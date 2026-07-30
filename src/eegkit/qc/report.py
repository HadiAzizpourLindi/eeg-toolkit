"""Composed QC panels: one subject, or a whole cohort run.

Two audiences. The subject panel is what you look at before freezing ICA
component indices or tuning a bad-channel threshold. The cohort report is what
tells you, after a long run, which subjects went wrong and how --- the questions
that otherwise get answered by re-running everything with print statements.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..data import EEGEpochs, EEGRecording  # noqa: E402
from . import display  # noqa: E402


def subject_panel(
    obj: Union[EEGRecording, EEGEpochs],
    path: Union[str, Path],
    before: Optional[Union[EEGRecording, EEGEpochs]] = None,
    max_components: int = 12,
) -> Path:
    """Write a one-subject QC figure.

    Pass ``before`` to get the spectrum overlaid pre- and post-processing, which
    is the fastest way to see whether a filter did what it was meant to and
    nothing else.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    scores = obj.meta.get("ica_scores")
    has_ica = scores is not None and "ica" in obj.meta
    n_rows = 3 if has_ica else 2
    fig = plt.figure(figsize=(12, 3.4 * n_rows))
    grid = fig.add_gridspec(n_rows, 3, hspace=0.55, wspace=0.28)

    line = obj.meta.get("line_freq") or {}
    line_hz = line.get("freq") if isinstance(line, dict) else None

    ax = fig.add_subplot(grid[0, 0])
    if before is not None:
        display.plot_psd(ax, before, label="before", color="gray")
    display.plot_psd(ax, obj, label="after" if before is not None else "", line_freq=line_hz,
                     color="steelblue")
    ax.set_title("power spectrum", fontsize=9)

    display.plot_channel_variance(fig.add_subplot(grid[0, 1:]), obj, bads=obj.bads)
    display.plot_traces(fig.add_subplot(grid[1, :2]), obj, bads=obj.bads)

    ax = fig.add_subplot(grid[1, 2])
    if isinstance(obj, EEGEpochs):
        display.plot_rejection(ax, obj)
    else:
        montage = obj.ensure_montage()
        std = obj.data.astype(np.float64).std(axis=1)
        display.plot_topomap(ax, std, obj.ch_names, montage, "channel std")

    if has_ica:
        montage = obj.ensure_montage()
        solution = obj.meta["ica"]
        n_show = min(max_components, solution["n_components"])
        sub = grid[2, :].subgridspec(1, n_show, wspace=0.05)
        excluded = set(obj.meta.get("ica_excluded", []))
        suggested = set(obj.meta.get("ica_suggested_exclude", []))
        for i in range(n_show):
            ax = fig.add_subplot(sub[0, i])
            label = scores.iloc[i]["label"] if i < len(scores) else "?"
            mark = "X " if i in excluded else ("* " if i in suggested else "")
            display.plot_topomap(
                ax, solution["mixing"][:, i], solution["ch_names"], montage,
                f"{mark}IC{i}\n{label}",
            )

    subject = obj.subject or Path(path).stem
    bads = f" | bads: {obj.bads}" if obj.bads else ""
    mains = f" | mains {line_hz:g} Hz" if line_hz else " | mains not detected"
    fig.suptitle(
        f"eegkit QC — {subject} | {obj.n_channels} ch @ {obj.sfreq:g} Hz{mains}{bads}",
        fontsize=10,
    )
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def _categorical_bar(ax, labels: List[str], values: List[float], colors) -> None:
    """Bar chart that stays readable when there are only one or two categories.

    Matplotlib stretches a lone bar across the whole axis, which reads as a
    filled panel rather than a count. Reserving room for at least four slots
    keeps a one-category result recognisable as one bar.
    """
    x = np.arange(len(labels))
    longest = max((len(str(v)) for v in labels), default=0)
    tilt = longest > 6 or len(labels) > 8
    ax.bar(x, values, width=0.6, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=60 if tilt else 0,
                       ha="right" if tilt else "center")
    ax.set_xlim(-0.75, max(len(labels), 4) - 0.25)


def cohort_report(run_dir: Union[str, Path], out_dir: Union[str, Path]) -> List[Path]:
    """Summarise a completed cohort run.

    Reads ``subjects.csv`` and ``manifest.csv`` from ``run_dir`` and writes a
    figure plus a rejection table. Answers, in one look: did every subject
    finish, did they all yield a comparable number of epochs, are the bad
    channels concentrated in one site, and did the cohort mix mains frequencies.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    subjects_path = run_dir / "subjects.csv"
    manifest_path = run_dir / "manifest.csv"
    if not subjects_path.exists():
        raise FileNotFoundError(f"{subjects_path} not found; is {run_dir} a cohort run output?")
    subjects = pd.read_csv(subjects_path)
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.subplots_adjust(hspace=0.45, wspace=0.28)

    ax = axes[0, 0]
    status = subjects["status"].astype(str).str.split(":").str[0].value_counts()
    _categorical_bar(
        ax, list(status.index), list(status.values),
        ["seagreen" if s in ("ok", "cached") else "crimson" for s in status.index],
    )
    ax.set_title(f"subject status ({len(subjects)} total)", fontsize=9)
    ax.set_ylabel("subjects")

    ax = axes[0, 1]
    if "n_epochs" in subjects:
        counts = subjects["n_epochs"].dropna()
        ax.bar(range(len(counts)), counts, color="steelblue")
        ax.axhline(counts.median(), color="gray", ls="--", lw=0.8)
        ax.set_xlabel("subject")
        ax.set_ylabel("epochs")
        ax.set_title(f"epochs per subject (median {counts.median():.0f})", fontsize=9)

    ax = axes[1, 0]
    bad_lists = subjects.get("bads", pd.Series(dtype=str)).fillna("").astype(str)
    tally: dict = {}
    for entry in bad_lists:
        for ch in filter(None, entry.split(";")):
            tally[ch] = tally.get(ch, 0) + 1
    if tally:
        order = sorted(tally, key=tally.get, reverse=True)
        _categorical_bar(ax, order, [tally[c] for c in order], "crimson")
        ax.set_ylabel("subjects")
    else:
        ax.text(0.5, 0.5, "no bad channels flagged", ha="center", va="center", fontsize=9)
        ax.set_axis_off()
    ax.set_title("bad channels across the cohort", fontsize=9)

    ax = axes[1, 1]
    if "line_freq" in subjects and subjects["line_freq"].notna().any():
        found = subjects["line_freq"].value_counts(dropna=False)
        labels = [("not detected" if pd.isna(k) else f"{k:g} Hz") for k in found.index]
        _categorical_bar(ax, labels, list(found.values), "slateblue")
        ax.set_ylabel("subjects")
        ax.set_title("detected mains frequency", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no mains measurements", ha="center", va="center", fontsize=9)
        ax.set_axis_off()

    fig.suptitle(f"eegkit cohort report — {run_dir}", fontsize=11)
    path = out_dir / "cohort.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    if manifest is not None and "reject_reason" in manifest.columns:
        reasons = manifest.loc[manifest.get("reject", False).astype(bool), "reject_reason"]
        table = (reasons.fillna("").value_counts().rename_axis("reason")
                 .reset_index(name="epochs"))
        path = out_dir / "rejection.csv"
        table.to_csv(path, index=False)
        written.append(path)

    path = out_dir / "subjects.csv"
    subjects.to_csv(path, index=False)
    written.append(path)
    return written
