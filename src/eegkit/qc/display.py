"""Individual QC plots.

Every function takes an axis and draws on it, so :mod:`eegkit.qc.report` can
compose them into panels without any of them owning a figure. The backend is
forced to Agg on import: QC has to work in CI and over SSH, and a plot that
blocks on a missing display is worse than no plot.
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

from ..data import EEGEpochs  # noqa: E402
from ..montage import Montage  # noqa: E402


def _flatten(obj) -> np.ndarray:
    """``(n_channels, n_samples)`` view of either container."""
    data = obj.data.astype(np.float64)
    if data.ndim == 3:
        return data.transpose(1, 0, 2).reshape(data.shape[1], -1)
    return data


def plot_psd(
    ax, obj, label: str = "", line_freq: Optional[float] = None, color: Optional[str] = None
) -> None:
    """Median power spectrum across channels, with an inter-quartile band."""
    data = _flatten(obj)
    nperseg = int(min(data.shape[1], max(256, obj.sfreq * 4)))
    freqs, psd = welch(data, fs=obj.sfreq, nperseg=nperseg, axis=1)
    median = np.median(psd, axis=0)
    lo, hi = np.percentile(psd, [25, 75], axis=0)

    ax.fill_between(freqs, lo, hi, alpha=0.2, color=color)
    ax.plot(freqs, median, lw=1.2, label=label or None, color=color)
    if line_freq:
        ax.axvline(line_freq, color="crimson", ls=":", lw=1,
                   label=f"mains {line_freq:g} Hz")
    ax.set_yscale("log")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(r"PSD ($\mu V^2$/Hz)")
    ax.set_xlim(0, min(60, obj.sfreq / 2))
    if label or line_freq:
        ax.legend(fontsize=7)


def plot_channel_variance(ax, obj, bads: Sequence[str] = ()) -> None:
    """Per-channel standard deviation, bads highlighted.

    The single most informative one-glance QC plot: a dead channel is a bar at
    zero and a hot one is a bar off the top, and both are obvious before any
    threshold is chosen.
    """
    data = _flatten(obj)
    std = data.std(axis=1)
    colors = ["crimson" if c in set(bads) else "steelblue" for c in obj.ch_names]
    ax.bar(range(len(std)), std, color=colors)
    ax.set_xticks(range(len(std)))
    ax.set_xticklabels(obj.ch_names, rotation=90, fontsize=6)
    ax.set_ylabel(r"std ($\mu$V)")
    median = float(np.median(std))
    ax.axhline(median, color="gray", ls="--", lw=0.8)
    ax.set_title(f"channel variance (median {median:.1f} " + r"$\mu$V)", fontsize=9)


def plot_topomap(
    ax, values: np.ndarray, ch_names: Sequence[str], montage: Montage, title: str = ""
) -> None:
    """Scalp map by inverse-distance interpolation onto a head outline.

    Deliberately simple: the map is a QC aid for spotting which components are
    frontal and which are focal, not a publication figure, and a crude
    interpolation makes that judgement just as well as a careful one.
    """
    placeable = [c for c in ch_names if c in montage]
    if len(placeable) < 3:
        ax.text(0.5, 0.5, "no montage", ha="center", va="center", fontsize=8)
        ax.set_axis_off()
        return

    idx = [list(ch_names).index(c) for c in placeable]
    xyz = montage.coords(placeable)
    v = np.asarray(values, dtype=np.float64)[idx]

    # Azimuthal-equidistant projection: distance from the vertex maps to radius,
    # which keeps the standard round-head look with the nose at the top.
    theta = np.arccos(np.clip(xyz[:, 2], -1, 1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    px, py = theta * np.cos(phi), theta * np.sin(phi)

    grid = np.linspace(-np.pi / 2, np.pi / 2, 80)
    gx, gy = np.meshgrid(grid, grid)
    d2 = (gx[..., None] - px) ** 2 + (gy[..., None] - py) ** 2
    weights = 1.0 / np.maximum(d2, 1e-6) ** 1.5
    gz = (weights * v).sum(axis=-1) / weights.sum(axis=-1)
    gz[gx ** 2 + gy ** 2 > (np.pi / 2) ** 2] = np.nan

    limit = float(np.nanmax(np.abs(v))) or 1.0
    ax.imshow(gz, origin="lower", extent=(-np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2),
              cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="bilinear")
    ax.scatter(px, py, s=4, c="k", zorder=3)
    ax.add_patch(plt.Circle((0, 0), np.pi / 2, fill=False, lw=1.0, color="k"))
    ax.plot([0, 0], [np.pi / 2, np.pi / 2 + 0.15], color="k", lw=1.0)  # nose
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=7)


def plot_traces(
    ax, obj, seconds: float = 10.0, max_channels: int = 20, bads: Sequence[str] = ()
) -> None:
    """Stacked time traces --- the plot that catches what statistics miss."""
    data = _flatten(obj)
    n = min(int(seconds * obj.sfreq), data.shape[1])
    show = list(obj.ch_names)[:max_channels]
    t = np.arange(n) / obj.sfreq
    spacing = 4.0 * float(np.median(data.std(axis=1))) or 1.0

    for row, ch in enumerate(show):
        i = list(obj.ch_names).index(ch)
        color = "crimson" if ch in set(bads) else "k"
        ax.plot(t, data[i, :n] + row * spacing, lw=0.4, color=color)
    ax.set_yticks([row * spacing for row in range(len(show))])
    ax.set_yticklabels(show, fontsize=6)
    ax.set_xlabel("time (s)")
    ax.set_xlim(0, t[-1] if n else 1)
    ax.set_title(f"first {n / obj.sfreq:.0f} s", fontsize=9)


def plot_rejection(ax, epochs: EEGEpochs) -> None:
    """Per-epoch peak-to-peak with rejected epochs marked."""
    data = epochs.data.astype(np.float64)
    ptp = np.ptp(data, axis=2).max(axis=1)
    rejected = (epochs.metadata["reject"].to_numpy(dtype=bool)
                if "reject" in epochs.metadata else np.zeros(len(ptp), bool))
    ax.plot(np.arange(len(ptp)), ptp, lw=0.8, color="steelblue")
    if rejected.any():
        ax.scatter(np.nonzero(rejected)[0], ptp[rejected], s=10, color="crimson", zorder=3,
                   label=f"{int(rejected.sum())} marked")
        ax.legend(fontsize=7)
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"max p-p ($\mu$V)")
    ax.set_title("epoch amplitude", fontsize=9)
