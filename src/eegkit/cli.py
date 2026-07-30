"""Command-line interface.

The same functions the library exposes are what these commands call, so a CLI
run and a script run are the same computation. Configs are the real
documentation; these verbs are how you point at them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import click
import numpy as np

from . import __version__

# Public datasets are deliberately absent until their redistribution terms have
# actually been checked. An unvetted hard-coded URL is worse than no fetch verb.
DATASETS: dict = {}


def _load_any(path: str, subject: str = ""):
    """Read a recording from whatever format the suffix implies."""
    from .io import edf, npz

    suffix = Path(path).suffix.lower()
    if suffix == ".edf":
        return edf.read_edf(path, subject=subject)
    if suffix == ".npz":
        return npz.read(path)
    from .io import mne_io

    return mne_io.read_mne(path, subject=subject)


@click.group()
@click.version_option(__version__, prog_name="eegkit")
def main() -> None:
    """Minimal, non-destructive EEG preprocessing."""


# ------------------------------------------------------------------- synth


@main.command()
@click.option("-c", "--config", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Head-model config (see configs/model.yaml).")
@click.option("-o", "--output", required=True, type=click.Path(),
              help="Output file for one subject, or a directory for a cohort.")
@click.option("--n-subjects", type=int, default=None,
              help="Override the config's cohort size.")
@click.option("--format", "fmt", type=click.Choice(["edf", "npz"]), default="edf",
              help="Cohort output format.")
@click.option("-q", "--quiet", is_flag=True)
def synth(config: str, output: str, n_subjects: Optional[int], fmt: str, quiet: bool) -> None:
    """Generate synthetic EEG with recorded ground truth.

    Writes a cohort directory when OUTPUT has no file suffix, otherwise one
    subject. Quantity comes from the config unless --n-subjects overrides it.
    """
    from .io import edf, npz
    from .synthetic import generate, generate_cohort, load_model, subject_seed

    model, cohort = load_model(config)
    out = Path(output)

    if out.suffix.lower() in {".edf", ".npz"}:
        group = cohort.assign(1)[0]
        rec = generate(model, subject=out.stem, seed=subject_seed(cohort.seed, 0), group=group)
        if out.suffix.lower() == ".edf":
            edf.write_edf(rec, out)
        else:
            npz.write(rec, out)
        import json
        out.with_suffix(".truth.json").write_text(json.dumps(rec.meta["truth"], indent=2))
        if not quiet:
            click.echo(f"[synth] wrote {out} and {out.with_suffix('.truth.json').name}")
            click.echo(f"[synth] {rec!r}")
        return

    generate_cohort(model, cohort, out, n_subjects=n_subjects, fmt=fmt, verbose=not quiet)


# -------------------------------------------------------------------- scan


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
def scan(path: str) -> None:
    """Dump an EDF header without reading the signal data."""
    from .io.edf import scan_edf

    info = scan_edf(path)
    click.echo(f"{info['path']}")
    click.echo(f"  version        {info['version']!r}")
    click.echo(f"  patient        {info['patient']!r}")
    click.echo(f"  recording      {info['recording']!r}")
    click.echo(f"  start          {info['startdate']} {info['starttime']}")
    click.echo(f"  records        {info['n_records']} x {info['record_seconds']} s "
               f"= {info['duration']:.1f} s")
    click.echo(f"  signals        {info['n_signals']}")
    for label, unit, sf in zip(info["labels"], info["units"], info["sfreqs"]):
        click.echo(f"    {label:<16} {unit:<6} {sf:g} Hz")


# -------------------------------------------------------------------- info


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--line-candidates", default="50,60",
              help="Comma-separated mains candidates to test for.")
def info(path: str, line_candidates: str) -> None:
    """Summarise a recording: channels, amplitudes, montage, mains frequency."""
    from .proc.filters import detect_line_freq

    rec = _load_any(path)
    click.echo(f"{path}")
    click.echo(f"  subject        {rec.subject!r}")
    click.echo(f"  sfreq          {rec.sfreq:g} Hz")
    click.echo(f"  duration       {rec.duration:.1f} s ({rec.n_samples} samples)")
    click.echo(f"  channels       {rec.n_channels}")

    montage = rec.ensure_montage()
    missing = montage.missing(rec.ch_names)
    click.echo(f"  montage        {rec.n_channels - len(missing)}/{rec.n_channels} placed"
               + (f", no position for {missing}" if missing else ""))

    candidates = [float(v) for v in line_candidates.split(",") if v.strip()]
    scanned = detect_line_freq(rec, candidates=candidates)
    line = scanned.meta["line_freq"]
    if line["freq"] is None:
        click.echo(f"  mains          none detected (best SNR {line['best_snr_db']:.1f} dB "
                   f"< threshold)")
    else:
        click.echo(f"  mains          {line['freq']:g} Hz (SNR {line['snr_db']:.1f} dB)")

    # Flag channels with the real detector rather than a display-only rule of
    # thumb. An `info` that says a channel is fine while `detect_bad_channels`
    # flags it is worse than no summary at all.
    from .proc.badchans import detect_bad_channels

    scanned = detect_bad_channels(rec)
    scores = scanned.meta["badchan_scores"]
    data = rec.data.astype(np.float64)
    ptp = np.ptp(data, axis=1)

    click.echo(f"  bad channels   {scanned.bads or 'none'}")
    click.echo("  per-channel    label      std uV    p-p uV   nbr r   flag")
    for i, ch in enumerate(rec.ch_names):
        row = scores.iloc[i]
        neighbour = row["neighbour_r"]
        neighbour_text = "  n/a" if np.isnan(neighbour) else f"{neighbour:5.2f}"
        click.echo(
            f"                 {ch:<10} {row['std_uv']:8.2f} {ptp[i]:9.1f}   "
            f"{neighbour_text}   {row['reason']}"
        )


# --------------------------------------------------------------------- run


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("-q", "--quiet", is_flag=True)
def run(config: str, quiet: bool) -> None:
    """Run a pipeline config: one subject, or a whole cohort."""
    from .pipeline import run as run_pipeline

    result = run_pipeline(config, verbose=not quiet)
    if not quiet:
        click.echo(f"[run] {result!r}")


# ---------------------------------------------------------------------- qc


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", required=True, type=click.Path(), help="Output PNG.")
@click.option("--no-detect", is_flag=True,
              help="Skip the detection stages and report only what the file already carries.")
def qc(path: str, output: str, no_detect: bool) -> None:
    """Write a one-subject QC panel.

    Runs the two detection stages first unless they have already been run, so
    the panel can label the mains frequency and highlight bad channels. Both are
    non-destructive by construction, so this cannot change what is plotted --
    only what is annotated.
    """
    from .data import EEGRecording
    from .proc.badchans import detect_bad_channels
    from .proc.filters import detect_line_freq
    from .qc.report import subject_panel

    rec = _load_any(path)
    if not no_detect and isinstance(rec, EEGRecording):
        if "line_freq" not in rec.meta:
            rec = detect_line_freq(rec)
        if not rec.bads and "badchan_scores" not in rec.meta:
            rec = detect_bad_channels(rec)
            if rec.bads:
                click.echo(f"[qc] flagged {rec.bads}")

    subject_panel(rec, output)
    click.echo(f"[qc] wrote {output}")


# ------------------------------------------------------------------ report


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("-o", "--output", required=True, type=click.Path(), help="Output directory.")
def report(run_dir: str, output: str) -> None:
    """Write a cohort QC report from a completed run directory."""
    from .qc.report import cohort_report

    paths = cohort_report(run_dir, output)
    for p in paths:
        click.echo(f"[report] wrote {p}")


# ----------------------------------------------------------------- augment


@main.command()
@click.argument("tensor", type=click.Path(exists=True, dir_okay=False))
@click.argument("manifest", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", required=True, type=click.Path(),
              help="Output directory for the augmented tensor and manifest.")
@click.option("--target", default="balance",
              help="'balance' to match the majority class, or an integer target per class.")
@click.option("--seed", type=int, default=0)
def augment(tensor: str, manifest: str, output: str, target: str, seed: int) -> None:
    """Augment a minority class offline.

    Deliberately a separate verb rather than a pipeline stage: as long as
    augmentation is a stage, someone eventually puts it before the train/test
    split. It operates on an already-written tensor, and preserves subject
    identity so a subject-wise split still holds.
    """
    from .proc.augment import augment_tensor

    out = augment_tensor(tensor, manifest, output, target=target, seed=seed)
    click.echo(f"[augment] wrote {out}")


# ------------------------------------------------------------------- fetch


@main.command()
@click.option("--name", default=None, help="Dataset name.")
def fetch(name: Optional[str]) -> None:
    """Download a public dataset (none vetted for redistribution yet)."""
    if not DATASETS:
        click.echo("No datasets are registered yet.")
        click.echo("Public EEG corpora vary in their redistribution terms, so eegkit ships no")
        click.echo("download URLs it has not checked. Point `eegkit run` at your own files, or")
        click.echo("generate a cohort with `eegkit synth -c configs/model.yaml -o build/cohort/`.")
        return
    raise click.BadParameter(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")


if __name__ == "__main__":  # pragma: no cover
    main()
