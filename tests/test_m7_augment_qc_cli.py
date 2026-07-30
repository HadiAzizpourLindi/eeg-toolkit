"""M7/M8 tests: augmentation stays out of the pipeline, QC renders, the CLI runs."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from eegkit.channels import set_montage
from eegkit.pipeline import STAGES, run_steps
from eegkit.proc import filters
from eegkit.proc.augment import augment_tensor
from eegkit.proc.epochs import epoch, reject_epochs
from eegkit.synthetic import (
    BadChannelRule,
    BlinkRule,
    Cohort,
    Group,
    HeadModel,
    LineRule,
    Oscillation,
    generate,
    generate_cohort,
)

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def _model(duration: float = 60.0, **kwargs) -> HeadModel:
    defaults = dict(
        ch_names=list(CH19), sfreq=128.0, duration_s=duration,
        oscillations=[Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55})],
        blinks=BlinkRule(rate_per_min=12.0, amplitude_uv=120.0),
        line=LineRule(freq=50.0, amplitude_uv=6.0),
        bad_channels=BadChannelRule(flat=["P8"], hot={"T7": 6.0}),
    )
    defaults.update(kwargs)
    return HeadModel(**defaults)


def _epochs(duration: float = 60.0):
    rec = filters.bandpass(set_montage(generate(_model(duration), seed=0)), 0.5, 40.0)
    return epoch(rec, length=3.0, overlap=0.0)


# ---------------------------------------------------------------- augmentation


def test_augmentation_is_not_a_pipeline_stage():
    # Structural, not documentary: as long as augmentation is in the registry,
    # someone eventually runs it before the train/test split.
    assert not any("augment" in name for name in STAGES)


def test_augmentation_balances_the_classes(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((30, 4, 50)).astype(np.float32)
    manifest = pd.DataFrame({
        "subject": ["s%02d" % (i // 5) for i in range(30)],
        "epoch": np.arange(30),
        "label": [0] * 20 + [1] * 10,
    })
    np.save(tmp_path / "epochs.npy", data)
    manifest.to_csv(tmp_path / "manifest.csv", index=False)

    out = augment_tensor(tmp_path / "epochs.npy", tmp_path / "manifest.csv", tmp_path / "aug")
    grown = np.load(out / "epochs.npy")
    table = pd.read_csv(out / "manifest.csv")

    assert grown.shape[0] == len(table) == 40
    assert table["label"].value_counts().to_dict() == {0: 20, 1: 20}


def test_augmented_rows_keep_their_subject_and_record_provenance(tmp_path):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "epochs.npy", rng.standard_normal((30, 4, 50)).astype(np.float32))
    pd.DataFrame({
        "subject": ["s%02d" % (i // 5) for i in range(30)],
        "epoch": np.arange(30),
        "label": [0] * 20 + [1] * 10,
    }).to_csv(tmp_path / "manifest.csv", index=False)

    out = augment_tensor(tmp_path / "epochs.npy", tmp_path / "manifest.csv", tmp_path / "aug")
    table = pd.read_csv(out / "manifest.csv")
    made = table[table["augmented"]]

    assert (made["source_epoch"] >= 0).all(), "every synthetic row names its origin"
    assert set(made["subject"]) <= set(table.loc[~table["augmented"], "subject"])
    assert (made["label"] == 1).all(), "only the minority class was grown"


def test_augmentation_requires_labels(tmp_path):
    np.save(tmp_path / "epochs.npy", np.zeros((4, 2, 10), dtype=np.float32))
    pd.DataFrame({"subject": ["a"] * 4, "epoch": range(4)}).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    with pytest.raises(ValueError, match="needs class labels"):
        augment_tensor(tmp_path / "epochs.npy", tmp_path / "manifest.csv", tmp_path / "aug")


def test_augmentation_rejects_a_mismatched_manifest(tmp_path):
    np.save(tmp_path / "epochs.npy", np.zeros((4, 2, 10), dtype=np.float32))
    pd.DataFrame({"subject": ["a"] * 3, "epoch": range(3), "label": 0}).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    with pytest.raises(ValueError, match="manifest has 3 rows"):
        augment_tensor(tmp_path / "epochs.npy", tmp_path / "manifest.csv", tmp_path / "aug")


# --------------------------------------------------------------------- QC


def test_subject_panel_renders_for_a_recording(tmp_path):
    from eegkit.qc.report import subject_panel

    rec = set_montage(generate(_model(30.0), seed=0))
    path = subject_panel(filters.detect_line_freq(rec), tmp_path / "qc.png")
    assert path.exists() and path.stat().st_size > 10_000


def test_subject_panel_renders_for_epochs_with_rejection(tmp_path):
    from eegkit.qc.report import subject_panel

    marked = reject_epochs(_epochs(60.0), ptp_uv=120.0, mode="mark")
    path = subject_panel(marked, tmp_path / "qc.png")
    assert path.exists()


def test_subject_panel_includes_ica_topographies(tmp_path):
    from eegkit.proc import reference
    from eegkit.proc.ica import ica_classify, ica_fit
    from eegkit.qc.report import subject_panel

    rec = reference.average_reference(
        filters.bandpass(set_montage(generate(_model(60.0), seed=0)), 0.5, 40.0)
    )
    with pytest.warns(UserWarning):
        fitted = ica_classify(ica_fit(rec, seed=0))
    plain = subject_panel(rec, tmp_path / "plain.png")
    with_ica = subject_panel(fitted, tmp_path / "ica.png")
    assert with_ica.stat().st_size > plain.stat().st_size, "the topomap row must add content"


def test_cohort_report_summarises_a_run(tmp_path):
    from eegkit.pipeline import run
    from eegkit.qc.report import cohort_report

    root = tmp_path / "in"
    generate_cohort(
        _model(30.0), Cohort(n_subjects=4, seed=1, groups=[Group("a", 0), Group("b", 1)]),
        root, n_subjects=4, verbose=False,
    )
    out_dir = tmp_path / "out"
    run({
        "input": {"cohort": {"root": str(root), "glob": "*.edf"}},
        "output": {"dir": str(out_dir)},
        "steps": [
            {"name": "set_montage"},
            {"name": "detect_line_freq"},
            {"name": "bandpass", "l_freq": 0.5, "h_freq": 40.0},
            {"name": "detect_bad_channels"},
            {"name": "epoch", "length": 3.0, "overlap": 0.0},
            {"name": "reject_epochs", "ptp_uv": 150.0},
        ],
    }, verbose=False)

    written = cohort_report(out_dir, tmp_path / "report")
    names = {p.name for p in written}
    assert "cohort.png" in names and "subjects.csv" in names
    assert (tmp_path / "report" / "cohort.png").stat().st_size > 10_000


def test_cohort_report_needs_a_real_run_directory(tmp_path):
    from eegkit.qc.report import cohort_report

    with pytest.raises(FileNotFoundError, match="cohort run output"):
        cohort_report(tmp_path, tmp_path / "out")


# -------------------------------------------------------------------- CLI


def _cli(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "eegkit.cli", *args],
                          capture_output=True, text=True, cwd=cwd)


def test_cli_synth_info_and_run_end_to_end(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text(yaml.safe_dump({
        "model": {
            "ch_names": CH19, "sfreq": 128.0, "duration_s": 30.0,
            "oscillations": [{"name": "alpha", "fmin": 8.0, "fmax": 12.0,
                              "amplitude_uv": 25.0,
                              "topography": {"center": "Oz", "sigma": 0.55}}],
            "line": {"freq": [50.0, 60.0], "amplitude_uv": 8.0},
        },
        "cohort": {"n_subjects": 2, "seed": 1},
    }))

    made = _cli("synth", "-c", str(config), "-o", str(tmp_path / "s.edf"))
    assert made.returncode == 0, made.stderr
    assert (tmp_path / "s.edf").exists() and (tmp_path / "s.truth.json").exists()

    described = _cli("info", str(tmp_path / "s.edf"))
    assert described.returncode == 0, described.stderr
    assert "mains" in described.stdout and "montage" in described.stdout

    scanned = _cli("scan", str(tmp_path / "s.edf"))
    assert scanned.returncode == 0 and "signals" in scanned.stdout

    pipeline = tmp_path / "run.yaml"
    pipeline.write_text(yaml.safe_dump({
        "input": {"path": str(tmp_path / "s.edf")},
        "output": {"path": str(tmp_path / "out.npz")},
        "steps": [
            {"name": "set_montage"},
            {"name": "bandpass", "l_freq": 0.5, "h_freq": 40.0},
            {"name": "average_reference"},
            {"name": "epoch", "length": 3.0, "overlap": 0.0},
        ],
    }))
    ran = _cli("run", str(pipeline))
    assert ran.returncode == 0, ran.stderr

    from eegkit.io import npz

    assert npz.read_epochs(tmp_path / "out.npz").shape == (10, 19, 384)


def test_cli_synth_writes_a_cohort_directory(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"ch_names": CH19[:6], "sfreq": 100.0, "duration_s": 10.0},
        "cohort": {"n_subjects": 2, "seed": 0},
    }))
    made = _cli("synth", "-c", str(config), "-o", str(tmp_path / "cohort"), "--n-subjects", "5")
    assert made.returncode == 0, made.stderr
    assert len(list((tmp_path / "cohort").glob("*.edf"))) == 5
    assert (tmp_path / "cohort" / "truth.csv").exists()


def test_cli_fetch_is_honest_about_having_no_datasets():
    result = _cli("fetch")
    assert result.returncode == 0
    assert "No datasets are registered yet" in result.stdout


def test_cli_reports_a_bad_stage_name(tmp_path):
    pipeline = tmp_path / "run.yaml"
    pipeline.write_text(yaml.safe_dump({
        "input": {"path": "nope.edf"},
        "steps": [{"name": "not_a_stage"}],
    }))
    result = _cli("run", str(pipeline))
    assert result.returncode != 0
    assert "unknown stage" in (result.stderr + result.stdout)


def test_run_steps_is_the_only_path_data_takes():
    # The cohort isolation guarantee in one assertion: run_steps takes a single
    # recording, so no stage can ever see two subjects' data at once.
    import inspect

    signature = inspect.signature(run_steps)
    assert list(signature.parameters)[0] == "rec"
    annotation = signature.parameters["rec"].annotation
    assert "EEGRecording" in str(annotation)
