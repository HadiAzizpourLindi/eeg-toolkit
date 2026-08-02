"""M2/M3 tests: stage ordering, varying channel counts, and cohort mode."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from eegkit.data import EEGEpochs
from eegkit.pipeline import STAGES, run, run_steps, subject_split, validate_steps
from eegkit.proc.epochs import epoch
from eegkit.synthetic import (
    BadChannelRule,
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
CH32 = CH19 + ["AF3", "AF4", "FC1", "FC2", "FC5", "FC6", "CP1", "CP2", "CP5", "CP6",
               "PO3", "PO4", "Oz"]

STEPS = [
    {"name": "set_montage"},
    {"name": "detect_line_freq", "candidates": [50.0, 60.0]},
    {"name": "bandpass", "l_freq": 0.5, "h_freq": 40.0},
    {"name": "average_reference"},
    {"name": "resample", "sfreq": 100.0},
    {"name": "epoch", "length": 3.0, "overlap": 0.0},
    {"name": "zscore_channel", "scope": "record"},
]


def _model(ch_names=None, duration: float = 60.0, **kwargs) -> HeadModel:
    defaults = dict(
        ch_names=list(ch_names or CH19), sfreq=256.0, duration_s=duration,
        oscillations=[Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55})],
        line=LineRule(freq=[50.0, 60.0], amplitude_uv=8.0),
    )
    defaults.update(kwargs)
    return HeadModel(**defaults)


# ------------------------------------------------------------ order checking


def test_every_registered_stage_declares_a_domain():
    from eegkit.pipeline import _DOMAIN

    assert set(STAGES) == set(_DOMAIN), "a stage without a domain escapes order validation"


def test_filtering_after_epoching_is_rejected_before_reading_data():
    bad = [{"name": "epoch", "length": 3.0, "overlap": 0.0}, {"name": "bandpass",
                                                              "l_freq": 0.5, "h_freq": 40.0}]
    with pytest.raises(ValueError, match="needs continuous data"):
        validate_steps(bad, verbose=False)


def test_epoched_stage_before_epoching_is_rejected():
    with pytest.raises(ValueError, match="needs epoched data"):
        validate_steps([{"name": "reject_epochs", "ptp_uv": 100.0}], verbose=False)


def test_unknown_stage_names_are_listed():
    with pytest.raises(KeyError, match="unknown stage 'bandpas'"):
        validate_steps([{"name": "bandpas"}], verbose=False)


def test_notch_after_resample_warns():
    steps = [{"name": "resample", "sfreq": 100.0}, {"name": "notch", "freq": 50.0}]
    with pytest.warns(UserWarning, match="notch first"):
        validate_steps(steps, verbose=False)


def test_normalising_before_rejection_warns():
    steps = [
        {"name": "epoch", "length": 3.0, "overlap": 0.0},
        {"name": "zscore_channel"},
        {"name": "reject_epochs", "ptp_uv": 100.0},
    ]
    with pytest.warns(UserWarning, match="microvolt thresholds"):
        validate_steps(steps, verbose=False)


def test_disabled_stages_are_skipped_entirely():
    steps = [dict(s) for s in STEPS]
    steps[2]["enabled"] = False
    names = validate_steps(steps, verbose=False)
    assert "bandpass" not in names
    out = run_steps(generate(_model(), seed=0), steps, verbose=False)
    assert "bandpass" not in " ".join(out.history)


# ------------------------------------------------- varying channel counts


@pytest.mark.parametrize("ch_names", [CH19[:8], CH19, CH32])
def test_the_same_config_runs_on_any_channel_count(ch_names):
    rec = generate(_model(ch_names=ch_names, duration=60.0), seed=0)
    out = run_steps(rec, STEPS, verbose=False)
    assert out.shape == (20, len(ch_names), 300)


def test_concat_raises_on_mismatched_channel_sets():
    a = epoch(generate(_model(CH19, 30.0), "s1", seed=0), length=3.0, overlap=0.0)
    b = epoch(generate(_model(CH19[:-1], 30.0), "s2", seed=1), length=3.0, overlap=0.0)
    with pytest.raises(ValueError, match="different channel set"):
        EEGEpochs.concat([a, b])


def test_concat_intersect_keeps_the_common_labels():
    a = epoch(generate(_model(CH19, 30.0), "s1", seed=0), length=3.0, overlap=0.0)
    b = epoch(generate(_model(CH19[:-1], 30.0), "s2", seed=1), length=3.0, overlap=0.0)
    out = EEGEpochs.concat([a, b], on_mismatch="intersect")
    assert out.ch_names == CH19[:-1]
    assert out.n_epochs == a.n_epochs + b.n_epochs
    assert "O2" in out.metadata["dropped_channels"].dropna().iloc[-1]


def test_concat_union_interpolates_and_flags():
    a = epoch(generate(_model(CH19, 30.0), "s1", seed=0), length=3.0, overlap=0.0)
    b = epoch(generate(_model(CH19[:-1], 30.0), "s2", seed=1), length=3.0, overlap=0.0)
    out = EEGEpochs.concat([a, b], on_mismatch="union")
    assert out.ch_names == CH19
    # The subject that never had O2 gets a reconstruction, and it is marked as
    # one — an interpolated channel is not a measured channel.
    flagged = out.metadata["interpolated_channels"].fillna("")
    assert (flagged == "O2").sum() == b.n_epochs
    assert "O2" in out.bads


def test_concat_rejects_incompatible_epoch_lengths():
    a = epoch(generate(_model(CH19, 30.0), "s1", seed=0), length=3.0, overlap=0.0)
    b = epoch(generate(_model(CH19, 30.0), "s2", seed=1), length=2.0, overlap=0.0)
    with pytest.raises(ValueError, match="epoch length must match"):
        EEGEpochs.concat([a, b])


# --------------------------------------------------------------- cohort mode


def _cohort(tmp_path, n=6, ch_names=None, duration=30.0):
    model = _model(ch_names=ch_names, duration=duration,
                   bad_channels=BadChannelRule(flat=["P8"], hot={"T7": 6.0}))
    cohort = Cohort(n_subjects=n, seed=3,
                    groups=[Group("control", 0), Group("patient", 1, effects={"alpha": 0.6})])
    generate_cohort(model, cohort, tmp_path, n_subjects=n, verbose=False)
    return tmp_path


def _cohort_config(root, out_dir, cache=None, **cohort_kwargs) -> dict:
    spec = {"root": str(root), "glob": "*.edf", "labels": str(root / "labels.csv")}
    spec.update(cohort_kwargs)
    output = {"dir": str(out_dir)}
    if cache:
        output["per_subject_dir"] = str(cache)
    return {"input": {"cohort": spec}, "output": output, "steps": STEPS}


def test_cohort_tensor_rows_match_the_manifest(tmp_path):
    root = _cohort(tmp_path / "in", n=6)
    out_dir = tmp_path / "out"
    cohort = run(_cohort_config(root, out_dir), verbose=False)

    tensor = np.load(out_dir / "epochs.npy")
    manifest = pd.read_csv(out_dir / "manifest.csv")
    subjects = pd.read_csv(out_dir / "subjects.csv")

    assert tensor.shape[0] == len(manifest) == cohort.n_epochs
    assert len(subjects) == 6 and (subjects["status"] == "ok").all()
    assert manifest["subject"].nunique() == 6
    assert (out_dir / "config.resolved.yaml").exists()


def test_cohort_records_the_per_subject_mains_frequency(tmp_path):
    root = _cohort(tmp_path / "in", n=8)
    out_dir = tmp_path / "out"
    run(_cohort_config(root, out_dir), verbose=False)

    subjects = pd.read_csv(out_dir / "subjects.csv")
    truth = pd.read_csv(root / "truth.csv")
    merged = subjects.merge(truth, on="subject", suffixes=("_found", "_true"))
    assert (merged["line_freq_found"] == merged["line_freq_true"]).all()
    assert merged["line_freq_true"].nunique() == 2, "the cohort must genuinely mix 50 and 60 Hz"


def test_labels_are_joined_into_the_manifest(tmp_path):
    root = _cohort(tmp_path / "in", n=6)
    out_dir = tmp_path / "out"
    run(_cohort_config(root, out_dir), verbose=False)
    manifest = pd.read_csv(out_dir / "manifest.csv")
    assert set(manifest["label"].unique()) == {0, 1}


def test_one_corrupt_file_does_not_kill_the_cohort(tmp_path):
    root = _cohort(tmp_path / "in", n=6)
    (root / "sub-003.edf").write_bytes(b"not an edf at all")
    out_dir = tmp_path / "out"

    with pytest.warns(UserWarning, match="failed and was skipped"):
        cohort = run(_cohort_config(root, out_dir), verbose=False)

    subjects = pd.read_csv(out_dir / "subjects.csv")
    assert (subjects["status"] == "ok").sum() == 5
    assert subjects.loc[subjects["subject"] == "sub-003", "status"].iloc[0].startswith("error")
    assert cohort.metadata["subject"].nunique() == 5


def test_on_error_raise_propagates(tmp_path):
    root = _cohort(tmp_path / "in", n=3)
    (root / "sub-002.edf").write_bytes(b"broken")
    cfg = _cohort_config(root, tmp_path / "out", on_error="raise")
    with pytest.raises(Exception):
        run(cfg, verbose=False)


def test_resume_reproduces_the_tensor_exactly(tmp_path):
    root = _cohort(tmp_path / "in", n=5)
    cache = tmp_path / "cache"
    first = run(_cohort_config(root, tmp_path / "a", cache), verbose=False)

    cfg = _cohort_config(root, tmp_path / "b", cache)
    cfg["resume"] = True
    second = run(cfg, verbose=False)

    assert np.array_equal(first.data, second.data)
    assert (pd.read_csv(tmp_path / "b" / "subjects.csv")["status"] == "cached").all()


def test_cohort_pipeline_must_end_in_epochs(tmp_path):
    root = _cohort(tmp_path / "in", n=2)
    cfg = _cohort_config(root, tmp_path / "out")
    cfg["steps"] = STEPS[:4]                       # stops while still continuous
    with pytest.warns(UserWarning):
        with pytest.raises(RuntimeError, match="every subject failed"):
            run(cfg, verbose=False)


def test_shipped_configs_all_validate():
    from pathlib import Path

    for path in sorted(Path("configs").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        if "steps" in cfg:
            validate_steps(cfg["steps"], verbose=False)


# ---------------------------------------------------------------- splitting


def test_split_never_puts_one_subject_on_both_sides(tmp_path):
    root = _cohort(tmp_path / "in", n=8)
    out_dir = tmp_path / "out"
    run(_cohort_config(root, out_dir), verbose=False)

    manifest = pd.read_csv(out_dir / "manifest.csv")
    train, test = subject_split(manifest, test_size=0.25, seed=0)
    train_subjects = set(manifest.iloc[train]["subject"])
    test_subjects = set(manifest.iloc[test]["subject"])
    assert not (train_subjects & test_subjects), "a subject in both splits leaks"
    assert train_subjects and test_subjects


def test_regex_subject_id_extracts_the_participant():
    from pathlib import Path

    from eegkit.pipeline import _subject_id

    a = Path("STUDY.INIT.100200300_RSEO_01_010203_112233_RawEEG.set")
    b = Path("STUDY.INIT.100200300_RSEO_02_010203_112233_RawEEG.set")
    assert _subject_id(a, "stem") != _subject_id(b, "stem"), "the default cannot group them"
    pattern = r"regex:INIT\.(\d+)_"
    assert _subject_id(a, pattern) == _subject_id(b, pattern) == "100200300"


def test_regex_subject_id_reports_a_pattern_that_does_not_match():
    from pathlib import Path

    from eegkit.pipeline import _subject_id

    with pytest.raises(ValueError, match="did not match"):
        _subject_id(Path("sub-001.set"), r"regex:INIT\.(\d+)_")


def test_split_warns_when_two_ids_look_like_one_person():
    # Found on a real cohort: '..._RSEO_01_...' and '..._RSEO_02_...' are two
    # sessions of one participant, and the session counter sits in the MIDDLE
    # of the name, where a trailing-suffix check would never see it.
    manifest = pd.DataFrame({"subject": [
        "STUDY.INIT.100200300_RSEO_01_010203_112233_RawEEG",
        "STUDY.INIT.100200300_RSEO_02_010203_112233_RawEEG",
        "STUDY.INIT.100200400_RSEO_01_040506_223344_RawEEG",
        "STUDY.INIT.100200500_RSEO_01_070809_334455_RawEEG",
    ] * 4})
    with pytest.warns(UserWarning, match="repeat session of the same person"):
        subject_split(manifest, test_size=0.25, seed=0, stratify_by=None)


def test_split_does_not_warn_on_genuinely_different_participants():
    manifest = pd.DataFrame({"subject": [
        "STUDY.INIT.100200400_RSEO_01_040506_223344_RawEEG",
        "STUDY.INIT.100200500_RSEO_01_070809_334455_RawEEG",
        "STUDY.INIT.100200600_RSEO_01_101112_445566_RawEEG",
    ] * 4})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        subject_split(manifest, test_size=0.34, seed=0, stratify_by=None)
    assert not [c for c in caught if "repeat session" in str(c.message)]


def test_split_stratifies_by_subject_label(tmp_path):
    root = _cohort(tmp_path / "in", n=8)
    out_dir = tmp_path / "out"
    run(_cohort_config(root, out_dir), verbose=False)

    manifest = pd.read_csv(out_dir / "manifest.csv")
    _, test = subject_split(manifest, test_size=0.25, seed=0, stratify_by="label")
    assert manifest.iloc[test]["label"].nunique() == 2, "both classes must reach the test set"
