"""M1 tests: the synthetic generator's ground truth, and file round-trips."""

from __future__ import annotations

import json

import numpy as np
import pytest

from eegkit.io import edf, npz
from eegkit.synthetic import (
    Cohort,
    Group,
    HeadModel,
    LineRule,
    Oscillation,
    generate,
    generate_cohort,
    subject_seed,
)

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def _model(duration: float = 60.0, ch_names=None, **kwargs) -> HeadModel:
    """A small but complete head model; tests override what they care about."""
    defaults = dict(
        ch_names=list(ch_names or CH19),
        sfreq=128.0,
        duration_s=duration,
        oscillations=[
            Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55}, 0.6),
            Oscillation("theta", 4.0, 8.0, 10.0, {"center": "Fz", "sigma": 0.7}, 0.7),
        ],
        line=LineRule(freq=50.0, amplitude_uv=8.0, harmonics=1),
    )
    defaults.update(kwargs)
    return HeadModel(**defaults)


def test_alpha_is_posterior_as_configured():
    rec = generate(_model(), seed=0)
    power = rec.meta["truth"]["band_power_clean"]["alpha"]
    occipital = power[rec.ch_names.index("O1")]
    frontal = power[rec.ch_names.index("Fp1")]
    assert occipital > 10 * frontal, "the alpha topography was centred on Oz"


def test_injected_bad_channels_are_exactly_what_the_truth_says():
    from eegkit.synthetic import BadChannelRule

    model = _model(bad_channels=BadChannelRule(flat=["P8"], hot={"T7": 6.0}))
    clean = generate(_model(), seed=0)
    rec = generate(model, seed=0)
    std = rec.data.astype(np.float64).std(axis=1)

    assert rec.meta["truth"]["bad_flat"] == ["P8"]
    assert rec.meta["truth"]["bad_hot"] == {"T7": 6.0}
    assert std[rec.ch_names.index("P8")] < 0.5, "the flat channel is near-silent"
    # The multiplier scales that channel's own baseline, not the montage
    # median, so compare against the same channel without the injection.
    base = clean.data.astype(np.float64).std(axis=1)[clean.ch_names.index("T7")]
    assert np.isclose(std[rec.ch_names.index("T7")], 6.0 * base, rtol=0.02)
    assert std[rec.ch_names.index("T7")] == std.max(), "the hot channel is the loudest"


def test_group_effect_lowers_alpha_by_the_stated_factor():
    model = _model()
    control = generate(model, seed=3, group=Group("control", 0))
    patient = generate(model, seed=3, group=Group("patient", 1, effects={"alpha": 0.5}))
    c = np.mean(control.meta["truth"]["band_power_clean"]["alpha"])
    p = np.mean(patient.meta["truth"]["band_power_clean"]["alpha"])
    assert p < c, "the patient group was configured with half the alpha amplitude"


def test_per_subject_seed_is_independent_of_cohort_size():
    model = _model(duration=20.0)
    small = generate(model, seed=subject_seed(7, 3))
    large = generate(model, seed=subject_seed(7, 3))
    assert np.array_equal(small.data, large.data)
    other = generate(model, seed=subject_seed(7, 4))
    assert not np.array_equal(small.data, other.data)


def test_line_frequency_is_drawn_per_subject():
    model = _model(line=LineRule(freq=[50.0, 60.0], amplitude_uv=8.0))
    seen = {generate(model, seed=subject_seed(0, i)).meta["truth"]["line_freq"]
            for i in range(12)}
    assert seen == {50.0, 60.0}, "a candidate list must produce a genuinely mixed cohort"


def test_any_channel_count_generates():
    for names in (CH19[:5], CH19, CH19 + ["AF3", "AF4", "FC1", "FC2", "Oz", "POz"]):
        rec = generate(_model(duration=10.0, ch_names=names), seed=0)
        assert rec.n_channels == len(names)


def test_edf_roundtrip_is_limited_only_by_quantisation(tmp_path):
    rec = generate(_model(duration=20.0), seed=0)
    path = tmp_path / "s.edf"
    edf.write_edf(rec, path)
    back = edf.read_edf(path)

    assert back.ch_names == rec.ch_names
    assert np.isclose(back.sfreq, rec.sfreq)
    peak = float(np.abs(rec.data).max())
    error = float(np.max(np.abs(back.data - rec.data[:, : back.n_samples])))
    assert error < peak * 1e-4, "16-bit storage should cost ~1e-5 relative"


def test_edf_scan_matches_the_written_header(tmp_path):
    rec = generate(_model(duration=10.0), seed=0)
    path = tmp_path / "s.edf"
    edf.write_edf(rec, path)
    header = edf.scan_edf(path)
    assert header["n_signals"] == rec.n_channels
    assert header["labels"] == rec.ch_names
    assert np.isclose(header["sfreqs"][0], rec.sfreq)


def test_edf_read_converts_volts_to_microvolts(tmp_path):
    # Hand-build a two-signal EDF declaring volts, and check the scaling.
    rec = generate(_model(duration=4.0, ch_names=["Cz", "Pz"]), seed=0)
    path = tmp_path / "v.edf"
    edf.write_edf(rec, path)
    raw = bytearray(path.read_bytes())
    unit_offset = 256 + 16 * 2 + 80 * 2          # labels, then transducers
    for i in range(2):
        raw[unit_offset + 8 * i: unit_offset + 8 * (i + 1)] = b"V       "
    path.write_bytes(bytes(raw))

    back = edf.read_edf(path)
    original = rec.data[:, : back.n_samples]
    # Tolerance is set by 16-bit storage over each channel's own range, not by
    # the scaling, which is exact.
    tolerance = np.abs(original).max(axis=1, keepdims=True) * 1e-4
    assert np.all(np.abs(back.data / 1e6 - original) < tolerance), \
        "a signal declared in volts must be scaled up by 1e6"


def test_npz_roundtrip_preserves_everything(tmp_path):
    from eegkit.proc.epochs import epoch

    rec = generate(_model(duration=20.0), seed=0)
    epochs = epoch(rec, length=2.0, overlap=0.0)
    path = tmp_path / "e.npz"
    npz.write(epochs, path)
    back = npz.read_epochs(path)

    assert back.shape == epochs.shape
    assert back.ch_names == epochs.ch_names
    assert back.history == epochs.history
    assert list(back.metadata.columns) == list(epochs.metadata.columns)
    assert np.allclose(back.data, epochs.data)
    assert back.montage is not None and back.montage.has_all(back.ch_names)


def test_mne_extra_declares_pymatreader():
    """Regression: the first real recording this library saw was unreadable.

    EEGLAB has written .set files as MATLAB v7.3 (HDF5) for years. Without
    pymatreader, MNE falls back to scipy.io.loadmat, which cannot read that
    format, so `pip install eegkit[mne]` produced an installation that could not
    open the most common EEGLAB file. The extra has to carry it.
    """
    tomllib = pytest.importorskip("tomllib")  # stdlib from 3.11
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    config = tomllib.loads((root / "pyproject.toml").read_text())
    extra = config["project"]["optional-dependencies"]["mne"]
    assert any(dep.startswith("pymatreader") for dep in extra), extra


def test_v73_matlab_error_is_translated_into_one_that_names_the_fix():
    """The raw NotImplementedError names neither the cause nor the remedy."""
    import inspect

    from eegkit.io import mne_io

    body = inspect.getsource(mne_io.read_mne)
    assert "v7.3" in body and "pymatreader" in body and "eegkit[mne]" in body


def test_npz_read_rejects_the_wrong_container(tmp_path):
    rec = generate(_model(duration=5.0), seed=0)
    path = tmp_path / "r.npz"
    npz.write(rec, path)
    with pytest.raises(TypeError, match="continuous data"):
        npz.read_epochs(path)


def test_generate_cohort_honours_n_subjects_and_writes_truth(tmp_path):
    model = _model(duration=10.0)
    cohort = Cohort(n_subjects=4, seed=1,
                    groups=[Group("control", 0, 2), Group("patient", 1, 2, {"alpha": 0.5})])
    table = generate_cohort(model, cohort, tmp_path, n_subjects=6, verbose=False)

    assert len(table) == 6, "--n-subjects must override the config"
    assert len(list(tmp_path.glob("*.edf"))) == 6
    assert (tmp_path / "truth.csv").exists() and (tmp_path / "labels.csv").exists()
    truth = json.loads((tmp_path / "sub-001.truth.json").read_text())
    assert truth["subject"] == "sub-001" and "line_freq" in truth
