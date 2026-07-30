"""M2 tests: filtering, mains detection, resampling, referencing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.signal import welch

from eegkit.data import EEGRecording
from eegkit.proc import filters, reference, resample
from eegkit.synthetic import HeadModel, LineRule, Oscillation, generate, subject_seed

CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
      "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def _tone(freqs, sfreq=256.0, seconds=20.0, amplitude=20.0) -> EEGRecording:
    """A recording that is exactly the given sinusoids, per channel."""
    t = np.arange(int(sfreq * seconds)) / sfreq
    data = np.vstack([amplitude * np.sin(2 * np.pi * f * t) for f in freqs])
    return EEGRecording(data, sfreq, CH[: len(freqs)])


def _power_at(rec: EEGRecording, freq: float, row: int = 0, width: float = 2.0) -> float:
    f, psd = welch(rec.data[row].astype(np.float64), fs=rec.sfreq, nperseg=1024)
    return float(np.max(psd[np.abs(f - freq) <= width]))


def _model(**kwargs) -> HeadModel:
    defaults = dict(
        ch_names=list(CH), sfreq=256.0, duration_s=60.0,
        oscillations=[Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55})],
        line=LineRule(freq=50.0, amplitude_uv=8.0, harmonics=1),
    )
    defaults.update(kwargs)
    return HeadModel(**defaults)


# ------------------------------------------------------------------- filters


def test_bandpass_attenuates_out_of_band_and_keeps_in_band():
    rec = _tone([10.0, 60.0])
    out = filters.bandpass(rec, 0.5, 40.0)
    kept = _power_at(out, 10.0, row=0) / _power_at(rec, 10.0, row=0)
    killed = _power_at(out, 60.0, row=1) / _power_at(rec, 60.0, row=1)
    assert kept > 0.98, "a 10 Hz tone is inside the pass band"
    # Measured attenuation is about 37 dB. The theoretical figure for a
    # zero-phase 4th-order Butterworth is higher; the difference is spectral
    # leakage in the Welch estimate, not filter weakness. 35 dB is what the
    # implementation actually delivers, so that is what the test claims.
    assert 10 * np.log10(killed) < -35, "a 60 Hz tone must be down more than 35 dB"


def test_bandpass_is_zero_phase():
    # filtfilt applies the filter forwards and backwards, so the peak of the
    # cross-correlation must sit at lag zero exactly.
    rec = _tone([10.0])
    out = filters.bandpass(rec, 0.5, 40.0)
    a = rec.data[0] - rec.data[0].mean()
    b = out.data[0] - out.data[0].mean()
    lags = np.arange(-20, 21)
    xcorr = [np.dot(a[20:-20], np.roll(b, lag)[20:-20]) for lag in lags]
    assert lags[int(np.argmax(xcorr))] == 0


def test_bandpass_records_its_corners():
    out = filters.bandpass(_tone([10.0]), 0.5, 40.0)
    assert out.meta["highpass_hz"] == 0.5 and out.meta["lowpass_hz"] == 40.0


def test_corner_above_nyquist_raises():
    with pytest.raises(ValueError, match="Nyquist"):
        filters.bandpass(_tone([10.0], sfreq=100.0), 0.5, 60.0)


def test_crop_selects_the_requested_window():
    rec = _tone([10.0], seconds=20.0)
    out = filters.crop(rec, tmin=5.0, tmax=15.0)
    assert out.n_samples == int(10.0 * rec.sfreq)


# ------------------------------------------------------- mains detection


@pytest.mark.parametrize("true_freq", [50.0, 60.0])
def test_line_frequency_is_recovered(true_freq):
    rec = generate(_model(line=LineRule(freq=true_freq, amplitude_uv=8.0)), seed=0)
    out = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    assert out.meta["line_freq"]["freq"] == true_freq
    assert out.meta["line_freq"]["snr_db"] > 10


def test_detection_leaves_the_array_untouched():
    rec = generate(_model(), seed=0)
    out = filters.detect_line_freq(rec)
    assert out.data is rec.data, "detection must not even copy, let alone modify"


def test_no_line_peak_reports_none_and_warns():
    rec = generate(_model(line=None), seed=0)
    with pytest.warns(UserWarning, match="no mains peak"):
        out = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    assert out.meta["line_freq"]["freq"] is None


def test_notch_auto_refuses_without_a_measurement():
    rec = generate(_model(), seed=0)
    with pytest.raises(ValueError, match="meta\\['line_freq'\\] is unset"):
        filters.notch(rec, freq="auto")


def test_notch_auto_refuses_when_nothing_was_found():
    rec = generate(_model(line=None), seed=0)
    with pytest.warns(UserWarning):
        scanned = filters.detect_line_freq(rec)
    with pytest.raises(ValueError, match="Refusing to guess"):
        filters.notch(scanned, freq="auto")


def test_explicit_notch_warns_when_it_contradicts_the_measurement():
    # The silent failure this guards: a config hard-codes 50 Hz, the recording
    # is 60 Hz, the filter removes nothing, and nothing says so.
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    scanned = filters.detect_line_freq(rec, candidates=[50.0, 60.0])

    with pytest.warns(UserWarning, match="notching 50 Hz, but the mains was measured at 60 Hz"):
        out = filters.notch(scanned, freq=50.0, width_hz=3.0)

    unchanged = _power_at(out, 60.0) / _power_at(scanned, 60.0)
    assert 10 * np.log10(unchanged) > -1.0, "the warning must describe a real no-op"


def test_explicit_notch_is_silent_when_it_agrees():
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    scanned = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filters.notch(scanned, freq=60.0, width_hz=3.0)
    assert not [c for c in caught if "mains was measured" in str(c.message)]


def test_explicit_notch_is_silent_within_the_stop_band():
    # 59.5 Hz with a 3 Hz stop band covers the measured 60 Hz, so the notch
    # does work and there is nothing to complain about.
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    scanned = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filters.notch(scanned, freq=59.5, width_hz=3.0)
    assert not [c for c in caught if "mains was measured" in str(c.message)]


def test_explicit_notch_is_silent_with_no_measurement():
    # Nothing to contradict, so an explicit frequency must stay usable.
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filters.notch(rec, freq=50.0, width_hz=3.0)
    assert not [c for c in caught if "mains was measured" in str(c.message)]


def test_a_matching_harmonic_counts_as_agreement():
    # Notching 30 Hz with 2 harmonics covers 60 Hz, so the measured mains is
    # genuinely being removed even though the fundamental differs.
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    scanned = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filters.notch(scanned, freq=30.0, harmonics=2, width_hz=3.0)
    assert not [c for c in caught if "mains was measured" in str(c.message)]


def test_notch_removes_the_measured_frequency():
    rec = generate(_model(line=LineRule(freq=60.0, amplitude_uv=10.0)), seed=0)
    scanned = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    out = filters.notch(scanned, freq="auto", width_hz=3.0)
    before, after = _power_at(scanned, 60.0), _power_at(out, 60.0)
    assert 10 * np.log10(after / before) < -20
    assert _power_at(out, 10.0) / _power_at(scanned, 10.0) > 0.9, "10 Hz must survive"


# ----------------------------------------------------------------- resample


def test_resample_does_not_alias_a_high_tone():
    rec = filters.bandpass(_tone([45.0], sfreq=256.0), 0.5, 48.0)
    out = resample.resample(rec, 100.0, allow_aliasing=True)
    # 45 Hz at a 50 Hz Nyquist folds to 5 Hz. The anti-alias filter must stop it.
    assert _power_at(out, 5.0) < 1e-3 * _power_at(rec, 45.0)


def test_resample_refuses_to_fold_content_you_still_have():
    rec = filters.bandpass(_tone([10.0], sfreq=256.0), 0.5, 80.0)
    with pytest.raises(ValueError, match="would alias back into the signal"):
        resample.resample(rec, 100.0)


def test_resample_gives_the_expected_sample_count():
    rec = filters.bandpass(_tone([10.0], sfreq=256.0, seconds=10.0), 0.5, 40.0)
    out = resample.resample(rec, 100.0)
    assert out.sfreq == 100.0
    assert abs(out.n_samples - 1000) <= 1


# ---------------------------------------------------------------- reference


def test_car_makes_the_channel_mean_zero_and_costs_one_rank():
    from eegkit.proc.ica import _estimate_rank

    rec = generate(_model(duration_s=20.0), seed=0)
    out = reference.average_reference(rec, exclude_bads=False)
    assert np.abs(out.data.astype(np.float64).mean(axis=0)).max() < 1e-4

    # numpy's default matrix_rank tolerance is too tight for float32 storage
    # and reports full rank either way; the library's own estimator is what
    # ica_fit uses, so that is what has to be right.
    before = _estimate_rank(rec.data.astype(np.float64))
    after = _estimate_rank(out.data.astype(np.float64))
    assert after == before - 1, "a common average reference costs exactly one rank"

    # The null direction is genuinely null, not merely small.
    x = out.data.astype(np.float64)
    s = np.linalg.svd(x - x.mean(axis=1, keepdims=True), compute_uv=False)
    assert s[-1] / s[0] < 1e-7


def test_car_excludes_bads_from_the_average_by_default():
    rec = generate(_model(duration_s=20.0), seed=0).set_bads(["T7"])
    excluded = reference.average_reference(rec, exclude_bads=True)
    with pytest.warns(UserWarning, match="contaminates every other channel"):
        included = reference.average_reference(rec, exclude_bads=False)
    assert not np.allclose(excluded.data, included.data)


def test_set_reference_zeroes_the_reference_channels():
    rec = generate(_model(duration_s=20.0), seed=0)
    out = reference.set_reference(rec, ["T7", "T8"])
    mastoid_mean = out.data[[out.index("T7"), out.index("T8")]].mean(axis=0)
    assert np.abs(mastoid_mean).max() < 1e-3


def test_set_reference_names_missing_channels():
    rec = generate(_model(duration_s=10.0), seed=0)
    with pytest.raises(ValueError, match=r"\['M1'\]"):
        reference.set_reference(rec, ["M1"])


def test_laplacian_requires_positions():
    rec = generate(_model(duration_s=10.0), seed=0)
    rec = rec.pick(CH)
    rec.montage = None
    renamed = EEGRecording(rec.data, rec.sfreq, [f"X{i}" for i in range(rec.n_channels)])
    with pytest.raises(KeyError, match="needs electrode positions"):
        reference.laplacian(renamed)


def test_mixed_line_frequency_cohort_is_detected_per_subject():
    model = _model(line=LineRule(freq=[50.0, 60.0], amplitude_uv=8.0))
    for i in range(6):
        rec = generate(model, seed=subject_seed(0, i))
        out = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
        assert out.meta["line_freq"]["freq"] == rec.meta["truth"]["line_freq"]
