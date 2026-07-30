"""M5 tests: FastICA correctness, blink removal, and the honest limits."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import welch

from eegkit.channels import set_montage
from eegkit.proc import filters, reference
from eegkit.proc.ica import ica_apply, ica_classify, ica_fit
from eegkit.synthetic import BlinkRule, HeadModel, LineRule, Oscillation, generate

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CH32 = CH19 + ["AF3", "AF4", "FC1", "FC2", "FC5", "FC6", "CP1", "CP2", "CP5", "CP6",
               "PO3", "PO4", "Oz"]


def _rec(ch_names=None, blinks=True, duration: float = 120.0, car: bool = True):
    model = HeadModel(
        ch_names=list(ch_names or CH19), sfreq=128.0, duration_s=duration,
        oscillations=[
            Oscillation("alpha", 8.0, 12.0, 30.0, {"center": "Oz", "sigma": 0.5}, 0.6),
            Oscillation("theta", 4.0, 8.0, 10.0, {"center": "Fz", "sigma": 0.7}, 0.7),
        ],
        blinks=BlinkRule(rate_per_min=18.0, amplitude_uv=150.0) if blinks else None,
        line=LineRule(freq=50.0, amplitude_uv=5.0),
    )
    rec = set_montage(generate(model, seed=0))
    rec = filters.bandpass(rec, 0.5, 40.0)
    return reference.average_reference(rec) if car else rec


def _band_power(rec, channel: str, lo: float, hi: float) -> float:
    x = rec.data[rec.index(channel)].astype(np.float64)
    f, psd = welch(x, fs=rec.sfreq, nperseg=int(min(len(x), 4 * rec.sfreq)))
    sel = (f >= lo) & (f <= hi)
    return float(np.trapezoid(psd[sel], f[sel])) if hasattr(np, "trapezoid") else \
        float(np.trapz(psd[sel], f[sel]))


# ---------------------------------------------------------------- correctness


def test_unmixing_matches_sklearn_up_to_permutation_and_sign():
    # The claim that makes a hand-written FastICA defensible instead of merely
    # smaller: it agrees with the reference implementation.
    sklearn = pytest.importorskip("sklearn.decomposition")

    rng = np.random.default_rng(0)
    n = 4000
    t = np.linspace(0, 8, n)
    sources = np.vstack([
        np.sign(np.sin(2 * np.pi * 3 * t)),
        np.sin(2 * np.pi * 0.7 * t),
        rng.uniform(-1, 1, n),
    ])
    mixing = rng.standard_normal((3, 3))
    from eegkit.data import EEGRecording

    rec = EEGRecording((mixing @ sources) * 20.0, 500.0, ["Fz", "Cz", "Pz"])
    ours = ica_fit(rec, highpass_hz=None, tol=1e-9, max_iter=2000,
                   low_density_warn=0).meta["ica"]

    reference_model = sklearn.FastICA(
        n_components=3, whiten="unit-variance", fun="logcosh",
        max_iter=2000, tol=1e-9, random_state=0,
    )
    reference_model.fit(rec.data.astype(np.float64).T)

    def normalise(matrix: np.ndarray) -> np.ndarray:
        rows = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        rows = rows * np.sign(rows[:, [np.argmax(np.abs(rows).max(axis=0))]])
        return np.array(sorted(rows.tolist()))

    assert np.allclose(
        normalise(ours["unmixing"]),
        normalise(reference_model.components_),
        atol=1e-3,
    )


def test_fit_changes_no_sample():
    rec = _rec(duration=60.0)
    out = ica_fit(rec)
    assert out.data is rec.data


def test_classify_changes_no_sample():
    rec = ica_fit(_rec(duration=60.0))
    assert ica_classify(rec).data is rec.data


def test_components_are_ordered_by_explained_variance():
    solution = ica_fit(_rec(duration=60.0)).meta["ica"]
    variance = solution["explained_variance"]
    assert np.all(np.diff(variance) <= 1e-12), "component 0 must be the largest"
    assert np.isclose(variance.sum(), 1.0, atol=1e-6)


def test_default_component_count_respects_the_rank_lost_to_car():
    rec = _rec(duration=60.0, car=True)
    solution = ica_fit(rec).meta["ica"]
    assert solution["n_components"] == len(CH19) - 1, \
        "a common average reference costs exactly one component"


def test_asking_for_more_components_than_rank_warns_and_clamps():
    rec = _rec(duration=60.0, car=True)
    with pytest.warns(UserWarning, match="exceeds the data rank"):
        solution = ica_fit(rec, n_components=len(CH19)).meta["ica"]
    assert solution["n_components"] == len(CH19) - 1


# ---------------------------------------------------------- honest limitations


def test_low_channel_count_warns_and_a_denser_montage_does_not():
    import warnings as _w

    def low_density_warnings(rec, threshold):
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            ica_fit(rec, low_density_warn=threshold)
        return [str(c.message) for c in caught if "mixtures rather than sources" in str(c.message)]

    assert low_density_warnings(_rec(CH19, duration=60.0), 32)
    assert not low_density_warnings(_rec(CH32, duration=60.0), 32)


def test_convergence_is_reported_per_component_not_pass_fail():
    # Symmetric FastICA does not fully converge on resting EEG --- scikit-learn
    # reports the same on the same data. What matters is that the solution says
    # so in a form you can act on, rather than either hiding it or refusing.
    solution = ica_fit(_rec(CH32, duration=90.0), low_density_warn=0).meta["ica"]
    convergence = solution["convergence"]
    for key in ("converged", "iterations", "n_stable", "n_components", "max_change"):
        assert key in convergence
    assert convergence["n_components"] == solution["n_components"]


def test_apply_with_nothing_excluded_warns_and_is_a_no_op():
    rec = ica_fit(_rec(duration=60.0))
    with pytest.warns(UserWarning, match="no components to exclude"):
        out = ica_apply(rec)
    assert out is rec


def test_apply_rejects_an_out_of_range_index():
    rec = ica_fit(_rec(duration=60.0))
    with pytest.raises(ValueError, match="outside the fitted range"):
        ica_apply(rec, exclude=[999])


def test_apply_refuses_to_remove_most_of_the_signal():
    # A misfiring heuristic reaches this long before a human freezing two or
    # three indices does, and the damage is otherwise invisible: the tensor
    # keeps its shape and the model still trains.
    rec = ica_fit(_rec(duration=60.0))
    everything = list(range(rec.meta["ica"]["n_components"]))
    with pytest.raises(ValueError, match="is not artifact rejection"):
        ica_apply(rec, exclude=everything)
    # ... unless the caller says so deliberately.
    assert ica_apply(rec, exclude=everything, max_removed_variance=1.0) is not rec


def test_a_stale_line_frequency_is_not_hunted_below_nyquist():
    # Regression: a chain that low-passes at 40 Hz and resamples to 100 Hz
    # leaves meta["line_freq"] = 50, which is then exactly Nyquist. Testing for
    # a peak there measures the spectrum's edge, every component scores highly,
    # and most of the decomposition gets labelled "line" — which, with
    # use_suggested, removed 87 % of the signal.
    from eegkit.proc import resample

    rec = _rec(CH19, duration=120.0, car=False)
    rec = filters.detect_line_freq(rec, candidates=[50.0, 60.0])
    assert rec.meta["line_freq"]["freq"] == 50.0

    rec = reference.average_reference(rec)
    rec = resample.resample(rec, 100.0)             # Nyquist is now 50 Hz
    fitted = ica_fit(rec, seed=0, low_density_warn=0)

    with pytest.warns(UserWarning, match="no line noise left to find"):
        scores = ica_classify(fitted).meta["ica_scores"]
    assert "line" not in set(scores["label"]), \
        "there is no 50 Hz content left after a 40 Hz low-pass and a resample to 100 Hz"


def test_apply_without_a_fit_raises():
    with pytest.raises(ValueError, match="run the ica_fit stage first"):
        ica_apply(_rec(duration=30.0), exclude=[0])


# ------------------------------------------------------------ blink removal


def test_removing_the_blink_component_cuts_frontal_variance_and_spares_alpha():
    rec = _rec(CH32, duration=180.0)
    fitted = ica_classify(ica_fit(rec, seed=0, low_density_warn=0))
    scores = fitted.meta["ica_scores"]
    eog = scores.index[scores["label"] == "eog"].tolist()
    assert eog, f"no EOG component identified; labels were {scores['label'].tolist()}"

    cleaned = ica_apply(fitted, exclude=eog)

    frontal_before = rec.data[rec.index("Fp1")].astype(np.float64).var()
    frontal_after = cleaned.data[cleaned.index("Fp1")].astype(np.float64).var()
    drop = 1.0 - frontal_after / frontal_before
    assert drop > 0.7, f"frontal variance fell only {drop:.0%}"

    alpha_before = _band_power(rec, "O1", 8.0, 12.0)
    alpha_after = _band_power(cleaned, "O1", 8.0, 12.0)
    change = abs(alpha_after - alpha_before) / alpha_before
    assert change < 0.05, f"occipital alpha moved by {change:.1%}, which is too much"


def test_blink_removal_also_works_on_a_low_density_cap():
    # ICA is off by default on low-density montages because components there are
    # mixtures. That is about *subtle* separation: a 150 uV blink is still
    # cleanly recoverable, and the library should not pretend otherwise.
    rec = _rec(CH19, duration=180.0)
    fitted = ica_classify(ica_fit(rec, seed=0, low_density_warn=0))
    scores = fitted.meta["ica_scores"]
    eog = scores.index[scores["label"] == "eog"].tolist()
    assert eog

    cleaned = ica_apply(fitted, exclude=eog)
    before = rec.data[rec.index("Fp1")].astype(np.float64).var()
    after = cleaned.data[cleaned.index("Fp1")].astype(np.float64).var()
    assert 1.0 - after / before > 0.7


def test_a_blink_free_recording_yields_no_eog_component():
    rec = _rec(CH32, blinks=False, duration=120.0)
    scores = ica_classify(ica_fit(rec, seed=0, low_density_warn=0)).meta["ica_scores"]
    assert "eog" not in set(scores["label"]), \
        "labelling a component EOG when no blinks were injected is a false positive"


def test_classification_reports_every_feature():
    rec = _rec(CH32, duration=90.0)
    scores = ica_classify(ica_fit(rec, seed=0, low_density_warn=0)).meta["ica_scores"]
    for column in ("frontal_ratio", "kurtosis", "lf_ratio", "hf_ratio", "spectral_slope",
                   "topo_focality", "line_ratio_db", "ecg_periodicity", "label"):
        assert column in scores.columns
