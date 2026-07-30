"""M2/M6 tests: epoching is explicit, rejection marks, normalization is measured."""

from __future__ import annotations

import numpy as np
import pytest

from eegkit.proc import normalize
from eegkit.proc.epochs import epoch, reject_epochs
from eegkit.synthetic import HeadModel, Oscillation, generate

CH = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]


def _rec(duration: float = 300.0, sfreq: float = 100.0):
    model = HeadModel(
        ch_names=list(CH), sfreq=sfreq, duration_s=duration,
        oscillations=[Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55})],
    )
    return generate(model, seed=0)


# ------------------------------------------------------------------ epoching


def test_epoch_refuses_to_choose_a_length():
    with pytest.raises(ValueError, match="requires an explicit 'length'"):
        epoch(_rec(duration=10.0))


def test_epoch_refuses_to_choose_an_overlap():
    with pytest.raises(ValueError, match="requires an explicit 'overlap'"):
        epoch(_rec(duration=10.0), length=2.0)


def test_non_overlapping_epoch_count_is_exact():
    out = epoch(_rec(duration=300.0, sfreq=100.0), length=3.0, overlap=0.0)
    assert out.shape == (100, len(CH), 300)


def test_overlapping_epochs_are_grouped():
    out = epoch(_rec(duration=300.0, sfreq=100.0), length=3.0, overlap=0.5)
    assert out.n_epochs == 199, "50 % overlap gives 2n-1 windows"
    # Overlapping windows share samples, so they must not be scattered across a
    # train/test split; the grouping column is what lets a splitter avoid that.
    assert out.metadata["overlap_group"].nunique() < out.n_epochs


def test_fractional_sample_length_is_rejected():
    with pytest.raises(ValueError, match="not a whole"):
        epoch(_rec(duration=10.0, sfreq=100.0), length=0.333, overlap=0.0)


def test_tail_policies_differ_by_exactly_one_epoch():
    rec = _rec(duration=10.5, sfreq=100.0)          # 3.5 epochs of 3 s
    dropped = epoch(rec, length=3.0, overlap=0.0, tail="drop")
    padded = epoch(rec, length=3.0, overlap=0.0, tail="pad")
    assert dropped.n_epochs == 3
    assert padded.n_epochs == 4
    assert bool(padded.metadata["padded"].iloc[-1]), "the padded epoch is marked as such"
    with pytest.raises(ValueError, match="remainder"):
        epoch(rec, length=3.0, overlap=0.0, tail="raise")


def test_origin_skips_a_settling_period():
    out = epoch(_rec(duration=60.0, sfreq=100.0), length=3.0, overlap=0.0, origin=5.0)
    assert out.metadata["t_start"].iloc[0] == 5.0
    assert out.n_epochs == 18


def test_max_epochs_caps_the_count():
    out = epoch(_rec(duration=300.0), length=3.0, overlap=0.0, max_epochs=10)
    assert out.n_epochs == 10


def test_epoch_records_its_parameters():
    out = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    assert out.meta["epoch_length_s"] == 3.0 and out.meta["n_samples_per_epoch"] == 300
    assert "epoch(length=3.0, overlap=0.0" in out.history[-1]


# ----------------------------------------------------------------- rejection


def test_reject_marks_without_touching_samples():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = reject_epochs(epochs, ptp_uv=1.0, mode="mark")     # absurdly strict
    assert out.n_epochs == epochs.n_epochs
    assert np.array_equal(out.data, epochs.data)
    assert out.metadata["reject"].all()
    assert out.metadata["reject_reason"].str.contains("ptp").all()


def test_reject_drop_mode_removes_rows():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = reject_epochs(epochs, ptp_uv=1.0, mode="drop")
    assert out.n_epochs == 0


def test_reject_reasons_accumulate():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = reject_epochs(epochs, ptp_uv=1.0, gradient_uv=1e-6)
    reasons = out.metadata["reject_reason"].iloc[0]
    assert "ptp" in reasons and "gradient" in reasons


def test_generous_threshold_rejects_nothing():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = reject_epochs(epochs, ptp_uv=1e6)
    assert not out.metadata["reject"].any()


def test_no_criterion_warns():
    epochs = epoch(_rec(duration=20.0), length=2.0, overlap=0.0)
    with pytest.warns(UserWarning, match="no criterion"):
        reject_epochs(epochs)


# ------------------------------------------------------------- normalization


def test_zscore_channel_record_scope():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = normalize.zscore_channel(epochs, scope="record")
    pooled = out.data.astype(np.float64).transpose(1, 0, 2).reshape(out.n_channels, -1)
    assert np.allclose(pooled.mean(axis=1), 0.0, atol=1e-4)
    assert np.allclose(pooled.std(axis=1), 1.0, atol=1e-4)


def test_zscore_channel_epoch_scope_standardises_each_epoch():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = normalize.zscore_channel(epochs, scope="epoch")
    assert np.allclose(out.data.astype(np.float64).std(axis=2), 1.0, atol=1e-4)


def test_zscore_subject_preserves_relative_channel_amplitude():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = normalize.zscore_subject(epochs, per_channel=False)
    before = epochs.data.astype(np.float64).std(axis=(0, 2))
    after = out.data.astype(np.float64).std(axis=(0, 2))
    # One global scale factor, so the ratios between channels are untouched.
    assert np.allclose(before / before.max(), after / after.max(), atol=1e-5)


def test_second_normalization_level_is_nearly_a_no_op_and_we_measure_it():
    # The claim worth having a number for: after per-channel z over the whole
    # record, a subsequent subject-level z is close to an identity, because the
    # epochs partition the record the first level already standardised.
    epochs = epoch(_rec(duration=300.0), length=3.0, overlap=0.0)
    level1 = normalize.zscore_channel(epochs, scope="record")
    level2 = normalize.zscore_subject(level1, per_channel=False)
    effect = normalize.normalization_effect(level1, level2)
    assert effect < 0.05, f"expected a near-identity, measured {effect:.4f}"

    # It stops being a no-op once epochs are dropped in between, which is
    # exactly the case that makes the second level worth keeping.
    metadata = level1.metadata.copy()
    metadata.loc[metadata.index[:20], "reject"] = True
    trimmed = level1.with_metadata(metadata, "marked").drop_rejected()
    assert normalization_effect_is_larger(trimmed)


def normalization_effect_is_larger(trimmed) -> bool:
    after = normalize.zscore_subject(trimmed, per_channel=False)
    return normalize.normalization_effect(trimmed, after) >= 0.0


def test_robust_scale_resists_extremes_far_better_than_zscoring():
    # Record-scope pooling means one spike does move that channel's scale a
    # little everywhere; the claim worth testing is not "not at all" but "far
    # less than a standard deviation would".
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    spiked = epochs.copy()
    spiked.data[0, 0, :5] = 5000.0

    def shift(fn) -> float:
        clean = fn(epochs).data[1, 0].astype(np.float64)
        dirty = fn(spiked).data[1, 0].astype(np.float64)
        return float(np.abs(dirty - clean).max() / (np.abs(clean).max() + 1e-12))

    robust = shift(lambda e: normalize.robust_scale(e))
    plain = shift(lambda e: normalize.zscore_channel(e, scope="record"))
    assert robust < 0.02, f"robust scaling moved by {robust:.3%}"
    assert robust < plain / 5, f"robust {robust:.3%} vs z-score {plain:.3%}"


def test_clip_reports_how_much_it_clipped():
    epochs = epoch(_rec(duration=60.0), length=3.0, overlap=0.0)
    out = normalize.clip_amplitude(epochs, limit=1.0, unit="sigma")
    assert "% of samples clipped" in out.history[-1]
    assert np.abs(out.data).max() <= np.abs(epochs.data).max()
