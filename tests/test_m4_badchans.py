"""M4 tests: bad-channel detection finds exactly the injected channels."""

from __future__ import annotations

import numpy as np
import pytest

from eegkit.channels import set_montage
from eegkit.proc import filters, reference
from eegkit.proc.badchans import detect_bad_channels, interpolate_bads
from eegkit.synthetic import BadChannelRule, HeadModel, LineRule, Oscillation, generate

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def _rec(flat=(), hot=None, duration: float = 60.0):
    model = HeadModel(
        ch_names=list(CH19), sfreq=256.0, duration_s=duration,
        oscillations=[
            Oscillation("alpha", 8.0, 12.0, 25.0, {"center": "Oz", "sigma": 0.55}, 0.6),
            Oscillation("theta", 4.0, 8.0, 12.0, {"center": "Fz", "sigma": 0.7}, 0.7),
        ],
        line=LineRule(freq=50.0, amplitude_uv=6.0),
        bad_channels=BadChannelRule(flat=list(flat), hot=dict(hot or {})),
    )
    rec = set_montage(generate(model, seed=0))
    return filters.bandpass(rec, 0.5, 40.0)


def test_detection_finds_exactly_the_injected_channels():
    rec = _rec(flat=["P8"], hot={"T7": 8.0})
    out = detect_bad_channels(rec)
    truth = set(rec.meta["truth"]["bad_flat"]) | set(rec.meta["truth"]["bad_hot"])
    assert set(out.bads) == truth, f"found {out.bads}, injected {sorted(truth)}"


def test_a_clean_recording_yields_no_bads():
    assert detect_bad_channels(_rec()).bads == []


def test_detection_does_not_modify_the_array():
    rec = _rec(flat=["P8"])
    out = detect_bad_channels(rec)
    assert out.data is rec.data, "detection must share the array, not copy or alter it"


def test_every_criterion_is_scored_even_when_disabled():
    out = detect_bad_channels(_rec(flat=["P8"]), criteria=["flat"])
    table = out.meta["badchan_scores"]
    for column in ("std_uv", "z_log_variance", "neighbour_r", "hf_ratio", "z_hf_ratio"):
        assert column in table.columns
    for name in ("flat", "variance", "neighbour_correlation", "hf_noise", "ransac"):
        assert f"flag_{name}" in table.columns
    # Only the enabled criterion decides, but the near-misses stay visible.
    assert set(out.bads) == {"P8"}


def test_the_reason_column_names_the_criterion():
    out = detect_bad_channels(_rec(flat=["P8"]))
    table = out.meta["badchan_scores"]
    assert "flat" in table.loc[table["channel"] == "P8", "reason"].iloc[0]


def test_a_decorrelated_channel_is_caught_by_neighbours_alone():
    # A channel with a plausible variance but no relationship to its
    # neighbours: the case that flat- and variance-thresholds both miss.
    rec = _rec()
    swapped = rec.copy()
    rng = np.random.default_rng(0)
    i = swapped.index("C3")
    swapped.data[i] = (rng.standard_normal(swapped.n_samples)
                       * swapped.data[i].std()).astype(np.float32)
    swapped = filters.bandpass(swapped, 0.5, 40.0)

    variance_only = detect_bad_channels(swapped, criteria=["flat", "variance"])
    with_neighbours = detect_bad_channels(swapped, criteria=["neighbour_correlation"])
    assert "C3" not in variance_only.bads, "amplitude criteria cannot see this"
    assert "C3" in with_neighbours.bads


def test_ransac_finds_the_flat_channel():
    out = detect_bad_channels(_rec(flat=["P8"], duration=30.0), criteria=["ransac"],
                              ransac_repeats=12)
    assert "P8" in out.bads


def test_append_preserves_pre_existing_bads():
    rec = _rec(flat=["P8"]).set_bads(["Fp1"])
    assert set(detect_bad_channels(rec, append=True).bads) == {"Fp1", "P8"}
    assert set(detect_bad_channels(rec, append=False).bads) == {"P8"}


def test_flagging_most_of_the_montage_warns():
    rec = _rec()
    with pytest.warns(UserWarning, match="thresholding problem"):
        detect_bad_channels(rec, criteria=["variance"], z_var=0.01)


# -------------------------------------------------------------- interpolation


def test_interpolation_recovers_a_channel_it_never_saw():
    rec = _rec()
    original = rec.data[rec.index("C3")].astype(np.float64)

    broken = rec.copy()
    broken.data[broken.index("C3")] = 0.0
    repaired = interpolate_bads(broken.set_bads(["C3"]))

    estimate = repaired.data[repaired.index("C3")].astype(np.float64)
    r = float(np.corrcoef(original, estimate)[0, 1])
    assert r > 0.8, f"spline reconstruction correlated only {r:.2f} with the truth"


def test_interpolation_preserves_the_channel_count():
    rec = _rec(flat=["P8"])
    out = interpolate_bads(detect_bad_channels(rec))
    assert out.n_channels == rec.n_channels, "repair, never removal"
    assert out.data[out.index("P8")].std() > 1.0, "the dead channel now carries signal"


def test_interpolated_channels_stay_marked_unless_reset():
    rec = detect_bad_channels(_rec(flat=["P8"]))
    assert interpolate_bads(rec).bads == ["P8"]
    assert interpolate_bads(rec, reset_bads=True).bads == []
    assert interpolate_bads(rec).meta["interpolated_channels"] == ["P8"]


def test_interpolation_is_a_no_op_without_bads():
    rec = _rec()
    assert interpolate_bads(rec) is rec


def test_interpolation_needs_a_position_for_the_bad_channel():
    from eegkit.data import EEGRecording

    rec = _rec()
    renamed = EEGRecording(rec.data, rec.sfreq, ["X%d" % i for i in range(rec.n_channels)],
                           bads=["X0"])
    with pytest.raises(KeyError, match="needs a position"):
        interpolate_bads(renamed)


def test_repairing_before_the_average_reference_matters():
    # The concrete reason interpolate_bads comes before average_reference: a
    # hot channel left in the average spreads its problem to every channel.
    rec = _rec(hot={"T7": 10.0})
    detected = detect_bad_channels(rec)
    assert "T7" in detected.bads

    contaminated = reference.average_reference(interpolate_bads(detected.set_bads([])),
                                               exclude_bads=False)
    repaired = reference.average_reference(interpolate_bads(detected), exclude_bads=True)
    clean = reference.average_reference(_rec(), exclude_bads=False)

    def error(x):
        i = x.index("O1")
        return float(np.std(x.data[i].astype(np.float64) - clean.data[i].astype(np.float64)))

    assert error(repaired) < error(contaminated), \
        "interpolating first must leave a distant channel closer to its clean value"
