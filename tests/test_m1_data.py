"""M1 tests: container validation, provenance, and channel selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eegkit.data import EEGEpochs, EEGRecording

CH = ["Fp1", "Fp2", "Cz", "O1"]


def _rec(n_samples: int = 512, sfreq: float = 128.0) -> EEGRecording:
    rng = np.random.default_rng(0)
    return EEGRecording(rng.standard_normal((len(CH), n_samples)) * 20.0, sfreq, CH, "s01")


def _epochs(n_epochs: int = 5, n_samples: int = 64) -> EEGEpochs:
    rng = np.random.default_rng(1)
    data = rng.standard_normal((n_epochs, len(CH), n_samples)) * 20.0
    metadata = pd.DataFrame({
        "subject": "s01", "epoch": np.arange(n_epochs), "t_start": np.arange(n_epochs) * 1.0,
        "reject": False, "reject_reason": "",
    })
    return EEGEpochs(data, 64.0, CH, metadata, subject="s01")


def test_recording_coerces_to_float32():
    rec = EEGRecording(np.ones((4, 10), dtype=np.float64), 100.0, CH)
    assert rec.data.dtype == np.float32
    assert rec.n_channels == 4 and rec.n_samples == 10


def test_recording_rejects_wrong_ndim():
    with pytest.raises(ValueError, match="must be 2-D"):
        EEGRecording(np.ones((4, 10, 3)), 100.0, CH)


def test_channel_name_count_must_match():
    with pytest.raises(ValueError, match="ch_names has 3 entries"):
        EEGRecording(np.ones((4, 10)), 100.0, CH[:3])


def test_duplicate_channel_names_rejected():
    with pytest.raises(ValueError, match="duplicate channel names"):
        EEGRecording(np.ones((4, 10)), 100.0, ["Cz", "Cz", "O1", "O2"])


def test_bads_must_name_real_channels():
    with pytest.raises(ValueError, match="do not exist"):
        EEGRecording(np.ones((4, 10)), 100.0, CH, bads=["T7"])


def test_volts_scale_warns():
    # Real EEG in volts is ~2e-5; eegkit assumes microvolts, so this must warn.
    with pytest.warns(UserWarning, match="looks like volts"):
        EEGRecording(np.full((4, 100), 2e-5), 100.0, CH)


def test_history_accumulates_in_order():
    rec = _rec()
    out = rec.with_data(rec.data, "one").with_data(rec.data, "two")
    assert out.history == ["one", "two"]
    assert rec.history == [], "the original must not be mutated"


def test_with_meta_shares_the_array():
    # Detection-only stages return with_meta(). Sharing rather than copying is
    # what makes "detection changes nothing" true by construction.
    rec = _rec()
    out = rec.with_meta("detected", flag=1)
    assert out.data is rec.data
    assert out.meta["flag"] == 1 and "flag" not in rec.meta


def test_pick_and_drop_preserve_order():
    rec = _rec()
    assert rec.pick(["O1", "Fp1"]).ch_names == ["O1", "Fp1"]
    assert rec.drop(["Cz"]).ch_names == ["Fp1", "Fp2", "O1"]


def test_drop_unknown_channel_raises():
    with pytest.raises(ValueError, match="do not exist"):
        _rec().drop(["T7"])


def test_epochs_metadata_row_count_checked():
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="metadata has 2 rows"):
        EEGEpochs(rng.standard_normal((5, 4, 8)), 64.0, CH,
                  pd.DataFrame({"epoch": [0, 1]}))


def test_drop_rejected_is_the_only_deletion():
    epochs = _epochs()
    metadata = epochs.metadata.copy()
    metadata.loc[[1, 3], "reject"] = True
    marked = epochs.with_metadata(metadata, "marked")
    assert marked.n_epochs == 5, "marking must not delete"
    assert marked.drop_rejected().n_epochs == 3
