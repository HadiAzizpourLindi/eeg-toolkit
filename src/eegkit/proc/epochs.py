"""Epoching and epoch-level rejection.

Epoching is the boundary between a continuous recording and the fixed-shape
tensor a model consumes, and it is the one stage with **no default**. Epoch
length silently determines the frequency resolution, the sample count, the
effective independence of the rows, and every downstream statistic. A library
that picks 2 s for you has made your methods decision without telling you, so
:func:`epoch` raises when ``length`` or ``overlap`` is omitted.

Rejection *marks* rather than deletes. The thesis-shaped failure this avoids is
"40 epochs were removed for artifacts" with no record of which ones or why:
here every epoch keeps a row, carrying ``reject`` and ``reject_reason``, and
only :meth:`~eegkit.data.EEGEpochs.drop_rejected` --- an explicit call --- makes
anything disappear.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from ..data import EEGEpochs, EEGRecording


def epoch(
    rec: EEGRecording,
    length: Optional[float] = None,
    overlap: Optional[float] = None,
    tail: str = "drop",
    origin: Union[str, float] = "start",
    max_epochs: Optional[int] = None,
) -> EEGEpochs:
    """Cut the recording into fixed-length epochs.

    Parameters
    ----------
    length : float
        Epoch length in **seconds**. Required --- there is no sensible default.
    overlap : float
        Fraction of an epoch shared with the next, in ``[0, 1)``. Required, and
        ``0.0`` is the ordinary non-overlapping case. Overlapping epochs are not
        independent samples; each gets an ``overlap_group`` so a downstream
        split can keep neighbours together instead of scattering near-duplicates
        across train and test.
    tail : {"drop", "pad", "raise"}
        What to do with the remainder too short to fill a window. ``"pad"``
        zero-fills it and marks the row ``padded``.
    origin : {"start"} or float
        Where the first epoch begins, in seconds. Lets a settling period be
        skipped without a separate crop.
    max_epochs : int, optional
        Keep at most this many, from the start. Useful when recordings differ
        wildly in length and equal weighting matters more than total data.
    """
    if length is None:
        raise ValueError(
            "epoch() requires an explicit 'length' in seconds. Epoch length determines the "
            "frequency resolution and the shape of every downstream tensor, so eegkit will "
            "not choose it for you."
        )
    if overlap is None:
        raise ValueError(
            "epoch() requires an explicit 'overlap' fraction. Use 0.0 for non-overlapping "
            "epochs; anything above 0 makes rows statistically dependent and must be a "
            "deliberate choice."
        )
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if tail not in {"drop", "pad", "raise"}:
        raise ValueError(f"tail must be 'drop', 'pad' or 'raise', got {tail!r}")

    exact = float(length) * rec.sfreq
    n_per = int(round(exact))
    if abs(exact - n_per) > 1e-6:
        raise ValueError(
            f"length={length} s at sfreq={rec.sfreq:g} Hz is {exact} samples, not a whole "
            f"number. Pick a length that divides evenly, or resample first."
        )
    if n_per < 2:
        raise ValueError(f"length={length} s at sfreq={rec.sfreq:g} Hz gives {n_per} samples")

    step = max(int(round(n_per * (1.0 - overlap))), 1)
    start = 0 if origin == "start" else int(round(float(origin) * rec.sfreq))
    if start < 0 or start >= rec.n_samples:
        raise ValueError(
            f"origin={origin} is outside the {rec.duration:.1f} s recording"
        )

    starts: List[int] = list(range(start, rec.n_samples - n_per + 1, step))
    remainder = rec.n_samples - (starts[-1] + n_per if starts else start)
    padded_last = False

    if remainder > 0 and tail != "drop":
        if tail == "raise":
            raise ValueError(
                f"the recording leaves a {remainder / rec.sfreq:.3f} s remainder that does not "
                f"fill a {length} s epoch; use tail='drop' or tail='pad'"
            )
        starts.append(rec.n_samples - remainder if not starts else starts[-1] + step)
        padded_last = True

    if not starts:
        raise ValueError(
            f"a {rec.duration:.1f} s recording holds no whole {length} s epoch "
            f"starting at {start / rec.sfreq:g} s"
        )
    if max_epochs is not None:
        starts = starts[: int(max_epochs)]
        padded_last = padded_last and len(starts) == len(starts)

    data = np.zeros((len(starts), rec.n_channels, n_per), dtype=np.float32)
    is_padded = np.zeros(len(starts), dtype=bool)
    for i, s in enumerate(starts):
        end = min(s + n_per, rec.n_samples)
        data[i, :, : end - s] = rec.data[:, s:end]
        if end - s < n_per:
            is_padded[i] = True

    label = rec.meta.get("label")
    metadata = pd.DataFrame({
        "subject": rec.subject,
        "epoch": np.arange(len(starts)),
        "t_start": np.asarray(starts, dtype=np.float64) / rec.sfreq,
        "reject": False,
        "reject_reason": "",
        "padded": is_padded,
        # Overlapping windows share samples, so they are not independent draws.
        # Grouping them lets a split keep them on the same side of the line.
        "overlap_group": (np.arange(len(starts)) // max(int(round(1 / (1 - overlap))), 1)
                          if overlap > 0 else np.arange(len(starts))),
    })
    if label is not None:
        metadata["label"] = label
    if "source_path" in rec.meta:
        metadata["source_path"] = rec.meta["source_path"]

    note = (f"epoch(length={length}, overlap={overlap}, tail={tail!r}, origin={origin!r}) "
            f"-> {len(starts)} x {n_per}")
    if padded_last:
        note += " (last epoch zero-padded)"

    return EEGEpochs(
        data=data, sfreq=rec.sfreq, ch_names=list(rec.ch_names), metadata=metadata,
        subject=rec.subject, bads=list(rec.bads), montage=rec.montage,
        meta={**rec.meta, "n_samples_per_epoch": n_per, "epoch_length_s": float(length),
              "epoch_overlap": float(overlap)},
        history=rec.history + [note],
    )


def reject_epochs(
    epochs: EEGEpochs,
    ptp_uv: Optional[float] = None,
    gradient_uv: Optional[float] = None,
    flat_uv: Optional[float] = None,
    percentile: Optional[float] = None,
    exclude_bads: bool = True,
    mode: str = "mark",
) -> EEGEpochs:
    """Flag epochs containing artifacts. **Marks by default; deletes nothing.**

    Four independent criteria, all optional, all reported in
    ``reject_reason`` so a rejected epoch can always be explained:

    ``ptp_uv``
        Peak-to-peak amplitude on any channel above this. The standard catch-all
        for blinks, movement and electrode pops. Typical: 100-200 uV on filtered
        resting data.
    ``gradient_uv``
        Largest sample-to-sample jump above this. Catches electrode pops and
        digital glitches that a peak-to-peak limit can miss when the epoch is
        otherwise quiet.
    ``flat_uv``
        Standard deviation on any channel *below* this --- a disconnected lead
        for part of the recording.
    ``percentile``
        Adaptive: reject the worst ``100 - percentile`` per cent of epochs by
        peak-to-peak, within this subject. Use when absolute thresholds do not
        transfer across a heterogeneous cohort. Note it always rejects something,
        even from a clean recording, which is why it is off by default.

    ``mode="mark"`` sets the metadata columns and leaves the array untouched;
    ``mode="drop"`` additionally removes the rows.
    """
    if mode not in {"mark", "drop"}:
        raise ValueError(f"mode must be 'mark' or 'drop', got {mode!r}")

    if exclude_bads and epochs.bads:
        idx = [i for i, c in enumerate(epochs.ch_names) if c not in epochs.bads]
        if not idx:
            raise ValueError("every channel is marked bad; nothing to test")
    else:
        idx = list(range(epochs.n_channels))

    data = epochs.data[:, idx, :].astype(np.float64)
    metadata = epochs.metadata.copy()
    reject = metadata["reject"].to_numpy(dtype=bool).copy()
    reasons = metadata["reject_reason"].astype(str).to_numpy().copy()

    def _flag(hit: np.ndarray, tag: str) -> None:
        for i in np.nonzero(hit)[0]:
            reasons[i] = f"{reasons[i]};{tag}".strip(";")
        np.logical_or(reject, hit, out=reject)

    applied: List[str] = []
    if ptp_uv is not None:
        _flag(np.ptp(data, axis=2).max(axis=1) > float(ptp_uv), f"ptp>{ptp_uv:g}")
        applied.append(f"ptp_uv={ptp_uv}")
    if gradient_uv is not None:
        _flag(np.abs(np.diff(data, axis=2)).max(axis=(1, 2)) > float(gradient_uv),
              f"gradient>{gradient_uv:g}")
        applied.append(f"gradient_uv={gradient_uv}")
    if flat_uv is not None:
        _flag(data.std(axis=2).min(axis=1) < float(flat_uv), f"flat<{flat_uv:g}")
        applied.append(f"flat_uv={flat_uv}")
    if percentile is not None:
        if not 0 < percentile < 100:
            raise ValueError(f"percentile must be in (0, 100), got {percentile}")
        worst = np.ptp(data, axis=2).max(axis=1)
        cut = float(np.percentile(worst, percentile))
        _flag(worst > cut, f"p{percentile:g}>{cut:.1f}")
        applied.append(f"percentile={percentile}")

    if not applied:
        warnings.warn("reject_epochs was called with no criterion enabled; nothing was flagged")

    metadata["reject"] = reject
    metadata["reject_reason"] = reasons
    n_rej = int(reject.sum())
    note = f"reject_epochs({', '.join(applied)}, mode={mode!r}) -> {n_rej}/{epochs.n_epochs} marked"

    out = epochs.with_metadata(metadata, note)
    return out.drop_rejected() if mode == "drop" else out
