"""Normalization --- the last stage, and the only deliberately destructive one.

Everything before this preserves microvolts, because every amplitude-based
detection (bad channels, epoch rejection) needs absolute scale to mean
something. Normalization throws that away on purpose: a network trained on raw
uV learns each subject's electrode impedance as a feature.

Two scopes are exposed separately because the difference matters and is easy to
get wrong by accident:

``zscore_channel(scope="record")``
    Each channel standardised over the subject's whole recording. Preserves the
    relative amplitude of one epoch against another --- a high-amplitude burst
    stays high-amplitude.
``zscore_channel(scope="epoch")``
    Each channel standardised within each epoch independently. Removes
    between-epoch amplitude differences entirely.

Worth knowing before stacking them: after ``scope="record"``, a subsequent
:func:`zscore_subject` over the *same* epochs is close to an identity, because
the epochs partition the record the first level already standardised. It stops
being an identity if epochs were dropped in between, if the first level was
per-epoch, or if the second is robust. :func:`normalization_effect` measures how
much the second level actually changed, so the answer is a number rather than an
assumption.
"""

from __future__ import annotations

from typing import Union

import numpy as np

from ..data import EEGEpochs, EEGRecording

_EPS = 1e-12
Container = Union[EEGRecording, EEGEpochs]


def _channel_axis_stats(data: np.ndarray, axes, robust: bool) -> tuple:
    """Centre and scale along ``axes``, keeping dims for broadcasting."""
    if robust:
        centre = np.median(data, axis=axes, keepdims=True)
        # 1.4826 * MAD estimates the standard deviation of a Gaussian, so the
        # robust and non-robust paths produce comparable magnitudes.
        scale = 1.4826 * np.median(np.abs(data - centre), axis=axes, keepdims=True)
    else:
        centre = data.mean(axis=axes, keepdims=True)
        scale = data.std(axis=axes, keepdims=True)
    return centre, np.where(scale > _EPS, scale, 1.0)


def zscore_channel(
    obj: Container, scope: str = "record", robust: bool = False
) -> Container:
    """Standardise each channel to zero mean and unit variance.

    ``scope="record"`` uses the whole recording (or, for epoched data, all of
    this subject's epochs pooled); ``scope="epoch"`` standardises within each
    epoch independently. On continuous data the two are the same thing.

    ``robust=True`` uses median and scaled MAD instead of mean and standard
    deviation, so a few extreme samples do not set the scale for everything.
    """
    if scope not in {"record", "epoch"}:
        raise ValueError(f"scope must be 'record' or 'epoch', got {scope!r}")
    data = obj.data.astype(np.float64)

    if isinstance(obj, EEGRecording):
        centre, scale = _channel_axis_stats(data, 1, robust)
    elif scope == "record":
        # Pool over epochs and time, per channel: axes (0, 2) of (n, ch, t).
        centre, scale = _channel_axis_stats(data, (0, 2), robust)
    else:
        centre, scale = _channel_axis_stats(data, 2, robust)

    out = (data - centre) / scale
    return obj.with_data(
        out.astype(np.float32), f"zscore_channel(scope={scope!r}, robust={robust})"
    )


def zscore_subject(
    epochs: EEGEpochs, per_channel: bool = False, robust: bool = False
) -> EEGEpochs:
    """Standardise across everything belonging to one subject.

    With ``per_channel=False`` (the default) a single mean and scale are
    computed over all channels, epochs and samples, so the *relative* amplitude
    between channels is preserved --- occipital alpha stays larger than frontal
    alpha --- while the subject's overall gain is normalised away. That is
    usually what "subject-level normalization" is meant to achieve.

    ``per_channel=True`` computes one per channel instead, which is identical to
    :func:`zscore_channel` with ``scope="record"`` on epoched data.
    """
    data = epochs.data.astype(np.float64)
    axes = (0, 2) if per_channel else (0, 1, 2)
    centre, scale = _channel_axis_stats(data, axes, robust)
    out = (data - centre) / scale
    return epochs.with_data(
        out.astype(np.float32),
        f"zscore_subject(per_channel={per_channel}, robust={robust})",
    )


def robust_scale(
    obj: Container, lower: float = 25.0, upper: float = 75.0, scope: str = "record"
) -> Container:
    """Centre on the median and scale by an inter-percentile range.

    An alternative to z-scoring for data with heavy tails: the interquartile
    range is unaffected by the extreme samples that inflate a standard
    deviation, so channels are put on comparable scales even when a few epochs
    contain artifact.
    """
    if not 0 <= lower < upper <= 100:
        raise ValueError(f"need 0 <= lower < upper <= 100, got {lower} and {upper}")
    data = obj.data.astype(np.float64)
    axes = 1 if isinstance(obj, EEGRecording) else ((0, 2) if scope == "record" else 2)

    centre = np.median(data, axis=axes, keepdims=True)
    span = (np.percentile(data, upper, axis=axes, keepdims=True)
            - np.percentile(data, lower, axis=axes, keepdims=True))
    out = (data - centre) / np.where(span > _EPS, span, 1.0)
    return obj.with_data(
        out.astype(np.float32), f"robust_scale({lower}, {upper}, scope={scope!r})"
    )


def clip_amplitude(obj: Container, limit: float = 5.0, unit: str = "sigma") -> Container:
    """Clamp extreme values.

    ``unit="sigma"`` clips at a multiple of each channel's own standard
    deviation; ``unit="uv"`` clips at an absolute microvolt value. Aggressive,
    and off by default: clipping turns an artifact into a plateau rather than
    removing it, and a model can learn the plateau. Occasionally the pragmatic
    choice when a handful of samples would otherwise dominate a loss function.
    """
    if unit not in {"sigma", "uv"}:
        raise ValueError(f"unit must be 'sigma' or 'uv', got {unit!r}")
    data = obj.data.astype(np.float64)
    if unit == "uv":
        bound = float(limit)
        out = np.clip(data, -bound, bound)
    else:
        axes = 1 if isinstance(obj, EEGRecording) else (0, 2)
        scale = data.std(axis=axes, keepdims=True)
        bound = float(limit) * np.where(scale > _EPS, scale, 1.0)
        out = np.clip(data, -bound, bound)
    fraction = float(np.mean(out != data))
    return obj.with_data(
        out.astype(np.float32),
        f"clip_amplitude({limit} {unit}) -> {fraction * 100:.3f}% of samples clipped",
    )


def normalization_effect(before: EEGEpochs, after: EEGEpochs) -> float:
    """Relative Frobenius-norm change between two tensors.

    Exists so the question "does the second normalization level actually do
    anything?" is answered with a measurement instead of an argument. Returns
    ``||after - before|| / ||before||``.
    """
    a = before.data.astype(np.float64)
    b = after.data.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    denominator = float(np.linalg.norm(a))
    if denominator < _EPS:
        return 0.0
    return float(np.linalg.norm(b - a) / denominator)
