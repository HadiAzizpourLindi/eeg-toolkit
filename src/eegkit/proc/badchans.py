"""Bad-channel detection and repair.

Detection and repair are separate stages on purpose. :func:`detect_bad_channels`
computes every criterion, records every score, and writes only the ``bads``
list --- the sample array it returns is the *same object* it was given, so
"detection changes nothing" is true by construction rather than by discipline.
Only :func:`interpolate_bads` touches data.

Five criteria, because no single one is reliable. A flat channel is obvious; a
channel that is merely *wrong* --- plugged into the wrong site, poor contact,
picking up a nearby cable --- often has a perfectly normal variance and is
caught only by its disagreement with its neighbours. All five scores are
recorded whether or not they fired, so the QC report shows the near-misses and a
threshold can be tuned on evidence.

Repair is by interpolation, never by removal. Dropping a channel gives different
subjects different channel sets, and a ``(N, n_channels, n_samples)`` tensor
needs every row to mean the same electrodes.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from ..data import EEGRecording
from ..montage import interpolate, spline_weights

_ALL_CRITERIA = ("flat", "variance", "neighbour_correlation", "hf_noise", "ransac")


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-score. Robust because the outlier is what we are looking for.

    A conventional z-score uses the mean and standard deviation, both of which
    are dragged by the very channel being tested --- one channel 50x too large
    inflates the standard deviation enough to make itself look ordinary.
    """
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad
    if scale < 1e-12:
        return np.zeros_like(values)
    return (values - median) / scale


def _band_ratio(data: np.ndarray, sfreq: float, split_hz: float = 30.0) -> np.ndarray:
    """Power above ``split_hz`` relative to power between 1 Hz and ``split_hz``."""
    nperseg = int(min(data.shape[1], max(256, sfreq * 4)))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=1)
    high = (freqs > split_hz)
    low = (freqs >= 1.0) & (freqs <= split_hz)
    if not high.any() or not low.any():
        return np.zeros(data.shape[0])
    hi = trapezoid(psd[:, high], freqs[high], axis=1)
    lo = trapezoid(psd[:, low], freqs[low], axis=1)
    return hi / np.maximum(lo, 1e-20)


def _neighbour_correlation(
    rec: EEGRecording, data: np.ndarray, k: int
) -> Optional[np.ndarray]:
    """Median correlation of each channel with its ``k`` nearest electrodes."""
    montage = rec.ensure_montage()
    placeable = [c for c in rec.ch_names if c in montage]
    if len(placeable) <= k:
        return None
    neighbours = montage.neighbours(placeable, k=k)
    corr = np.corrcoef(data)
    out = np.full(rec.n_channels, np.nan)
    for ch in placeable:
        i = rec.index(ch)
        idx = [rec.index(n) for n in neighbours[ch]]
        out[i] = float(np.median(corr[i, idx]))
    return out


def _ransac_correlation(
    rec: EEGRecording,
    data: np.ndarray,
    fraction: float,
    n_repeats: int,
    window_s: float,
    seed: int,
) -> Optional[np.ndarray]:
    """Correlation between each channel and a prediction from a random subset.

    The pyprep idea: a good channel is predictable from the others by spherical
    interpolation, because scalp potentials are spatially smooth. A channel that
    cannot be predicted from a random quarter of the montage, repeatedly, is
    measuring something the head is not doing.

    Costly --- ``n_repeats`` spline solves --- which is why it is off by default.
    """
    montage = rec.ensure_montage()
    placeable = [c for c in rec.ch_names if c in montage]
    n_place = len(placeable)
    n_subset = max(int(round(fraction * n_place)), 3)
    if n_place < n_subset + 2:
        return None

    xyz = montage.coords(placeable)
    rows = np.array([rec.index(c) for c in placeable])
    signal = data[rows]

    # Correlate over windows rather than the whole record: a channel that fails
    # for one minute out of five should still be caught.
    n_win = max(int(round(window_s * rec.sfreq)), 64)
    n_win = min(n_win, signal.shape[1])
    edges = list(range(0, signal.shape[1] - n_win + 1, n_win)) or [0]

    rng = np.random.default_rng(seed)
    per_repeat = np.zeros((n_repeats, n_place))
    for r in range(n_repeats):
        subset = rng.choice(n_place, size=n_subset, replace=False)
        weights = spline_weights(xyz[subset], xyz)
        scores = np.zeros(n_place)
        for start in edges:
            block = signal[:, start:start + n_win]
            predicted = weights @ block[subset]
            for i in range(n_place):
                a, b = block[i], predicted[i]
                sa, sb = a.std(), b.std()
                scores[i] += (np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)
                              if sa > 1e-12 and sb > 1e-12 else 0.0)
        # A channel in the predictor subset predicts itself; exclude those draws
        # so the score measures genuine predictability from *other* electrodes.
        scores /= len(edges)
        scores[subset] = np.nan
        per_repeat[r] = scores

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(per_repeat, axis=0)
    out = np.full(rec.n_channels, np.nan)
    out[rows] = median
    return out


def detect_bad_channels(
    rec: EEGRecording,
    criteria: Sequence[str] = ("flat", "variance", "neighbour_correlation", "hf_noise"),
    flat_uv: float = 0.5,
    z_var: float = 4.0,
    corr_min: float = 0.35,
    z_hf: float = 4.0,
    corr_neighbours: int = 4,
    ransac_fraction: float = 0.25,
    ransac_repeats: int = 50,
    ransac_corr_min: float = 0.60,
    ransac_window_s: float = 4.0,
    seed: int = 0,
    append: bool = True,
) -> EEGRecording:
    """Score every channel by every criterion; flag with the enabled ones.

    **Changes no sample.** Writes the ``bads`` list and a per-channel score table
    to ``meta["badchan_scores"]``.

    Criteria
    --------
    ``flat``
        Standard deviation below ``flat_uv``. A disconnected or shorted lead.
    ``variance``
        Robust z of log-variance above ``z_var``. A channel far noisier than its
        peers --- loose electrode, movement, a bad amplifier channel.
    ``neighbour_correlation``
        Median correlation with the ``corr_neighbours`` nearest electrodes below
        ``corr_min``. The single most reliable criterion: neighbouring
        electrodes on a head see overlapping sources and *must* correlate.
        Needs a montage; skipped with a warning when positions are unavailable.
    ``hf_noise``
        Robust z of the >30 Hz power ratio above ``z_hf``. Muscle contamination
        and poor contact both show up as broadband high-frequency power.
    ``ransac``
        Median correlation with a spherical-spline prediction from a random
        ``ransac_fraction`` of electrodes, over ``ransac_repeats`` draws, below
        ``ransac_corr_min``. Off by default: roughly fifty times the cost of
        everything else combined.

    ``append=True`` adds to any existing ``bads`` rather than replacing them, so
    a channel marked bad in the source file is not silently un-marked.
    """
    unknown = [c for c in criteria if c not in _ALL_CRITERIA]
    if unknown:
        raise ValueError(f"unknown criteria {unknown}; known: {list(_ALL_CRITERIA)}")

    data = rec.data.astype(np.float64)
    scores: Dict[str, np.ndarray] = {}
    flagged: Dict[str, np.ndarray] = {}

    std = data.std(axis=1)
    scores["std_uv"] = std
    flagged["flat"] = std < flat_uv

    with np.errstate(divide="ignore"):
        log_var = np.log(np.maximum(std, 1e-12) ** 2)
    scores["z_log_variance"] = _robust_z(log_var)
    flagged["variance"] = np.abs(scores["z_log_variance"]) > z_var

    corr = _neighbour_correlation(rec, data, corr_neighbours)
    if corr is None:
        if "neighbour_correlation" in criteria:
            warnings.warn(
                f"subject {rec.subject!r}: neighbour_correlation needs electrode positions for "
                f"more than {corr_neighbours} channels; criterion skipped"
            )
        scores["neighbour_r"] = np.full(rec.n_channels, np.nan)
        flagged["neighbour_correlation"] = np.zeros(rec.n_channels, dtype=bool)
    else:
        scores["neighbour_r"] = corr
        flagged["neighbour_correlation"] = np.nan_to_num(corr, nan=1.0) < corr_min

    ratio = _band_ratio(data, rec.sfreq)
    scores["hf_ratio"] = ratio
    scores["z_hf_ratio"] = _robust_z(np.log(np.maximum(ratio, 1e-20)))
    flagged["hf_noise"] = scores["z_hf_ratio"] > z_hf

    if "ransac" in criteria:
        ransac = _ransac_correlation(
            rec, data, ransac_fraction, ransac_repeats, ransac_window_s, seed
        )
        if ransac is None:
            warnings.warn(f"subject {rec.subject!r}: too few placeable channels for RANSAC")
            scores["ransac_r"] = np.full(rec.n_channels, np.nan)
            flagged["ransac"] = np.zeros(rec.n_channels, dtype=bool)
        else:
            scores["ransac_r"] = ransac
            flagged["ransac"] = np.nan_to_num(ransac, nan=1.0) < ransac_corr_min
    else:
        scores["ransac_r"] = np.full(rec.n_channels, np.nan)
        flagged["ransac"] = np.zeros(rec.n_channels, dtype=bool)

    hit = np.zeros(rec.n_channels, dtype=bool)
    for name in criteria:
        hit |= flagged[name]

    table = pd.DataFrame({"channel": rec.ch_names, **scores})
    for name in _ALL_CRITERIA:
        table[f"flag_{name}"] = flagged[name]
    table["bad"] = hit
    table["reason"] = [
        ";".join(n for n in criteria if flagged[n][i]) for i in range(rec.n_channels)
    ]

    found = [c for i, c in enumerate(rec.ch_names) if hit[i]]
    bads: List[str] = list(rec.bads) if append else []
    bads += [c for c in found if c not in bads]

    if len(bads) > rec.n_channels // 2:
        warnings.warn(
            f"subject {rec.subject!r}: {len(bads)} of {rec.n_channels} channels flagged bad "
            f"({bads}). That usually means a thresholding problem or a whole-recording issue, "
            f"not that half the electrodes failed."
        )

    out = rec.with_meta(
        f"detect_bad_channels({list(criteria)}) -> {found or 'none'}",
        badchan_scores=table,
    )
    return out.set_bads(bads)


def interpolate_bads(
    rec: EEGRecording, reset_bads: bool = False, order: int = 4, reg: float = 1e-5
) -> EEGRecording:
    """Reconstruct bad channels from the good ones by spherical spline.

    Perrin et al. (1989). The channel count is preserved, which is the whole
    point --- a fixed-shape cohort tensor cannot survive channels being dropped.

    Two things to be honest about: an interpolated channel carries no
    independent information (it is a smooth function of its neighbours, so the
    data rank drops by one per repaired channel), and interpolation quality
    falls off badly at the montage edge, where a channel has neighbours on one
    side only.

    ``reset_bads=False`` keeps the repaired channels marked, so downstream
    stages and the QC report still know which ones are reconstructed.
    """
    if not rec.bads:
        return rec

    montage = rec.ensure_montage()
    good = [c for c in rec.ch_names if c not in rec.bads and c in montage]
    bad = [c for c in rec.bads if c in rec.ch_names]
    unplaceable = [c for c in bad if c not in montage]
    if unplaceable:
        raise KeyError(
            f"interpolate_bads needs a position for every bad channel; none known for "
            f"{unplaceable}. Attach one with set_montage(positions='my_cap.csv')."
        )
    if len(good) < 3:
        raise ValueError(
            f"interpolation needs at least 3 good placeable channels, got {len(good)} "
            f"(bads: {bad})"
        )

    data = rec.data.astype(np.float64)
    good_idx = [rec.index(c) for c in good]
    filled = interpolate(
        data[good_idx], montage.coords(good), montage.coords(bad), order=order, reg=reg
    )
    out = data.copy()
    for row, ch in enumerate(bad):
        out[rec.index(ch)] = filled[row]

    result = rec.with_data(
        out.astype(np.float32),
        f"interpolate_bads({bad}, from {len(good)} good channels)",
    )
    result.meta["interpolated_channels"] = list(bad)
    return result.set_bads([] if reset_bads else bad)
