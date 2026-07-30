"""Temporal filtering, cropping, and mains-frequency detection.

All filters are **zero-phase** (``sosfiltfilt``): they run the filter forwards
and backwards, so there is no group delay to correct and no phase distortion to
explain. The cost is a doubled effective order and an impulse response that
extends both ways in time, which is exactly why filtering must happen on
continuous data before epoching --- a 0.5 Hz Butterworth rings for longer than a
3 s epoch is wide.

Filters record their corner frequencies in ``meta``. That is not bookkeeping for
its own sake: :func:`~eegkit.proc.resample.resample` reads ``meta["lowpass_hz"]``
to refuse a target rate whose Nyquist sits below content the signal still has.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Union

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.signal import detrend as _scipy_detrend

from ..data import EEGRecording


def _nyquist(rec: EEGRecording) -> float:
    return 0.5 * rec.sfreq


def _check_corner(rec: EEGRecording, freq: float, name: str) -> float:
    nyq = _nyquist(rec)
    if not 0 < freq < nyq:
        raise ValueError(
            f"{name}={freq} Hz must lie strictly between 0 and the Nyquist frequency "
            f"({nyq:g} Hz at sfreq={rec.sfreq:g})"
        )
    return freq / nyq


# ------------------------------------------------------------------- cropping


def crop(rec: EEGRecording, tmin: float = 0.0, tmax: Optional[float] = None) -> EEGRecording:
    """Keep the samples between ``tmin`` and ``tmax`` seconds.

    The first seconds of a resting recording are usually the subject settling,
    and the amplifier settling with them. Off by default --- discarding data is
    the caller's decision --- but 5 s is a reasonable ``tmin``.
    """
    i0 = int(round(max(tmin, 0.0) * rec.sfreq))
    i1 = rec.n_samples if tmax is None else int(round(tmax * rec.sfreq))
    i1 = min(i1, rec.n_samples)
    if i1 <= i0:
        raise ValueError(
            f"crop(tmin={tmin}, tmax={tmax}) selects no samples from a "
            f"{rec.duration:.1f} s recording"
        )
    return rec.with_data(rec.data[:, i0:i1], f"crop(tmin={tmin}, tmax={tmax})")


def detrend(rec: EEGRecording, kind: str = "linear") -> EEGRecording:
    """Remove a per-channel constant or linear trend.

    Largely subsumed by a high-pass, and off by default for that reason. It is
    here for pipelines that deliberately run without one.
    """
    if kind not in {"linear", "constant"}:
        raise ValueError(f"kind must be 'linear' or 'constant', got {kind!r}")
    out = _scipy_detrend(rec.data.astype(np.float64), axis=1, type=kind)
    return rec.with_data(out.astype(np.float32), f"detrend(kind={kind!r})")


# ------------------------------------------------------- mains-frequency search


def detect_line_freq(
    rec: EEGRecording,
    candidates: Sequence[float] = (50.0, 60.0),
    band_hz: float = 1.0,
    neighbourhood_hz: float = 5.0,
    min_snr_db: float = 3.0,
) -> EEGRecording:
    """Measure the mains frequency and record it. **Changes no sample.**

    Mains is 50 Hz in most of the world and 60 Hz in the Americas, and a cohort
    pooled across sites can contain both. Assuming the wrong one either leaves
    the hum in place or notches out real EEG, so eegkit measures instead: the
    median power spectrum across channels is compared, at each candidate,
    against its own local neighbourhood, and the winner must clear
    ``min_snr_db``.

    When nothing clears the threshold, the result is ``None`` and a warning ---
    an amplifier with a good hardware notch genuinely has no line peak, and
    inventing one would be worse than reporting its absence. Downstream,
    :func:`notch` with ``freq="auto"`` raises rather than guessing.

    Writes ``meta["line_freq"] = {freq, snr_db, best_snr_db, candidates,
    per_candidate_snr_db, decided_by}``.
    """
    nyq = _nyquist(rec)
    usable = [float(f) for f in candidates if 0 < f < nyq]
    skipped = [float(f) for f in candidates if f not in usable]

    result = {
        "freq": None, "snr_db": None, "best_snr_db": -np.inf,
        "candidates": [float(f) for f in candidates],
        "candidates_above_nyquist": skipped,
        "per_candidate_snr_db": {},
        "min_snr_db": float(min_snr_db),
        "decided_by": "measurement",
    }

    if not usable:
        warnings.warn(
            f"no line-frequency candidate is below the Nyquist frequency ({nyq:g} Hz); "
            f"candidates were {list(candidates)}"
        )
        result["best_snr_db"] = None
        return rec.with_meta("detect_line_freq(no usable candidate)", line_freq=result)

    nperseg = int(min(rec.n_samples, max(1024, rec.sfreq * 8)))
    freqs, psd = welch(rec.data.astype(np.float64), fs=rec.sfreq, nperseg=nperseg, axis=1)
    spectrum = np.median(psd, axis=0)

    for f0 in usable:
        peak_sel = np.abs(freqs - f0) <= band_hz
        near_sel = (np.abs(freqs - f0) <= neighbourhood_hz) & ~peak_sel
        if not peak_sel.any() or not near_sel.any():
            continue
        peak = float(np.max(spectrum[peak_sel]))
        baseline = float(np.median(spectrum[near_sel]))
        snr = 10.0 * np.log10(peak / baseline) if baseline > 0 and peak > 0 else -np.inf
        result["per_candidate_snr_db"][f0] = round(float(snr), 3)

    if result["per_candidate_snr_db"]:
        best_f = max(result["per_candidate_snr_db"], key=result["per_candidate_snr_db"].get)
        best_snr = result["per_candidate_snr_db"][best_f]
        result["best_snr_db"] = best_snr
        if best_snr >= min_snr_db:
            result["freq"] = float(best_f)
            result["snr_db"] = float(best_snr)

    if result["freq"] is None:
        warnings.warn(
            f"subject {rec.subject!r}: no mains peak cleared {min_snr_db} dB "
            f"(best {result['best_snr_db']} dB at {list(result['per_candidate_snr_db'])}); "
            f"line_freq recorded as None. notch(freq='auto') will refuse to guess."
        )

    return rec.with_meta(
        f"detect_line_freq(freq={result['freq']}, snr_db={result['snr_db']})",
        line_freq=result,
    )


# -------------------------------------------------------------------- filters


def _warn_if_freq_contradicts_measurement(
    rec: EEGRecording, f0: float, width_hz: float, harmonics: int
) -> None:
    """Warn when an explicit notch frequency misses the measured mains.

    The failure this catches: a config that hard-codes ``freq: 50`` runs against
    a 60 Hz recording, the filter removes nothing, and nothing says so. The
    measurement is already sitting in ``meta``, so the library holds both
    numbers --- not comparing them is the only reason the mistake stays silent.

    A warning rather than an error, because notching something other than the
    mains is legitimate: an MRI gradient, a stimulator, a known equipment
    artifact. The check only fires when the measured frequency falls outside
    *every* stop band actually being applied, which is exactly the condition
    under which the notch cannot do what it was presumably meant to do.
    """
    measured = rec.meta.get("line_freq")
    if not isinstance(measured, dict):
        return
    target = measured.get("freq")
    if target is None:
        return

    half = width_hz / 2.0
    if any(abs(target - f0 * k) <= half for k in range(1, int(harmonics) + 1)):
        return

    snr = measured.get("snr_db")
    warnings.warn(
        f"subject {rec.subject!r}: notching {f0:g} Hz, but the mains was measured at "
        f"{target:g} Hz"
        + (f" (SNR {snr:.1f} dB)" if isinstance(snr, (int, float)) else "")
        + f". A {f0:g} Hz notch will remove nothing and the {target:g} Hz hum will remain. "
        f"Use freq='auto' to follow the measurement, or ignore this if {f0:g} Hz is a "
        f"different interferer you mean to remove."
    )


def notch(
    rec: EEGRecording,
    freq: Union[float, str] = "auto",
    width_hz: float = 2.0,
    harmonics: int = 1,
    order: int = 4,
) -> EEGRecording:
    """Zero-phase band-stop at the mains frequency and its harmonics.

    ``freq="auto"`` reads the measurement :func:`detect_line_freq` left in
    ``meta`` and **raises if it is missing or ``None``** rather than falling
    back to 50 Hz. That refusal is the point of the stage: a silent wrong guess
    either leaves the hum or removes real signal, and both are invisible later.

    An explicit numeric ``freq`` is still checked against that measurement and
    **warns when the two disagree** --- hard-coding 50 Hz is what someone does
    when porting a config between sites, and against a 60 Hz recording the
    filter then removes nothing at all while reporting success.

    A pass-band that already excludes the mains (a 40 Hz low-pass against 50 Hz
    mains, say) makes this stage unnecessary, which is why it is off by default.
    """
    if isinstance(freq, str):
        if freq != "auto":
            raise ValueError(f"freq must be a number or 'auto', got {freq!r}")
        measured = rec.meta.get("line_freq")
        if measured is None:
            raise ValueError(
                "notch(freq='auto') needs a measurement, but meta['line_freq'] is unset. "
                "Run the detect_line_freq stage first, or give an explicit frequency."
            )
        if measured.get("freq") is None:
            raise ValueError(
                f"notch(freq='auto') found no mains peak for subject {rec.subject!r} "
                f"(best SNR {measured.get('best_snr_db')} dB). Either the recording is already "
                f"clean at the mains frequency, or the candidate list "
                f"{measured.get('candidates')} is wrong. Refusing to guess."
            )
        f0 = float(measured["freq"])
    else:
        f0 = float(freq)
        _warn_if_freq_contradicts_measurement(rec, f0, width_hz, harmonics)

    nyq = _nyquist(rec)
    out = rec.data.astype(np.float64)
    applied = []
    for k in range(1, int(harmonics) + 1):
        centre = f0 * k
        lo, hi = centre - width_hz / 2.0, centre + width_hz / 2.0
        if hi >= nyq:
            break
        sos = butter(order, [lo / nyq, hi / nyq], btype="bandstop", output="sos")
        out = sosfiltfilt(sos, out, axis=1)
        applied.append(centre)

    if not applied:
        warnings.warn(
            f"notch({f0} Hz) had no effect: every harmonic is at or above the Nyquist "
            f"frequency ({nyq:g} Hz)"
        )
        return rec

    return rec.with_data(
        out.astype(np.float32), f"notch(freq={f0:g}, harmonics={applied}, width_hz={width_hz})"
    )


def bandpass(rec: EEGRecording, l_freq: float, h_freq: float, order: int = 4) -> EEGRecording:
    """Zero-phase Butterworth band-pass between ``l_freq`` and ``h_freq`` (Hz).

    The workhorse. A high-pass around 0.5 Hz removes electrode drift and sweat
    artifact; a low-pass at 40-45 Hz removes EMG and, incidentally, 50 Hz mains.
    """
    if l_freq >= h_freq:
        raise ValueError(f"l_freq ({l_freq}) must be below h_freq ({h_freq})")
    lo = _check_corner(rec, l_freq, "l_freq")
    hi = _check_corner(rec, h_freq, "h_freq")
    sos = butter(order, [lo, hi], btype="band", output="sos")
    out = sosfiltfilt(sos, rec.data.astype(np.float64), axis=1)
    result = rec.with_data(out.astype(np.float32), f"bandpass({l_freq}, {h_freq}, order={order})")
    result.meta["highpass_hz"] = float(l_freq)
    result.meta["lowpass_hz"] = float(h_freq)
    return result


def highpass(rec: EEGRecording, freq: float, order: int = 4) -> EEGRecording:
    """Zero-phase Butterworth high-pass."""
    sos = butter(order, _check_corner(rec, freq, "freq"), btype="high", output="sos")
    out = sosfiltfilt(sos, rec.data.astype(np.float64), axis=1)
    result = rec.with_data(out.astype(np.float32), f"highpass({freq}, order={order})")
    result.meta["highpass_hz"] = float(freq)
    return result


def lowpass(rec: EEGRecording, freq: float, order: int = 4) -> EEGRecording:
    """Zero-phase Butterworth low-pass."""
    sos = butter(order, _check_corner(rec, freq, "freq"), btype="low", output="sos")
    out = sosfiltfilt(sos, rec.data.astype(np.float64), axis=1)
    result = rec.with_data(out.astype(np.float32), f"lowpass({freq}, order={order})")
    result.meta["lowpass_hz"] = float(freq)
    return result
