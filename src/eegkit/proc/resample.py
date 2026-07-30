"""Anti-aliased resampling.

The ordering trap this stage exists to prevent: resampling folds everything
above the new Nyquist frequency back into the signal, permanently. Going from
256 Hz to 100 Hz puts Nyquist at 50 Hz --- exactly where European mains sits. A
50 Hz notch applied *after* that resample does nothing useful, because the hum
is no longer at 50 Hz; it has been smeared into the band by aliasing.

So :func:`resample` refuses a target rate whose Nyquist falls below the last
low-pass corner the recording recorded in ``meta``. That is a hard error, not a
warning, because the damage is unrecoverable and invisible.
"""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from ..data import EEGRecording


def resample(
    rec: EEGRecording,
    sfreq: float,
    max_denominator: int = 1000,
    allow_aliasing: bool = False,
) -> EEGRecording:
    """Resample to ``sfreq`` Hz with a polyphase anti-alias filter.

    The rate change is expressed as an exact rational ``up/down`` so the output
    sample count is predictable, and ``scipy.signal.resample_poly`` applies the
    anti-alias low-pass as part of the same operation.

    Raises when the target Nyquist would fold content the recording still
    contains, judged by ``meta["lowpass_hz"]``. ``allow_aliasing=True`` overrides
    that, for the rare case where the caller genuinely knows the band is empty.
    """
    target = float(sfreq)
    if target <= 0:
        raise ValueError(f"sfreq must be positive, got {target}")
    if np.isclose(target, rec.sfreq):
        return rec

    new_nyquist = target / 2.0
    lowpass = rec.meta.get("lowpass_hz")
    if lowpass is not None and lowpass > new_nyquist and not allow_aliasing:
        raise ValueError(
            f"resampling {rec.sfreq:g} -> {target:g} Hz puts Nyquist at {new_nyquist:g} Hz, "
            f"below the {lowpass:g} Hz low-pass this recording still carries. Everything "
            f"between {new_nyquist:g} and {lowpass:g} Hz would alias back into the signal, "
            f"permanently. Low-pass below {new_nyquist:g} Hz first (and notch the mains before "
            f"that, not after), or pass allow_aliasing=True if you are certain the band is empty."
        )
    if lowpass is None and target < rec.sfreq and not allow_aliasing:
        warnings.warn(
            f"subject {rec.subject!r}: downsampling {rec.sfreq:g} -> {target:g} Hz with no "
            f"recorded low-pass. resample_poly applies its own anti-alias filter, so this is "
            f"safe, but filtering first is what lets eegkit verify it."
        )

    ratio = Fraction(target / rec.sfreq).limit_denominator(max_denominator)
    up, down = ratio.numerator, ratio.denominator
    if up == 0:
        raise ValueError(f"cannot express {rec.sfreq:g} -> {target:g} Hz as a rational ratio")
    actual = rec.sfreq * up / down
    if not np.isclose(actual, target, rtol=1e-6):
        warnings.warn(
            f"{rec.sfreq:g} -> {target:g} Hz is not exactly rational; using {up}/{down} "
            f"= {actual:.6f} Hz (raise max_denominator for a closer fit)"
        )

    out = resample_poly(rec.data.astype(np.float64), up, down, axis=1)
    result = rec.with_data(out.astype(np.float32), f"resample({rec.sfreq:g} -> {actual:g})")
    result.sfreq = float(actual)
    # The polyphase filter has imposed its own low-pass at the new Nyquist.
    result.meta["lowpass_hz"] = min(lowpass, new_nyquist) if lowpass else new_nyquist
    return result
