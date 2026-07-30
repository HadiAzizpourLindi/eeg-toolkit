"""Re-referencing.

EEG has no absolute zero: every sample is a potential *difference*, and the
reference is part of the measurement. Changing it changes every number, so this
module states what each option does and refuses the combinations that are
quietly wrong.

The one that bites people: a common average reference computed over a channel
set that includes a dead or hot channel spreads that channel's problem to every
other one. Interpolate or exclude first. :func:`average_reference` warns when
``bads`` is non-empty and it has been told to include them anyway.
"""

from __future__ import annotations

import warnings
from typing import Sequence, Union

import numpy as np

from ..data import EEGRecording


def average_reference(rec: EEGRecording, exclude_bads: bool = True) -> EEGRecording:
    """Common average reference (CAR): subtract the across-channel mean.

    The usual default for a montage with reasonable head coverage. Two
    consequences worth stating, because both matter downstream:

    * CAR reduces the data rank by exactly 1 --- the channels now sum to zero at
      every sample. ICA must be told, or it manufactures a spurious near-null
      component out of the rank deficiency.
    * With few electrodes, or coverage biased to one part of the head, the
      "average" is not a neutral reference and CAR introduces its own spatial
      bias. It is still usually better than a single physical reference.

    ``exclude_bads=True`` computes the average over good channels only, but
    still applies it to every channel, so a bad channel stays comparable after
    interpolation.
    """
    data = rec.data.astype(np.float64)
    if exclude_bads and rec.bads:
        good_idx = [i for i, c in enumerate(rec.ch_names) if c not in rec.bads]
        if not good_idx:
            raise ValueError("every channel is marked bad; nothing to average over")
        reference = data[good_idx].mean(axis=0)
        note = f"average_reference(over {len(good_idx)}/{rec.n_channels} good channels)"
    else:
        if rec.bads:
            warnings.warn(
                f"subject {rec.subject!r}: computing the common average over channels that "
                f"include bads {rec.bads}. A dead or hot channel in the average contaminates "
                f"every other channel. Interpolate first, or use exclude_bads=True."
            )
        reference = data.mean(axis=0)
        note = f"average_reference(over all {rec.n_channels} channels)"

    out = rec.with_data((data - reference).astype(np.float32), note)
    out.meta["reference"] = "average"
    return out


def set_reference(rec: EEGRecording, ch_names: Union[str, Sequence[str]]) -> EEGRecording:
    """Re-reference to one channel or to the mean of several.

    Two named channels is the linked-mastoid / linked-earlobe reference
    (``["M1", "M2"]`` or ``["A1", "A2"]``), the clinical convention. The
    reference channels themselves become identically zero afterwards, which is
    correct and also why they are usually dropped next.
    """
    names = [ch_names] if isinstance(ch_names, str) else [str(c) for c in ch_names]
    absent = [c for c in names if c not in rec.ch_names]
    if absent:
        raise ValueError(
            f"set_reference: subject {rec.subject!r} has no {absent}; available: {rec.ch_names}"
        )
    bad_refs = [c for c in names if c in rec.bads]
    if bad_refs:
        warnings.warn(
            f"subject {rec.subject!r}: referencing to {bad_refs}, which are marked bad. "
            f"Every channel will inherit that channel's problem."
        )

    data = rec.data.astype(np.float64)
    idx = [rec.index(c) for c in names]
    reference = data[idx].mean(axis=0)
    out = rec.with_data((data - reference).astype(np.float32), f"set_reference({names})")
    out.meta["reference"] = names
    return out


def laplacian(rec: EEGRecording, k: int = 4, exclude_bads: bool = True) -> EEGRecording:
    """Nearest-neighbour surface Laplacian: subtract the mean of ``k`` neighbours.

    A reference-free spatial high-pass. It sharpens focal activity and is
    genuinely useful for connectivity work, but it is the most aggressive option
    here: it suppresses any spatially broad component, including real ones, and
    on a sparse montage the "neighbours" can be far enough apart that the
    estimate is poor. Off by default; use it deliberately.

    Needs electrode positions and raises when any channel lacks one.
    """
    montage = rec.ensure_montage()
    usable = [c for c in rec.ch_names if c in montage]
    missing = [c for c in rec.ch_names if c not in montage]
    if missing:
        raise KeyError(
            f"laplacian needs electrode positions; no position for {missing}. "
            f"Attach a montage with set_montage(positions='my_cap.csv')."
        )
    if exclude_bads:
        usable = [c for c in usable if c not in rec.bads]
    if len(usable) <= k:
        raise ValueError(
            f"laplacian(k={k}) needs more than {k} usable channels, got {len(usable)}"
        )

    neighbours = montage.neighbours(usable, k=k)
    data = rec.data.astype(np.float64)
    out = data.copy()
    for i, ch in enumerate(rec.ch_names):
        near = neighbours.get(ch)
        if not near:
            continue
        idx = [rec.index(n) for n in near]
        out[i] = data[i] - data[idx].mean(axis=0)

    result = rec.with_data(out.astype(np.float32), f"laplacian(k={k})")
    result.meta["reference"] = f"laplacian(k={k})"
    return result
