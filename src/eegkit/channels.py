"""Channel selection, renaming, and montage assignment.

All metadata-level: nothing here changes a sample value. Selection is where a
recording's channel *set* is decided, and since eegkit never assumes a channel
count, this is also where a cohort's channel sets are made to agree --- by an
explicit config line rather than by accident.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

from .data import EEGRecording
from .montage import Montage, read_positions, standard_montage


def pick_channels(
    rec: EEGRecording, ch_names: Sequence[str], missing: str = "raise"
) -> EEGRecording:
    """Keep only ``ch_names``, in the order given.

    ``missing="raise"`` (default) refuses when a requested channel is absent;
    ``"ignore"`` keeps whatever is present. The default is strict because
    quietly returning 18 channels where the config asked for 19 produces a
    cohort whose rows do not mean the same thing.
    """
    wanted = [str(c) for c in ch_names]
    absent = [c for c in wanted if c not in rec.ch_names]
    if absent:
        if missing == "raise":
            raise ValueError(
                f"pick_channels: subject {rec.subject!r} has no {absent}; "
                f"available: {rec.ch_names}. Use missing='ignore' to accept a smaller set."
            )
        if missing != "ignore":
            raise ValueError(f"missing must be 'raise' or 'ignore', got {missing!r}")
        warnings.warn(f"subject {rec.subject!r}: pick_channels skipped absent {absent}")
        wanted = [c for c in wanted if c in rec.ch_names]
    return rec.pick(wanted, f"pick_channels(n={len(wanted)})")


def drop_channels(
    rec: EEGRecording, ch_names: Sequence[str], missing: str = "ignore"
) -> EEGRecording:
    """Drop ``ch_names``, keeping the rest in their original order.

    Lenient by default, the mirror image of :func:`pick_channels`: dropping a
    channel that was never there leaves the channel set correct either way.
    """
    unwanted = {str(c) for c in ch_names}
    absent = sorted(unwanted - set(rec.ch_names))
    if absent and missing == "raise":
        raise ValueError(f"drop_channels: subject {rec.subject!r} has no {absent}")
    keep = [c for c in rec.ch_names if c not in unwanted]
    if not keep:
        raise ValueError(f"drop_channels({sorted(unwanted)}) would remove every channel")
    return rec.pick(keep, f"drop_channels({sorted(unwanted & set(rec.ch_names))})")


def rename_channels(rec: EEGRecording, mapping: Dict[str, str]) -> EEGRecording:
    """Rename channels via ``{old: new}``.

    Useful before :func:`set_montage` when a file uses labels the 10-10 table
    does not know. Note the built-in table already resolves the superseded
    10-20 names (``T3``, ``T4``, ``T5``, ``T6``) and the mastoid/earlobe
    aliases, so renaming for those is unnecessary.
    """
    renamed = {str(k): str(v) for k, v in mapping.items()}
    absent = sorted(set(renamed) - set(rec.ch_names))
    if absent:
        raise ValueError(f"rename_channels: no such channels {absent}")
    new_names = [renamed.get(c, c) for c in rec.ch_names]
    duplicates = [c for c in set(new_names) if new_names.count(c) > 1]
    if duplicates:
        raise ValueError(f"rename_channels would create duplicate names: {sorted(duplicates)}")

    out = rec.with_meta(f"rename_channels({renamed})")
    out.ch_names = new_names
    out.bads = [renamed.get(b, b) for b in rec.bads]
    return out


def set_montage(
    rec: EEGRecording,
    positions: Optional[Union[str, Path, Montage]] = None,
    strict: bool = False,
) -> EEGRecording:
    """Attach electrode positions.

    With no ``positions``, labels are resolved against the built-in 10-10 table
    (aliases included). With a path, a custom ``label,x,y,z`` or
    ``label,theta,phi`` file is read instead --- which is how a cap the table
    does not cover is supported without a code change.

    ``strict=True`` refuses when any channel is unplaceable. The default is
    lenient so that a recording with a couple of non-EEG channels still gets
    geometry for the rest; the stages that actually need positions raise on
    their own when they hit a channel without one.
    """
    if isinstance(positions, Montage):
        montage = positions
    elif positions is not None:
        montage = read_positions(positions)
    else:
        montage = standard_montage(rec.ch_names, strict=strict)

    missing = montage.missing(rec.ch_names)
    if missing:
        if strict:
            raise KeyError(f"set_montage: no position for {missing}")
        warnings.warn(
            f"subject {rec.subject!r}: no electrode position for {missing}; stages needing "
            f"geometry (interpolation, Laplacian, topomaps) will refuse to run on them"
        )

    out = rec.with_meta(f"set_montage(placed={rec.n_channels - len(missing)}/{rec.n_channels})")
    out.montage = montage
    return out
