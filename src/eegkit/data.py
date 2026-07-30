"""Core in-memory containers for EEG.

Every processing stage in ``eegkit`` takes a container and returns a new one, so
the whole pipeline is a chain of pure transforms with no hidden state.

Units, stated once and assumed by every stage: **amplitudes are microvolts**,
time is in **seconds**, ``sfreq`` is in **Hz**, and samples are stored as
``float32`` while stages compute in ``float64``. Amplitude thresholds in configs
are therefore in uV, and a file read in volts will make every one of them
meaningless --- which is why :func:`_warn_on_scale` exists.

There are two containers rather than one. Continuous data is 2-D and
time-contiguous; epoched data is 3-D with one metadata row per epoch. Fusing
them would put an ``if self.is_epoched`` in every stage, and would throw away
the pipeline's ability to reject a bad stage *order* before reading any data.

Nothing here assumes a channel count. ``n_channels`` is always read from the
array, and geometry-dependent behaviour lives in :mod:`eegkit.montage`, which
raises on labels it cannot place instead of guessing a layout.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .montage import Montage, standard_montage

# A resting EEG channel sits in the tens of microvolts. Anything whose typical
# absolute sample is below this is almost certainly volts (or millivolts) that
# were never scaled.
_MIN_PLAUSIBLE_UV = 1e-3


def _warn_on_scale(data: np.ndarray) -> None:
    """Warn when the amplitude scale suggests the data is not in microvolts."""
    if data.size == 0:
        return
    typical = float(np.median(np.abs(data[np.isfinite(data)][:100_000])))
    if 0.0 < typical < _MIN_PLAUSIBLE_UV:
        warnings.warn(
            f"median |amplitude| is {typical:.3g}; eegkit assumes microvolts, so this looks "
            f"like volts. Every uV threshold in your config will be wrong. Scale the data "
            f"(x1e6 for volts) before processing.",
            stacklevel=3,
        )


def _validate_names(ch_names: Sequence[str], n_channels: int) -> List[str]:
    names = [str(c) for c in ch_names]
    if len(names) != n_channels:
        raise ValueError(f"ch_names has {len(names)} entries but there are {n_channels} channels")
    duplicates = [c for c in set(names) if names.count(c) > 1]
    if duplicates:
        raise ValueError(f"duplicate channel names: {sorted(duplicates)}")
    return names


# ---------------------------------------------------------------- continuous


@dataclass
class EEGRecording:
    """One subject's continuous recording.

    Parameters
    ----------
    data : np.ndarray
        Shape ``(n_channels, n_samples)``, stored as ``float32``, in microvolts.
    sfreq : float
        Sampling frequency in Hz.
    ch_names : list of str
        One label per channel row. Any length --- no montage is assumed.
    subject : str
        Subject identifier. Carried through epoching into the metadata so a
        cohort tensor can always be grouped back by subject.
    bads : list of str
        Channels marked bad. Detection stages write here; only
        ``interpolate_bads`` acts on it.
    montage : Montage, optional
        Electrode positions. Required only by stages that need geometry.
    meta : dict
        Free-form per-recording results: ``line_freq``, ``badchan_scores``, the
        ICA solution, dataset labels.
    history : list of str
        Provenance --- one entry per applied stage, in order.
    """

    data: np.ndarray
    sfreq: float
    ch_names: List[str]
    subject: str = ""
    bads: List[str] = field(default_factory=list)
    montage: Optional[Montage] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = np.ascontiguousarray(self.data, dtype=np.float32)
        if self.data.ndim != 2:
            raise ValueError(
                f"continuous data must be 2-D (n_channels, n_samples); got shape {self.data.shape}"
            )
        self.ch_names = _validate_names(self.ch_names, self.n_channels)
        self.sfreq = float(self.sfreq)
        if self.sfreq <= 0:
            raise ValueError(f"sfreq must be positive, got {self.sfreq}")
        self.bads = [str(b) for b in self.bads]
        unknown = [b for b in self.bads if b not in self.ch_names]
        if unknown:
            raise ValueError(f"bads names channels that do not exist: {unknown}")
        _warn_on_scale(self.data)

    # ------------------------------------------------------------------ shape
    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration(self) -> float:
        """Recording length in seconds."""
        return self.n_samples / self.sfreq

    def times(self) -> np.ndarray:
        """Time axis in seconds, shape ``(n_samples,)``."""
        return np.arange(self.n_samples) / self.sfreq

    def index(self, ch: str) -> int:
        """Row index of a channel, raising with the available names if absent."""
        try:
            return self.ch_names.index(ch)
        except ValueError:
            raise ValueError(f"no channel '{ch}'; have {self.ch_names}") from None

    @property
    def good_names(self) -> List[str]:
        return [c for c in self.ch_names if c not in self.bads]

    # ------------------------------------------------------------- transforms
    def copy(self) -> "EEGRecording":
        return EEGRecording(
            self.data.copy(), self.sfreq, list(self.ch_names), self.subject,
            list(self.bads), self.montage, dict(self.meta), list(self.history),
        )

    def with_data(self, data: np.ndarray, history: str = "") -> "EEGRecording":
        """New recording with different samples but the same metadata.

        Used by every stage that only reshapes amplitudes (filter, reference,
        ICA) and leaves the channel set and timing untouched.
        """
        return EEGRecording(
            data, self.sfreq, list(self.ch_names), self.subject, list(self.bads),
            self.montage, dict(self.meta), self.history + ([history] if history else []),
        )

    def with_meta(self, history: str = "", **updates: Any) -> "EEGRecording":
        """New recording with the *same samples* and extra ``meta`` entries.

        This is what a detection-only stage returns: the array is shared, not
        copied, precisely so that "detection changes nothing" is true by
        construction rather than by discipline.
        """
        out = EEGRecording(
            self.data, self.sfreq, list(self.ch_names), self.subject, list(self.bads),
            self.montage, {**self.meta, **updates},
            self.history + ([history] if history else []),
        )
        return out

    def set_bads(self, bads: Sequence[str], history: str = "") -> "EEGRecording":
        """New recording with a different bad-channel list; samples untouched."""
        out = self.with_meta(history)
        out.bads = [str(b) for b in bads]
        unknown = [b for b in out.bads if b not in out.ch_names]
        if unknown:
            raise ValueError(f"bads names channels that do not exist: {unknown}")
        return out

    def pick(self, ch_names: Sequence[str], history: str = "") -> "EEGRecording":
        """Keep only ``ch_names``, in the order given."""
        idx = [self.index(c) for c in ch_names]
        return EEGRecording(
            self.data[idx], self.sfreq, [self.ch_names[i] for i in idx], self.subject,
            [b for b in self.bads if b in ch_names], self.montage, dict(self.meta),
            self.history + ([history] if history else []),
        )

    def drop(self, ch_names: Sequence[str], history: str = "") -> "EEGRecording":
        """Drop ``ch_names``, keeping the remaining order."""
        drop_set = {str(c) for c in ch_names}
        unknown = drop_set - set(self.ch_names)
        if unknown:
            raise ValueError(f"cannot drop channels that do not exist: {sorted(unknown)}")
        return self.pick([c for c in self.ch_names if c not in drop_set], history)

    def ensure_montage(self, strict: bool = False) -> Montage:
        """Return the montage, falling back to the built-in 10-10 table.

        Stages needing geometry call this rather than reading ``.montage``
        directly, so a recording whose labels happen to be standard just works.
        """
        if self.montage is not None:
            return self.montage
        return standard_montage(self.ch_names, strict=strict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"EEGRecording(subject={self.subject!r}, n_channels={self.n_channels}, "
            f"n_samples={self.n_samples}, sfreq={self.sfreq:g} Hz, "
            f"duration={self.duration:.1f} s, bads={self.bads})"
        )


# ------------------------------------------------------------------- epoched


@dataclass
class EEGEpochs:
    """Fixed-length epochs, the shape a model consumes.

    Parameters
    ----------
    data : np.ndarray
        Shape ``(n_epochs, n_channels, n_samples)``, ``float32``, microvolts
        (until a normalization stage runs, after which it is dimensionless).
    metadata : pandas.DataFrame
        One row per epoch. Conventional columns: ``subject, epoch, t_start,
        reject, reject_reason, label, overlap_group``. Rejection is *marked*
        here rather than applied, so nothing is lost silently.
    """

    data: np.ndarray
    sfreq: float
    ch_names: List[str]
    metadata: pd.DataFrame
    subject: str = ""
    bads: List[str] = field(default_factory=list)
    montage: Optional[Montage] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = np.ascontiguousarray(self.data, dtype=np.float32)
        if self.data.ndim != 3:
            raise ValueError(
                f"epoched data must be 3-D (n_epochs, n_channels, n_samples); "
                f"got shape {self.data.shape}"
            )
        self.ch_names = _validate_names(self.ch_names, self.n_channels)
        self.sfreq = float(self.sfreq)
        if self.sfreq <= 0:
            raise ValueError(f"sfreq must be positive, got {self.sfreq}")
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("metadata must be a pandas DataFrame")
        if len(self.metadata) != self.n_epochs:
            raise ValueError(
                f"metadata has {len(self.metadata)} rows but there are {self.n_epochs} epochs"
            )
        # Keep a clean positional index that always matches the epoch axis.
        self.metadata = self.metadata.reset_index(drop=True)
        self.bads = [str(b) for b in self.bads]
        _warn_on_scale(self.data)

    # ------------------------------------------------------------------ shape
    @property
    def n_epochs(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[2])

    @property
    def shape(self) -> tuple:
        return tuple(self.data.shape)

    def times(self) -> np.ndarray:
        """Within-epoch time axis in seconds."""
        return np.arange(self.n_samples) / self.sfreq

    def index(self, ch: str) -> int:
        try:
            return self.ch_names.index(ch)
        except ValueError:
            raise ValueError(f"no channel '{ch}'; have {self.ch_names}") from None

    # ------------------------------------------------------------- transforms
    def copy(self) -> "EEGEpochs":
        return EEGEpochs(
            self.data.copy(), self.sfreq, list(self.ch_names), self.metadata.copy(),
            self.subject, list(self.bads), self.montage, dict(self.meta), list(self.history),
        )

    def with_data(self, data: np.ndarray, history: str = "") -> "EEGEpochs":
        return EEGEpochs(
            data, self.sfreq, list(self.ch_names), self.metadata.copy(), self.subject,
            list(self.bads), self.montage, dict(self.meta),
            self.history + ([history] if history else []),
        )

    def with_metadata(self, metadata: pd.DataFrame, history: str = "") -> "EEGEpochs":
        """New object with updated per-epoch metadata and the *same* samples."""
        return EEGEpochs(
            self.data, self.sfreq, list(self.ch_names), metadata, self.subject,
            list(self.bads), self.montage, dict(self.meta),
            self.history + ([history] if history else []),
        )

    def pick(self, ch_names: Sequence[str], history: str = "") -> "EEGEpochs":
        idx = [self.index(c) for c in ch_names]
        return EEGEpochs(
            self.data[:, idx, :], self.sfreq, [self.ch_names[i] for i in idx],
            self.metadata.copy(), self.subject, [b for b in self.bads if b in ch_names],
            self.montage, dict(self.meta), self.history + ([history] if history else []),
        )

    def select(self, mask: Sequence) -> "EEGEpochs":
        """Subset of epochs by boolean mask or integer index array."""
        mask = np.asarray(mask)
        return EEGEpochs(
            self.data[mask], self.sfreq, list(self.ch_names),
            self.metadata.iloc[mask], self.subject, list(self.bads), self.montage,
            dict(self.meta), list(self.history),
        )

    def drop_rejected(self) -> "EEGEpochs":
        """Apply the ``reject`` column. The only place epochs actually disappear."""
        if "reject" not in self.metadata.columns:
            return self
        keep = ~self.metadata["reject"].to_numpy(dtype=bool)
        return self.select(keep)

    def ensure_montage(self, strict: bool = False) -> Montage:
        if self.montage is not None:
            return self.montage
        return standard_montage(self.ch_names, strict=strict)

    # ----------------------------------------------------------------- concat
    @staticmethod
    def concat(parts: Sequence["EEGEpochs"], on_mismatch: str = "raise") -> "EEGEpochs":
        """Stack per-subject epochs into one cohort tensor.

        A ``(N, n_channels, n_samples)`` array requires every row to mean the
        same electrodes, and real cohorts do not guarantee that. Rather than
        assume, the caller chooses:

        ``"raise"``
            Refuse to stack differing channel sets, naming the offending
            subject and the differing labels. The default, because a silent
            channel substitution is worse than a failed run.
        ``"intersect"``
            Keep the labels common to all parts, in the first part's order. The
            same labels are dropped for *everyone*, so the axis stays
            consistent; what was dropped is recorded per subject.
        ``"union"``
            Keep the union, reconstructing each subject's missing labels by
            spherical spline. Requires positions for every label. Interpolated
            channels are marked, because an interpolated channel is not a
            measured one.

        Sampling frequency and epoch length must match in every case; those are
        not reconcilable by policy.
        """
        parts = [p for p in parts if p is not None]
        if not parts:
            raise ValueError("concat needs at least one EEGEpochs")
        if len(parts) == 1 and on_mismatch != "union":
            return parts[0]

        ref = parts[0]
        for p in parts[1:]:
            if not np.isclose(p.sfreq, ref.sfreq):
                raise ValueError(
                    f"subject {p.subject!r} has sfreq {p.sfreq} but {ref.subject!r} has {ref.sfreq}"
                )
            if p.n_samples != ref.n_samples:
                raise ValueError(
                    f"subject {p.subject!r} has {p.n_samples} samples per epoch but "
                    f"{ref.subject!r} has {ref.n_samples}; epoch length must match"
                )

        target = _resolve_channels(parts, on_mismatch)
        aligned = [_align_to(p, target, on_mismatch) for p in parts]

        data = np.concatenate([p.data for p in aligned], axis=0)
        metadata = pd.concat([p.metadata for p in aligned], ignore_index=True)
        bads = sorted({b for p in aligned for b in p.bads})
        return EEGEpochs(
            data, ref.sfreq, target, metadata, subject="", bads=bads,
            montage=ref.montage, meta={"n_subjects": len(aligned)},
            history=[f"concat(n_parts={len(aligned)}, on_mismatch={on_mismatch!r})"],
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        n_rej = int(self.metadata["reject"].sum()) if "reject" in self.metadata else 0
        return (
            f"EEGEpochs(n_epochs={self.n_epochs}, n_channels={self.n_channels}, "
            f"n_samples={self.n_samples}, sfreq={self.sfreq:g} Hz, marked_reject={n_rej})"
        )


def _resolve_channels(parts: Sequence[EEGEpochs], on_mismatch: str) -> List[str]:
    """The channel list the concatenated tensor will use."""
    ref = list(parts[0].ch_names)
    if on_mismatch == "raise":
        for p in parts[1:]:
            if list(p.ch_names) != ref:
                only_here = sorted(set(p.ch_names) - set(ref))
                only_there = sorted(set(ref) - set(p.ch_names))
                raise ValueError(
                    f"subject {p.subject!r} has a different channel set: "
                    f"extra={only_here}, missing={only_there}. Use "
                    f"on_mismatch='intersect' or 'union' to reconcile them deliberately."
                )
        return ref
    if on_mismatch == "intersect":
        common = set(ref)
        for p in parts[1:]:
            common &= set(p.ch_names)
        if not common:
            raise ValueError("no channel is present in every subject; cannot intersect")
        return [c for c in ref if c in common]
    if on_mismatch == "union":
        seen = list(ref)
        for p in parts[1:]:
            seen.extend(c for c in p.ch_names if c not in seen)
        return seen
    raise ValueError(f"on_mismatch must be 'raise', 'intersect' or 'union'; got {on_mismatch!r}")


def _align_to(part: EEGEpochs, target: Sequence[str], on_mismatch: str) -> EEGEpochs:
    """Reshape one subject onto the ``target`` channel list."""
    target = list(target)
    if list(part.ch_names) == target:
        return part

    dropped = sorted(set(part.ch_names) - set(target))
    missing = [c for c in target if c not in part.ch_names]

    if not missing:
        out = part.pick(target, history=f"align(dropped={dropped})")
        _note(out, dropped_channels=";".join(dropped))
        return out

    if on_mismatch != "union":  # pragma: no cover - guarded by _resolve_channels
        raise ValueError(f"subject {part.subject!r} is missing {missing}")

    # Reconstruct the missing labels by spherical spline from what this subject
    # does have. This needs geometry for both sides of the interpolation.
    from .montage import interpolate, lookup

    montage = part.ensure_montage()
    good = [c for c in part.ch_names if c in montage and c not in part.bads]
    good_xyz = montage.coords(good)
    target_xyz = []
    for c in missing:
        xyz = montage.positions.get(c)
        if xyz is None:
            xyz = lookup(c)
        if xyz is None:
            raise KeyError(
                f"on_mismatch='union' must interpolate '{c}' for subject {part.subject!r}, "
                f"but no electrode position is known for it"
            )
        target_xyz.append(xyz)

    good_idx = [part.index(c) for c in good]
    flat = part.data[:, good_idx, :].transpose(1, 0, 2).reshape(len(good), -1)
    filled = interpolate(flat, good_xyz, np.vstack(target_xyz))
    filled = filled.reshape(len(missing), part.n_epochs, part.n_samples).transpose(1, 0, 2)

    names = list(part.ch_names) + missing
    data = np.concatenate([part.data, filled.astype(np.float32)], axis=1)
    grown = EEGEpochs(
        data, part.sfreq, names, part.metadata.copy(), part.subject,
        list(part.bads) + missing, part.montage, dict(part.meta),
        part.history + [f"align(interpolated={missing})"],
    )
    out = grown.pick(target)
    _note(out, dropped_channels=";".join(dropped), interpolated_channels=";".join(missing))
    return out


def _note(epochs: EEGEpochs, **columns: str) -> None:
    """Record an alignment outcome on every epoch row, for the manifest."""
    for name, value in columns.items():
        if value:
            epochs.metadata[name] = value
