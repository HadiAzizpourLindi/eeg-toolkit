"""Optional MNE-Python bridge for formats beyond EDF.

Correctness risk in EEG is concentrated in file I/O --- per-channel gains,
physical scaling, vendor quirks, endianness --- and that is also the least
interesting code in the package. So MNE lives here, behind ``pip install
eegkit[mne]``, and covers BDF, GDF, BrainVision, EEGLAB ``.set`` and FIF.

Hard rule: this module converts at the boundary and **never returns an MNE
object**. An ``mne.Raw`` leaking into the rest of the library would turn an
optional extra into a hard dependency by accident.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from ..data import EEGRecording

_READERS = {
    ".bdf": "read_raw_bdf",
    ".gdf": "read_raw_gdf",
    ".vhdr": "read_raw_brainvision",
    ".set": "read_raw_eeglab",
    ".fif": "read_raw_fif",
    ".cnt": "read_raw_cnt",
    ".edf": "read_raw_edf",
}


def available() -> bool:
    """Whether the ``[mne]`` extra is installed."""
    try:
        import mne  # noqa: F401
    except ImportError:
        return False
    return True


def read_mne(
    path: Union[str, Path],
    subject: str = "",
    exclude: Optional[Sequence[str]] = None,
    meta: Optional[Dict[str, object]] = None,
) -> EEGRecording:
    """Read any MNE-supported format into an :class:`~eegkit.data.EEGRecording`.

    MNE reports EEG in volts; eegkit works in microvolts, so the conversion
    happens here, once, on the way in.
    """
    try:
        import mne
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "reading this format needs MNE-Python. Install it with: pip install 'eegkit[mne]'"
        ) from None

    path = Path(path)
    reader_name = _READERS.get(path.suffix.lower())
    if reader_name is None:
        raise ValueError(
            f"{path.name}: no MNE reader for suffix {path.suffix!r}; known: {sorted(_READERS)}"
        )

    reader = getattr(mne.io, reader_name)
    try:
        raw = reader(str(path), preload=True, verbose="ERROR")
    except NotImplementedError as exc:
        # EEGLAB has written .set files as MATLAB v7.3 (HDF5) for years. Without
        # pymatreader, MNE falls back to scipy.io.loadmat, which cannot read
        # that format, and the resulting error names neither the cause nor the
        # fix. Translate it into one that does.
        if "v7.3" in str(exc) or "HDF" in str(exc):
            raise ImportError(
                f"{path.name} is a MATLAB v7.3 file, which needs pymatreader. "
                f"Install it with: pip install 'eegkit[mne]' (or pip install pymatreader)"
            ) from exc
        raise
    raw.pick("eeg")
    if exclude:
        drop = [c for c in raw.ch_names if c in set(exclude)]
        if drop:
            raw.drop_channels(drop)

    data_uv = np.asarray(raw.get_data(), dtype=np.float64) * 1e6
    return EEGRecording(
        data=data_uv,
        sfreq=float(raw.info["sfreq"]),
        ch_names=list(raw.ch_names),
        subject=subject or path.stem,
        bads=[c for c in raw.info["bads"] if c in raw.ch_names],
        meta={"source_path": str(path), "source_format": path.suffix.lstrip("."), **(meta or {})},
        history=[f"read_mne({path.name})"],
    )
