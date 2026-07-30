"""European Data Format (EDF/EDF+) reader and writer.

EDF is a fixed-layout format with an ASCII header, which makes a correct
implementation short enough to own outright --- so ``pip install eegkit`` reads
the most common clinical format with no optional dependency. Other formats
(BDF, BrainVision, ``.set``, ``.fif``) go through :mod:`eegkit.io.mne_io`.

The one thing worth getting right is the scaling. EDF stores 16-bit integers
plus a per-signal affine map, and the physical unit is declared per signal.
Everything in eegkit is microvolts, so this module converts on read: a signal
declared in ``mV`` is multiplied by 1000, one in ``V`` by 1e6. Getting that
wrong silently invalidates every amplitude threshold downstream, which is why
the conversion happens here and nowhere else.

Signals whose sample rate differs from the majority (annotations, and the
occasional slow auxiliary channel) cannot share one array, so they are dropped
with a warning naming them rather than resampled behind the caller's back.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..data import EEGRecording

# Physical dimension string -> multiplier that converts it to microvolts.
_TO_UV: Dict[str, float] = {
    "uv": 1.0, "µv": 1.0, "μv": 1.0, "microvolt": 1.0,
    "mv": 1e3, "millivolt": 1e3,
    "v": 1e6, "volt": 1e6,
    "nv": 1e-3,
}


def _ascii(raw: bytes) -> str:
    return raw.decode("ascii", errors="replace").strip()


def _fields(buf: bytes, offset: int, width: int, count: int) -> List[str]:
    """``count`` fixed-width ASCII fields starting at ``offset``."""
    return [_ascii(buf[offset + i * width: offset + (i + 1) * width]) for i in range(count)]


def scan_edf(path: Union[str, Path]) -> Dict[str, object]:
    """Parse only the header. Used by ``eegkit scan`` on an unfamiliar file."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(256)
        if len(head) < 256:
            raise ValueError(f"{path}: file is shorter than one EDF header")
        n_signals = int(_ascii(head[252:256]))
        sig = fh.read(256 * n_signals)

    n_records = int(_ascii(head[236:244]))
    record_seconds = float(_ascii(head[244:252]))
    labels = _fields(sig, 0, 16, n_signals)
    units = _fields(sig, 96 * n_signals, 8, n_signals)
    samples = [int(v) for v in _fields(sig, 216 * n_signals, 8, n_signals)]
    return {
        "path": str(path),
        "version": _ascii(head[0:8]),
        "patient": _ascii(head[8:88]),
        "recording": _ascii(head[88:168]),
        "startdate": _ascii(head[168:176]),
        "starttime": _ascii(head[176:184]),
        "n_signals": n_signals,
        "n_records": n_records,
        "record_seconds": record_seconds,
        "duration": n_records * record_seconds,
        "labels": labels,
        "units": units,
        "samples_per_record": samples,
        "sfreqs": [s / record_seconds for s in samples],
    }


def read_edf(
    path: Union[str, Path],
    subject: str = "",
    exclude: Optional[Sequence[str]] = None,
    meta: Optional[Dict[str, object]] = None,
) -> EEGRecording:
    """Read an EDF file into an :class:`~eegkit.data.EEGRecording`, in microvolts.

    ``exclude`` drops signals by label (case-insensitive) before anything else
    --- the usual use is an ECG or respiration trace that shares the file.
    """
    path = Path(path)
    exclude_lower = {str(e).strip().lower() for e in (exclude or ())}

    with open(path, "rb") as fh:
        head = fh.read(256)
        if len(head) < 256:
            raise ValueError(f"{path}: file is shorter than one EDF header")
        n_signals = int(_ascii(head[252:256]))
        n_records = int(_ascii(head[236:244]))
        record_seconds = float(_ascii(head[244:252]))
        sig = fh.read(256 * n_signals)
        payload = np.frombuffer(fh.read(), dtype="<i2")

    if record_seconds <= 0:
        raise ValueError(f"{path}: record duration is {record_seconds}, must be positive")

    labels = _fields(sig, 0, 16, n_signals)
    units = _fields(sig, 96 * n_signals, 8, n_signals)
    phys_min = np.array([float(v) for v in _fields(sig, 104 * n_signals, 8, n_signals)])
    phys_max = np.array([float(v) for v in _fields(sig, 112 * n_signals, 8, n_signals)])
    dig_min = np.array([float(v) for v in _fields(sig, 120 * n_signals, 8, n_signals)])
    dig_max = np.array([float(v) for v in _fields(sig, 128 * n_signals, 8, n_signals)])
    per_record = np.array([int(v) for v in _fields(sig, 216 * n_signals, 8, n_signals)])

    record_len = int(per_record.sum())
    if n_records < 0 or record_len == 0:
        raise ValueError(f"{path}: header declares {n_records} records of {record_len} samples")
    expected = n_records * record_len
    if payload.size < expected:
        # A truncated recording is common enough (interrupted acquisition) that
        # salvaging the whole records is more useful than refusing the file.
        usable = payload.size // record_len
        warnings.warn(
            f"{path}: expected {expected} samples but found {payload.size}; "
            f"reading the first {usable} of {n_records} records"
        )
        n_records = usable
        payload = payload[: n_records * record_len]
    else:
        payload = payload[:expected]

    block = payload.reshape(n_records, record_len)
    offsets = np.concatenate([[0], np.cumsum(per_record)])

    keep: List[int] = []
    dropped_rate: List[str] = []
    dropped_named: List[str] = []
    majority = int(np.bincount(per_record).argmax())
    for i, label in enumerate(labels):
        if label.strip().lower() in exclude_lower or "annotation" in label.lower():
            dropped_named.append(label)
        elif per_record[i] != majority:
            dropped_rate.append(f"{label} ({per_record[i] / record_seconds:g} Hz)")
        else:
            keep.append(i)

    if dropped_rate:
        warnings.warn(
            f"{path}: dropped signals whose sample rate differs from the majority "
            f"({majority / record_seconds:g} Hz): {dropped_rate}"
        )
    if not keep:
        raise ValueError(f"{path}: no signal survived selection (labels were {labels})")

    data = np.empty((len(keep), n_records * majority), dtype=np.float64)
    for row, i in enumerate(keep):
        raw = block[:, offsets[i]: offsets[i + 1]].reshape(-1).astype(np.float64)
        span_dig = dig_max[i] - dig_min[i]
        span_phys = phys_max[i] - phys_min[i]
        if span_dig == 0:
            raise ValueError(f"{path}: signal '{labels[i]}' has digital min == max")
        physical = (raw - dig_min[i]) * (span_phys / span_dig) + phys_min[i]
        scale = _TO_UV.get(units[i].strip().lower())
        if scale is None:
            warnings.warn(
                f"{path}: signal '{labels[i]}' declares unit {units[i]!r}, which is not a known "
                f"voltage; treating it as microvolts"
            )
            scale = 1.0
        data[row] = physical * scale

    return EEGRecording(
        data=data,
        sfreq=majority / record_seconds,
        ch_names=[labels[i] for i in keep],
        subject=subject or Path(path).stem,
        meta={"source_path": str(path), "source_format": "edf", **(meta or {})},
        history=[f"read_edf({path.name})"],
    )


def write_edf(rec: EEGRecording, path: Union[str, Path], record_seconds: float = 1.0) -> None:
    """Write a recording to EDF in microvolts.

    Digital range is fixed at the EDF-conventional ``[-32768, 32767]`` and the
    physical range is taken per channel from the data with a 10 % margin, so a
    round trip is limited only by 16-bit quantisation. Channels whose amplitude
    is identically zero get a nominal +-1 uV range, since a zero-width physical
    range is unrepresentable.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    per_record = int(round(rec.sfreq * record_seconds))
    if per_record <= 0:
        raise ValueError(f"record_seconds={record_seconds} gives {per_record} samples per record")
    n_records = rec.n_samples // per_record
    if n_records == 0:
        raise ValueError(
            f"recording is {rec.duration:.3f} s, shorter than one {record_seconds} s record"
        )
    usable = n_records * per_record
    if usable != rec.n_samples:
        warnings.warn(
            f"{path.name}: EDF stores whole records only; dropping the trailing "
            f"{rec.n_samples - usable} samples ({(rec.n_samples - usable) / rec.sfreq:.3f} s)"
        )
    data = rec.data[:, :usable].astype(np.float64)

    amp = np.max(np.abs(data), axis=1)
    amp = np.where(amp > 0, amp * 1.1, 1.0)
    dig_min, dig_max = -32768, 32767

    def pad(text: str, width: int) -> bytes:
        out = str(text)[:width]
        return out.ljust(width).encode("ascii", errors="replace")

    ns = rec.n_channels
    header = b"".join([
        pad("0", 8), pad(rec.subject or "X", 80), pad("Startdate X", 80),
        pad("01.01.85", 8), pad("00.00.00", 8),
        pad(256 * (ns + 1), 8), pad("EDF", 44),
        pad(n_records, 8), pad(f"{record_seconds:g}", 8), pad(ns, 4),
    ])
    signals = b"".join([
        b"".join(pad(c, 16) for c in rec.ch_names),
        b"".join(pad("AgAgCl electrode", 80) for _ in range(ns)),
        b"".join(pad("uV", 8) for _ in range(ns)),
        b"".join(pad(f"{-a:.6g}"[:8], 8) for a in amp),
        b"".join(pad(f"{a:.6g}"[:8], 8) for a in amp),
        b"".join(pad(dig_min, 8) for _ in range(ns)),
        b"".join(pad(dig_max, 8) for _ in range(ns)),
        b"".join(pad("", 80) for _ in range(ns)),
        b"".join(pad(per_record, 8) for _ in range(ns)),
        b"".join(pad("", 32) for _ in range(ns)),
    ])

    # Physical -> digital is the exact inverse of the read-side affine, so the
    # only loss in a round trip is the rounding on this line.
    scale = (dig_max - dig_min) / (2.0 * amp)
    digital = np.rint((data + amp[:, None]) * scale[:, None] + dig_min)
    digital = np.clip(digital, dig_min, dig_max).astype("<i2")

    # EDF interleaves by record, then by signal: record 0 signal 0, record 0
    # signal 1, ... So reshape to (n_channels, n_records, per_record) and swap.
    blocks = digital.reshape(ns, n_records, per_record).transpose(1, 0, 2)

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(signals)
        fh.write(blocks.tobytes())
