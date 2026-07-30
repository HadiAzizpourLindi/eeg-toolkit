"""Native ``.npz`` round-trip for both containers.

This is the format the cohort runner caches per-subject results in, so it has to
preserve everything a resumed run would otherwise recompute: channel names,
bads, provenance, per-epoch metadata, and the contents of ``meta``. Anything in
``meta`` that is not JSON-serialisable (an ICA solution, say) is stored as its
own array rather than being silently dropped.
"""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from ..data import EEGEpochs, EEGRecording
from ..montage import Montage

_ARRAY_PREFIX = "meta__"


def _split_meta(meta: Dict[str, Any]) -> tuple:
    """Separate ``meta`` into a JSON part and an array part."""
    plain: Dict[str, Any] = {}
    arrays: Dict[str, np.ndarray] = {}
    for key, value in meta.items():
        if isinstance(value, np.ndarray):
            arrays[_ARRAY_PREFIX + key] = value
        elif isinstance(value, pd.DataFrame):
            plain[key] = {"__frame__": value.to_dict(orient="list")}
        else:
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                continue
            plain[key] = value
    return plain, arrays


def _rebuild_meta(plain: Dict[str, Any], stored: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for key, value in plain.items():
        if isinstance(value, dict) and "__frame__" in value:
            meta[key] = pd.DataFrame(value["__frame__"])
        else:
            meta[key] = value
    for key in stored.files:
        if key.startswith(_ARRAY_PREFIX):
            meta[key[len(_ARRAY_PREFIX):]] = stored[key]
    return meta


def _montage_arrays(montage: Union[Montage, None]) -> Dict[str, np.ndarray]:
    if montage is None:
        return {}
    labels = list(montage.positions)
    return {
        "montage_labels": np.array(labels, dtype=object),
        "montage_xyz": np.vstack([montage.positions[c] for c in labels]) if labels else
        np.zeros((0, 3)),
    }


def _rebuild_montage(stored: Any) -> Union[Montage, None]:
    if "montage_labels" not in stored.files:
        return None
    labels = [str(c) for c in stored["montage_labels"]]
    xyz = stored["montage_xyz"]
    if not labels:
        return None
    return Montage({c: xyz[i] for i, c in enumerate(labels)})


def write(obj: Union[EEGRecording, EEGEpochs], path: Union[str, Path]) -> None:
    """Write either container to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain, arrays = _split_meta(obj.meta)
    payload: Dict[str, Any] = {
        "data": obj.data,
        "sfreq": np.float64(obj.sfreq),
        "ch_names": np.array(obj.ch_names, dtype=object),
        "bads": np.array(obj.bads, dtype=object),
        "subject": np.array(obj.subject, dtype=object),
        "history": np.array(obj.history, dtype=object),
        "meta_json": np.array(json.dumps(plain), dtype=object),
        "kind": np.array("epochs" if isinstance(obj, EEGEpochs) else "recording", dtype=object),
        **arrays,
        **_montage_arrays(obj.montage),
    }
    if isinstance(obj, EEGEpochs):
        payload["metadata_json"] = np.array(
            obj.metadata.to_json(orient="split"), dtype=object
        )
    np.savez_compressed(path, **payload)


def read(path: Union[str, Path]) -> Union[EEGRecording, EEGEpochs]:
    """Read whichever container was written to ``path``."""
    path = Path(path)
    with np.load(path, allow_pickle=True) as stored:
        kind = str(stored["kind"])
        common = dict(
            data=stored["data"],
            sfreq=float(stored["sfreq"]),
            ch_names=[str(c) for c in stored["ch_names"]],
            subject=str(stored["subject"]),
            bads=[str(c) for c in stored["bads"]],
            montage=_rebuild_montage(stored),
            meta=_rebuild_meta(json.loads(str(stored["meta_json"])), stored),
            history=[str(h) for h in stored["history"]],
        )
        if kind == "epochs":
            # StringIO, not the bare string: pandas >= 2.1 treats a str argument
            # as a path and a long JSON blob then fails as "file name too long".
            metadata = pd.read_json(StringIO(str(stored["metadata_json"])), orient="split")
            return EEGEpochs(metadata=metadata, **common)
        return EEGRecording(**common)


def read_recording(path: Union[str, Path], subject: str = "") -> EEGRecording:
    """Read and require a continuous recording (the pipeline's entry point)."""
    obj = read(path)
    if not isinstance(obj, EEGRecording):
        raise TypeError(f"{path} holds epoched data, but a continuous recording was expected")
    if subject:
        obj.subject = subject
    return obj


def read_epochs(path: Union[str, Path]) -> EEGEpochs:
    obj = read(path)
    if not isinstance(obj, EEGEpochs):
        raise TypeError(f"{path} holds continuous data, but epochs were expected")
    return obj
