"""Offline augmentation --- deliberately outside the pipeline registry.

This module is not in ``STAGES`` and never will be. As long as augmentation is
a pipeline stage, sooner or later someone runs it before the train/test split,
and then synthetic copies of a training subject's epochs end up in the test set.
The reported accuracy is then partly a measure of how well the model recognises
noise added to data it has already seen. Making augmentation a separate verb
operating on an already-written tensor prevents that structurally rather than by
documentation.

Three transforms, all standard for EEG and all amplitude- or time-domain only:
additive Gaussian noise, amplitude scaling, and a circular time shift. Each
preserves the subject identity, which is recorded in the output manifest so a
subject-wise split still holds afterwards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import pandas as pd


def jitter(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise, scaled to a fraction of the epoch's own SD."""
    return x + rng.standard_normal(x.shape) * (sigma * x.std())


def scale(x: np.ndarray, low: float, high: float, rng: np.random.Generator) -> np.ndarray:
    """Multiply the whole epoch by one random gain --- an impedance-like change."""
    return x * rng.uniform(low, high)


def time_shift(x: np.ndarray, max_frac: float, rng: np.random.Generator) -> np.ndarray:
    """Circular shift along time.

    Circular rather than zero-padded because a resting-state epoch has no
    meaningful onset, so wrapping introduces no artificial edge that a
    convolutional model could latch onto.
    """
    n = x.shape[-1]
    shift = int(rng.integers(-int(max_frac * n), int(max_frac * n) + 1))
    return np.roll(x, shift, axis=-1)


def augment_tensor(
    tensor_path: Union[str, Path],
    manifest_path: Union[str, Path],
    out_dir: Union[str, Path],
    target: Union[str, int] = "balance",
    label_column: str = "label",
    noise_sigma: float = 0.05,
    scale_range: tuple = (0.9, 1.1),
    shift_frac: float = 0.1,
    seed: int = 0,
) -> Path:
    """Augment the minority class of a written tensor.

    ``target="balance"`` brings every class up to the size of the largest;
    an integer targets that count per class. Only *training* data should be
    passed here --- augmenting before a split is exactly what this module's
    separateness is meant to prevent, and the output manifest marks every
    generated row with ``augmented=True`` and its ``source_epoch`` so the
    provenance survives.
    """
    tensor_path, manifest_path, out_dir = Path(tensor_path), Path(manifest_path), Path(out_dir)
    data = np.load(tensor_path)
    manifest = pd.read_csv(manifest_path)
    if len(manifest) != data.shape[0]:
        raise ValueError(
            f"manifest has {len(manifest)} rows but the tensor has {data.shape[0]} epochs"
        )
    if label_column not in manifest.columns:
        raise ValueError(
            f"manifest has no '{label_column}' column; augmentation needs class labels "
            f"(columns: {list(manifest.columns)})"
        )
    if "subject" not in manifest.columns:
        raise ValueError("manifest needs a 'subject' column so augmented rows keep their group")

    counts: Dict[object, int] = manifest[label_column].value_counts().to_dict()
    goal = max(counts.values()) if target == "balance" else int(target)

    rng = np.random.default_rng(seed)
    new_epochs: List[np.ndarray] = []
    new_rows: List[dict] = []

    for label, count in sorted(counts.items(), key=lambda kv: str(kv[0])):
        need = goal - count
        if need <= 0:
            continue
        pool = manifest.index[manifest[label_column] == label].to_numpy()
        picks = rng.choice(pool, size=need, replace=True)
        for k, i in enumerate(picks):
            x = data[i].astype(np.float64)
            x = jitter(x, noise_sigma, rng)
            x = scale(x, scale_range[0], scale_range[1], rng)
            x = time_shift(x, shift_frac, rng)
            new_epochs.append(x.astype(np.float32))
            row = manifest.iloc[i].to_dict()
            row.update({"augmented": True, "source_epoch": int(i),
                        "epoch": f"aug-{label}-{k}"})
            new_rows.append(row)

    manifest = manifest.copy()
    manifest["augmented"] = False
    manifest["source_epoch"] = -1

    if new_epochs:
        out_data = np.concatenate([data, np.stack(new_epochs)], axis=0)
        out_manifest = pd.concat([manifest, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        out_data, out_manifest = data, manifest

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "epochs.npy", out_data)
    out_manifest.to_csv(out_dir / "manifest.csv", index=False)

    before = dict(counts)
    after = out_manifest[label_column].value_counts().to_dict()
    print(f"[augment] {before} -> {after}; wrote {out_data.shape} to {out_dir}/")
    return out_dir
