"""Electrode positions and spherical-spline interpolation.

Positions are **constructed, not tabulated**. The 10-10 system is a geometric
rule (Oostenveld & Praamstra 2001), so generating it is both shorter and less
error-prone than typing ~85 coordinate triples: every label's position follows
from two numbers, its row and its lateral index, and a mistyped digit becomes
impossible rather than merely unlikely.

Coordinate convention, stated once and used everywhere: a unit sphere in RAS
orientation --- ``+x`` right, ``+y`` anterior (nose), ``+z`` superior (vertex).
So nasion is ``(0, 1, 0)``, inion ``(0, -1, 0)``, left pre-auricular
``(-1, 0, 0)``, and ``Cz`` is ``(0, 0, 1)``.

The construction: the sagittal midline from nasion over the vertex to inion is a
half great-circle, divided into 10 % steps --- Fpz at 10 %, AFz at 20 %, ... Oz
at 90 %. The horizontal "equator" through nasion, the pre-auricular points and
inion is divided the same way. For a given row at fraction ``f``, its midline
point and its two equator points all share the same ``y``, so the row is a
*small* circle of radius ``sin(f * pi)``; the eleven lateral positions
(``9, 7, 5, 3, 1, z, 2, 4, 6, 8, 10``) sit at 18-degree steps along it.

Nothing here assumes a channel count. Labels absent from the 10-10 set are
supported through :func:`read_positions`, which reads a user-supplied
``label,x,y,z`` or ``label,theta,phi`` file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# --------------------------------------------------------------- 10-10 layout

# Row name -> (fraction along the nasion->inion midline, the eleven lateral
# labels at -90, -72, -54, -36, -18, 0, +18, +36, +54, +72, +90 degrees).
# ``None`` marks a grid position the 10-10 standard does not name.
_ROWS: Dict[str, Tuple[float, Sequence[Optional[str]]]] = {
    "Fp": (0.10, (None, None, None, None, "Fp1", "Fpz", "Fp2", None, None, None, None)),
    "AF": (0.20, ("AF9", "AF7", "AF5", "AF3", "AF1", "AFz",
                  "AF2", "AF4", "AF6", "AF8", "AF10")),
    "F": (0.30, ("F9", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "F10")),
    "FC": (0.40, ("FT9", "FT7", "FC5", "FC3", "FC1", "FCz",
                  "FC2", "FC4", "FC6", "FT8", "FT10")),
    "C": (0.50, ("T9", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T10")),
    "CP": (0.60, ("TP9", "TP7", "CP5", "CP3", "CP1", "CPz",
                  "CP2", "CP4", "CP6", "TP8", "TP10")),
    "P": (0.70, ("P9", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "P10")),
    "PO": (0.80, ("PO9", "PO7", "PO5", "PO3", "PO1", "POz",
                  "PO2", "PO4", "PO6", "PO8", "PO10")),
    "O": (0.90, (None, None, None, None, "O1", "Oz", "O2", None, None, None, None)),
}

# Superseded 10-20 names and the reference electrodes, mapped onto 10-10
# positions. Kept as aliases rather than duplicate rows so that a file using the
# old names and one using the new names resolve to the same geometry.
_ALIASES: Dict[str, str] = {
    "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
    "A1": "T9", "A2": "T10",      # earlobes sit next to the T9/T10 positions
    "M1": "TP9", "M2": "TP10",    # mastoids
}


def _build_standard() -> Dict[str, np.ndarray]:
    """Generate the 10-10 positions from the construction rule described above."""
    pos: Dict[str, np.ndarray] = {}
    for frac, labels in _ROWS.values():
        b = frac * np.pi                      # angle along the midline from nasion
        y = np.cos(b)                         # the whole row shares this y
        r = np.sin(b)                         # small-circle radius
        for i, label in enumerate(labels):
            if label is None:
                continue
            c = np.deg2rad((i - 5) * 18.0)    # -90 deg (left) .. +90 deg (right)
            pos[label] = np.array([r * np.sin(c), y, r * np.cos(c)], dtype=np.float64)
    return pos


_STANDARD: Dict[str, np.ndarray] = _build_standard()
_LOOKUP: Dict[str, str] = {k.lower(): k for k in _STANDARD}
_LOOKUP.update({k.lower(): v for k, v in _ALIASES.items()})


def standard_labels() -> List[str]:
    """Every label the built-in 10-10 table knows, aliases included."""
    return sorted(_STANDARD) + sorted(_ALIASES)


def lookup(label: str) -> Optional[np.ndarray]:
    """Unit-sphere position for ``label``, case-insensitively, or ``None``.

    Alias resolution happens here, so ``lookup("T3")`` and ``lookup("t7")``
    return the same coordinates.
    """
    canonical = _LOOKUP.get(str(label).strip().lower())
    if canonical is None:
        return None
    return _STANDARD[_ALIASES.get(canonical, canonical)].copy()


# -------------------------------------------------------------------- montage


@dataclass
class Montage:
    """Electrode positions for a specific set of channels.

    Parameters
    ----------
    positions : dict
        Maps channel label to a unit-sphere ``(3,)`` position. Only channels
        with a known position appear; a caller asking for geometry it does not
        have gets a :class:`KeyError` naming the label rather than a plausible
        wrong answer.
    """

    positions: Dict[str, np.ndarray]

    def __post_init__(self) -> None:
        clean: Dict[str, np.ndarray] = {}
        for label, xyz in self.positions.items():
            arr = np.asarray(xyz, dtype=np.float64).ravel()
            if arr.size != 3:
                raise ValueError(f"position for '{label}' must have 3 components, got {arr.size}")
            norm = np.linalg.norm(arr)
            if norm < 1e-9:
                raise ValueError(f"position for '{label}' is the origin, which is not on the head")
            clean[label] = arr / norm      # project onto the unit sphere
        self.positions = clean

    def __contains__(self, label: str) -> bool:
        return label in self.positions

    def has_all(self, ch_names: Sequence[str]) -> bool:
        return all(ch in self.positions for ch in ch_names)

    def missing(self, ch_names: Sequence[str]) -> List[str]:
        """Labels in ``ch_names`` this montage cannot place."""
        return [ch for ch in ch_names if ch not in self.positions]

    def coords(self, ch_names: Sequence[str]) -> np.ndarray:
        """``(len(ch_names), 3)`` array, raising on the first unplaceable label."""
        missing = self.missing(ch_names)
        if missing:
            raise KeyError(
                f"no electrode position for {missing}; supply one with "
                f"set_montage(positions='my_cap.csv') or rename the channels"
            )
        return np.vstack([self.positions[ch] for ch in ch_names])

    def neighbours(self, ch_names: Sequence[str], k: int = 4) -> Dict[str, List[str]]:
        """The ``k`` geodesically nearest other channels for each of ``ch_names``."""
        xyz = self.coords(ch_names)
        # Great-circle distance is monotonic in the dot product, so ordering by
        # -dot is the same ordering as by angle and avoids the arccos.
        sim = xyz @ xyz.T
        np.fill_diagonal(sim, -np.inf)
        out: Dict[str, List[str]] = {}
        for i, ch in enumerate(ch_names):
            order = np.argsort(-sim[i])[:k]
            out[ch] = [ch_names[j] for j in order]
        return out

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Montage(n_positions={len(self.positions)})"


def standard_montage(ch_names: Sequence[str], strict: bool = False) -> Montage:
    """Montage for ``ch_names`` drawn from the built-in 10-10 table.

    Unknown labels are simply absent from the result (``strict=False``), so a
    recording with a few non-EEG channels still gets a usable montage for the
    rest. With ``strict=True`` an unknown label is an error instead.
    """
    positions: Dict[str, np.ndarray] = {}
    unknown: List[str] = []
    for ch in ch_names:
        xyz = lookup(ch)
        if xyz is None:
            unknown.append(ch)
        else:
            positions[ch] = xyz
    if strict and unknown:
        raise KeyError(f"labels not in the built-in 10-10 table: {unknown}")
    return Montage(positions)


def read_positions(path: Union[str, Path]) -> Montage:
    """Read a custom electrode file: ``label,x,y,z`` or ``label,theta,phi``.

    ``theta`` is the polar angle from the vertex and ``phi`` the azimuth from
    the right ear towards the nose, both in degrees --- the same convention the
    module docstring describes. Any cap the built-in table does not cover is
    supported this way, with no code change.
    """
    table = pd.read_csv(path)
    cols = {c.lower(): c for c in table.columns}
    if "label" not in cols:
        raise ValueError(f"{path}: needs a 'label' column, found {list(table.columns)}")
    labels = table[cols["label"]].astype(str).str.strip()

    if {"x", "y", "z"} <= set(cols):
        xyz = table[[cols["x"], cols["y"], cols["z"]]].to_numpy(dtype=np.float64)
    elif {"theta", "phi"} <= set(cols):
        theta = np.deg2rad(table[cols["theta"]].to_numpy(dtype=np.float64))
        phi = np.deg2rad(table[cols["phi"]].to_numpy(dtype=np.float64))
        xyz = np.column_stack([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ])
    else:
        raise ValueError(
            f"{path}: needs either x,y,z or theta,phi columns, found {list(table.columns)}"
        )
    return Montage({label: row for label, row in zip(labels, xyz)})


# ------------------------------------------------- Perrin 1989 spherical spline


def _legendre_sum(cos_gamma: np.ndarray, order: int = 4, n_terms: int = 50) -> np.ndarray:
    """The Perrin ``g`` function: ``1/4pi * sum (2n+1)/(n^m (n+1)^m) P_n(x)``.

    ``order`` is Perrin's ``m`` (4 is the standard choice for potentials) and
    ``n_terms`` truncates the series --- 50 terms is well past the point where
    the ``n^-8`` weighting makes further terms invisible in float64.
    """
    x = np.clip(np.asarray(cos_gamma, dtype=np.float64), -1.0, 1.0)
    p_prev = np.ones_like(x)            # P_0
    p_curr = x.copy()                   # P_1
    total = np.zeros_like(x)
    for n in range(1, n_terms + 1):
        weight = (2.0 * n + 1.0) / ((n ** order) * ((n + 1) ** order))
        total += weight * p_curr
        # Bonnet recursion for the next degree.
        p_next = ((2 * n + 1) * x * p_curr - n * p_prev) / (n + 1)
        p_prev, p_curr = p_curr, p_next
    return total / (4.0 * np.pi)


def spline_weights(
    good_xyz: np.ndarray,
    target_xyz: np.ndarray,
    order: int = 4,
    reg: float = 1e-5,
) -> np.ndarray:
    """Interpolation matrix mapping good-channel values to target positions.

    Perrin et al. (1989) spherical splines. Solves the augmented system

    ``[G  1; 1^T  0] [C; c0] = [V; 0]``

    once for the good electrodes, then evaluates ``c0 + sum_i C_i g(cos gamma)``
    at each target. Returning the *matrix* rather than interpolated values keeps
    the expensive solve out of per-channel loops --- RANSAC calls this hundreds
    of times.

    ``reg`` is a Tikhonov term on the diagonal of ``G``. Without it, two nearly
    coincident electrodes make the system singular; with it, the interpolation
    is very slightly smoothed, which is the right trade for real caps.
    """
    good_xyz = np.atleast_2d(np.asarray(good_xyz, dtype=np.float64))
    target_xyz = np.atleast_2d(np.asarray(target_xyz, dtype=np.float64))
    n = good_xyz.shape[0]
    if n < 3:
        raise ValueError(f"spherical-spline interpolation needs at least 3 good channels, got {n}")

    g_gg = _legendre_sum(good_xyz @ good_xyz.T, order=order)
    g_tg = _legendre_sum(target_xyz @ good_xyz.T, order=order)
    g_gg = g_gg + reg * np.eye(n)

    # Augmented system: the trailing row/column enforce sum(C) = 0 and solve for
    # the constant term c0 that Perrin's formulation carries alongside it.
    aug = np.zeros((n + 1, n + 1), dtype=np.float64)
    aug[:n, :n] = g_gg
    aug[:n, n] = 1.0
    aug[n, :n] = 1.0
    inv = np.linalg.pinv(aug)

    # V enters as [V; 0], so only the first n columns of the inverse matter.
    coef = inv[:, :n]                      # (n+1, n): rows are [C ...; c0]
    return g_tg @ coef[:n, :] + coef[n, :]  # (n_targets, n_good)


def interpolate(
    values: np.ndarray,
    good_xyz: np.ndarray,
    target_xyz: np.ndarray,
    order: int = 4,
    reg: float = 1e-5,
) -> np.ndarray:
    """Interpolate ``values`` (``n_good`` x ``n_samples``) onto ``target_xyz``."""
    weights = spline_weights(good_xyz, target_xyz, order=order, reg=reg)
    return weights @ np.atleast_2d(values)
