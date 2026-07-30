"""Synthetic EEG with recorded ground truth.

This is the analogue of a seismic forward model: declare a head, generate what
it would produce, and keep the parameters so a test can assert that processing
recovered them. Without it, every claim this library makes about detecting a
bad channel or removing a blink would be untestable.

**The generator holds no magic constants.** Every number below comes from the
config, and the rules it implements are these, in order:

1. **Background** --- ``n_sources`` pink (``1/f^beta``) sources at random
   positions on the head, each projected through a Gaussian topography, plus
   independent per-channel sensor noise. The projection is what makes channels
   correlated the way real EEG is, rather than independent noise traces.
2. **Oscillations** --- per band, narrowband-filtered noise gated by a slow
   random envelope with a stated duty cycle, projected through a topography and
   scaled so the strongest channel reaches ``amplitude_uv``.
3. **Group effect** --- a per-group multiplier on named oscillations, so a
   *known* between-group difference exists for an analysis to find.
4. **EOG blinks** --- unipolar pulses at a stated rate, frontal topography.
5. **EMG bursts** --- high-frequency noise bursts, temporal topography.
6. **Line noise** --- a sinusoid at a per-subject frequency plus harmonics. The
   frequency is drawn per subject on purpose, so a cohort can mix 50 and 60 Hz
   sites and detection has something real to find.
7. **Bad channels** --- named channels forced flat or scaled hot.
8. **Drift** --- a slow multiplicative envelope.

Amplitudes are microvolts throughout. Every generated subject carries its truth
in ``rec.meta["truth"]``, and :func:`generate_cohort` writes it beside the data
as ``truth.csv`` plus one ``<subject>.truth.json`` each.

Reproducibility: the per-subject seed is derived from the cohort seed and the
subject *index*, so subject 7 is identical whether you generate 10 subjects or
1000.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from scipy.integrate import trapezoid
from scipy.signal import butter, sosfiltfilt, welch

from .data import EEGRecording
from .montage import Montage, lookup, standard_montage

# --------------------------------------------------------------- topographies


def _topography(
    ch_names: Sequence[str],
    montage: Montage,
    spec: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Per-channel projection weights in ``[0, 1]``.

    Two forms, both declared in the config:

    ``{"center": "Oz", "sigma": 0.6}``
        Gaussian in great-circle angle around one electrode. This is the
        physically sensible one --- a cortical source falls off smoothly.
    ``{"channels": ["Fp1", "Fp2"], "elsewhere": 0.1}``
        Explicit weights, for when a test needs an exactly-known support.

    ``None`` means uniform, which is what line noise looks like.
    """
    n = len(ch_names)
    if not spec:
        return np.ones(n, dtype=np.float64)

    if "channels" in spec:
        named = {str(c) for c in spec["channels"]}
        inside = float(spec.get("weight", 1.0))
        outside = float(spec.get("elsewhere", 0.0))
        return np.array([inside if c in named else outside for c in ch_names])

    center = str(spec["center"])
    sigma = float(spec.get("sigma", 0.6))
    # The centre is a *location*, not necessarily a recorded channel: a source
    # under Oz projects onto O1 and O2 whether or not Oz itself was recorded.
    # So fall back to the standard table before giving up.
    c_xyz = montage.positions.get(center)
    if c_xyz is None:
        c_xyz = lookup(center)
    if c_xyz is None:
        raise KeyError(
            f"topography centre '{center}' has no electrode position, in this montage or the "
            f"built-in 10-10 table; use a standard label or add it via a custom position file"
        )
    weights = np.empty(n, dtype=np.float64)
    for i, ch in enumerate(ch_names):
        xyz = montage.positions.get(ch)
        if xyz is None:
            weights[i] = 0.0
            continue
        angle = float(np.arccos(np.clip(np.dot(xyz, c_xyz), -1.0, 1.0)))
        weights[i] = np.exp(-(angle ** 2) / (2.0 * sigma ** 2))
    return weights


# ------------------------------------------------------------------- sources


def _pink(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance ``1/f^beta`` noise of length ``n``."""
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0)
    freqs[0] = freqs[1] if len(freqs) > 1 else 1.0
    spectrum /= freqs ** (beta / 2.0)
    out = np.fft.irfft(spectrum, n=n)
    std = out.std()
    return out / std if std > 0 else out


def _bandlimited(
    n: int, sfreq: float, fmin: float, fmax: float, rng: np.random.Generator
) -> np.ndarray:
    """Unit-variance noise confined to ``[fmin, fmax]``."""
    nyq = 0.5 * sfreq
    lo, hi = max(fmin, 0.05) / nyq, min(fmax, nyq * 0.99) / nyq
    if not 0 < lo < hi < 1:
        raise ValueError(f"band {fmin}-{fmax} Hz is not representable at sfreq={sfreq}")
    sos = butter(4, [lo, hi], btype="band", output="sos")
    out = sosfiltfilt(sos, rng.standard_normal(n))
    std = out.std()
    return out / std if std > 0 else out


def _burst_envelope(
    n: int, sfreq: float, duty: float, rng: np.random.Generator, rate_hz: float = 0.3
) -> np.ndarray:
    """Smooth envelope in ``[0, 1]`` that is 'on' roughly ``duty`` of the time.

    Real alpha comes in bursts, not as a continuous tone, and a detector that
    only ever sees a steady sinusoid is not being tested on anything realistic.
    """
    if duty >= 1.0:
        return np.ones(n, dtype=np.float64)
    nyq = 0.5 * sfreq
    sos = butter(2, min(rate_hz, nyq * 0.5) / nyq, btype="low", output="sos")
    slow = sosfiltfilt(sos, rng.standard_normal(n))
    threshold = np.quantile(slow, 1.0 - max(duty, 1e-3))
    mask = 1.0 / (1.0 + np.exp(-(slow - threshold) * 8.0 / (slow.std() + 1e-12)))
    return mask


def _blink_waveform(width_s: float, sfreq: float) -> np.ndarray:
    """One blink: a fast rise and a slower decay, the usual EOG shape."""
    n = max(int(round(width_s * sfreq)), 3)
    t = np.linspace(0.0, 1.0, n)
    shape = (t ** 2) * np.exp(-4.0 * t)
    peak = shape.max()
    return shape / peak if peak > 0 else shape


def _poisson_onsets(
    duration: float, rate_per_min: float, rng: np.random.Generator, guard: float = 0.0
) -> List[float]:
    """Event onset times, spaced by exponential waiting times."""
    if rate_per_min <= 0:
        return []
    onsets: List[float] = []
    t = rng.exponential(60.0 / rate_per_min)
    while t < duration - guard:
        onsets.append(float(t))
        t += rng.exponential(60.0 / rate_per_min)
    return onsets


# -------------------------------------------------------------- model dataclasses


@dataclass
class Oscillation:
    """One rhythmic component."""

    name: str
    fmin: float
    fmax: float
    amplitude_uv: float
    topography: Optional[Dict[str, Any]] = None
    duty: float = 1.0


@dataclass
class BlinkRule:
    rate_per_min: float = 12.0
    amplitude_uv: float = 120.0
    width_s: float = 0.4
    topography: Dict[str, Any] = field(default_factory=lambda: {"center": "Fpz", "sigma": 0.45})


@dataclass
class EmgRule:
    rate_per_min: float = 4.0
    duration_s: float = 0.6
    amplitude_uv: float = 30.0
    fmin: float = 20.0
    fmax: float = 90.0
    topography: Dict[str, Any] = field(default_factory=lambda: {"center": "T7", "sigma": 0.35})


@dataclass
class LineRule:
    """Mains interference.

    ``freq`` may be a single number or a list of candidates; with a list, each
    subject draws one, which is exactly the cohort-mixing case the detector has
    to handle.
    """

    freq: Union[float, Sequence[float]] = 50.0
    amplitude_uv: float = 8.0
    harmonics: int = 1


@dataclass
class DriftRule:
    period_s: float = 60.0
    depth: float = 0.15


@dataclass
class BadChannelRule:
    """Channels deliberately broken, named so a test can assert exactly these."""

    flat: List[str] = field(default_factory=list)
    hot: Dict[str, float] = field(default_factory=dict)
    flat_residual_uv: float = 0.1


@dataclass
class Group:
    """A subject group and how it differs from the others."""

    name: str
    label: int = 0
    n: int = 0
    effects: Dict[str, float] = field(default_factory=dict)  # oscillation name -> multiplier


@dataclass
class HeadModel:
    """Everything needed to generate one subject."""

    ch_names: List[str]
    sfreq: float = 256.0
    duration_s: float = 300.0
    background_beta: float = 1.4
    background_uv: float = 18.0
    background_sources: int = 12
    sensor_noise_uv: float = 2.0
    oscillations: List[Oscillation] = field(default_factory=list)
    blinks: Optional[BlinkRule] = None
    emg: Optional[EmgRule] = None
    line: Optional[LineRule] = None
    drift: Optional[DriftRule] = None
    bad_channels: BadChannelRule = field(default_factory=BadChannelRule)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "HeadModel":
        cfg = dict(cfg)
        oscillations = [Oscillation(**o) for o in cfg.pop("oscillations", [])]
        blinks = cfg.pop("blinks", None)
        emg = cfg.pop("emg", None)
        line = cfg.pop("line", None)
        drift = cfg.pop("drift", None)
        bad = cfg.pop("bad_channels", None)
        return cls(
            oscillations=oscillations,
            blinks=BlinkRule(**blinks) if blinks else None,
            emg=EmgRule(**emg) if emg else None,
            line=LineRule(**line) if line else None,
            drift=DriftRule(**drift) if drift else None,
            bad_channels=BadChannelRule(**bad) if bad else BadChannelRule(),
            **cfg,
        )


@dataclass
class Cohort:
    """How many subjects to make, and of what kind."""

    n_subjects: int = 1
    seed: int = 0
    groups: List[Group] = field(default_factory=list)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "Cohort":
        cfg = dict(cfg)
        groups = [Group(**g) for g in cfg.pop("groups", [])]
        return cls(groups=groups, **cfg)

    def assign(self, n_subjects: Optional[int] = None) -> List[Group]:
        """One :class:`Group` per subject, honouring each group's ``n``.

        Groups with an explicit ``n`` are filled first; whatever remains is
        spread round-robin over the groups. With no groups at all, every
        subject gets an unnamed control group --- a cohort does not *have* to
        have a design.
        """
        total = int(n_subjects if n_subjects is not None else self.n_subjects)
        if total <= 0:
            raise ValueError(f"n_subjects must be positive, got {total}")
        if not self.groups:
            return [Group(name="all", label=0)] * total

        out: List[Group] = []
        for group in self.groups:
            out.extend([group] * int(group.n))
        if len(out) > total:
            return out[:total]
        i = 0
        while len(out) < total:
            out.append(self.groups[i % len(self.groups)])
            i += 1
        return out


def load_model(path: Union[str, Path]) -> Tuple[HeadModel, Cohort]:
    """Read a model config: a ``model:`` block and an optional ``cohort:`` block."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "model" not in cfg:
        raise ValueError(f"{path}: needs a top-level 'model:' block")
    model = HeadModel.from_dict(cfg["model"])
    cohort = Cohort.from_dict(cfg.get("cohort", {}) or {})
    return model, cohort


# ---------------------------------------------------------------- generate


def subject_seed(cohort_seed: int, index: int) -> np.random.Generator:
    """Deterministic per-subject generator, independent of the cohort size."""
    return np.random.default_rng([int(cohort_seed), int(index)])


def _band_powers(
    data: np.ndarray, sfreq: float, oscillations: Sequence[Oscillation]
) -> Dict[str, List[float]]:
    """Per-channel power in each declared band, measured on the given signal."""
    if not oscillations:
        return {}
    nperseg = int(min(data.shape[1], max(256, sfreq * 4)))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=1)
    out: Dict[str, List[float]] = {}
    for osc in oscillations:
        sel = (freqs >= osc.fmin) & (freqs <= osc.fmax)
        out[osc.name] = trapezoid(psd[:, sel], freqs[sel], axis=1).round(6).tolist()
    return out


def generate(
    model: HeadModel,
    subject: str = "s00",
    seed: int = 0,
    group: Optional[Group] = None,
    montage: Optional[Montage] = None,
) -> EEGRecording:
    """Generate one subject. Ground truth lands in ``rec.meta["truth"]``."""
    rng = np.random.default_rng(seed) if np.isscalar(seed) else seed
    ch_names = list(model.ch_names)
    n_ch = len(ch_names)
    n = int(round(model.duration_s * model.sfreq))
    if n < 2:
        raise ValueError(f"duration_s={model.duration_s} at sfreq={model.sfreq} gives {n} samples")
    montage = montage or standard_montage(ch_names)
    group = group or Group(name="all", label=0)

    truth: Dict[str, Any] = {
        "subject": subject, "group": group.name, "label": int(group.label),
        "sfreq": float(model.sfreq), "duration_s": float(model.duration_s),
        "ch_names": ch_names,
    }

    # --------------------------------------------------------- 1. background
    data = np.zeros((n_ch, n), dtype=np.float64)
    placeable = [c for c in ch_names if c in montage]
    for _ in range(int(model.background_sources)):
        if placeable:
            centre = str(rng.choice(placeable))
            weights = _topography(ch_names, montage, {"center": centre, "sigma": 0.8})
        else:
            weights = rng.random(n_ch)
        data += np.outer(weights, _pink(n, model.background_beta, rng))
    scale = np.std(data) or 1.0
    data *= model.background_uv / scale
    data += model.sensor_noise_uv * rng.standard_normal((n_ch, n))

    # ------------------------------------------------------- 2/3. oscillations
    for osc in model.oscillations:
        amplitude = osc.amplitude_uv * float(group.effects.get(osc.name, 1.0))
        if amplitude <= 0:
            continue
        source = _bandlimited(n, model.sfreq, osc.fmin, osc.fmax, rng)
        source = source * _burst_envelope(n, model.sfreq, osc.duty, rng)
        weights = _topography(ch_names, montage, osc.topography)
        peak = weights.max() or 1.0
        rms = source.std() or 1.0
        data += np.outer(weights / peak, source * (amplitude / rms))
    truth["group_effects"] = dict(group.effects)
    truth["band_power_clean"] = _band_powers(data, model.sfreq, model.oscillations)

    # -------------------------------------------------------------- 4. blinks
    if model.blinks is not None:
        rule = model.blinks
        onsets = _poisson_onsets(model.duration_s, rule.rate_per_min, rng, guard=rule.width_s)
        wave = _blink_waveform(rule.width_s, model.sfreq)
        weights = _topography(ch_names, montage, rule.topography)
        train = np.zeros(n, dtype=np.float64)
        for t0 in onsets:
            i0 = int(round(t0 * model.sfreq))
            i1 = min(i0 + wave.size, n)
            train[i0:i1] += wave[: i1 - i0]
        data += np.outer(weights * rule.amplitude_uv, train)
        truth["blink_times"] = [round(t, 4) for t in onsets]
        truth["blink_topography"] = dict(zip(ch_names, weights.round(4).tolist()))
    else:
        truth["blink_times"] = []

    # ----------------------------------------------------------------- 5. EMG
    if model.emg is not None:
        rule = model.emg
        onsets = _poisson_onsets(model.duration_s, rule.rate_per_min, rng, guard=rule.duration_s)
        weights = _topography(ch_names, montage, rule.topography)
        noise = _bandlimited(n, model.sfreq, rule.fmin, rule.fmax, rng)
        gate = np.zeros(n, dtype=np.float64)
        width = int(round(rule.duration_s * model.sfreq))
        for t0 in onsets:
            i0 = int(round(t0 * model.sfreq))
            i1 = min(i0 + width, n)
            gate[i0:i1] = np.hanning(max(i1 - i0, 3))[: i1 - i0]
        data += np.outer(weights * rule.amplitude_uv, noise * gate)
        truth["emg_times"] = [round(t, 4) for t in onsets]
    else:
        truth["emg_times"] = []

    # ---------------------------------------------------------- 6. line noise
    if model.line is not None:
        rule = model.line
        candidates = np.atleast_1d(np.asarray(rule.freq, dtype=float))
        f0 = float(rng.choice(candidates))
        t = np.arange(n) / model.sfreq
        nyq = 0.5 * model.sfreq
        hum = np.zeros(n, dtype=np.float64)
        for k in range(1, int(rule.harmonics) + 1):
            if f0 * k >= nyq:
                break
            phase = rng.random() * 2 * np.pi
            hum += (rule.amplitude_uv / k) * np.sin(2 * np.pi * f0 * k * t + phase)
        # A little per-channel variation, because real hum is not identical
        # everywhere and a detector should not depend on it being so.
        data += np.outer(1.0 + 0.2 * rng.standard_normal(n_ch), hum)
        truth["line_freq"] = f0
        truth["line_amplitude_uv"] = float(rule.amplitude_uv)
    else:
        truth["line_freq"] = None

    # -------------------------------------------------------- 7. bad channels
    rule = model.bad_channels
    for label in rule.flat:
        if label in ch_names:
            i = ch_names.index(label)
            data[i] = rule.flat_residual_uv * rng.standard_normal(n)
    for label, factor in rule.hot.items():
        if label in ch_names:
            data[ch_names.index(label)] *= float(factor)
    truth["bad_flat"] = [c for c in rule.flat if c in ch_names]
    truth["bad_hot"] = {c: float(v) for c, v in rule.hot.items() if c in ch_names}

    # --------------------------------------------------------------- 8. drift
    if model.drift is not None:
        t = np.arange(n) / model.sfreq
        envelope = 1.0 + model.drift.depth * np.sin(2 * np.pi * t / model.drift.period_s)
        data *= envelope

    return EEGRecording(
        data=data,
        sfreq=model.sfreq,
        ch_names=ch_names,
        subject=subject,
        montage=montage,
        meta={"truth": truth, "label": int(group.label), "group": group.name},
        history=[f"synthetic.generate(subject={subject!r}, group={group.name!r})"],
    )


def generate_cohort(
    model: HeadModel,
    cohort: Cohort,
    out_dir: Union[str, Path],
    n_subjects: Optional[int] = None,
    fmt: str = "edf",
    verbose: bool = True,
) -> pd.DataFrame:
    """Generate ``n_subjects`` subjects into ``out_dir`` and return the truth table.

    Writes one data file plus one ``<subject>.truth.json`` per subject, a
    ``truth.csv`` summarising the cohort, and a ``labels.csv`` in the shape the
    cohort runner expects to join.
    """
    from .io import edf, npz

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assignments = cohort.assign(n_subjects)

    rows: List[Dict[str, Any]] = []
    for i, group in enumerate(assignments):
        subject = f"sub-{i + 1:03d}"
        rec = generate(model, subject=subject, seed=subject_seed(cohort.seed, i), group=group)
        path = out_dir / f"{subject}.{'edf' if fmt == 'edf' else 'npz'}"
        if fmt == "edf":
            edf.write_edf(rec, path)
        else:
            npz.write(rec, path)

        truth = rec.meta["truth"]
        (out_dir / f"{subject}.truth.json").write_text(json.dumps(truth, indent=2))
        rows.append({
            "subject": subject,
            "path": path.name,
            "group": group.name,
            "label": int(group.label),
            "line_freq": truth["line_freq"],
            "n_channels": len(rec.ch_names),
            "duration_s": rec.duration,
            "bad_flat": ";".join(truth["bad_flat"]),
            "bad_hot": ";".join(truth["bad_hot"]),
            "n_blinks": len(truth["blink_times"]),
        })
        if verbose:
            print(f"[synth] {i + 1}/{len(assignments)} {subject}: {path.name} "
                  f"({group.name}, line={truth['line_freq']})")

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "truth.csv", index=False)
    table[["subject", "label", "group"]].to_csv(out_dir / "labels.csv", index=False)
    if verbose:
        print(f"[synth] wrote {len(table)} subjects + truth.csv + labels.csv to {out_dir}/")
    return table
