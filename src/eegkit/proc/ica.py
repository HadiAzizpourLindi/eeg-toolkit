"""Independent component analysis, and honest limits on what it can do here.

Three separate stages, because two of them are free and one is not:

:func:`ica_fit`
    Estimates the unmixing matrix. Changes no sample.
:func:`ica_classify`
    Scores each component against artifact templates. Changes no sample.
:func:`ica_apply`
    Removes components. **This is the destructive one.**

All three are **off by default**, and that is a considered position, not
caution. ICA separates at most as many sources as there are channels. On a
19-channel clinical cap the head is producing far more concurrent generators
than that, so a component is never purely a blink --- it is a blink mixed with
whatever frontal EEG shares its topography. Removing it removes real frontal
delta and theta along with the artifact. On a 64- or 128-channel montage the
same code separates far better.

Rather than encode one opinion, eegkit ships the machinery and warns at runtime
when the channel count is low, so the with-versus-without comparison is a
measurement on your own data (``configs/ica_ablation.yaml``) instead of an
argument.

On automatic component labelling: ICLabel is a convolutional network trained on
thousands of expert-labelled components, and reimplementing it here is not
possible. :func:`ica_classify` is a **screening heuristic** --- thresholded
spectral and topographic features --- validated only against synthetic
injections. For anything reproducible, run once, look at the QC topomaps, and
freeze explicit indices: ``ica_apply(exclude=[3, 7])``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import butter, sosfiltfilt, welch

from ..data import EEGRecording

_EPS = 1e-12


# ------------------------------------------------------------------- FastICA


def _whiten(x: np.ndarray, n_components: int) -> tuple:
    """PCA whitening. Returns the whitening matrix, its inverse, and the mean."""
    mean = x.mean(axis=1, keepdims=True)
    centred = x - mean
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    u = u[:, :n_components]
    s = s[:n_components]
    n_samples = centred.shape[1]
    scale = np.sqrt(n_samples) / np.maximum(s, _EPS)
    whitening = (u * scale).T                      # (k, n_channels)
    dewhitening = u / scale                        # (n_channels, k)
    return whitening, dewhitening, mean


def _fastica(
    x_white: np.ndarray, max_iter: int, tol: float, rng: np.random.Generator
) -> tuple:
    """Symmetric-decorrelation FastICA with the logcosh nonlinearity.

    Hyvarinen's fixed-point iteration. Each row of ``W`` is pushed towards a
    direction of maximal non-Gaussianity --- the working assumption being that a
    mixture of independent sources is more Gaussian than any one of them, so
    un-mixing means maximising non-Gaussianity.

    Symmetric decorrelation (the ``W (W W^T)^-1/2`` step) updates all components
    at once and re-orthogonalises, rather than deflating one at a time, so no
    component inherits the estimation error of the ones before it.

    Returns ``(W, info)``, where ``info`` reports **per-component** stability
    rather than one pass/fail. That distinction matters on real EEG: with a few
    dozen components, the large, genuinely non-Gaussian ones (blinks, EMG,
    mains) lock in within tens of iterations while a tail of near-Gaussian
    pink-noise directions keeps rotating freely inside a degenerate subspace and
    never settles. A single "did not converge" verdict would condemn a solution
    whose useful components are perfectly stable. ``scikit-learn``'s
    implementation, with the same update and the same criterion, reports
    non-convergence on the same data --- this is FastICA's behaviour, not a
    defect in this one.
    """
    k, n = x_white.shape
    w = rng.standard_normal((k, k))
    w = _symmetric_decorrelation(w)
    per_component = np.full(k, np.inf)

    for iteration in range(1, max_iter + 1):
        g = np.tanh(w @ x_white)              # logcosh derivative
        g_prime = 1.0 - g ** 2
        w_new = (g @ x_white.T) / n - np.mean(g_prime, axis=1, keepdims=True) * w
        w_new = _symmetric_decorrelation(w_new)

        # How far each component's direction moved. The absolute value is
        # because a sign flip is not a change of direction.
        per_component = np.abs(np.abs(np.einsum("ij,ij->i", w_new, w)) - 1.0)
        w = w_new
        if per_component.max() < tol:
            return w, {"converged": True, "iterations": iteration,
                       "n_stable": int(k), "n_components": int(k),
                       "max_change": float(per_component.max())}

    stable = int(np.sum(per_component < tol))
    return w, {"converged": False, "iterations": max_iter, "n_stable": stable,
               "n_components": int(k), "max_change": float(per_component.max()),
               "unstable_components": np.nonzero(per_component >= tol)[0].tolist()}


def _symmetric_decorrelation(w: np.ndarray) -> np.ndarray:
    """``W (W W^T)^-1/2`` --- orthogonalise without preferring any component."""
    eigenvalues, eigenvectors = np.linalg.eigh(w @ w.T)
    scale = 1.0 / np.sqrt(np.maximum(eigenvalues, _EPS))
    return (eigenvectors * scale) @ eigenvectors.T @ w


def _estimate_rank(x: np.ndarray, tol: float = 1e-6) -> int:
    """Numerical rank from the singular-value spectrum.

    The tolerance is relative to the largest singular value and is set for
    **float32 storage**, not float64: after a common average reference the null
    direction sits around 1e-8 of the largest singular value rather than the
    1e-16 exact arithmetic would give. A genuine EEG component is never within
    six orders of magnitude of the largest, so 1e-6 separates the two cleanly
    with room to spare. numpy's own default tolerance is far too tight here and
    would report the rank as full, defeating the purpose.
    """
    s = np.linalg.svd(x - x.mean(axis=1, keepdims=True), compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s > s[0] * tol))


def ica_fit(
    rec: EEGRecording,
    n_components: Optional[int] = None,
    highpass_hz: Optional[float] = 1.0,
    max_iter: int = 400,
    tol: float = 1e-5,
    seed: int = 0,
    exclude_bads: bool = True,
    low_density_warn: int = 32,
    check_stability: bool = False,
) -> EEGRecording:
    """Fit an unmixing matrix. **Changes no sample.**

    ``highpass_hz`` fits on a high-passed *copy* while the solution is applied
    to the unfiltered data --- the standard trick. Slow drifts are large,
    strongly non-Gaussian and shared across channels, so they dominate the
    objective and starve the components you actually want; removing them for the
    fit alone converges far better without high-passing the output.

    ``n_components`` defaults to the numerical rank of the data. That default
    matters after a common average reference, which drops the rank by exactly
    one: asking for ``n_channels`` components then forces ICA to manufacture a
    component out of a null direction.

    ``check_stability=True`` refits once more with a different random seed and
    records, per component, its best absolute cosine similarity with the second
    solution. This costs a second fit and is worth it before freezing an
    ``exclude`` list, because it answers the question the convergence flag
    cannot: *would I have got this component again?* On resting EEG the answer
    is a sharp split --- the few components carrying most of the variance
    reproduce at 1.000, while the near-Gaussian tail lands anywhere between 0.3
    and 0.9. A component you intend to remove should be at the top of that
    range.

    The solution goes in ``meta["ica"]``; nothing is removed until
    :func:`ica_apply`.
    """
    if exclude_bads and rec.bads:
        names = [c for c in rec.ch_names if c not in rec.bads]
    else:
        names = list(rec.ch_names)
    if len(names) < 2:
        raise ValueError(f"ICA needs at least 2 good channels, got {len(names)}")
    if len(names) < low_density_warn:
        warnings.warn(
            f"subject {rec.subject!r}: fitting ICA on {len(names)} channels. Below about "
            f"{low_density_warn}, components are mixtures rather than sources: the 'blink' "
            f"component will also carry real frontal EEG, and removing it removes both. "
            f"Compare with and without before trusting the result."
        )

    rows = [rec.index(c) for c in names]
    x = rec.data[rows].astype(np.float64)

    fit_x = x
    if highpass_hz:
        nyq = 0.5 * rec.sfreq
        if 0 < highpass_hz < nyq:
            sos = butter(4, highpass_hz / nyq, btype="high", output="sos")
            fit_x = sosfiltfilt(sos, x, axis=1)

    rank = _estimate_rank(fit_x)
    if n_components is None:
        n_components = rank
    elif n_components > rank:
        warnings.warn(
            f"subject {rec.subject!r}: n_components={n_components} exceeds the data rank "
            f"({rank}). A common average reference drops the rank by exactly 1, so the extra "
            f"component(s) will be fitted to numerical noise. Using {rank}."
        )
        n_components = rank
    n_components = int(min(n_components, len(names)))
    if n_components < 2:
        raise ValueError(f"data rank is {rank}; ICA needs at least 2 components")

    whitening, dewhitening, mean = _whiten(fit_x, n_components)
    w, convergence = _fastica(
        whitening @ (fit_x - mean), max_iter, tol, np.random.default_rng(seed)
    )
    if not convergence["converged"]:
        warnings.warn(
            f"subject {rec.subject!r}: FastICA reached {max_iter} iterations without the "
            f"whole basis settling (largest change {convergence['max_change']:.2e} vs tol "
            f"{tol:g}). This is normal on resting EEG and scikit-learn reports the same on "
            f"the same data: symmetric decorrelation couples every component, so a tail of "
            f"near-Gaussian pink-noise directions keeps the joint criterion above tolerance "
            f"even when the large components are fully settled. It is not a reason to "
            f"distrust the top components -- pass check_stability=True to measure which "
            f"components reproduce across seeds."
        )

    unmixing = w @ whitening                     # (k, n_channels)
    mixing = dewhitening @ w.T                   # (n_channels, k)

    # Order components by the variance they explain in the sensor data, so
    # component 0 is the largest. Without this, FastICA's order is arbitrary and
    # a frozen `exclude` list would not survive a re-run with a different seed.
    sources = unmixing @ (x - x.mean(axis=1, keepdims=True))
    variance = np.array([
        np.var(np.outer(mixing[:, i], sources[i])) for i in range(n_components)
    ])
    order = np.argsort(-variance)

    solution: Dict[str, Any] = {
        "unmixing": unmixing[order],
        "mixing": mixing[:, order],
        "ch_names": names,
        "n_components": int(n_components),
        "rank": int(rank),
        "explained_variance": variance[order] / max(variance.sum(), _EPS),
        "highpass_hz": highpass_hz,
        "seed": int(seed),
        "convergence": convergence,
    }

    if check_stability:
        solution["component_stability"] = _stability(
            solution["mixing"], whitening @ (fit_x - mean), dewhitening, whitening,
            max_iter, tol, seed,
        )

    return rec.with_meta(
        f"ica_fit(n_components={n_components}, rank={rank}, seed={seed})", ica=solution
    )


def _stability(
    mixing: np.ndarray,
    x_white: np.ndarray,
    dewhitening: np.ndarray,
    whitening: np.ndarray,
    max_iter: int,
    tol: float,
    seed: int,
) -> np.ndarray:
    """Per-component agreement with a refit from a different random start.

    Compares mixing columns by absolute cosine similarity --- absolute because
    ICA fixes neither the sign nor the order of its components, so a component
    recovered with the opposite polarity is the same component.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # the refit warns for the same reason
        w2, _ = _fastica(x_white, max_iter, tol, np.random.default_rng(seed + 1_000_003))
    other = dewhitening @ w2.T

    a = mixing / np.maximum(np.linalg.norm(mixing, axis=0, keepdims=True), _EPS)
    b = other / np.maximum(np.linalg.norm(other, axis=0, keepdims=True), _EPS)
    return np.abs(a.T @ b).max(axis=1)


# --------------------------------------------------------------- classification


def get_sources(rec: EEGRecording) -> np.ndarray:
    """Component time courses, ``(n_components, n_samples)``."""
    solution = rec.meta.get("ica")
    if solution is None:
        raise ValueError("no ICA solution in meta['ica']; run the ica_fit stage first")
    rows = [rec.index(c) for c in solution["ch_names"]]
    x = rec.data[rows].astype(np.float64)
    return solution["unmixing"] @ (x - x.mean(axis=1, keepdims=True))


def ica_classify(
    rec: EEGRecording,
    frontal: Sequence[str] = ("Fp1", "Fp2", "Fpz", "F7", "F8", "AF7", "AF8", "Fz"),
    frontal_ratio_min: float = 1.5,
    kurtosis_min: float = 3.0,
    lf_ratio_min: float = 0.5,
    eog_votes_min: int = 3,
    hf_ratio_min: float = 0.5,
    focality_min: float = 0.35,
    slope_max: float = -0.5,
    line_ratio_min_db: float = 6.0,
    neighbourhood_hz: float = 5.0,
    ecg_periodicity_min: float = 0.3,
) -> EEGRecording:
    """Score every component against artifact templates. **Changes no sample.**

    Features, per component, from its mixing column ``m`` and source ``s``:

    ==================== ==========================================================
    ``frontal_ratio``    mean |m| over frontal sites / mean |m| overall
    ``kurtosis``         Fisher kurtosis of ``s`` --- blinks are strongly peaked
    ``lf_ratio``         share of power in 0.5-4 Hz
    ``spectral_slope``   OLS slope of log PSD vs log f over 2-40 Hz
    ``hf_ratio``         share of power above 20 Hz
    ``topo_focality``    max |m| / sum |m| --- how spatially tight the map is
    ``line_ratio_db``    power at the mains frequency vs its neighbourhood
    ``ecg_periodicity``  peak autocorrelation of |s| at 0.6-1.5 s lags
    ==================== ==========================================================

    The EOG rule **votes** rather than requiring every indicator at once: a
    component is called EOG when at least ``eog_votes_min`` of its four
    indicators fire. Requiring all four is brittle for a reason worth knowing
    --- ``frontal_ratio`` is diluted by the montage's own size, because the
    denominator averages over every channel. The same blink scores about 2.5 on
    a 19-channel cap and 1.9 on a 64-channel one, so any fixed conjunction
    threshold is really a threshold on channel count. Voting degrades gracefully
    instead of flipping.

    Every threshold is a parameter, so tuning happens in the config rather than
    in the source.

    This is a screening heuristic and the README says so. It reliably finds a
    gross blink component in synthetic data; on real low-density recordings
    expect it to catch obvious blink, EMG and line components and to miss subtle
    ones. It is a way to look at the right components first, not a classifier
    whose accuracy you can quote.
    """
    solution = rec.meta.get("ica")
    if solution is None:
        raise ValueError("no ICA solution in meta['ica']; run the ica_fit stage first")

    sources = get_sources(rec)
    mixing = solution["mixing"]
    names = solution["ch_names"]
    n_comp = sources.shape[0]

    frontal_idx = [i for i, c in enumerate(names) if c in set(frontal)]
    nperseg = int(min(sources.shape[1], max(256, rec.sfreq * 4)))
    freqs, psd = welch(sources, fs=rec.sfreq, nperseg=nperseg, axis=1)
    total = trapezoid(psd, freqs, axis=1) + _EPS

    # The mains measurement is a fact about the *original* recording, and it
    # outlives the band it was measured in: a chain that low-passes at 40 Hz and
    # resamples to 100 Hz leaves meta["line_freq"] = 50, which is now exactly
    # Nyquist. Testing for a peak there measures the spectrum's edge, not mains,
    # and every component scores highly -- which then labels most of the
    # decomposition "line". So the rule only runs when the frequency and its
    # comparison neighbourhood still fit inside the current band.
    line_freq = None
    measured = rec.meta.get("line_freq")
    if isinstance(measured, dict):
        candidate = measured.get("freq")
        nyquist = 0.5 * rec.sfreq
        lowpass = rec.meta.get("lowpass_hz")
        in_band = (
            candidate is not None
            and candidate + neighbourhood_hz < nyquist
            and (lowpass is None or candidate < lowpass)
        )
        if in_band:
            line_freq = candidate
        elif candidate is not None:
            warnings.warn(
                f"subject {rec.subject!r}: mains was measured at {candidate:g} Hz, but the "
                f"signal now has a Nyquist of {nyquist:g} Hz"
                + (f" and a {lowpass:g} Hz low-pass" if lowpass else "")
                + ". There is no line noise left to find, so the line rule is skipped."
            )

    rows: List[Dict[str, Any]] = []
    for i in range(n_comp):
        m = np.abs(mixing[:, i])
        s = sources[i]
        centred = s - s.mean()
        sigma = centred.std()

        lf = trapezoid(psd[i][(freqs >= 0.5) & (freqs <= 4.0)],
                      freqs[(freqs >= 0.5) & (freqs <= 4.0)]) / total[i]
        hf = trapezoid(psd[i][freqs >= 20.0], freqs[freqs >= 20.0]) / total[i]

        band = (freqs >= 2.0) & (freqs <= 40.0) & (psd[i] > 0)
        if band.sum() >= 3:
            slope = float(np.polyfit(np.log(freqs[band]), np.log(psd[i][band]), 1)[0])
        else:
            slope = 0.0

        line_db = 0.0
        if line_freq:
            peak_sel = np.abs(freqs - line_freq) <= 1.0
            near_sel = (np.abs(freqs - line_freq) <= 5.0) & ~peak_sel
            if peak_sel.any() and near_sel.any():
                peak = float(np.max(psd[i][peak_sel]))
                base = float(np.median(psd[i][near_sel]))
                line_db = 10.0 * np.log10(peak / base) if base > 0 and peak > 0 else 0.0

        # ECG shows up as a regular pulse train: the envelope autocorrelates at
        # the heart period, roughly 40-100 bpm.
        envelope = np.abs(centred)
        envelope = envelope - envelope.mean()
        lo, hi = int(0.6 * rec.sfreq), int(1.5 * rec.sfreq)
        periodicity = 0.0
        if envelope.size > hi > lo:
            denom = float(np.dot(envelope, envelope)) + _EPS
            lags = np.linspace(lo, hi, 25, dtype=int)
            periodicity = float(max(
                np.dot(envelope[:-lag], envelope[lag:]) / denom for lag in lags if lag > 0
            ))

        rows.append({
            "component": i,
            "explained_variance": float(solution["explained_variance"][i]),
            "frontal_ratio": float(m[frontal_idx].mean() / (m.mean() + _EPS))
            if frontal_idx else np.nan,
            "kurtosis": float(np.mean(centred ** 4) / (sigma ** 4 + _EPS) - 3.0)
            if sigma > _EPS else 0.0,
            "lf_ratio": float(lf),
            "hf_ratio": float(hf),
            "spectral_slope": slope,
            "topo_focality": float(m.max() / (m.sum() + _EPS)),
            "line_ratio_db": float(line_db),
            "ecg_periodicity": periodicity,
        })

    table = pd.DataFrame(rows)

    def _eog_votes(r: pd.Series) -> int:
        return int(sum((
            r["frontal_ratio"] > frontal_ratio_min,     # sits over the eyes
            r["kurtosis"] > kurtosis_min,               # spiky, not continuous
            r["lf_ratio"] > lf_ratio_min,               # blink energy is slow
            r["spectral_slope"] < slope_max,            # steeply falling spectrum
        )))

    table["eog_votes"] = table.apply(_eog_votes, axis=1)

    def _label(r: pd.Series) -> str:
        if line_freq and r["line_ratio_db"] > line_ratio_min_db:
            return "line"
        if r["eog_votes"] >= eog_votes_min:
            return "eog"
        if r["hf_ratio"] > hf_ratio_min and r["topo_focality"] > focality_min:
            return "emg"
        # ECG last, and never for a slow frontal component: a blink train is
        # quasi-periodic too, and without this guard it out-votes the EOG rule
        # on exactly the components that matter most.
        if (r["ecg_periodicity"] > ecg_periodicity_min
                and r["topo_focality"] < focality_min
                and r["lf_ratio"] < lf_ratio_min):
            return "ecg"
        return "brain"

    table["label"] = table.apply(_label, axis=1)
    suggested = table.index[table["label"] != "brain"].tolist()

    out = rec.with_meta(
        f"ica_classify() -> {table['label'].value_counts().to_dict()}",
        ica_scores=table,
        ica_suggested_exclude=suggested,
    )
    return out


def ica_apply(
    rec: EEGRecording,
    exclude: Optional[Sequence[int]] = None,
    use_suggested: bool = False,
    max_removed_variance: float = 0.5,
) -> EEGRecording:
    """Remove components and reconstruct. **This is the destructive stage.**

    ``exclude`` is an explicit list of component indices, and that is the
    recommended way to use this: fit once, look at the QC topomaps, freeze the
    indices in the config. The run is then fully reproducible and every removal
    is a decision someone made and can defend.

    ``use_suggested=True`` takes :func:`ica_classify`'s heuristic labels
    instead. Convenient for exploration, but it makes the output depend on
    threshold choices that were never validated against labelled components ---
    do not use it for a result you intend to publish.

    ``max_removed_variance`` is a **hard stop**, not advice: removing more than
    this fraction of the signal's variance raises. Artifact rejection that takes
    most of the signal is not artifact rejection, and the failure is invisible
    downstream --- the tensor still has the right shape, the model still trains,
    and the numbers are quietly meaningless. A misfiring heuristic reaches this
    limit long before a human freezing two or three indices does. Raise it
    deliberately, or set it to ``1.0`` to disable the check.
    """
    solution = rec.meta.get("ica")
    if solution is None:
        raise ValueError("no ICA solution in meta['ica']; run the ica_fit stage first")

    drop = list(exclude) if exclude is not None else []
    if use_suggested:
        drop += [i for i in rec.meta.get("ica_suggested_exclude", []) if i not in drop]
    drop = sorted({int(i) for i in drop})

    n_comp = solution["n_components"]
    out_of_range = [i for i in drop if not 0 <= i < n_comp]
    if out_of_range:
        raise ValueError(
            f"component indices {out_of_range} are outside the fitted range 0..{n_comp - 1}"
        )
    if not drop:
        warnings.warn("ica_apply was called with no components to exclude; data is unchanged")
        return rec

    removed_variance = float(np.sum(solution["explained_variance"][drop]))
    if removed_variance > max_removed_variance:
        labels = ""
        scores = rec.meta.get("ica_scores")
        if scores is not None:
            labels = f" (labelled {scores.loc[drop, 'label'].tolist()})"
        raise ValueError(
            f"subject {rec.subject!r}: excluding {len(drop)} of {n_comp} components{labels} "
            f"would remove {removed_variance * 100:.0f}% of the signal variance, over the "
            f"{max_removed_variance * 100:.0f}% limit. Artifact rejection that takes most of "
            f"the signal is not artifact rejection. Inspect the topographies with "
            f"`eegkit qc`, exclude specific indices instead, or raise "
            f"max_removed_variance if this really is what you intend."
        )
    if removed_variance > 0.25:
        warnings.warn(
            f"subject {rec.subject!r}: excluding components {drop} removes "
            f"{removed_variance * 100:.0f}% of the signal variance. That is a great deal for "
            f"artifact rejection; check the topographies before trusting it."
        )

    names = solution["ch_names"]
    rows = [rec.index(c) for c in names]
    x = rec.data[rows].astype(np.float64)
    mean = x.mean(axis=1, keepdims=True)
    sources = solution["unmixing"] @ (x - mean)
    sources[drop] = 0.0

    out = rec.data.astype(np.float64).copy()
    out[rows] = solution["mixing"] @ sources + mean

    result = rec.with_data(
        out.astype(np.float32),
        f"ica_apply(exclude={drop}, removed_variance={removed_variance:.3f})",
    )
    result.meta["ica_excluded"] = drop
    return result
