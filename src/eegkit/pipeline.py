"""YAML-driven pipeline runner.

A pipeline is an ordered list of stages, each a name plus parameters. The same
functions the library exposes are what the registry maps to, so a config run and
a script run are the same computation.

Two things here that a single-subject seismic pipeline has no need for:

**Static order validation.** Each stage declares which container it consumes and
which it produces, and the whole list is checked *before any data is read*. Stage
order is what goes wrong in EEG pipelines --- filtering after epoching, notching
after resampling, normalising before amplitude-based rejection --- so a config
with ``bandpass`` after ``epoch`` fails in milliseconds instead of three hours
into a cohort run.

**Cohort mode.** EEG is processed per subject and then pooled. The governing
invariant, true by construction: *no stage in ``STAGES`` ever sees more than one
subject.* Every stage runs inside :func:`run_steps`, which receives exactly one
recording. Cross-subject statistics are therefore impossible to compute, so
normalisation cannot leak across subjects, and concatenation happens only after
each subject is finished.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .channels import drop_channels, pick_channels, rename_channels, set_montage
from .data import EEGEpochs, EEGRecording
from .proc import badchans, filters, ica, normalize, reference, resample
from .proc import epochs as epochs_mod

# ------------------------------------------------------------ stage registry

STAGES: Dict[str, Callable[..., Any]] = {
    # channels
    "set_montage": set_montage,
    "rename_channels": rename_channels,
    "pick_channels": pick_channels,
    "drop_channels": drop_channels,
    # time-domain
    "crop": filters.crop,
    "detrend": filters.detrend,
    "detect_line_freq": filters.detect_line_freq,
    "notch": filters.notch,
    "bandpass": filters.bandpass,
    "highpass": filters.highpass,
    "lowpass": filters.lowpass,
    # channel repair
    "detect_bad_channels": badchans.detect_bad_channels,
    "interpolate_bads": badchans.interpolate_bads,
    # spatial
    "average_reference": reference.average_reference,
    "set_reference": reference.set_reference,
    "laplacian": reference.laplacian,
    # rate
    "resample": resample.resample,
    # decomposition
    "ica_fit": ica.ica_fit,
    "ica_classify": ica.ica_classify,
    "ica_apply": ica.ica_apply,
    # epoching
    "epoch": epochs_mod.epoch,
    "reject_epochs": epochs_mod.reject_epochs,
    # normalization
    "zscore_channel": normalize.zscore_channel,
    "zscore_subject": normalize.zscore_subject,
    "robust_scale": normalize.robust_scale,
    "clip_amplitude": normalize.clip_amplitude,
}

# Which container each stage consumes and which it produces. "any" means the
# stage works on either and preserves what it was given. This table is what
# makes a mis-ordered pipeline a startup error rather than a runtime surprise.
_DOMAIN: Dict[str, Tuple[str, str]] = {
    "set_montage": ("continuous", "continuous"),
    "rename_channels": ("continuous", "continuous"),
    "pick_channels": ("continuous", "continuous"),
    "drop_channels": ("continuous", "continuous"),
    "crop": ("continuous", "continuous"),
    "detrend": ("continuous", "continuous"),
    "detect_line_freq": ("continuous", "continuous"),
    "notch": ("continuous", "continuous"),
    "bandpass": ("continuous", "continuous"),
    "highpass": ("continuous", "continuous"),
    "lowpass": ("continuous", "continuous"),
    "detect_bad_channels": ("continuous", "continuous"),
    "interpolate_bads": ("continuous", "continuous"),
    "average_reference": ("continuous", "continuous"),
    "set_reference": ("continuous", "continuous"),
    "laplacian": ("continuous", "continuous"),
    "resample": ("continuous", "continuous"),
    "ica_fit": ("continuous", "continuous"),
    "ica_classify": ("continuous", "continuous"),
    "ica_apply": ("continuous", "continuous"),
    "epoch": ("continuous", "epoched"),
    "reject_epochs": ("epoched", "epoched"),
    "zscore_channel": ("any", "same"),
    "zscore_subject": ("epoched", "epoched"),
    "robust_scale": ("any", "same"),
    "clip_amplitude": ("any", "same"),
}

# Advisory ordering rules. These are warnings rather than errors: each one is
# wrong in almost every pipeline, but "almost" is doing real work --- someone
# deliberately comparing orderings should not be blocked.
_ORDER_ADVICE: List[Tuple[str, str, str]] = [
    ("resample", "notch",
     "notching after resampling cannot remove mains that has already aliased below the new "
     "Nyquist frequency; notch first"),
    ("average_reference", "interpolate_bads",
     "a bad channel included in the common average contaminates every channel; interpolate "
     "before re-referencing"),
    ("zscore_channel", "detect_bad_channels",
     "bad-channel detection uses absolute microvolt thresholds, which normalisation destroys"),
    ("zscore_channel", "reject_epochs",
     "epoch rejection uses absolute microvolt thresholds, which normalisation destroys"),
    ("zscore_subject", "reject_epochs",
     "epoch rejection uses absolute microvolt thresholds, which normalisation destroys"),
    ("ica_apply", "ica_fit",
     "ica_apply needs a solution; put ica_fit before it"),
    ("ica_classify", "ica_fit",
     "ica_classify needs a solution; put ica_fit before it"),
]


def _normalize_step(step: Union[str, dict]) -> Tuple[str, dict, bool]:
    """Return ``(name, params, enabled)``.

    ``enabled`` (default ``True``) toggles a stage off without deleting its
    line, so the whole pipeline lives in one config and an ablation is a diff of
    flags rather than a different file.
    """
    if isinstance(step, str):
        return step, {}, True
    step = dict(step)
    if "name" not in step:
        raise ValueError(f"pipeline step {step!r} has no 'name'")
    name = step.pop("name")
    enabled = bool(step.pop("enabled", True))
    return name, step, enabled


def validate_steps(steps: Sequence[Union[str, dict]], verbose: bool = True) -> List[str]:
    """Check stage names and ordering before any data is touched.

    Returns the list of enabled stage names. Raises on an unknown stage or a
    domain mismatch; warns on an ordering that is legal but almost certainly a
    mistake.
    """
    enabled_names: List[str] = []
    for i, step in enumerate(steps, start=1):
        name, _, enabled = _normalize_step(step)
        if name not in STAGES:
            raise KeyError(f"unknown stage '{name}' at step {i}. Known: {sorted(STAGES)}")
        if enabled:
            enabled_names.append(name)

    domain = "continuous"
    for i, name in enumerate(enabled_names, start=1):
        wants, gives = _DOMAIN[name]
        if wants != "any" and wants != domain:
            raise ValueError(
                f"stage '{name}' (step {i}) needs {wants} data but the pipeline is at "
                f"{domain} by then. "
                + ("Filtering, referencing and ICA run on continuous data; move them before "
                   "'epoch'." if wants == "continuous" else
                   "This stage runs on epochs; put it after 'epoch'.")
            )
        if gives != "same":
            domain = gives

    for later, earlier, why in _ORDER_ADVICE:
        if later in enabled_names and earlier in enabled_names:
            if enabled_names.index(earlier) > enabled_names.index(later):
                warnings.warn(f"stage order: '{earlier}' comes after '{later}' --- {why}")

    if verbose:
        print(f"[pipeline] {len(enabled_names)} stages validated, ending in {domain} data")
    return enabled_names


def run_steps(
    rec: EEGRecording, steps: Sequence[Union[str, dict]], verbose: bool = True
) -> Union[EEGRecording, EEGEpochs]:
    """Apply a validated step list to exactly one subject.

    This function is the isolation boundary that makes cross-subject leakage
    impossible: it takes one recording and never has access to another.
    """
    data: Union[EEGRecording, EEGEpochs] = rec
    for i, step in enumerate(steps, start=1):
        name, params, enabled = _normalize_step(step)
        if not enabled:
            if verbose:
                print(f"[pipeline] step {i}: {name} (skipped, disabled)")
            continue
        if verbose:
            print(f"[pipeline] step {i}: {name} {params or ''}")
        data = STAGES[name](data, **params)
    return data


# ------------------------------------------------------------------- input


def read_any(
    path: Union[str, Path],
    subject: str = "",
    reader: Optional[str] = None,
    **kwargs: Any,
) -> EEGRecording:
    """Read a recording, choosing the reader from ``reader`` or the suffix."""
    from .io import edf, mne_io, npz

    path = Path(path)
    suffix = path.suffix.lower()
    if reader == "edf" or (reader is None and suffix == ".edf"):
        return edf.read_edf(path, subject=subject, **kwargs)
    if reader == "npz" or (reader is None and suffix == ".npz"):
        return npz.read_recording(path, subject=subject)
    return mne_io.read_mne(path, subject=subject, **kwargs)


def _read_labels(spec: Optional[Union[str, Path]]) -> Dict[str, Dict[str, Any]]:
    """Read a labels CSV keyed by subject into ``{subject: {column: value}}``."""
    if not spec:
        return {}
    table = pd.read_csv(spec)
    if "subject" not in table.columns:
        raise ValueError(f"{spec}: labels file needs a 'subject' column")
    table["subject"] = table["subject"].astype(str)
    return {row["subject"]: {k: v for k, v in row.items() if k != "subject"}
            for _, row in table.iterrows()}


def _subject_id(path: Path, mode: str) -> str:
    """Derive a subject identifier from a filename.

    Modes: ``stem``, ``parent``, ``split:<sep>,<index>``, or
    ``regex:<pattern>`` where the pattern's first capture group is the
    identifier. The regex form exists for the common real case where the
    filename encodes participant *and* session --- ``regex:sub-(\\d+)_``
    pulls the participant out of
    ``study_sub-1042_ses-02_20240115_raw`` so that two sessions of
    one person group together instead of looking like two people.
    """
    if mode == "stem":
        return path.stem
    if mode == "parent":
        return path.parent.name
    if mode.startswith("split:"):
        sep, index = mode[len("split:"):].rsplit(",", 1)
        return path.stem.split(sep)[int(index)]
    if mode.startswith("regex:"):
        pattern = mode[len("regex:"):]
        match = re.search(pattern, path.stem)
        if match is None:
            raise ValueError(
                f"subject_from regex {pattern!r} did not match {path.stem!r}"
            )
        return match.group(1) if match.groups() else match.group(0)
    raise ValueError(
        f"subject_from must be 'stem', 'parent', 'split:<sep>,<i>' or 'regex:<pattern>'; "
        f"got {mode!r}"
    )


def _tokens(subject: str) -> List[str]:
    """Split an identifier on its separators, for the repeat-session check."""
    return [t for t in re.split(r"[._\-\s]+", str(subject)) if t]


# --------------------------------------------------------------- single run


def run(
    config: Union[str, Path, dict], verbose: bool = True
) -> Union[EEGRecording, EEGEpochs]:
    """Run a pipeline from a config path or dict.

    Dispatches to :func:`run_cohort` when ``input`` names a cohort directory,
    otherwise processes the single file in ``input.path``.
    """
    cfg = yaml.safe_load(Path(config).read_text()) if isinstance(config, (str, Path)) \
        else dict(config)

    inp = cfg.get("input")
    if not isinstance(inp, dict):
        raise ValueError("config needs an 'input:' mapping (with 'path' or 'cohort')")
    if "cohort" in inp:
        return run_cohort(cfg, verbose=verbose)

    steps = cfg.get("steps", [])
    validate_steps(steps, verbose=verbose)

    path = inp.get("path")
    if not path:
        raise ValueError("input needs either 'path' (one subject) or 'cohort' (a directory)")
    rec = read_any(path, subject=inp.get("subject", ""), reader=inp.get("reader"),
                   **(inp.get("reader_kwargs") or {}))
    if verbose:
        print(f"[pipeline] loaded {path}: {rec!r}")

    result = run_steps(rec, steps, verbose=verbose)

    out = cfg.get("output")
    if isinstance(out, str):
        from .io import npz
        npz.write(result, out)
        if verbose:
            print(f"[pipeline] wrote {out}")
    elif isinstance(out, dict) and out.get("path"):
        from .io import npz
        npz.write(result, out["path"])
        if verbose:
            print(f"[pipeline] wrote {out['path']}")
    return result


# --------------------------------------------------------------- cohort run


def run_cohort(cfg: dict, verbose: bool = True) -> EEGEpochs:
    """Run one pipeline over a directory of subjects.

    Per-subject isolation is the design: every stage sees exactly one subject,
    so no statistic can cross subjects and normalisation cannot leak. Subjects
    are concatenated only after each has been fully processed, and
    :meth:`~eegkit.data.EEGEpochs.concat` refuses to stack mismatched channel
    sets unless the config says how to reconcile them.

    Writes four artifacts, all of them cheap and all of them load-bearing:

    ``epochs.npy``
        the ``(N, n_channels, n_samples)`` tensor.
    ``manifest.csv``
        one row per epoch --- subject, index, start time, reject flag and
        reason, label. This is what a subject-wise split consumes, and it turns
        "some epochs were dropped for artifacts" into a queryable table.
    ``subjects.csv``
        one row per subject --- status, epoch counts, bads, detected mains
        frequency, channels dropped or interpolated during alignment.
    ``config.resolved.yaml``
        the recipe, beside the tensor it produced.
    """
    from .io import npz

    spec = cfg["input"]["cohort"]
    steps = cfg.get("steps", [])
    validate_steps(steps, verbose=verbose)

    root = Path(spec["root"])
    if not root.is_dir():
        raise ValueError(f"cohort root {root} is not a directory")
    paths = sorted(root.glob(spec.get("glob", "*.edf")))
    if not paths:
        raise ValueError(f"no files matched {spec.get('glob', '*.edf')} in {root}")

    labels = _read_labels(spec.get("labels"))
    subject_from = spec.get("subject_from", "stem")
    on_error = spec.get("on_error", "skip")
    if on_error not in {"skip", "raise"}:
        raise ValueError(f"on_error must be 'skip' or 'raise', got {on_error!r}")
    on_mismatch = spec.get("on_mismatch", "raise")
    reader = spec.get("reader")
    reader_kwargs = spec.get("reader_kwargs") or {}

    out_cfg = cfg.get("output") or {}
    out_dir = Path(out_cfg["dir"]) if out_cfg.get("dir") else None
    cache_dir = Path(out_cfg["per_subject_dir"]) if out_cfg.get("per_subject_dir") else None
    resume = bool(cfg.get("resume", False))
    if resume and cache_dir is None:
        raise ValueError("resume: true needs output.per_subject_dir to cache into")

    parts: List[EEGEpochs] = []
    rows: List[Dict[str, Any]] = []

    for j, path in enumerate(paths, start=1):
        subject = _subject_id(path, subject_from)
        cache = cache_dir / f"{subject}.npz" if cache_dir else None
        row: Dict[str, Any] = {"subject": subject, "path": str(path)}

        if resume and cache is not None and cache.exists():
            part = npz.read_epochs(cache)
            parts.append(part)
            rows.append({**row, "status": "cached", "n_epochs": part.n_epochs,
                         "bads": ";".join(part.bads)})
            if verbose:
                print(f"[cohort] {j}/{len(paths)} {subject}: cached ({part.n_epochs} epochs)")
            continue

        try:
            rec = read_any(path, subject=subject, reader=reader, **reader_kwargs)
            extra = labels.get(subject, {})
            rec.meta.update(extra)
            result = run_steps(rec, steps, verbose=False)
            if not isinstance(result, EEGEpochs):
                raise TypeError(
                    "a cohort pipeline must end in epoched data; add an 'epoch' stage"
                )
            if cache is not None:
                npz.write(result, cache)
            parts.append(result)

            line = result.meta.get("line_freq") or {}
            rows.append({
                **row, "status": "ok",
                "n_epochs": result.n_epochs,
                "n_rejected": int(result.metadata["reject"].sum())
                if "reject" in result.metadata else 0,
                "n_channels": result.n_channels,
                "bads": ";".join(result.bads),
                "line_freq": line.get("freq") if isinstance(line, dict) else None,
                "interpolated": ";".join(result.meta.get("interpolated_channels", [])),
                **{k: v for k, v in extra.items()},
            })
            if verbose:
                print(f"[cohort] {j}/{len(paths)} {subject}: {result.n_epochs} epochs"
                      + (f", bads {result.bads}" if result.bads else ""))
        except Exception as exc:  # one unreadable file must not kill the cohort
            rows.append({**row, "status": f"error: {exc}"})
            if on_error == "raise":
                raise
            warnings.warn(f"subject {subject} failed and was skipped: {exc}")
            if verbose:
                print(f"[cohort] {j}/{len(paths)} {subject}: FAILED ({exc})")

    if not parts:
        raise RuntimeError(
            f"every subject failed. First error: "
            f"{next((r['status'] for r in rows if str(r['status']).startswith('error')), '?')}"
        )

    cohort = EEGEpochs.concat(parts, on_mismatch=on_mismatch)
    subjects = pd.DataFrame(rows)

    # Alignment may have dropped or interpolated channels; surface it per
    # subject so a tensor that "just worked" never hides a channel substitution.
    if "dropped_channels" in cohort.metadata.columns:
        dropped = cohort.metadata.groupby("subject")["dropped_channels"].first()
        subjects["dropped_channels"] = subjects["subject"].map(dropped).fillna("")
    if "interpolated_channels" in cohort.metadata.columns:
        filled = cohort.metadata.groupby("subject")["interpolated_channels"].first()
        subjects["interpolated_channels"] = subjects["subject"].map(filled).fillna("")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "epochs.npy", cohort.data)
        cohort.metadata.to_csv(out_dir / "manifest.csv", index=False)
        subjects.to_csv(out_dir / "subjects.csv", index=False)
        (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        npz.write(cohort, out_dir / "cohort.npz")
        if verbose:
            print(f"[cohort] wrote epochs.npy {cohort.shape}, manifest.csv, subjects.csv, "
                  f"config.resolved.yaml to {out_dir}/")

    if verbose:
        ok = int((subjects["status"].isin(["ok", "cached"])).sum())
        print(f"[cohort] {ok}/{len(paths)} subjects OK -> {cohort!r}")
    return cohort


# --------------------------------------------------------------- split helper


def _warn_on_repeated_participants(subjects: np.ndarray) -> None:
    """Warn when distinct subject ids look like sessions of the same person.

    Found on a real cohort: two files named ``..._RSEO_01_...`` and
    ``..._RSEO_02_...`` shared a participant id but, under the default
    ``subject_from: stem``, became two different "subjects". A subject-wise
    split would then cheerfully put one session in train and the other in test
    --- the exact leak this helper exists to prevent, defeated by a filename.

    The rule: split each id on its separators and flag pairs that agree on
    every token but one, where the odd token is a short number on both sides.
    That is what a session counter looks like, and it catches it wherever it
    sits in the name --- the real case had ``_01`` and ``_02`` in the *middle*,
    which a trailing-suffix check misses entirely. Two genuinely different
    participants differ in more than one token (id *and* date *and* time), so
    they do not trip it.

    It cannot know whether two recordings really are the same person, so it
    warns and names them rather than merging anything on its own.
    """
    unique = sorted(set(subjects))
    if len(unique) < 2 or len(unique) > 2000:      # O(n^2); skip absurd cohorts
        return

    tokenised = {s: _tokens(s) for s in unique}
    pairs: List[Tuple[str, str]] = []
    for i, a in enumerate(unique):
        ta = tokenised[a]
        for b in unique[i + 1:]:
            tb = tokenised[b]
            if len(ta) != len(tb):
                continue
            differing = [k for k, (x, y) in enumerate(zip(ta, tb)) if x != y]
            if len(differing) != 1:
                continue
            k = differing[0]
            x, y = ta[k], tb[k]
            if x.isdigit() and y.isdigit() and len(x) <= 3 and len(y) <= 3:
                pairs.append((a, b))

    if not pairs:
        return
    shown = pairs[:3]
    detail = "; ".join(f"{a!r} vs {b!r}" for a, b in shown)
    warnings.warn(
        f"{len(pairs)} pair(s) of subject ids differ only by a small number, which is what a "
        f"repeat session of the same person looks like: {detail}"
        + (" ..." if len(pairs) > len(shown) else "")
        + ". Splitting on these ids would put one person in both train and test. Re-run the "
        "cohort with a subject_from that extracts the participant id "
        "(e.g. subject_from: 'regex:sub-(\\d+)_'), or merge the ids before splitting."
    )


def subject_split(
    manifest: Union[pd.DataFrame, str, Path],
    test_size: float = 0.2,
    seed: int = 0,
    stratify_by: Optional[str] = "label",
) -> Tuple[np.ndarray, np.ndarray]:
    """Split epoch indices by **subject**, never by epoch.

    Epochs from one subject are not independent samples: a model that has seen
    four minutes of someone's EEG will recognise the fifth, and a random
    epoch-level split therefore reports a subject-recognition score dressed up
    as a diagnosis. Splitting by subject is the only honest option, and this
    helper exists so the correct thing is also the easy thing.

    Returns ``(train_idx, test_idx)`` into the manifest's rows.
    """
    table = manifest if isinstance(manifest, pd.DataFrame) else pd.read_csv(manifest)
    if "subject" not in table.columns:
        raise ValueError("manifest needs a 'subject' column to split by subject")

    subjects = table["subject"].astype(str).to_numpy()
    _warn_on_repeated_participants(subjects)
    unique = np.array(sorted(set(subjects)))
    rng = np.random.default_rng(seed)

    if stratify_by and stratify_by in table.columns:
        # Stratify on the subject's label, not the epoch's, so class balance is
        # preserved at the level the split actually operates on.
        per_subject = table.groupby("subject")[stratify_by].first()
        held: List[str] = []
        for value in sorted(per_subject.unique()):
            members = np.array(sorted(per_subject.index[per_subject == value].astype(str)))
            n_test = max(int(round(len(members) * test_size)), 1) if len(members) > 1 else 0
            held.extend(rng.permutation(members)[:n_test].tolist())
        test_subjects = set(held)
    else:
        n_test = max(int(round(len(unique) * test_size)), 1)
        test_subjects = set(rng.permutation(unique)[:n_test].tolist())

    is_test = np.isin(subjects, list(test_subjects))
    train_idx = np.nonzero(~is_test)[0]
    test_idx = np.nonzero(is_test)[0]
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError(
            f"test_size={test_size} over {len(unique)} subjects leaves one side empty"
        )
    return train_idx, test_idx
