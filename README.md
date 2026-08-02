# eegkit

Minimal, non-destructive EEG preprocessing: from a raw recording to a
deep-learning-ready tensor, doing the least that makes the data usable.

Most EEG preprocessing libraries offer you everything. This one is opinionated
about doing *less*: every stage that modifies a sample is off by default unless
it has to be on, detection is separated from repair so that measuring costs you
nothing, and the stages that genuinely distort the signal say so in their own
docstrings.

```
   EDF / BDF / SET / FIF
            |
      set_montage ............ 10-10 positions, aliases resolved
            |
    detect_line_freq ......... measures 50 vs 60 Hz. Never assumes.
            |
        bandpass ............. zero-phase, on continuous data
            |
  detect_bad_channels ........ optional. 5 criteria, none acting alone
            |
    interpolate_bads ......... optional. Spherical spline, never removal
            |
   average_reference ......... CAR, excluding bads from the average
            |
        resample ............. OPTIONAL. Omit it and keep your own rate
            |
    ica_fit / apply .......... optional, off by default, README says why
            |
          epoch .............. length and overlap are REQUIRED of you
            |
     reject_epochs ........... optional. Marks, never deletes
            |
   zscore channel/subject .... last, because thresholds need real microvolts
            |
   (n_epochs, n_channels, n_samples) + a per-epoch manifest
```

A fixed *order*, not a fixed *recipe*: most of these stages are optional, and
every number they take comes from your config.

## Your recording does not need to look like ours

The examples in this README use 256 Hz recordings resampled to 100 Hz with
3 second epochs, because the worked example reproduces one published study.
**None of that is a requirement.** No stage has a built-in default for a
number — `resample(rec, sfreq)`, `bandpass(rec, l_freq, h_freq)` and
`epoch(rec, length, overlap)` all make you say what you want.

The same chain, varied only by what the config asks for:

| Configuration | Output |
|---|---|
| 512 Hz in, **no resample stage at all**, 2 s epochs | `(30, 19, 1024)` @ 512 Hz |
| 1000 Hz in, **no resample**, 1 s epochs | `(60, 19, 1000)` @ 1000 Hz |
| 250 Hz in, resample to 125 Hz, 4 s epochs | `(15, 19, 500)` @ 125 Hz |
| 128 Hz in, **no resample**, 5 s epochs | `(12, 19, 640)` @ 128 Hz |
| 256 Hz in, resample to 100 Hz, 3 s epochs | `(20, 19, 300)` @ 100 Hz |

Resampling is an ordinary optional stage. Delete it from your config, or set
`enabled: false`, and the recording keeps its native rate all the way to the
tensor. The only rate rule eegkit enforces is the anti-alias guard: `resample`
refuses a target whose Nyquist would fall below a low-pass corner the recording
still carries, because that damage is silent and unrecoverable.

Channel count is equally free — see [Channel counts are not
fixed](#channel-counts-are-not-fixed) below.

## Install

```bash
pip install eegkit
```

EDF is read natively. For BDF, GDF, BrainVision, EEGLAB `.set` or FIF:

```bash
pip install "eegkit[mne]"
```

## Quick start (CLI)

No EEG data to hand? Generate some, with recorded ground truth:

```bash
eegkit synth -c configs/model.yaml -o build/synth.edf
eegkit info build/synth.edf
eegkit run configs/minimal.yaml
```

A whole cohort, then one tensor plus a manifest:

```bash
eegkit synth -c configs/model.yaml -o build/cohort/ --n-subjects 24
eegkit run configs/cohort.yaml
```

## What it does, and why in that order

Order is the highest-value thing this library encodes. Each of these is a
mistake that is easy to make, invisible afterwards, and enforced or flagged
here.

**Mains frequency is measured, not assumed.** 50 Hz in most of the world, 60 Hz
in the Americas, and a pooled cohort can contain both. `detect_line_freq`
compares each candidate against its own spectral neighbourhood and records
`{freq, snr_db, per_candidate_snr_db}`. On synthetic data the true frequency
scores 30+ dB and the wrong one about 1 dB, so the decision is not close. When
nothing clears the threshold it records `None` and warns — an amplifier with a
good hardware notch genuinely has no line peak — and `notch(freq="auto")` then
*raises* rather than falling back to 50 Hz.

An explicit `notch: {freq: 50}` is still checked against that measurement and
**warns when the two disagree**. Hard-coding 50 Hz is what someone does when
porting a config between sites; against a 60 Hz recording the filter then
removes nothing while reporting success, and the library already holds both
numbers. It stays a warning rather than an error because notching a non-mains
interferer — an MRI gradient, a stimulator — is legitimate.

**Notch before resample.** Going 256 → 100 Hz puts Nyquist at 50 Hz, exactly
where European mains sits. After that fold, no filter can remove it. `resample`
refuses a target rate whose Nyquist falls below the low-pass corner the
recording still carries.

**Filter on continuous data.** A zero-phase 0.5 Hz Butterworth's impulse
response is longer than a 3 s epoch is wide. The pipeline runner rejects
`bandpass` after `epoch` before reading a single byte.

**Interpolate before re-referencing.** One dead channel included in a common
average contaminates every channel. `average_reference` excludes bads by
default and warns loudly when told not to.

**Detection never modifies.** `detect_bad_channels` and `ica_classify` return
the *same array* they were given — not a copy, the same object — so "detection
changes nothing" is true by construction rather than by discipline.

**Normalise last.** Every amplitude-based threshold above is in microvolts, and
normalisation destroys them.

A measured aside, since two-level normalisation is common and rarely examined:
after `zscore_channel(scope="record")`, a subsequent `zscore_subject` changes the
tensor by **0.0000 %** — it is a literal no-op, because the epochs partition the
record the first level already standardised. It becomes meaningful only when
epochs are dropped between the two levels, where the same measurement gives
**9.8 %**. `normalize.normalization_effect` computes this, so which case you are
in is a number rather than an assumption.

## Channel counts are not fixed

Nothing in eegkit hard-codes a channel count or a label set. `n_channels` is
always read from the array; montage lookups are by label; the built-in table
covers the extended 10-10 set (~83 labels) with the superseded 10-20 names
(`T3`, `T4`, `T5`, `T6`) and mastoid/earlobe aliases resolved. A cap the table
does not cover needs no code change:

```yaml
- name: set_montage
  positions: my_cap.csv        # label,x,y,z  or  label,theta,phi
```

Positions are *constructed* from the 10-10 geometric rule (Oostenveld &
Praamstra 2001) rather than typed in as a table of coordinates — shorter, and a
mistyped digit becomes impossible rather than merely unlikely.

The one place a fixed shape is unavoidable is the cohort tensor, so
`EEGEpochs.concat` takes an explicit policy instead of an assumption:

| `on_mismatch` | Behaviour |
|---|---|
| `raise` (default) | refuse, naming the subject and the differing labels |
| `intersect` | keep the labels common to all, dropping the same ones for everyone |
| `union` | keep the union, reconstructing each subject's missing labels by spherical spline and flagging them |

Whichever happened lands in `subjects.csv`, so a tensor that "just worked" never
hides a silent channel substitution.

## Cohort mode

EEG is processed per subject and pooled — that is the real difference from
single-signal toolkits. The governing invariant, true by construction: **no
stage ever sees more than one subject.** Every stage runs inside a function that
receives exactly one recording, so cross-subject statistics are impossible to
compute and normalisation cannot leak. Concatenation happens only after each
subject is finished.

Four artifacts land beside the tensor:

- **`epochs.npy`** — the `(N, n_channels, n_samples)` array.
- **`manifest.csv`** — one row per epoch: subject, index, start time, `reject`,
  `reject_reason`, label. This is what a subject-wise split consumes, and it
  turns "40 epochs were removed for artifacts" from a footnote into a queryable
  table.
- **`subjects.csv`** — per subject: status, epoch counts, bads, the detected
  mains frequency, channels dropped or interpolated during alignment.
- **`config.resolved.yaml`** — the recipe, beside the tensor it produced.

A subject that fails to read is recorded and skipped, never aborting the rest.
`resume: true` reuses per-subject caches.

`pipeline.subject_split` splits by subject, not by epoch — epochs from one
person are not independent samples, and a random epoch-level split reports a
subject-recognition score dressed up as a diagnosis.

## On ICA

ICA is built, tested, and **off by default at every stage**. That is a position,
not caution.

ICA separates at most as many sources as there are channels. On a 19-channel
clinical cap the head is running far more concurrent generators than that, so a
component is never purely a blink — it is a blink mixed with whatever frontal
EEG shares its topography, and removing it removes real frontal delta and theta
along with the artifact. On a 64- or 128-channel montage the same code separates
far better, which is why `ica_fit` warns below a configurable channel count
rather than refusing.

Rather than ship an opinion, eegkit ships the ablation:
`configs/ica_ablation.yaml` is `configs/minimal.yaml` with four `enabled:` flags
flipped. Run both, compare, and you have a measurement on your own data. On the
shipped synthetic subject the two arms differ by 64 % in Frobenius norm: frontal
0.5–4 Hz power at Fp1 drops 87 % while occipital alpha at O1 is preserved to
within 2.5 %. That is the best case — deliberately large injected blinks with a
known topography. Do not expect it to transfer to a real recording unexamined.

Three safeguards, each of which caught a real failure during development:

- `ica_fit` defaults `n_components` to the measured numerical rank, because a
  common average reference costs exactly one and asking for `n_channels` makes
  ICA invent a component out of the null direction.
- `ica_classify` skips the mains rule when the recorded line frequency no longer
  fits in the band. A chain that low-passes at 40 Hz and resamples to 100 Hz
  leaves `line_freq = 50` sitting exactly at Nyquist; testing for a peak there
  measures the spectrum's edge and labels most of the decomposition `line`.
- `ica_apply` **raises** rather than warns when the excluded components carry
  more than `max_removed_variance` (default 50 %) of the signal. Artifact
  rejection that takes most of the signal is not artifact rejection, and it is
  otherwise invisible: the tensor keeps its shape and the model still trains.

`check_stability=True` refits with a second seed and reports, per component, how
well it reproduces. On the shipped data the split is sharp: components above 1 %
of the variance agree at 0.9999, while the sub-0.1 % tail lands around 0.57.
Check this before freezing an `exclude` list.

The FastICA implementation is hand-written (symmetric decorrelation, logcosh) so
there is no scikit-learn in the runtime dependency tree. Correctness is a stated
claim, not a hope: a test asserts the unmixing matches
`sklearn.decomposition.FastICA` to within 1e-3 up to permutation and sign.

**On automatic component labelling, plainly:** ICLabel is a convolutional
network trained on thousands of expert-labelled components. It is not
reimplementable here and eegkit does not pretend otherwise. `ica_classify` is a
**screening heuristic** — thresholded spectral and topographic features
(frontal ratio, kurtosis, low-frequency share, spectral slope, high-frequency
share, topographic focality, line ratio, ECG periodicity) — validated only
against synthetic injections. It reliably finds a gross blink component in
synthetic data; on real low-density recordings expect it to catch obvious blink,
EMG and line components and to miss subtle ones. For anything reproducible: fit
once, look at the topomaps, freeze explicit indices in the config.

## Synthetic data

`eegkit.synthetic` generates EEG with recorded ground truth, because no test of
"did we detect the bad channel" means anything without one. It holds no magic
constants — every number comes from the config, and the generation rules are:

| Rule | Ground truth recorded |
|---|---|
| 1/f^β background, sources projected through topographies | — |
| Oscillations per band, burst-gated with a stated duty cycle | per-channel band powers |
| Per-group multiplier on named bands | the effect size |
| EOG blinks, frontal topography | onset times, projection |
| EMG bursts, temporal topography | burst times |
| Line noise, **frequency drawn per subject** | the true frequency |
| Flat and hot channels, named | the exact label list |
| Slow multiplicative drift | — |

Every subject gets a `truth.json`; every cohort a `truth.csv`. A cohort that
deliberately mixes 50 Hz and 60 Hz subjects, or 19-, 32- and 64-channel caps, is
a config, not a special-case fixture. Per-subject seeds derive from the cohort
seed and the subject *index*, so subject 7 is identical whether you generate 10
subjects or 1000.

## Library use

```python
from eegkit.io import edf
from eegkit.channels import set_montage
from eegkit.proc import filters, reference, resample, epochs, normalize

rec = edf.read_edf("subject01.edf")
rec = set_montage(rec)
rec = filters.detect_line_freq(rec)          # measures; changes nothing
rec = filters.bandpass(rec, 0.5, 40.0)
rec = reference.average_reference(rec)
rec = resample.resample(rec, 100.0)

ep = epochs.epoch(rec, length=3.0, overlap=0.0)
ep = normalize.zscore_channel(ep, scope="record")

print(ep.shape)        # (n_epochs, n_channels, 300)
print(ep.history)      # every stage, in order, with its parameters
```

Every stage is `f(data, **params) -> data` over an immutable dataclass. There is
no processor object and no hidden state, so any stage can be called on its own
and the pipeline is just function composition.

## Which config should I start from?

| Config | What it is |
|---|---|
| `minimal.yaml` | **the starting point.** Copy it and change the numbers to suit your recording |
| `resting_repro.yaml` | one published study's exact recipe, shipped to show that reproduction is possible. Its 0.5–40 Hz, 100 Hz and 3 s are *that study's* choices, not recommendations |
| `ica_ablation.yaml` | `minimal.yaml` with the ICA flags flipped, for measuring whether ICA helps on your data |
| `cohort.yaml` | a directory of subjects into one tensor plus a manifest |
| `model.yaml` | the synthetic generator — a data source, not a preprocessing pipeline |

Every config is heavily commented, and those comments are the real
documentation for what each parameter does and why.

## Stage reference

The third column says which stages `configs/minimal.yaml` switches on. It is
**not** a list of what the functions do on their own: no stage has a built-in
default for a frequency, a sample rate, an epoch length or a threshold. Those
always come from the config you pass.

| Stage | Function | Domain | In `minimal.yaml` | Modifies samples? |
|---|---|---|---|---|
| `set_montage` | `channels.set_montage` | continuous | on | no |
| `rename_channels` | `channels.rename_channels` | continuous | off | no |
| `pick_channels` / `drop_channels` | `channels.*` | continuous | as configured | no |
| `crop` | `filters.crop` | continuous | off | trims |
| `detrend` | `filters.detrend` | continuous | off | mild |
| `detect_line_freq` | `filters.detect_line_freq` | continuous | **on** | **no** |
| `notch` | `filters.notch` | continuous | off | moderate |
| `bandpass` / `highpass` / `lowpass` | `filters.*` | continuous | **on** | mild, zero-phase |
| `detect_bad_channels` | `badchans.detect_bad_channels` | continuous | off | **no** |
| `interpolate_bads` | `badchans.interpolate_bads` | continuous | off | moderate |
| `average_reference` / `set_reference` / `laplacian` | `reference.*` | continuous | **CAR on** | mild → aggressive |
| `resample` | `resample.resample` | continuous | **on** | mild, anti-aliased |
| `ica_fit` / `ica_classify` | `ica.*` | continuous | off | **no** |
| `ica_apply` | `ica.ica_apply` | continuous | off | **aggressive** |
| `epoch` | `epochs.epoch` | continuous → epoched | **required params** | no |
| `reject_epochs` | `epochs.reject_epochs` | epoched | off, `mode="mark"` | **no in mark mode** |
| `zscore_channel` / `zscore_subject` | `normalize.*` | epoched | **on** | by design |
| `robust_scale` / `clip_amplitude` | `normalize.*` | epoched | off | by design |

Augmentation is deliberately **not** in the registry. It is a separate verb,
`eegkit augment`, operating on an already-written tensor: as long as
augmentation is a pipeline stage, someone eventually puts it before the
train/test split.

## Status

Built milestone by milestone:

- **M1** — data model (`EEGRecording` / `EEGEpochs`, explicit `concat` policy),
  constructed 10-10 montage + Perrin spherical splines, rule-driven synthetic
  head model with `truth.json`, EDF + npz I/O, `info` / `scan` ✅
- **M2** — minimal chain: line-frequency detection, filters, resample,
  channel selection, CAR / linked-mastoid, parameterised epoching, two-level
  z-score; `STAGES` registry with static order validation; `run` ✅
- **M3** — cohort mode: directory → one tensor + per-epoch manifest +
  per-subject status, resume, labels join, mixed-channel-set policies ✅
- **M4** — bad channels: flat / variance / neighbour-correlation / HF-noise /
  RANSAC, all scored; spherical-spline interpolation ✅
- **M5** — ICA: hand-written FastICA, heuristic component screening, the
  with/without ablation as a config diff, sklearn cross-check ✅
- **M6** — epoch rejection: peak-to-peak, gradient, flat, adaptive percentile,
  marked in the manifest rather than silently dropped ✅
- **M7** — QC: PSD before/after, channel-variance map, bad-channel map,
  rejection table, ICA component topographies ✅
- **M8** — offline augmentation + subject-wise split helper, both outside the
  pipeline registry on purpose ✅
- **M9** — packaging: wheel and sdist build, install clean into a fresh
  environment, and run end-to-end from the installed package ✅

### Validated on one real recording

A 20-channel, 256 Hz, 5-minute resting eyes-closed EEGLAB recording. Those
numbers describe the file under test, not anything eegkit expects — it reads
whatever the recording contains. Not a cohort, and not a claim of generality:
one subject, one site, one amplifier. What it established:

- **It found a packaging bug immediately.** EEGLAB has written `.set` files as
  MATLAB v7.3 (HDF5) for years; without `pymatreader`, MNE silently falls back
  to `scipy.io.loadmat`, which cannot read that format. `pymatreader` is now
  part of the `[mne]` extra, and the unhelpful `NotImplementedError` is
  translated into one that names the fix.
- **The old 10-20 labels resolved without configuration.** The file uses
  `T3/T4/T5/T6`; all 20 channels were placed by the built-in montage.
- **The mains detector was right where a human assumption would have been
  wrong.** Everything about the recording's provenance said 50 Hz. The data
  says otherwise: 60 Hz sits 22 dB above its local baseline with the peak at
  exactly 60.00 Hz, while 50 Hz shows +1.0 dB — nothing. A config that
  hard-coded 50 Hz would have removed nothing and reported success, which is
  precisely what `notch`'s mismatch warning now catches. This is the whole
  argument for measuring rather than assuming, and it took one real file to
  make it.
- **It surfaced a real data defect nobody asked it to look for.** Several
  channels clip at exactly ±50.00 µV for 0.05 % of their samples — visible in
  `eegkit info` as a peak-to-peak of exactly 100.0 µV repeated across channels.
- **`configs/resting_repro.yaml` reproduced the published shape exactly**:
  `(100, 19, 300)` after dropping POz, band-passing 0.5–40 Hz, common average
  reference, resampling to 100 Hz and 3 s non-overlapping epochs.
- **The physiology came out right**, which is the check no synthetic test can
  make: a clean 9 Hz alpha peak with posterior dominance (alpha/theta 2.49 at
  O1 and 1.99 at O2, against 1.66 frontally), and `T6` flagged for
  high-frequency noise — visibly buzzing in the trace plot.

### And on a real 58-subject cohort

58 resting eyes-open recordings from the same study, 20 channels at 256 Hz,
5 minutes each — again, the study's parameters, not eegkit's. All 58 processed
in 75 seconds on one core, to a `(5798, 19, 300)` tensor. What it showed:

- **The bad-channel pattern is anatomically right, which no synthetic test can
  confirm.** 42 of 58 subjects had none. Of the 27 flags that did fire, 15 were
  temporal (`T3` 6, `T4` 4, `T5` 3, `T6` 2) — the sites that are hardest to
  keep in contact — and 5 were frontopolar. That is what real electrode failure
  looks like, not a uniform scatter.
- **The mains detector refused where it should.** 45 subjects have a clear
  60 Hz peak; 13 sit at 1–4 dB and were reported as *not detected* rather than
  guessed. Spot-checking those 13 confirmed the peak genuinely is not there.
- **Absolute amplitude thresholds do not transfer, with a number.** At 150 µV
  peak-to-peak the per-subject rejection rate ranges from 4 % to 95 %, median
  26 %. This is why rejection marks rather than drops, and why the shipped
  configs say so.
- **It caught a leak that would have inflated a model's accuracy.** Two files
  were sessions 01 and 02 of the *same* participant. Under the default
  `subject_from: stem` they became two different "subjects", so a subject-wise
  split would have put one person on both sides. `subject_split` now detects
  ids that differ only by a small number and warns; `subject_from` gained a
  `regex:` mode so the participant id can be extracted properly.

Still unvalidated: any other amplifier or file format, and whether these
bad-channel thresholds transfer to a different study. Read the QC panel on your
own files before trusting a cohort run.

Not on PyPI yet: the release workflow is written and waiting for a tag, but the
project and its trusted publisher still have to be registered on pypi.org.

**Deferred:** ICLabel-grade component classification (a trained classifier, not
reimplementable here — the shipped heuristic is a screening tool and is
documented as one), REST reference (needs a three-shell lead field; a
half-correct reference silently changes every result, so it is absent rather
than approximate), CleanLine-style spectral line-noise interpolation,
autoreject's cross-validated threshold search, source localisation, and any
GUI.

## Tests and CI

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
```

146 tests. They assert against the synthetic generator's ground truth rather
than against themselves: that the *injected* flat and hot channels are the ones
detected and no others, that a subject generated with 60 Hz mains is detected as
60 and not 50, that blink variance at frontal sites drops while occipital alpha
survives, that a resumed cohort run reproduces its tensor byte for byte. CI runs
ruff, pytest and a wheel build on Python 3.9 through 3.12.

Measured on the shipped synthetic data, so the claims above are checkable:

| Claim | Measured |
|---|---|
| Mains detection separates the candidates | 34 dB at the true frequency, ~1 dB at the wrong one |
| 0.5–40 Hz band-pass rejects 60 Hz | −37 dB, with a 10 Hz tone preserved to within 2 % |
| Spherical-spline interpolation of a held-out channel | r > 0.95 against the original |
| Bad-channel detection | exactly the injected flat and hot channels, no others |
| Blink component removal | Fp1 variance −90 %, O1 alpha within 0.2 % |
| Hand-written FastICA vs `sklearn` | agree to 1e-3 up to permutation and sign |
| EDF round trip | 1.7e-5 relative — pure 16-bit quantisation |

One honest negative, since the README should record what does not work as well
as what does: symmetric FastICA does **not** fully converge on resting EEG at
any iteration count worth waiting for. `scikit-learn` reports the same on the
same data — a tail of near-Gaussian pink-noise directions keeps the joint
criterion above tolerance. The large components are unaffected and reproduce at
0.9999 across seeds, which is why eegkit reports per-component stability instead
of a single pass/fail verdict.

## License

MIT.
