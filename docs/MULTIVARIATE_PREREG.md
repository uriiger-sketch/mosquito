# Part F pre-registration: does a multivariate spectro-temporal identifier beat f0 alone on unseen sites, phones and domains?

**Status: registered before any held-out result.** This document, the
feature extractor (`tools/multivariate/features.js`), its tests
(`tests/mv-features.test.js`) and the data/fold driver
(`tools/real/mv-benchmark.js`) were committed together, before any outer-fold
score of the multivariate models or of the comparator was computed. The git
timestamp of that commit is the registration time. Results go to
`docs/MULTIVARIATE.md`; anything done differently from this document is
recorded under **Deviations** at the end, dated, in a commit before the final
results.

What had been seen when this was written:

- Part C's results (`docs/BENCHMARK.md`): the fitted f0-only classifier's
  balanced accuracies on the Part C data (no HumBugDB Zenodo audio, BioDCASE
  ≤ 500 per species × domain).
- Metadata only for the new data: HumBugDB clip counts per species × site ×
  device × sex, Abuzz folder counts, BioDCASE clip counts, sample rates and
  durations per species × domain.
- The feature extractor's behaviour on synthetic signals, and its run time on
  15 real clips per dataset (timing and "is a feature produced", no labels
  looked at).
- Per-clip coverage (how many clips yield a Part C f0 and features) may be
  computed before scoring. It is not a held-out result.

## 1. Question and hypotheses

Prof. Jörg Albert bets that wingbeat-frequency (f0) identification of the 9
main vector species of 3 genera is only marginally better than chance, and
that success, if possible at all, needs "multivariate parameters (or complex
spectro-temporal patterns thereof)". Prof. Stephen Roberts requires that
evaluation splits fall between recordings or sites, never within one. The
BioDCASE 2026 Task 5 baseline CNN reports species balanced accuracy 0.879 on
seen domains and 0.185 on unseen ones: rich features can learn the room and
phone instead of the mosquito.

- **H1.** A multivariate identifier built from per-clip spectro-temporal
  features beats the fitted f0-only classifier of Part C by ≥ 5
  balanced-accuracy points, with a 95 % cluster-bootstrap CI of the gain
  excluding 0, when whole sites (HumBug + Abuzz + HumBugDB) and whole domains
  (BioDCASE) are held out, at the species or the genus level.
- **H0.** It does not (the gain is < 5 points or its CI includes 0 on at least
  one of the two schemes, at both levels).

## 2. Data

All audio is read locally from `/home/user/mosquito-real-data` and never
committed; nothing from the privately shared test data is used. Items, labels and group keys
come from `tools/real/benchmark-data.js` (Part C) through
`tools/real/mv-benchmark.js`.

- **Set A: HumBug + Abuzz + HumBugDB.**
  - HumBugDB audio, Zenodo 4904800 (Kiskin et al., NeurIPS 2021; CC BY 4.0),
    downloaded with `tools/real/fetch-zenodo.sh` on 2026-12-06 (4 archives,
    4,055,443,016 bytes, MD5-verified), labels from the HumBugDB metadata at
    GitHub `5065675`.
  - Where a HumBugDB clip also exists as a segment of a MozzBNN copy (the
    three CDC culture recordings and Oxford R4), the MozzBNN segment is used:
    it is read with its whole recording's stationary-line mask (Part C's
    handling of the CDC 284.5 Hz room line) and carries `tools/real/splits.js`'s
    recording id. The Zenodo copy of the same clip is dropped.
  - HumBug classification-platform *An. arabiensis* (7 pieces of ≤ 5 s, one
    recording, its own site "unknown (HumBug)", device unknown).
  - Abuzz, Zenodo 4964774 (Mukundarajan et al. 2017, *eLife*; CC0): 300
    recordings of the nine species, 5-s windows (Part C).
  - Only clips whose label is one of the nine species (Part C `albert9`
    mapping: *An. gambiae* s.s./s.l. and *An. coluzzii* → *An. gambiae*;
    "culex pipiens complex" → *Cx. pipiens*). The crowd-labelled HumBug
    *Culex* set (genus only) is not used.
- **Set B: BioDCASE 2026 Task 5 development set**, Zenodo 19095788 (CC BY 4.0).
  Seeded subset of ≤ **1000** clips per species × domain (Part C's sampler,
  seed 20261206; Part C used 500). Recording = site = device = domain, as in
  Part C (source recordings are not identified). Never pooled with set A.
- **Groups.** Recording = `<dataset>|<recording>` (Part C); site = the item's
  site (HumBugDB `place`; Abuzz lab, both CDC sources one site; the unnamed
  Abuzz phone-comparison lab one site); device = the item's device label
  (HumBugDB `device_type`, else `mic_type`; Abuzz phone with Part C's aliases).
- **Labels.** Species (the nine) and genus (*Aedes*, *Anopheles*, *Culex*).
  Sex from HumBugDB where given.
- **Covered clips.** A clip enters every analysis only if BOTH the Part C clip
  f0 and the multivariate features exist (§3, §4). Coverage is reported per
  set: labelled clips, clips with a Part C f0, clips with both.

## 3. The comparator (Part C, unchanged)

- Clip f0: `tools/real/benchmark-f0.js` `clipF0` (method version
  `a54b04943b`: thresholds `TONAL`, refinement `transit-f0.js` `estimateF0`),
  at the clip's own sample rate, with the source recording's stationary-line
  mask where the loader supplies one.
- Classifier: `tools/real/benchmark-eval.js` `GaussianF0` (one log-normal per
  class, SD floored at 0.02, equal priors), fitted on the training rows of
  each outer fold, predicting the class of highest likelihood. Its class
  probabilities (for calibration) are the softmax of its log-likelihoods.
- It is run by `tools/real/mv-benchmark.js` on exactly the folds and covered
  clips the multivariate models use.

## 4. Features (`tools/multivariate/features.js`, constants `MV`)

Computed per clip from the audio; plain arithmetic plus a radix-2 FFT, so they
port to browser JavaScript.

1. **Common rate.** Every clip is resampled to **8000 Hz** (Kaiser-windowed
   sinc, β = 8, half-width 8 ms, −6 dB at 3800 Hz; flat to 3.6 kHz, ≥ 80 dB
   down from 4.1 kHz); 8 kHz input is used as is. Nothing above **3600 Hz**
   is used. Where the loader supplies a stationary-line mask, Part C's notch
   (zero-phase biquad, Q = 30) is applied first.
2. **Frames.** 1024 samples (128 ms), hop 256 (32 ms), Hann, zero-padded to
   4096 (1.953 Hz bins). Noise floor NB(k): median power over ±150 Hz
   (coarse grid every 19 bins, linear interpolation).
3. **Per-frame track, anchored on the Part C clip f0** (f_a). Candidate bin
   = argmax over bins in [f_a/1.12, 1.12·f_a] of the salience
   Σ_{k=1..4, k·f ≤ 3600} c_k·max log10(1 + P/NB) within ±max(1 bin, 0.5 %·k·f)
   of k·f, c = (1, 0.7, 0.5, 0.35). Harmonic peaks H1..H6 (≤ 3600 Hz) are
   located within ±max(2 bins, 1 %·k·f) of k·f and interpolated (parabola on
   ln power), in two passes (around the candidate, then around a provisional
   fit). Frame f0 = Σ w_k·k·f_k / Σ w_k·k² over harmonics ≥ 6 dB above NB,
   w_k = min(1000, SNR_k). **Voiced** iff H1 and at least one of H2..H4 stand
   ≥ 8 dB above NB and the frame f0 lies in [f_a/1.12, 1.12·f_a].
4. **Segments.** Consecutive 2-s segments; a last partial segment of ≥ 1 s is
   kept, a shorter tail is not a segment; a clip of ≤ 2 s is one segment. A
   segment counts if it has ≥ 5 voiced frames. A clip feature is the median
   over its counting segments (except `lf0` and `f0_iqr`, over all voiced
   frames of the clip). A clip with no counting segment is **not covered**.
5. **Feature list** (16 in R, 16 in W, 9 in I; missing values are NaN):

| name | definition |
|---|---|
| `lf0` | ln of the median voiced-frame f0 of the clip (Hz) |
| `f0_iqr` | IQR of ln f0 over the clip's voiced frames |
| `f0_cv` | 1.4826·MAD of ln f0 within a segment |
| `fm_rate`, `fm_depth` | rate (Hz) and amplitude (cents) of the sinusoid, rate on a 1–12 Hz grid in 0.25 Hz steps restricted to ≥ 1 full period in the track, that best fits (least squares, jointly with a linear trend) the segment's f0 track in cents re its median; needs ≥ 8 voiced frames |
| `h2`..`h6` | median over voiced frames of 10·log10(P(H_k)/P(H1)) (dB); NaN if k × segment median f0 > 3600 Hz |
| `hslope` | least-squares slope of (0, h2, …, h6) on log2 k (dB/octave), ≥ 3 points |
| `hcent` | median over frames of Σ_{k=1..4} k·a_k / Σ a_k, a_k = amplitude of H_k; NaN if 4 f0 > 3600 Hz |
| `w2`..`w6`, `wslope`, `wcent` | the same on SNR_k = P(H_k)/NB(k f0), i.e. each harmonic re the local noise floor at its own frequency |
| `inharm` | median over frames with H1 ≥ 8 dB of mean_{k=2..4, ≥ 6 dB}(f_k/(k·f_1) − 1), per mille |
| `lnq1` | median over frames with H1 ≥ 8 dB of ln(f_1 / −3 dB bandwidth of the H1 peak) |
| `am_rate`, `am_depth` | as FM, on the track of 10·log10 of the summed power of H1..H4 (dB) |

## 5. Channel normalisation: three variants (and one ablation)

- **R (raw):** all 16 features. Harmonic levels re H1 are ratios within a
  clip, but they still carry the phone's frequency response
  |G(k f0)|²/|G(f0)|² and the room's colouring.
- **W (noise-whitened):** `h*`, `hslope`, `hcent` replaced by the
  noise-referenced `w*`, `wslope`, `wcent`. If the noise floor is acoustic,
  it passes through the same channel G as the mosquito, so
  SNR_k = |G|²P_k/(|G|²N_k) = P_k/N_k: any linear phone/room colouring
  cancels exactly (it does not if the floor is electronic or codec noise; the
  room's own noise spectrum shape remains).
- **I (channel-invariant subset):** `lf0`, `f0_iqr`, `f0_cv`, `fm_rate`,
  `fm_depth`, `inharm`, `lnq1`, `am_rate`, `am_depth`. Frequencies, frequency
  ratios, bandwidths relative to frequency, and the time course of a
  narrowband component's level are unchanged by any linear time-invariant
  channel and by gain (not by automatic gain control, noise suppression or a
  wrong sample clock).
- **F (ablation only, never selected):** `lf0` alone in the same models,
  to tell gains from features apart from gains from the model or the
  estimator.
- The common 8 kHz analysis (§4.1) removes the sample rate itself, and
  anything above 4 kHz, as a device/domain marker.

The unit tests on synthetic clips check: harmonic levels, slope, centroid,
FM and AM rate and depth, inharmonicity, Q, identical features at 8/44.1/48
kHz, gain invariance of every feature, invariance of W and I (and not R) to a
first-order channel filter applied to tone and noise together.

## 6. Models (at most 3 families) and hyperparameter grids

scikit-learn 1.9.1 in `/home/user/.mn-venv`, `random_state = 0`, every class
weighted by n / (K · n_c) on the fitting rows (balanced), since the endpoint is
balanced accuracy.

| family | preprocessing | fixed | grid |
|---|---|---|---|
| multinomial logistic regression (LR) | median imputation + missing indicators, standardisation | lbfgs, max_iter 3000 | C ∈ {0.01, 0.1, 1, 10} |
| gradient-boosted trees (HGB, `HistGradientBoostingClassifier`) | none (NaN native) | max_iter 100, min_samples_leaf 20, l2 1.0, no early stopping | learning_rate ∈ {0.05, 0.2} × max_leaf_nodes ∈ {7, 31} |
| small MLP (`MLPClassifier`) | as LR | adam, lr 1e-3, batch 256, max_iter 200, no early stopping | hidden ∈ {(32), (64, 32)} × alpha ∈ {1e-3, 1e-1} |

36 candidate pipelines (3 variants × 12 settings). Tie order (first wins):
variant I, W, R; family LR, HGB, MLP; grid in the order listed.

## 7. Folds (all from `tools/real/splits.js`, through `tools/real/mv-benchmark.js`)

Outer folds are leave-one-group-out (`splits.js` `cvFolds` via
`benchmark-eval.js` `groupFolds`), held out in sorted group order:

- **(a) leave-one-site-out**, set A, group = site.
- **(b) leave-one-domain-out**, set B, group = domain (D1..D5).
- **(c) leave-one-device-out**, set A clips with a labelled device
  (not "unknown"), group = device.

**Inner folds** (hyperparameter, family and variant choice) use the same group
key over the outer fold's training rows only (`cvFolds` again), the training
groups dealt round-robin in sorted order into min(5, n_groups) folds. No group
is on both sides of any outer or inner fold, and the evaluator
(`tools/real/mv_eval.py`) never builds a fold itself.

**Selection, inside each outer fold.** Each of the 36 pipelines is scored by
inner CV: predictions pooled over the inner folds, balanced accuracy over the
inner-test rows whose class occurs in that inner fold's training rows. The
best setting of each (variant, family) is refitted on the whole outer
training set (9 "per-pipeline" models); the overall best of the 36 is the
**selected** multivariate identifier of that fold. The test site/domain/device
is never used for any choice.

## 8. Endpoints

**Balanced accuracy** = mean over the true classes present of the recall,
computed on predictions pooled over all outer folds.

**Evaluable rows** = covered clips whose class occurs in the training rows of
their outer fold (no model can name a class it has never seen; both models
are scored on exactly these rows).

**Primary endpoints (4):** balanced accuracy of the selected multivariate
identifier and of the comparator, on evaluable rows, for

- species (9 classes) and genus (3 classes),
- on (a) and (b).

**Success criterion.** For each primary endpoint, success means:

- gain = bacc(selected) − bacc(comparator) ≥ **5 points**, and
- the 95 % percentile cluster-bootstrap CI of the gain (B = 2000, seed
  20261206, the evaluable rows' clusters resampled with replacement, both
  models' held-out predictions fixed) **excludes 0**.

Clusters are recordings in set A and domains in set B (5 clusters: the finest
unit known never to be split; this CI will be wide).

**"Beats f0-only"** iff success on BOTH (a) and (b) at the same taxonomic
level, for at least one level (species or genus).

**Reported for every endpoint:** both balanced accuracies and the gain with
its CI, chance (1/K over the classes present), number of rows, recordings and
groups, the per-held-out-group values, and the same on ALL covered rows
(unseen classes counted wrong; Part C's convention, so 13.5 % etc. are
comparable). The selected (variant, family, setting) per fold is reported.

**Secondary endpoints and analyses** (reported, not part of the criterion):

1. (c) leave-one-device-out, species and genus, as the primary ones.
2. Each of the 9 (variant, family) pipelines with inner-tuned settings, on
   (a), (b) and (c), with the gain's CI.
3. Ablation F (`lf0` only, the 3 families, inner-tuned) on (a) and (b).
4. Calibration: expected calibration error (15 equal-width bins of the top-1
   probability) of the selected identifier and of the comparator, on the
   evaluable rows of (a) and (b).
5. Sex (female vs male), if the labels allow (≥ 5 recordings of each sex):
   - primary sex analysis: HumBugDB clips with a sex label at Ifakara on the
     tascam recorder (one site, one device, both sexes);
   - also all sexed clips of set A;
   - outer folds: 5 folds by recording (`cvFolds(…, 'track')` keyed by the
     recording); inner folds: the other 4 folds; selection as §7;
   - comparator `GaussianF0` on sex; CI by recording.
6. For (b), a clip-level (i.i.d.) bootstrap CI of the gain as a sensitivity
   analysis; it ignores the unknown recordings and is anti-conservative.

## 9. Confound checks

1. **Shortcut learning: can the features predict the site, device or
   domain?**
   - Fixed HGB (learning_rate 0.1, max_leaf_nodes 31, max_iter 100,
     balanced), on each of R, W, I and F.
   - Targets: set A site and labelled device, with 5 folds by recording
     (`cvFolds(…, 'track')` keyed by the recording); set B domain, with 5
     folds by clip (the recordings are unknown, so this one is optimistic).
   - Reported: balanced accuracy against 1/K, overall and within species. The
     within-species value is the mean over species present in ≥ 2 groups of
     (bacc − 1/K_s), the model refitted within each species.
   - Reading, fixed now: a variant whose within-species margin exceeds F's by
     ≥ 10 points carries recording-channel information beyond f0, and its
     gains under (a)/(b) must be read with that in mind.
2. **Sites/devices with ≥ 2 species.**
   - (a′) = (a) and (c′) = (c), restricted to covered clips from sites
     (devices) that hold ≥ 2 of the nine species, in training and test alike,
     so no site (device) is a proxy for a species.
   - The full nested procedure is re-run; both models are reported with the
     gain's CI, at species and genus level.
3. **Label-permutation null within groups.**
   - N = 40 permutations (seed 20261206), for (a) and (b), species and genus.
   - (a): the species labels of (recording, species) blocks are permuted
     among the blocks of the same site; genus follows the permuted species.
   - (b): species labels are permuted among the clips of the same domain.
   - In each outer fold, the configuration selected in the real run is
     refitted on the permuted training labels and scored on the evaluable
     rows (under the permuted labels). The comparator is treated the same
     way.
   - Reported: null mean and 95th percentile of each model's balanced
     accuracy and of the gain, and p = (1 + #{null ≥ observed}) / (1 + N).
   - A real gain should exceed the null gain distribution.

## 10. Tools and outputs

- `tools/multivariate/features.js`: the extractor. It makes no grouping
  choice; it is in `tools/multivariate/` because it is a pure per-clip
  library, not a real-data tool.
- `tools/real/mv-benchmark.js`: items, Part C f0, features, all folds (from
  `splits.js`) and the comparator, written to one table outside the
  repository (per-clip values of third-party data are never committed).
- `tools/real/mv_eval.py`: nested CV, bootstrap, confound checks, null and
  calibration from that table; run with `/home/user/.mn-venv/bin/python -I`.
- `tools/real/results/multivariate-summary.json`: summary only (< 1 MB).
- `docs/MULTIVARIATE.md`: the report.
- If the criterion is met: a JavaScript prototype of the extractor for the
  app, tested against this reference, and an integration plan. If it is not
  met: a plain statement and its implications.

## Deviations

None yet.
