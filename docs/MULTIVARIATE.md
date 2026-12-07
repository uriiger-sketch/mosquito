# Part F: a multivariate spectro-temporal identifier against f0 alone, on unseen sites, phones and domains

Pre-registration: `docs/MULTIVARIATE_PREREG.md`. Every number here comes from
one run of the registered analysis, `tools/real/mv_eval.py`. Its summary is
`tools/real/results/multivariate-summary.json`; the commands are in §9.

## 1. Bottom line

**The pre-registered criterion is not met.** The multivariate identifier does
not beat the f0-only classifier on any of the four primary endpoints.

| primary endpoint | f0-only (Part C) | multivariate (selected by inner CV) | gain [95 % cluster-bootstrap CI] | success? |
|---|---:|---:|---|---|
| (a) new **site**, 9 species | 21.7 % | 8.5 % | **−13.2** [−15.0, −11.5] | no |
| (a) new **site**, 3 genera | 33.8 % | 30.0 % | **−3.8** [−6.4, −1.2] | no |
| (b) new BioDCASE **domain**, 9 species | 21.2 % | 24.7 % | **+3.5** [−8.9, +10.3] | no |
| (b) new BioDCASE **domain**, 3 genera | 39.8 % | 34.1 % | **−5.7** [−9.8, +30.9] | no |

- Chance is 1/K: 12.5 % for (a) species (8 classes can be scored), 11.1 %
  for (b) species and 33.3 % for genus.
- Success needed a gain of ≥ 5 points with a CI excluding 0, on both (a) and
  (b), at one taxonomic level. No endpoint has that.
- On new sites the multivariate identifier is **worse** than f0 alone, and at
  or below chance. On new domains it gains 3.5 points for species and loses
  5.7 for genus; neither CI excludes 0.
- Even with hindsight, none of the 9 (variant, family) pipelines reaches
  +5 points with a CI above 0 on (a) or (b) (§5.2).
- **Why, from the confound checks (§6).**
  - The extra features predict the site, the phone and the domain much
    better than f0 does, even within a species.
  - When the site is new, the models do no better than models trained on
    labels permuted within each site.
  - The extra parameters describe the room and the phone more than the
    mosquito, as the BioDCASE baseline CNN's collapse from 0.879 to 0.185
    warned.

## 2. Registration, timeline and deviations

| when (UTC, 2026-12-06) | what | commit |
|---|---|---|
| 18:01:21 | pre-registration, feature extractor, synthetic tests, data/fold driver | `850fbc1` |
| 18:10:26 | evaluator (`tools/real/mv_eval.py`) and its test | `c283dea` |
| 17:57–19:41 | per-clip Part C f0 and features: coverage only, no fold, no score | — |
| 19:42 | table with folds and the comparator's held-out predictions | — |
| 19:55 | first outer-fold score (a)/species, in the run's log | — |

**Deviations: none.** The prereg's *Deviations* section is empty.

Two implementation details are not spelled out in the prereg; neither changes
any information a model sees:

- The imputer keeps a column that is empty in a fold, as zeros
  (`keep_empty_features`).
- scikit-learn convergence and batch-size warnings are silenced.

The comparator in the table was re-derived independently in Python from the
same folds; it agrees with Part C's `GaussianF0` on 100 % of the held-out
predictions in all six scheme × task cells.

## 3. Data

| | set A: HumBug + Abuzz + HumBugDB | set B: BioDCASE 2026 Task 5 (dev) |
|---|---|---|
| labelled clips of the nine species | 7960 | 10,908 (≤ 1000 per species × domain, seeded) |
| with a Part C f0 | 6203 | 9057 |
| **covered** (f0 and features) | **6089 (76.5 %)** | **8894 (81.5 %)** |
| audio covered | 13.7 h, clip median 5 s | 11.7 h, clip median 0.63 s |
| recordings | 1796 | 5 (recording = domain) |
| sites / domains | 11 sites | 5 domains |
| devices | 16 labelled (5 clips unknown) | — (domain) |
| sample rates of covered clips | 44.1 kHz 3768, 8 kHz 2223, 48 kHz 98 | 8 kHz 7631, 44.1 kHz 1252, 48 kHz 11 |

- **Sources of set A (covered clips).**
  - HumBugDB Zenodo audio: 3396 clips (downloaded 2026-12-06,
    4,055,443,016 B, MD5-verified).
  - Abuzz: 2584 windows of 5 s.
  - MozzBNN copies of the CDC culture recordings and Oxford R4: 104
    segments, used in place of their Zenodo copies so the 284.5 Hz room line
    is masked as in Part C.
  - HumBug platform *An. arabiensis*: 5 pieces.
- **Sites (a).** Abuzz phone-comparison lab (unnamed), Auburn, CDC Atlanta
  (HumBug and Abuzz together), Ifakara, LSTMH London, Oxford Zoology,
  San Mateo MVCD, UC Davis, USAMRU-K, Pu Teuy field site (Thailand), and
  HumBug "unknown".
- **Devices (c).** Alcatel, Alcatel 4009X, Alcatel 4015X, Huawei866C, Nexus,
  Nokia5235, Nokia6555B, T209, Telinga, Xperia, iPhone4C, iPhone4S, iPhone6,
  itel A16, olympus, tascam.
- **Why clips are not covered.** In set A, 1751 had no tonal frame or too few
  confident frames for Part C's f0, and 114 had too few voiced frames for the
  features. In set B, the figures are 1837 and 163.

Covered clips per species, with their recordings and sites (set A) or domains
(set B):

| species | set A clips (recordings, sites) | set B clips (domains) |
|---|---|---|
| *Ae. aegypti* | 409 (68, 4) | 1216 (4) |
| *Ae. albopictus* | 235 (8, **1**) | 1177 (4) |
| *An. arabiensis* | 2237 (909, 3) | 1847 (2) |
| *An. dirus* | 293 (85, 3) | 121 (2) |
| *An. gambiae* | 782 (232, 5) | 1210 (2) |
| *An. minimus* | 388 (57, 3) | 336 (4) |
| *An. stephensi* | 425 (59, 3) | 324 (4) |
| *Cx. pipiens* | 624 (333, 2) | 1103 (4) |
| *Cx. quinquefasciatus* | 696 (50, 3) | 1560 (3) |

*Ae. albopictus* was recorded at CDC only. It cannot be scored when CDC is
held out, so (a) species has 8 scorable classes and 5854 evaluable clips.

**Licences.**

- HumBugDB (Kiskin et al., NeurIPS 2021): Zenodo 4904800, CC BY 4.0;
  metadata MIT, GitHub `5065675`.
- BioDCASE 2026 Task 5 development set: Zenodo 19095788, CC BY 4.0.
- Abuzz (Mukundarajan et al. 2017, *eLife* 6:e27854): Zenodo 4964774, CC0 1.0.
- MozzBNN copies (HumBug, MIT repository; HumBugDB data CC BY 4.0) and the
  HumBug classification-platform file (no licence stated): evaluation only.

No audio, and no per-clip feature value of any of these, is in the
repository.

## 4. Method in one paragraph

Each clip's Part C f0 (`clipF0`) anchors a dense per-frame f0 track at a
common 8 kHz (128-ms frames, 32-ms hop). From it come 16 features
(`tools/multivariate/features.js`):

- f0 median, IQR and within-segment CV;
- FM rate and depth;
- H2–H6 re H1, harmonic slope and centroid;
- inharmonicity;
- H1 Q;
- AM rate and depth.

They come in three channel variants:

- **R**: raw;
- **W**: each harmonic referred to the local noise floor at its own
  frequency, which cancels any linear phone/room colouring of acoustic noise;
- **I**: only features unchanged by any linear channel (frequency, ratios,
  bandwidth, modulation).

Three model families (multinomial LR, gradient-boosted trees, a small MLP),
each with a 4-point grid, give 36 candidate pipelines. Within each outer fold
they are scored by inner grouped CV over the training groups (same grouping,
≤ 5 folds), and the best one is the "selected" identifier.

The comparator is Part C's `GaussianF0` (one log-normal per class on the Part
C f0, equal priors), on the same folds and clips. Every fold comes from
`tools/real/splits.js` (`cvFolds`); the evaluator reads folds and never makes
one. Balanced accuracy is scored on predictions pooled over the outer folds,
on clips whose class occurs in the fold's training data.

## 5. Results

### 5.1 Per held-out group (balanced accuracy, %)

**(a) Leave-one-site-out, species.** The 11 folds chose a mix: W/LR ×3,
R/LR ×4, I/HGB ×2, I/LR, I/MLP.

| held-out site | clips | species | f0-only | multivariate |
|---|---:|---:|---:|---:|
| Abuzz phone-comparison lab | 1057 | 4 | 7.2 | 11.6 |
| Auburn | 58 | 1 | 0.0 | 8.6 |
| CDC Atlanta | 1024 | 7 | 15.8 | 9.7 |
| Ifakara | 2486 | 4 | 15.5 | 6.7 |
| LSTMH London | 16 | 2 | 9.1 | 0.0 |
| Oxford Zoology | 592 | 1 | 41.4 | 14.0 |
| San Mateo MVCD | 213 | 2 | 41.9 | 16.6 |
| UC Davis | 73 | 1 | 0.0 | 2.7 |
| USAMRU-K | 215 | 1 | 57.2 | 7.4 |
| Pu Teuy field site | 115 | 2 | 0.0 | 0.0 |
| HumBug unknown | 5 | 1 | 0.0 | 20.0 |

The best inner leave-sites-out score in each outer fold was 0.11–0.14 for
species (chance 0.11–0.125; all 36 pipelines spanned 0.05–0.14). The
selection had nothing clearly better than chance to choose from.

**(b) Leave-one-domain-out, species.** The 5 folds chose W/HGB ×4 and I/MLP ×1.

| held-out domain | clips | species | f0-only | multivariate |
|---|---:|---:|---:|---:|
| D1 | 2250 | 9 | 14.9 | 29.1 |
| D2 | 543 | 4 | 31.5 | 58.3 |
| D3 | 494 | 5 | 22.4 | 38.0 |
| D4 | 168 | 5 | 32.0 | 23.3 |
| D5 | 5439 | 6 | 30.3 | 14.6 |

The multivariate identifier wins on three domains and loses on the largest
(D5, the 0.63-s clips). The pooled gain is small, and with 5 clusters its CI
is wide.

- **Genus.** (a): f0-only 33.8, multivariate 30.0. (b): 39.8 vs 34.1. The
  per-group tables are in the JSON.
- **Unseen classes counted wrong** (Part C's convention): (a) species
  f0-only 19.3 % vs multivariate 7.5 % (chance 11.1 %). With HumBugDB's
  sites added, f0-only on new sites is 19.3 %, up from Part C's 13.5 %.

### 5.2 Every pipeline (inner-tuned settings), balanced accuracy % (gain vs f0-only)

| pipeline | (a) species | (a) genus | (b) species | (b) genus | (c) species | (c) genus |
|---|---:|---:|---:|---:|---:|---:|
| I / LR | 8.6 (−13.1) | 27.5 (−6.2) | 23.4 (+2.2) | 30.2 (−9.6) | 19.8 (−5.6) | 36.6 (−5.3) |
| I / HGB | 10.1 (−11.5) | 28.3 (−5.4) | 22.8 (+1.6) | 32.1 (−7.7) | 25.2 (−0.2) | 36.7 (−5.2) |
| I / MLP | 9.8 (−11.9) | 27.9 (−5.8) | 25.0 (+3.8) | 32.7 (−7.1) | 24.6 (−0.9) | 38.2 (−3.7) |
| W / LR | 9.8 (−11.9) | 26.8 (−7.0) | 22.9 (+1.7) | 30.1 (−9.7) | 20.6 (−4.8) | 34.6 (−7.3) |
| W / HGB | 8.5 (−13.2) | 27.4 (−6.3) | 26.0 (+4.8) | 38.6 (−1.2) | 23.4 (−2.0) | 38.3 (−3.6) |
| W / MLP | 9.1 (−12.6) | 35.4 (+1.7) | 23.0 (+1.8) | 34.5 (−5.3) | 22.4 (−3.0) | 41.3 (−0.6) |
| R / LR | 6.7 (−15.0) | 31.9 (−1.9) | 20.9 (−0.3) | 33.5 (−6.3) | 18.7 (−6.7) | 40.0 (−1.9) |
| R / HGB | 9.2 (−12.5) | 34.2 (+0.4) | 23.6 (+2.4) | 33.9 (−5.9) | 21.6 (−3.8) | 41.4 (−0.5) |
| R / MLP | 8.0 (−13.7) | 36.1 (+2.3) | 21.5 (+0.3) | 35.0 (−4.8) | 20.3 (−5.1) | 44.3 (+2.4) |
| **f0-only (Part C)** | 21.7 | 33.8 | 21.2 | 39.8 | 25.4 | 41.9 |

The largest gains are +4.8 [−5.9, +12.2] (W/HGB, (b) species) and +2.3
[−0.3, +5.0] (R/MLP, (a) genus). The CIs of all 54 cells are in the JSON.

### 5.3 Secondary endpoints

- **(c) Leave-one-device-out** (16 devices, 6084 clips):
  - species: f0-only 25.4 %, multivariate 23.2 %, gain −2.3 [−4.6, −0.3];
  - genus: 41.9 % vs 35.1 %, gain −6.8 [−13.0, −1.4].
- **Ablation F** (the same three families, inner-tuned, on `lf0` alone):

  | | species (a) | genus (a) | species (b) | genus (b) |
  |---|---:|---:|---:|---:|
  | flexible models on f0 alone | 13.3 | 30.5 | 14.6 | 43.5 |
  | the same models with the features (selected) | 8.5 | 30.0 | 24.7 | 34.1 |
  | f0-only comparator (log-normal per class) | 21.7 | 33.8 | 21.2 | 39.8 |

  - The flexible models lose to the one-parameter comparator even on f0
    alone: −8.4 and −6.6 points for species.
  - On new sites the features then cost a further 4.8 points.
  - On new domains the features add 10.1 points over the same models on f0
    alone. Most of that only recovers what the comparator's strong prior
    already gives.
  - For genus on new domains, f0 alone in the flexible models beats the
    comparator, by +3.7 [+0.9, +15.2].
- **Calibration** (expected calibration error, 15 bins; lower is better):

  | | (a) species | (a) genus | (b) species | (b) genus |
  |---|---:|---:|---:|---:|
  | multivariate | 0.23 | 0.31 | 0.48 | 0.45 |
  | f0-only | 0.17 | 0.11 | 0.04 | 0.14 |

  The multivariate identifier is confidently wrong on new sites and domains.
- **Sex** (female vs male, 5 folds by recording):
  - Ifakara, tascam recorder: 1343 ♀ / 27 ♂ clips in 862 / 18 recordings;
    f0-only 84.5 %, multivariate 83.1 %, gain −1.4 [−7.4, +2.7].
  - All sexed clips: 85.3 % vs 83.5 %, gain −1.9 [−6.5, +3.8].
  - f0 separates the sexes well (males fly at ≈ 1.4× f0), and the features
    add nothing. The male clips are few, and the labels are cup annotations.
- **BioDCASE, clip-level bootstrap** (anti-conservative; ignores the unknown
  recordings): species gain CI [+2.2, +4.7], genus [−7.1, −4.2]. Even so,
  the species gain stays under 5 points.

## 6. Confound checks

### 6.1 Shortcut learning: what else do the features predict?

Method:

- fixed gradient-boosted trees;
- 5 folds by recording (set A) or by clip (set B, optimistic);
- balanced accuracy against chance 1/K;
- "within species" = mean over species of (balanced accuracy − 1/K), the
  model refitted within each species.

| target | chance | R | W | I | F (f0 only) | within-species margin R / W / I / F |
|---|---:|---:|---:|---:|---:|---|
| site (11) | 9.1 | 48.1 | 44.6 | 37.6 | 27.1 | 27.6 / 26.5 / 23.5 / 15.5 |
| device (16) | 6.2 | 49.3 | 39.2 | 30.8 | 19.3 | 28.8 / 19.1 / 12.8 / 5.3 |
| BioDCASE domain (5) | 20.0 | 76.7 | 73.5 | 65.3 | 36.4 | 41.7 / 39.4 / 35.6 / 20.6 |

The registered reading: a variant carries recording-channel information
beyond f0 if its within-species margin exceeds F's by ≥ 10 points.

- **R** does, for site (+12.1), device (+23.5) and domain (+21.1).
- **W** does, for site (+11.0), device (+13.8) and domain (+18.8).
- **I** does for domain (+15.0), but not for site (+8.0) or device (+7.5).

Noise-referencing (W) and restricting to channel-invariant quantities (I)
reduce the channel signature but do not remove it. Within one species, the
features still tell rooms, phones and BioDCASE domains apart far better than
f0 does. That is what a model learns when species and site are confounded.

### 6.2 Only sites and devices with ≥ 2 species

The full nested procedure was re-run on the restricted subsets.

| | clips (groups) | f0-only | multivariate | gain [CI] |
|---|---|---:|---:|---|
| (a′) sites with ≥ 2 species, species | 4911 (6 sites) | 18.6 | 12.1 | −6.4 [−9.0, −2.6] |
| (a′) same, genus | 5146 (6 sites) | 46.8 | 25.7 | −21.1 [−24.5, −17.2] |
| (c′) devices with ≥ 2 species, species | 4113 (11 devices) | 29.4 | 30.6 | +1.1 [−1.8, +3.8] |
| (c′) same, genus | 4113 (11 devices) | 33.6 | 44.2 | **+10.6 [+1.6, +17.7]** |

- **New sites.** Restricting to multi-species sites does not rescue the
  multivariate identifier.
- **New phones.** The one positive result is genus on phones that recorded
  ≥ 2 species. Holding a phone out still leaves its room, colony and
  sessions in training: the unnamed Abuzz lab recorded every species on
  every phone. So this is what richer features do when the site is NOT new.
  It is secondary, and the stricter site test (a′) contradicts it.

### 6.3 Label permutation within groups (N = 40)

Labels were permuted within each group, and the per-fold selected
configurations refitted on them. Values are balanced accuracy, %.

| | observed | null mean | null 95th pct. | p |
|---|---:|---:|---:|---:|
| (a) species, multivariate | 8.5 | 11.3 | 14.7 | 0.93 |
| (a) species, f0-only | 21.7 | 17.3 | 23.6 | 0.10 |
| (a) species, gain | −13.2 | −6.0 | −2.8 | 1.0 |
| (a) genus, multivariate | 30.0 | 32.6 | 36.1 | 0.90 |
| (a) genus, f0-only | 33.8 | 33.5 | 36.9 | 0.46 |
| (b) species, multivariate | 24.7 | 14.4 | 16.0 | 0.024 |
| (b) species, f0-only | 21.2 | 15.7 | 17.2 | 0.024 |
| (b) species, gain | +3.5 | −1.3 | +1.2 | 0.024 |
| (b) genus, multivariate | 34.1 | 31.9 | 33.3 | 0.024 |
| (b) genus, f0-only | 39.8 | 37.9 | 40.1 | 0.10 |

- **New sites.** The multivariate identifier does no better than models
  trained on labels shuffled among the recordings of each site. Its
  held-out score is explained by site structure alone.
- The f0-only comparator is only marginally above its own null (p = 0.10).
  Its null mean of 17.3 % is above chance because single-species sites keep
  their labels.
- **New domains.** Both models, and the species gain, exceed their nulls
  (p = 0.024, the smallest value 40 permutations allow). The 3.5-point
  species gain on domains is real signal, but it is small and short of the
  registered 5 points.

## 7. Verdict and the answer to Albert

**Verdict against the pre-registered criterion: not met.**

- The multivariate identifier does not beat f0-only identification on
  recordings from sites, phones or domains it has never seen.
- On new sites it is worse than f0 alone (−13.2 points for species, −3.8 for
  genus) and indistinguishable from a site-permutation null.
- On new BioDCASE domains it gains +3.5 points for species (CI −8.9 to
  +10.3) and loses 5.7 for genus.
- It is worse calibrated than f0 alone everywhere.

**Answer to Albert.**

> On 6089 clips from 1796 recordings at 11 sites, and on 8894 BioDCASE clips
> in 5 domains, a pre-registered identifier built from 16 spectro-temporal
> parameters did not beat a one-parameter wingbeat-frequency classifier on
> unseen sites (species 8.5 % vs 21.7 %, chance 12.5 %) or unseen domains
> (24.7 % vs 21.2 %, chance 11.1 %; the gain's CI includes 0). Your bet
> stands. So does your condition, with a twist: in these recordings the
> extra parameters carry more about the room and the phone than about the
> mosquito, so success needs recordings that cross species with sites and
> phones, not richer features alone.

**What it means for the app.**

- **No multivariate identifier.** Do not ship one, and do not port
  `tools/multivariate/features.js` into the app. A model that names a
  species with confidence (ECE 0.23–0.48) and is right less often than f0
  alone would make the map worse.
- **Species names.** Per-detection species names stay unsupported. Part C
  showed the shipped catalogue is at or below chance, and this part shows
  that richer per-clip features do not rescue identification on a new
  phone in a new room. At most, a genus-level hint, refitted to measured f0
  and labelled as uncertain.
- **What the evidence supports** (`docs/INNOVATION.md` §3, §9):
  - presence detection;
  - **population composition** from many detections (the mixture on ln f0,
    with the identifiable-partition rule and per-group uncertainty), not
    per-insect identity.
  - The composition approach rests on f0 distributions, which transfer
    between sites at least as well as anything tested here.
  - It needs the f0 components refitted on measured data (Part C §6; the
    catalogue's *Anopheles* centres are far off).
- **Data that would change this verdict.** Lab recordings that cross species
  with phones and rooms: several species in the same room on the same
  phones, and the same species on several phones in several rooms, with
  temperature and sex logged (`docs/LAB_PROTOCOL.md`). Only such data can
  separate a species signature from a channel signature. Today's corpora
  confound them: most species come from one or two labs, each with its own
  phones.

## 8. Limits

- **Lab colonies, cups and cages.** None of these is free flight in a home.
  Temperature is unknown everywhere, and sex is known for few clips.
- **BioDCASE recordings are not identified**, so its CI rests on 5 domains
  and is wide. The clip-level CI is anti-conservative.
- **Coverage selects tonal clips**: 76.5 % of set A and 81.5 % of set B. The
  same clips are used for both models.
- **One feature set.** It was fixed in advance and is implementable on a
  phone. A learned representation such as a CNN on spectrograms was not
  tested here. The BioDCASE organisers' own CNN falls to 0.185 on unseen
  domains (`docs/BENCHMARK.md` §2.4), close to this multivariate identifier
  (0.247) and to f0 alone (0.212).
- **Few groups.** Several species occur at only 2–3 sites, and
  *Ae. albopictus* at one. Each held-out site's score rests on 1–7 species.

## 9. Reproduce

```sh
DEST=/home/user/mosquito-real-data
tools/real/fetch-zenodo.sh "$DEST" humbugdb                 # 4.06 GB, resumable, MD5-verified (biodcase, abuzz: Part C)
MV_SCRATCH=/tmp/mn-multivariate node tools/real/mv-benchmark.js --jobs 4   # Part C f0 + features (≈ 1.7 h on 4 cores), folds, comparator → table outside the repo
/home/user/.mn-venv/bin/python -I tools/real/mv_eval.py --table /tmp/mn-multivariate/table-3cce79e736.json \
    --work /tmp/mn-multivariate/work --jobs 4 --json tools/real/results/multivariate-summary.json   # ≈ 1.8 h on 4 cores
node --test tests/mv-features.test.js tests/mv-benchmark.test.js tests/mv-eval.test.js
```

- Method version (cache key) `3cce79e736`: Part C `TONAL` and `estimateF0`
  settings, `MV`, the variants.
- scikit-learn 1.9.1, NumPy 2.5.5, Python 3.13.
- The evaluator's run took 6375 s.
