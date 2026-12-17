# Wingbeat catalogue refit, male model, detector band and claims policy

Public data only: the labelled recordings of the benchmark (tools/real/SOURCES.md:
HumBugDB recordings CC BY 4.0, Abuzz CC0 1.0, BioDCASE 2026 Task 5 development
set CC BY 4.0) and published literature. No other data were used.

## 1. Rules stated before the measurements they govern

Changing any of these after seeing the numbers they decide would be a new
analysis and is reported as such.

### 1.1 Catalogue refit (`tools/real/catalogue-fit.js`, constants `RULES`)

Fixed in the code before the first run:

- A **unit** is one species at one site (BioDCASE: one domain). Units with
  fewer than 20 clips with an f0 are not fitted (their clips are still scored).
- Per unit, a three-component mixture of ln f0: female N(μ, s²), male
  N(μ + ln r, s² + MALE_RATIO_SD²) with r the genus' published male/female
  ratio (js/species.js; not fitted), and a uniform outlier component over the
  f0 band (250–1100 Hz). MAP-EM, Dirichlet prior (3, 1, 1) on the weights, so a
  one-mode unit defaults to female. Sex-labelled clips keep their sex. The
  **lower** component is the female, because males beat faster than females
  of the same species in every genus measured (§3).
- **Octave rule**: a unit whose female centre lies within ±12 % of an octave
  from the median of its species' other units, and more than 3 robust SD
  (1.4826 × MAD of their ln centres, floored at 0.05) away, is flagged. If more
  than half of its clips show the harmonic signature of an estimator octave
  error (H2 above H1, or a line ≥ 6 dB at f0/2), its centre is corrected by an
  octave; otherwise the discrepancy is not the estimator's and the unit is
  left out of the fit. It is never left out of the scoring.
- **Random effects** per catalogue entry: centre = mean of the unit female
  centres (ln f0); spread² = mean within-unit female variance + between-unit
  variance (method of moments: variance of the centres minus their mean
  sampling variance, floored at 0).
- **Temperature**: the recordings are lab colonies; their room temperature is
  ASSUMED 27 ± 1 °C (lab-to-lab SD 1 °C). The catalogue `freq` is the centre
  at 26 °C: e^centre / (1 + β·(27 − 26)), β = 0.015. The app adds its own
  room-temperature variance (β·σ_T)² at use, so the lab-to-lab part (β·1)² is
  subtracted from the between-unit variance — it is not counted twice.
- Entries without public data keep their literature centre; their spread is
  widened, in quadrature, by the median between-unit SD of the measured entries.
- **Validation**: nested leave-one-site-out. Every clip is scored by a
  catalogue fitted without its site (domain). The two bodies (HumBug + Abuzz;
  BioDCASE) are never pooled for validation, because BioDCASE may contain the
  same recordings; a fold trains on its own body only.

Added after the first fit (its unit table, §2), before any validation number
of that run was read:

- **One-mode sex rule**: an unsexed unit (fewer than half its clips
  sex-labelled) whose minor mixture component holds < 20 % of its clips cannot
  tell its own sex. It is read as females unless that reading lies > 3 robust
  SD above its species' other units while the male reading (centre − ln r)
  lies within 3 SD; then it is read as males.

### 1.2 Claims policy

- A level (species, genus) is presented as an identification only if, on
  held-out sites, the class-balanced precision of its claims is ≥ 80 % at a
  posterior threshold θ whose coverage is ≥ 5 % of reportable clips, in BOTH
  bodies. Class-balanced: every true class carries equal total weight, so an
  over-recorded colony cannot buy precision.
- θ is chosen by nested grouped CV: for each held-out group, θ is the smallest
  value on the grid 0.50, 0.51, …, 0.99, 0.995 that reaches the target on the
  other groups' out-of-fold scores (each scored without its own group and
  without the held-out one). The held-out group is then scored at that θ.
- A level that never meets the target is not presented as identification:
  the app keeps the presence-first card and says plainly that sound cannot
  tell the species (or genus).

### 1.3 Detector band, F_HI (stated before it was measured)

Candidate: raise the f0 search band's upper edge `MN_DSP.F_HI` from 900 Hz to
1100 Hz, everything else equal (the engine after the catalogue refit and the
claims change). Reason to consider it: the refit spreads put the female
populations' +2σ (temperature included) near or above 900 Hz for the highest
species, and males (1.4–1.6 × the female) at 750–1000 Hz.

1100 Hz ships only if ALL of these hold at the default sensitivity (level 3):

1. **ESC-50** (`tools/real/realdata.js`, all 2,000 clips): detection events at
   1100 Hz rise by at most 10 % relative to 900 Hz, or stay inside the exact
   Poisson 95 % interval of the 900 Hz count.
2. **Real backgrounds, leave-one-site-out** (`tools/real/tune.js sweep
   --scheme loso --side test`, level 3): the same test on the false-alarm
   events pooled over the held-out folds.
3. **Labelled Culex** (`tools/real/labelled.js`, level 3): episode recall does
   not fall (point estimate at 1100 ≥ at 900).
4. **`npm run eval:quick`**: `--check` passes, and none of the detection
   metrics gets worse than at 900 Hz: mean SNR50 not higher, pDetectLoud not
   lower, pre-onset false frames not higher, pooled false-alarm events not
   higher.

Otherwise F_HI stays 900 Hz.

### 1.4 Detector band, F_LO (stated before it was measured)

Candidate: lower the f0 search band's lower edge `MN_DSP.F_LO` from 262 Hz
to **225 Hz**, everything else equal (the engine after the onset-frame fix of
§7.1, with the current burst operating points). Reason: in the identifier's
own population model (log-normal, refit spreads, room temperature unknown:
26 ± 3.5 °C), 262 Hz is −0.80σ of *Toxorhynchites* (21 % of its females
below the band), −2.14σ of *Cs. annulata* (1.6 %), −2.25σ of
*Cx. quinquefasciatus* (1.2 %) and −2.60σ of *Ae. aegypti* (0.5 %); 225 Hz
is −2.0σ of *Toxorhynchites* (2.3 % below), the same σ the F_HI candidate
aimed at. The risk: mains harmonics (200, 240, 250 Hz), the blade-pass tones
of fans and air conditioners, and voices (adult fundamentals ≈ 85–255 Hz)
live there. Their false alarms are measured, not assumed.

225 Hz ships only if ALL of these hold at the default sensitivity (level 3),
each compared with 262 Hz on the same engine:

1. **ESC-50** (all 2,000 clips): detection events in the 1,960 non-insect
   clips rise by at most 10 %, or stay inside the exact Poisson 95 % interval
   of the 262 Hz count.
2. **Real backgrounds, leave-one-site-out** (`tools/real/tune.js sweep
   --scheme loso --side test`, fold plausibility models): the same test on
   the false-alarm events pooled over the held-out folds.
3. **Labelled Culex** (`tools/real/labelled.js`): episode recall does not
   fall.
4. **`npm run eval:quick`**: `--check` passes and no detection metric gets
   worse (mean SNR50 not higher, pDetectLoud not lower, pre-onset false
   frames not higher, pooled false-alarm events not higher).
5. **`npm test`** passes (the known symlink failure aside) — the standing
   gate that stopped F_HI, now stated.

Otherwise F_LO stays 262 Hz. Reported, not criteria: the same comparisons at
levels 1 and 2 (where a low-pitched source would show first), and the f0 and
class of every false-alarm event that one band has and the other has not.

Every number in §2–§6 was printed by one run of `tools/real/catalogue-fit.js`
(command in §10); its machine-readable summary is
`tools/real/results/catalogue-fit.json`. Fitted and assumed numbers are kept
apart in §9.

## 2. Units and the reading rules

32 units have ≥ 20 clips with an f0 (2,742 HumBug + Abuzz clips, 5,577
BioDCASE clips: the benchmark's own items, `tools/real/benchmark.js`). Four
smaller units are scored but not fitted. Within one species the units' female
centres (at the assumed 27 °C lab temperature) differ widely before the
reading rules — *Ae. aegypti* 300–596 Hz, *Ae. albopictus* 578–822 Hz,
*Cx. quinquefasciatus* 344–474 Hz; the full table is §1 of the tool's output.

Each rule fired once:

- **Octave rule — *Ae. aegypti*, UC Davis.** Female centre 300 Hz, 0.54 × the
  median of the species' other units (robust SD 0.089 in ln f0). Its clips
  show H1 10.2 dB and H2 7.1 dB above the local median and only 0.5 dB at
  f0/2; 31.5 % of its 73 clips look like a sub-harmonic pick, below the 50 %
  the rule asks for. So the discrepancy is not the estimator's: the unit is
  **left out of the fit** (it stays in the scoring). What it is remains open.
- **One-mode sex rule — *Ae. albopictus*, BioDCASE D5.** One mode at 822 Hz,
  1.36 × the median of the species' other units (> 3 robust SD 0.064); read as
  males it sits −2.5 SD from them, so it is read as **males**, female centre
  514 Hz.

## 3. The male model (literature; not fitted to these data)

`freq` is the female. A male beats at `freq × maleRatio`, with an extra
ln-scale spread `MALE_RATIO_SD`. Per genus, the geometric mean of the ratios
published for sexed recordings. No full text could be read from here, so each
value is marked with where it was read: **[a]** the paper's abstract or a
search extract of it, **[n]** news coverage of the paper, **[r]** a quotation
already in this repository. None is from the privately shared data.

| genus | ratio | sources |
|---|---:|---|
| *Anopheles* | 1.44 | *An. gambiae* females 547–556 Hz; males 751 Hz outside and 844 Hz at swarm time → 1.36 and 1.53 (Somers et al. 2022, Sci Adv 8:eabl4844) [a] |
| *Aedes* | 1.60 | *Ae. aegypti* ≈ 400 vs ≈ 600 Hz → 1.50 (Cator et al. 2009, Science 323:1077) [a]; *Ae. aegypti* 532 vs 887 Hz → 1.67 and *Ae. albopictus* 566 vs 921 Hz → 1.63 (iScience 2024, doi:10.1016/j.isci.2024.110264) [n] |
| *Culex* | 1.51 | *Cx. quinquefasciatus* 475 vs 717 Hz (Nakata et al. 2022, J R Soc Interface 19:20220285) [r]; consistent with the 3:2 harmonic convergence of *Culex* mating duets (Warren et al. 2009, Curr Biol 19:485; qualitative) |
| *Toxorhynchites* | 1.00 | males and females fly in broadly similar ranges and interact at the fundamental (Gibson & Russell 2006, Curr Biol 16:1311; Gibson, Warren & Russell 2010, JARO 11:527) — qualitative, no numeric ratio |
| other genera | 1.53 | the geometric mean of the six numeric ratios above |

Not used: a 2025 Sci Rep DOI cited earlier in this repository for
*Cx. quinquefasciatus* and *Ae. albopictus*, whose title and authors could not
be confirmed.

`MALE_RATIO_SD` = 0.10 (was 0.07): the spread of the six ratios between
studies of one genus, 0.065 in ln (**fitted**), and 0.07 for the males' own
between-individual spread beyond the females' (**assumed**: no verified sexed
spread was found), in quadrature.

Check, not used for any choice: a free male/female ratio fitted per unit with
≥ 20 % male share gives 1.29–1.80 (8 public units, seven BioDCASE and one
Abuzz, as tools/real/catalogue-fit.js prints them; *Anopheles* 1.45, 1.56,
1.59, 1.29; *Aedes* 1.50, 1.66, 1.80; *Culex* 1.45) — around the literature
values, with a spread that the 0.10 covers only roughly.

## 4. The refit catalogue

Females at 26 °C. "Within" and "between" are ln-f0 SDs; the total CV
includes both. Entries without public recordings keep their literature centre;
their CV is 0.06 widened in quadrature by the median between-unit SD of the
measured entries, 0.099.

| entry | units | freq (Hz) | within SD | between SD | total CV | freqSigma (Hz) | ±1σ band (Hz) | earlier (literature) freq |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| *An. gambiae* (`anopheles`) | 7 | **528** | 0.092 | 0.053 | 0.106 | 56.1 | 475–587 | 406 |
| *An. stephensi* | 5 | **548** | 0.084 | 0.139 | 0.162 | 88.8 | 466–644 | 388 |
| *Ae. aegypti* | 6 | **504** | 0.112 | 0.219 | 0.246 | 124.1 | 394–645 | 617 |
| *Ae. albopictus* | 4 | **576** | 0.046 | 0.098 | 0.108 | 62.3 | 517–642 | 668 |
| *Cx. quinquefasciatus* (`culex`) | 4 | **400** | 0.150 | 0.101 | 0.180 | 72.2 | 334–479 | 453 |
| *Cx. pipiens* | 5 | **614** | 0.052 | 0.078 | 0.094 | 57.7 | 559–674 | 594 |
| *Ae. japonicus* | 0 | 730 | — | — | 0.116 | 84.8 | 650–820 | 730 |
| *Ae. vexans* | 0 | 515 | — | — | 0.116 | 59.8 | 459–578 | 515 |
| *Ma. uniformis* | 0 | 570 | — | — | 0.116 | 66.2 | 507–640 | 570 |
| *Cs. annulata* | 0 | 344 | — | — | 0.116 | 39.9 | 306–386 | 344 |
| *Oc. caspius* | 0 | 548 | — | — | 0.116 | 63.6 | 488–615 | 548 |
| *Toxorhynchites* | 0 | 290 | — | — | 0.116 | 33.7 | 258–326 | 290 |

*An. gambiae* units include *An. arabiensis* (the catalogue's
`anopheles` entry stands for the *An. gambiae* complex). In js/species.js each
entry carries `freqSource` ('refit' or 'literature') and `freqLit` (the
earlier value).

The measured centres differ from the literature ones by up to 160 Hz, in both
directions, and the between-colony spread is as large as the within-colony
spread or larger: colonies of one species recorded in different labs differ by
about as much as species do. The six measured centres now lie within
400–614 Hz, four of them within 504–576 Hz.

**Sensitivity** (freq / total CV):

| entry | all units | HumBug + Abuzz only | BioDCASE only | reading rules off |
|---|---|---|---|---|
| *An. gambiae* | 528 / 0.106 | 550 / 0.100 | 512 / 0.101 | 528 / 0.106 |
| *An. stephensi* | 548 / 0.162 | 597 / 0.077 | 536 / 0.175 | 548 / 0.162 |
| *Ae. aegypti* | 504 / 0.246 | 548 / 0.077 | 484 / 0.300 | 467 / 0.302 |
| *Ae. albopictus* | 576 / 0.108 | 594 / 0.074 | 570 / 0.126 | 647 / 0.163 |
| *Cx. quinquefasciatus* | 400 / 0.180 | 398 / 0.235 | 403 / 0.185 | 400 / 0.180 |
| *Cx. pipiens* | 614 / 0.094 | 534 / 0.073 | 636 / 0.054 | 614 / 0.094 |

*Ae. aegypti* is the least stable entry: its BioDCASE D4 unit (22 clips) reads
as female 331 Hz with a 70 % male share under the *Aedes* ratio 1.60, but as
female ≈ 546 Hz under a ratio of 1.45, and the entry's centre moves from 538 to
504 Hz with it. With few clips and no sex labels, which mode is the female is
decided by the assumed ratio. This is reported, not resolved.

## 5. Validation and the claims policy

### 5.1 Accuracy, nested leave-one-site-out (no location, temperature unknown)

Balanced accuracy, % [95 % CI: cluster bootstrap over the held-out groups].
"Shipped" is the catalogue before this change (commit 2f46b07), "refit" the
catalogue fitted without the held-out group, "fitted" the benchmark's f0-only
comparator (one log-normal per class, trained on the other groups). "All 12"
is the app with no location (every species enabled); "the 6 measured" is a
diagnostic that disables the entries without data.

| body | task | species enabled | shipped | refit (nested) | fitted f0-only | chance |
|---|---|---|---|---|---|---:|
| HumBug + Abuzz (7 sites) | genus | all 12 | 29.3 [4.5–54.0] | **31.9** [5.8–41.1] | 40.3 [20.2–44.0] | 33.3 |
| | genus | the 6 measured | 30.7 [9.6–51.1] | **28.5** [5.8–42.2] | ″ | 33.3 |
| | species | all 12 | 4.9 [1.7–23.0] | **2.4** [0.5–7.6] | 16.5 [10.9–23.8] | 16.7 |
| | species | the 6 measured | 16.7 [3.8–39.6] | **13.0** [1.1–22.5] | ″ | 16.7 |
| BioDCASE (5 domains) | genus | all 12 | 38.4 [31.9–39.6] | **33.3** [32.0–33.7] | 40.2 [29.7–42.4] | 33.3 |
| | genus | the 6 measured | 33.2 [19.5–35.7] | **45.2** [40.1–51.9] | ″ | 33.3 |
| | species | all 12 | 11.9 [2.9–16.3] | **20.5** [15.9–28.4] | 33.1 [25.9–50.7] | 16.7 |
| | species | the 6 measured | 19.7 [12.9–25.0] | **29.1** [23.5–47.4] | ″ | 16.7 |

Read plainly: **on held-out sites, the refit is no better than chance for the
genus or the species in the app's own setting (all 12 species, no location),
and neither was the shipped catalogue.** With all 12 entries enabled, five
*Aedes* entries crowd 500–730 Hz and the genus posterior says *Aedes* for
most clips of every genus (refit, per-genus recall, HumBug + Abuzz and
BioDCASE: *Aedes* 87 % and 98 %, *Anopheles* 1 % and 0 %, *Culex* 7 % and
2 %). Restricted to the six measured entries, the refit beats chance on BioDCASE (genus 45.2 %, species 29.1 %) but
not on HumBug + Abuzz. Even the fitted comparator, which knows exactly the
classes it is tested on, stays within its CI of chance on HumBug + Abuzz.

### 5.2 The earlier species rule

The engine named a species at posterior ≥ 0.6 (`SPECIES_P` 0.6), and showed
the genus otherwise. On the same held-out clips:

| body | level | claims | precision, class-balanced [CI] | raw precision | coverage of reportable clips |
|---|---|---:|---|---:|---:|
| HumBug + Abuzz | species named | 126 | 0.0 [0.0–0.0] | 0.0 | 4.7 % |
| | genus shown | 2,708 | 29.3 [4.5–54.0] | 20.0 | 100 % |
| BioDCASE | species named | 60 | 0.0 [0.0–0.0] | 0.0 | 1.1 % |
| | genus shown | 5,385 | 38.1 [31.1–39.3] | 31.9 | 100 % |

**None of the 186 species claims was right** (exact binomial 95 % upper bound
2.0 %, ignoring clustering). Every one named *Toxorhynchites* (104) or
*Culiseta annulata* (82), the two entries far below the rest, for low-pitched
clips of other species (mostly *Cx. quinquefasciatus*, 86, and
*Ae. aegypti*, 64): where only one entry is near, the posterior is confident
whether or not the clip belongs to it.

### 5.3 Thresholds by nested grouped CV (rule §1.2)

For every held-out group of either body, at either level, **no θ on the grid
reached 80 % class-balanced precision at ≥ 5 % coverage on the other groups.**
The target is not met anywhere, so both levels are off. For the record, the
best out-of-fold point of each curve (class-balanced precision / coverage):

| body | level | best out-of-fold point |
|---|---|---|
| HumBug + Abuzz | species | 4.5 % / 12.7 % at θ 0.50 (0 % from θ 0.60) |
| HumBug + Abuzz | genus | 6.2 % / 42.1 % at θ 0.50 (0 % from θ 0.70) |
| BioDCASE | species | 0 % at every θ (coverage ≤ 0.5 %) |
| BioDCASE | genus | 47.4 % / 28.5 % at θ 0.50 (raw 36.1 %); no claims above θ 0.65 |

### 5.4 What ships

- `MN_PL.SPECIES_P = null`, `MN_PL.GENUS_P = null` (js/detector.js). The one
  claims rule, `MosquitoClassifier.claimLevel(pSpecies, pGenus, cfg)`, returns
  `'species'`, `'genus'` or `'presence'`; a threshold that is not a finite
  number is never reached, so a missing or broken setting fails closed.
  `Detection.taxonLevel` is now always `'presence'`.
- The app keeps its presence-first card and still lists what the wingbeat is
  consistent with, marked unconfirmed; it now says plainly "Sound alone can't
  tell the species or the genus", or "Genus uncertain: *Aedes*, *Anopheles*
  and *Culex* mosquitoes all beat near 540 Hz" when the posterior spreads over
  genera. No disease is named for an unclaimed match ("The disease risk
  depends on the species, which sound alone can't tell"), and the advice comes
  from the location (malaria advice where *Anopheles* vectors are native), not
  from the best match. History records are `level: 'presence'`, named
  "Mosquito (not identified)".
- A future build may switch a level on only by re-running the rule of §1.2 on
  new held-out data and setting the threshold it returns.

## 6. Uploads: species rows and presence rows

Before 3.3 only species-level detections were uploaded
(`FederatedLearningClient.speciesLevel`, applied to the device's result and to
the public one). With no species level, that build uploaded no detections:

| data | detections (true mosquitoes) | species-level, before | after |
|---|---:|---:|---:|
| Real benchmark, HumBug + Abuzz (reportable clips, no location) | 2,708 | 126 (4.7 %) | 0 |
| Real benchmark, BioDCASE | 5,385 | 60 (1.1 %) | 0 |
| Synthetic eval corpus, `eval:quick` (detected mosquito trials; species-level and peak ≥ 0.70) | 71 (69 after) | 8 (11.3 %) | 0 |
| Synthetic false-alarm events | 4 / 5 | 1 | 0 |

**Since 3.3 (implemented)** a confident detection is uploaded at the level of
its PUBLIC identification: a species row where that names a species (no build
does yet), and otherwise a **presence row** — "a mosquito was heard here",
with no taxon at all. So every confident event with a shared location is
uploaded once again; the table's last column counts species rows only.

- **Schema.** Every row now carries `level`. A presence row (`level:
  'presence'`) carries `eventId`, `deviceId`, `confidence` (3 dp),
  `frequency` and `f0` (0.1 Hz), `ts`, `lat`/`lng` (the shared point to 4 dp:
  the per-report ± 0.001° jitter was dropped in 3.3.x, see invariant 6), `range`, `snr`, `appVersion` and the
  private `tempC`/`tempSource` — and **no** `species`, `speciesName`,
  `disease`, `risk`, `asymptomatic`, `genus` or `posterior`. A species row is
  unchanged apart from `level: 'species'`. There are no genus rows: a
  genus-level public identification (none in any build yet) is published as
  presence. (index.html `FederatedLearningClient.publicRow`, `reportDetection`.)
- **When a row is sent** (`App.handleDetections`): once per event, when its
  peak confidence reaches `CONF_UPLOAD` (0.70), at most one row per
  `SERVER_CD` (60 s) per published species, or per device for presence rows
  (key `'presence'`). A presence row needs a shared location: without one it
  says nothing, and the species the engine is enabled for — which decide what
  it reports at all — would come from the precise fix. The one exception
  (app 3.8, `FederatedLearningClient.countryOnly`): location off and no fix at
  all, where it goes with the country of the phone's time zone and no point. A lost track
  re-acquired within ± 10 % of the wingbeat of an insect heard in the last
  minute joins that insect's event (until 3.3 it joined on the best genus,
  which depends on the room temperature and the native list and is right no
  more often than chance).
- **Server** (federated_server.py, tests/server/test_presence.py).
  `_parse_detection` accepts a missing `species` iff `level == 'presence'`;
  a presence row carrying any taxon field (non-null) is a 400; an unknown
  `level` is a 400 (never "unknown species": a 3.3.x client keeps a presence
  row refused with that reason, which only a server before 3.3 gives, and
  sends presence rows only to a server whose stats list `presence` in
  `levels`); rows without `level` (every client before 3.3) are
  species rows, exactly as before. `level` is stored and public
  (`_PUBLIC_KEYS`); `KNOWN_SPECIES`, the confidence floor, the f0 bounds,
  idempotency and CORS are unchanged.
  **Merge key:** a second row within `RECENT_WINDOW` (60 s) of arrival, whose
  own `ts` is also within 60 s of the first's, updates the first;
  species rows merge per device and species (`<device>:<species>`), presence
  rows per device (`<device>:presence`) — the client's own cooldown, so a
  modified client cannot multiply presence rows by varying f0. Only a row
  not yet public is updated: once released at the end of its hour, a row
  never changes, and a second row then is stored as a row of its own (an
  update after release dated the row to the minute again). (A night queued
  offline reaches the server seconds apart in the morning: its rows are kept
  apart by their own times.)
  **Aggregates:** `presence_detections` in every stats body (persisted, and
  recounted from the append-only log at boot); `/hotspots` gains `presence`
  (cells), `presence_total`, `presence_step` and `presence_min_installs`. A
  presence cell is the row's PUBLIC point — the per-device secret offset,
  then the public grid — the very point `/log` shows for that row, so the
  cell layer adds no precision. It is published only while
  `PRESENCE_MIN_INSTALLS` (3) distinct installs **and** as many distinct
  networks (a keyed tag of the sender's /24, IPv6 /48, stored privately for
  at most `RETENTION_DAYS`, never published) were heard there within
  `PRESENCE_WINDOW_DAYS` (30): device ids are free to invent, networks are
  not. A presence row shows the point in `/log` only if its square was public
  when the row was released, and keeps that for good: a row released below
  the threshold is in `/log` with `lat`/`lng` null (still counted) even after
  the square opens, so no install is ever alone at a public point and other
  installs joining never place its earlier nights. Which rows showed a point
  is written to the log at each release (`{"op":"rel"}`), so a restart, a
  rebuild or compaction shows exactly what was released; the square's count
  is of those rows. At most `PRESENCE_PUBLIC_MAX` (2000) squares are listed,
  those public longest, in key order (a later flood adds squares after them,
  never in their place), and one address
  opens at most 30 new squares (then one per 2 min; IPv6 per /48): over that
  a row is stored and counted but not mapped. A state file without the
  squares' installs and networks (3.3.0, 3.3.x before the networks, a server
  before 3.3 after a rollback, or another `PSEUDONYM_SECRET`) has them
  recounted from the log at boot. (Species
  hotspots, on the un-offset point, keep their count threshold.) Species
  cells and `?species=` filters never see presence rows; `/log` and
  `/log.txt` take `?level=presence|species`; `/log.txt` labels a presence
  row "mosquito heard (no species)" with no risk; the admin view labels it
  "presence (no species)".
  **Public time and identity (3.3.x privacy review):** every public row shows
  its time to the UTC hour and is released only once the hour it arrived in
  has ended (`PUBLIC_TIME_STEP`; one watermark for `/log`, `/log.txt`,
  `/hotspots` and the public counts; nothing public — `/health`, the stats,
  the model and its counters — moves before then); the rows released
  together get public ids shuffled among themselves by a keyed permutation,
  so ids no longer give the arrival order within the hour; presence rows
  carry a pseudonym per row (species rows: per UTC day); `appVersion` is
  published as major.minor; rows older than `RETENTION_DAYS` (30) are kept
  only in that public form plus their acoustic fields and room temperature
  (tests/server/test_public_privacy.py, test_presence_abuse.py,
  test_release_batches.py, test_routes.py).
- **Map.** A separate, taxon-free "mosquitoes heard" layer: one neutral
  colour shaded by count, a popup with the count and "no species is claimed",
  every server value checked and escaped; species squares stay as they are
  for rows that carry one. The legend and the About text describe both
  (tests/e2e/presence.e2e.js runs the whole path: fake microphone → presence
  row → real server → `/log` → map).
- **Federated learning.** A training step used the device's best acoustic
  match as its label, and the model's classes are genera, which on held-out
  sites were right no more often than chance (§5). Training now needs a
  genus- or species-level label (`FederatedLearningClient.trainingLabel`,
  `MosquitoClassifier.claimLevel`); this build has neither, so it trains
  nothing and sends no model updates until a validated label exists.

**Privacy invariants**, each tested in tests/presence-privacy.test.js
(engine: the real detector; client: the real `FederatedLearningClient` and
`App.handleDetections` extracted from index.html), with
tests/temperature-privacy.test.js and tests/location-privacy.test.js:

1. **Shared data only.** Whether a row is sent, and every field it carries,
   depends on the sound, the shared point, the user's own settings
   (sensitivity, species toggles) and the native list at the shared point —
   never the precise fix, the native list at the fix, or a manual
   temperature. Tested: a session's rows are identical across room
   temperatures (Auto/climate, default, manual 16, 22.5 and 34 °C) and across
   two precise fixes in one shared cell, while the device's own
   identifications differ; with storage blocked (no shared point) nothing is
   sent.
2. **Acoustic fields.** `confidence`, `range`, `snr` and `f0` come from the
   engine's track statistics (js/detector.js): the confidence logistic reads
   the vote margin and the busyness (how many plausible tracks compete), and
   both were found to depend on the room temperature through the
   species-range gate (a track whose f0 is outside every enabled species' band
   at the assumed temperature was dropped, changing busyness and votes). The
   range gate now uses the default temperature (commit "Engine: the
   species-range gate leaves the room temperature out"): `confidence`,
   `range`, `snr` and `f0` are bit-identical across temperature sources and
   readings, and do not depend on the posterior, the location priors or the
   time of day. They still depend on the enabled species (shared data).
   `eval:quick` is unchanged by this.
3. **Uniform gate.** Confidence ≥ `CONF_UPLOAD` alone (with the cooldowns and
   the shared location) decides, for every temperature source.
4. **Grid cell.** It moves only when a row is actually queued.
5. **One event, one row.** Per-event and per-device cooldowns apply to
   presence rows; re-acquisition is by wingbeat, not by identification.
6. **No new linkability.** A presence row carries a strict subset of the
   fields a species row carried; the f0 is a property of the insect heard
   (it varies with the individual, its size and the air temperature; two
   installs hearing the same mosquito at one shared point send the same
   fields apart from ids and time — the same coordinates too, as there is no
   per-report jitter), not of the phone; `level` is constant in a build.
   The public fields no longer group rows by install: the pseudonym is per
   row, the time is the hour, the version is major.minor, ids are shuffled
   within each release, and the point is withheld unless 3 installs on 3
   networks were heard there when the row was released. (A night queued
   offline still arrives, and is released, as one batch: its rows' order is
   hidden, not that they are a batch.) (Grouping by the daily
   pseudonym, then linking days by point set, version and mean f0, linked
   34–56 % of a simulated city's install-days in 3.3.0; tested in
   tests/server/test_public_privacy.py and tests/presence-privacy.test.js
   (f).)

What remains: the native-species list is set at the shared point of the
first fix and kept if the user moves; which detections exist at all depends
on the enabled species (shared data); in a build that names species, Auto
(climate) and the default temperature can change a row's level (both shared
data); `appVersion` (now major.minor), `snr` and `confidence` were already
published. A public row still dates a detection to its hour at a ~5 km point
heard from at least 3 installs on 3 networks, so nights without rows at a busy
point are not tied to any one install; `active_now` (heartbeats, no location)
is live. Someone with installs on 3 networks near a home can open its square:
from then on rows released there show its point (never the earlier ones).

## 7. Detector band: F_HI

Measured after the refit and the claims change, at level 3, with a copy of
the engine that differs only in `F_HI` (tools/real/realdata.js and
tools/real/labelled.js `--root`; tools/real/tune.js config override; eval.js
`--root`):

| criterion (§1.3) | 900 Hz | 1100 Hz | met |
|---|---|---|---|
| 1. ESC-50, all 2,000 clips run; events in the 1,960 non-insect clips (the 40 insect clips: 0 at both edges) | 6 (1.84/h; Poisson 95 % 2.2–13.1 events) | 7 (2.14/h) | yes: +17 %, but inside the 900 Hz interval |
| 2. Real backgrounds, leave-one-site-out test folds: events | 9 in 1.10 h (8.2/h) | 8 (7.3/h) | yes |
| 3. Labelled *Culex*, 94 episodes: recall | 12.8 % (12) | 13.8 % (13) | yes |
| 4. `eval:quick --check` | passes | passes | yes |
| — mean SNR50 | −19.7 dB | −20.1 dB | yes (lower) |
| — pDetectLoud | 1.0 | 1.0 | yes |
| — pre-onset false frames | 0 | 0 | yes |
| — pooled false-alarm events | 5 | 4 | yes |

(Not criteria: held-out field recall 14.8 % → 16.9 %; the claims decision of
§5 is the same with either band.)

All four pre-stated conditions hold. They were stated as necessary ("ships
only if"), and the repository's own tests are a standing gate: at 1100 Hz,
`tests/detector-p1.test.js` fails — a constant-level, non-flying 500 Hz tone
with slow pitch wander, which the detector must reject, becomes a detection
(32 frames, confidence 0.98; at 900 Hz none). None of the four criteria
contains such a tone. **F_HI stays 900 Hz.** With the refit spreads, 900 Hz
sits at +1.6σ of *Ae. japonicus* (was +2.6σ) and below most male centres of
the *Aedes* entries (806–922 Hz; *Ae. japonicus* 1,168 Hz), so some females
and many males of the fastest species are outside the band.

### 7.1 Why 1100 Hz made the 500 Hz tone a detection: an onset frame, not the band

Investigated afterwards, with the engine of this section. The test tone has
a constant level and a pitch that wanders ±4 Hz at 0.6 Hz, so its pitch is
not "steady"; the one rule that rejects it is level steadiness (the level's
modulation bound `ubl` below `STEADY_LEVEL` = 0.3 dB: "steadier than any
flying insect").

- **The detection was the 500 Hz track itself** (f0 501 Hz, lock path), not
  its second harmonic and not a frequency near the band edge.
- **At 1100 Hz** that track was born on the tone's first analysis frame
  (5.11 s), whose 8192-sample window held the tone for only 58 % of its
  length and read 2.1 dB low. With that frame in the track's 4-s history the
  level bound was 0.38–0.57 dB and the level-modulation significance 22–30
  (`Z_MOD` = 2): the onset ramp read as flight modulation. The track voted,
  locked at 7.5 s, and was rejected (`machine-level`) at 9.1 s, the frame at
  which the onset frame left the 4-s history.
- **At 900 Hz** noise peaks held all four track slots when the tone began;
  its track was born 0.6 s later, never held the onset frame, and its first
  eight frames marked it a machine (pitch bound 5.7 × 10⁻⁴ < 6 × 10⁻⁴, level
  0.10 dB).
- So the band edge mattered only by changing which noise peaks occupied the
  track slots, hence when the tone's track was born. **The same failure
  happens at 900 Hz**: the same tone with 12 noise seeds × 4 onsets (5, 5.3,
  6.2, 7.1 s) was detected in 8 of 48 runs at 900 Hz (10 of 48 at 1100 Hz).
  The regression test had passed by luck.

**Fix** (`MosquitoClassifier._steadiness`, `STEADY_EDGE` = 2). A window of N
samples moved by N/2 holds a sound that starts or stops inside it in at most
two frames, which read low by up to tens of dB (2–20 dB here). The rejections
"steadier than any flying insect" (`machine`, `machine-decay`,
`machine-level`) are now also judged with the first and last two frames of
every run of test frames (in-bin SNR ≥ 8) left out. The evidence *for*
modulation still uses every frame, so the change can only add rejections; the
burst path's model features are unchanged (the model was fitted on them).
Leaving the edge frames out of the whole test instead was tried first and
rejected: weak tones cross the SNR-8 gate often, so their runs are short and
almost nothing was left (synthetic SNR50 −19.7 → −14.7 dB).

| | before the fix | after |
|---|---|---|
| constant 500 Hz tone, 48 runs, F_HI 900 Hz | 8 detected | **0** |
| the same, F_HI 1100 Hz | 10 detected | 2 (below) |
| `eval:quick` (test seeds) | SNR50 −19.7 dB, pDetectLoud 1, 5 FA events | identical (all detection metrics and locked frames) |
| synthetic dev seeds (`eval.js --quick --split dev`) | SNR50 −20.1 dB | identical |
| `bench:quick` | — | identical output |

`tests/detector-p1.test.js` now runs the eight failing (seed, onset) cases
and checks the steadiness statistic on a constructed history.

**What remains at 1100 Hz** is a second, separate route: in 2 of the 48 runs a
*burst* detection at ≈ 1036 Hz, 30 s after the onset, from short tracks in the
neighbourhood of the tone's second harmonic (1000 Hz, inside an 1100 Hz band)
that the harmonic test (a simultaneous track at 2.00 ± 0.05 × f) does not
catch. At 900 Hz no constant tone at 380, 400 or 430 Hz (second harmonic in
the band) produced it in 96 runs. A future attempt to raise F_HI has to deal
with this first.

### 7.2 F_LO: 225 Hz measured, not adopted

Measured as §1.4 states, after the onset-frame fix of §7.1 and with the
burst operating points current then (before the level-3 re-choice of
`docs/REAL_DATA.md`, which was made at 262 Hz), with a copy of the engine
that differs only in `F_LO` (same tools as §7):

| criterion (§1.4), level 3 | 262 Hz | 225 Hz | met |
|---|---|---|---|
| 1. ESC-50, all 2,000 clips run; events in the 1,960 non-insect clips (insect clips: 0 at both edges) | 6 (1.84/h; Poisson 95 % 2.2–13.1 events) | 7 (2.14/h) | yes: +17 %, inside the 262 Hz interval |
| 2. Real backgrounds, leave-one-site-out test folds (fold models): events | 9 in 1.10 h (8.2/h; 95 % 4.1–17.1 events) | 11 (10.0/h) | yes: +22 %, inside the interval |
| 3. Labelled *Culex*, 94 episodes: recall | 12.8 % (12) | 17.0 % (16) | yes |
| 4. `eval:quick --check` | passes | passes | — |
| — mean SNR50 / pDetectLoud / pre-onset false frames | −19.7 dB / 1.0 / 0 | the same | yes |
| — pooled false-alarm events | 5 | **8** | **no** |
| 5. `npm test` (symlink failure aside) | passes | **2 failures** | **no** |

**F_LO stays 262 Hz.** The two failures are the predicted risk. Synthetic
voiced speech (f0 gliding over 150–280 Hz, 12 harmonics;
`tests/detector-p1.test.js`) became a detection (115 frames), and short
tones at scattered pitches of 350–800 Hz (`tests/detector-robustness.test.js`)
were accumulated into a burst detection (33 frames, sensitivity 2) — a tone at
450–524 Hz has its f0/2 inside a 225 Hz band. The extra synthetic false alarms
were speech_child, singing, music_flute, tv and one more humming event
(fan_small went from 3 to 1).

Reported, not criteria. ESC-50 events that one band has and the other has
not, at level 3 (class, median f0 of the class's event frames, genus):
262 Hz only — glass breaking (389 Hz, *Culex*); 225 Hz only — one more
snoring event (300 Hz, *Toxorhynchites*) and a door creak (881 Hz, *Aedes*).
Leave-one-site-out, fold models, 262 → 225 Hz:

| level | field recall | CDC recall | real-background events (1.10 h) |
|---|---|---|---|
| 1 | 33.8 → 28.2 % | 4.9 → 9.3 % | 31 → 34 |
| 2 | 24.6 → 22.5 % | 5.6 → 8.0 % | 20 → 21 |
| 3 | 9.2 → 7.7 % | 0 → 0 % | 9 → 11 |

Labelled *Culex* at levels 1 / 2: 36 → 38 and 35 → 34 of 94 episodes, with
unlabelled events 23 → 27 and 17 → 22. ESC-50 at levels 1 / 2: 20 → 21
and 15 → 18 events (new at 225 Hz: chainsaw, train, keyboard typing,
fireworks, and more snoring, church-bell and clock-tick events; gone: cow,
airplane, glass breaking, one door creak). The lower edge therefore stays at −0.8σ of *Toxorhynchites*
(21 % of its females below the band, about 1–2 % of *Cs. annulata*,
*Cx. quinquefasciatus* and *Ae. aegypti*). Lowering it needs a voice and
sub-harmonic defence that holds in 225–262 Hz first.

## 8. The synthetic regression gate (`npm run eval:quick`)

The synthetic corpus draws each female at her species' catalogue centre
(tools/eval/population.js), so the refit moved the corpus's tones as well as
the identifier's model. Run on a fixed corpus (the old catalogue's), the refit
engine detects exactly as before: the same per-species SNR50 (mean −20.5 dB),
the same locked frames in all 14 false-alarm classes, the same 72 detection
trials. Two things changed:

- **Detection metrics on the new corpus**: mean SNR50 −20.5 → −19.7 dB with the
  old engine and the new engine alike (it is the corpus: anopheles now sits at
  528 Hz, aegypti at 504, culex at 400). False-alarm events 4 → 5: one
  `fan_small` bout whose (unclaimed) best match takes three species labels
  instead of two; the eval counts events per species label (tools/eval/runner.js), the
  app per track. Locked frames are identical.
- **Identification on the synthetic corpus** fell (genus top-1 0.833 → 0.625,
  species 0.625 → 0.458) because the corpus itself became harder: the
  Bayes-optimal f0-only classifier, which knows the corpus's true densities,
  reaches genus 70.9 % → **62.7 %** and species 48.9 % → **45.3 %** (24,000
  draws; `node tools/eval/ceiling.js [--root <checkout>]`). The engine's
  expected top-1 on the same draws: 70.9 / 48.7 % → 59.5 / 42.8 %. The quick
  run's 24 trials sit within one binomial SD of that.

So `tools/eval/thresholds.json` lowers the two identification floors (genus
0.65 → 0.45, species 0.45 → 0.28, the same ≈ 0.18 margin below the new
reference values) and leaves every detection limit unchanged.

## 9. What is fitted and what is assumed

| quantity | value | status |
|---|---|---|
| entry centres, within- and between-unit SD (6 entries) | §4 | **fitted** (public recordings) |
| median between-unit SD (widens unmeasured entries) | 0.099 | **fitted** |
| male ratio spread between studies | 0.065 | **fitted** (literature values, §3) |
| male/female ratios per genus | §3 | literature |
| extra male spread | 0.07 | **assumed** |
| lab room temperature | 27 ± 1 °C | **assumed** (no logged temperatures) |
| wingbeat temperature coefficient β | 0.015 /°C | literature (Unwin & Corbet 1984; Villarreal et al. 2017) |
| room temperature without a reading | 26 ± 3.5 °C | assumed (unchanged) |
| within-colony CV for unmeasured entries | 0.06 | literature (unchanged) |
| mixture prior (female, male, outlier) | Dirichlet (3, 1, 1) | **assumed** |
| non-native prior, male prior, measurement SD | 0.03, 0.25, 0.004 | assumed (unchanged) |
| claims target | 80 % precision, 5 % coverage | **pre-stated** (§1.2) |

**Open issues.**

- Validation is without location. The location prior (native ranges) may
  sharpen real identifications, but it was not and cannot be validated on lab
  colonies; the claims rule therefore runs on posteriors that include it, at a
  threshold set without it.
- BioDCASE may contain HumBugDB recordings; the two bodies are never pooled
  for validation, but the refit pools them (sensitivity table, §4).
- *Ae. aegypti*'s centre depends on the assumed *Aedes* male ratio (§4); the
  UC Davis unit remains unexplained (§2).
- Lab colonies are not wild mosquitoes in bedrooms; no field recording here
  has species labels.
- The federated model still takes one training step per confident event,
  labelled with the (unclaimed) best match's genus class. It is not shown to
  users as an identification, but it trains on labels that are no better than
  chance; this is left for the federated-learning owner.
- F_LO (262 Hz) now sits at −0.8σ of *Toxorhynchites*' widened spread (was
  −1.4σ): about a fifth of its females fly below the band. 225 Hz (−2.0σ) was
  measured under a stated rule (§1.4, §7.2) and not adopted: it detected
  synthetic voiced speech and accumulated sub-harmonic bursts.
- The species fixtures of the end-to-end tests now assert presence, not a
  genus (tests/e2e/detection.e2e.js).

## 10. Reproduce

```
# the "shipped" column needs the catalogue before this change
mkdir -p /tmp/base && git archive 2f46b07 | tar -x -C /tmp/base
node tools/real/catalogue-fit.js --baseline-root /tmp/base \
     --json tools/real/results/catalogue-fit.json      # ≈ 10 min; --cache DIR keeps the f0s

# §7.2 (F_LO): an engine copy that differs only in F_LO
mkdir -p /tmp/flo225/js && cp js/species.js /tmp/flo225/js/
sed 's/^  F_LO: 262,/  F_LO: 225,/' js/detector.js > /tmp/flo225/js/detector.js
node tools/real/realdata.js --only esc50 --level 3 --root /tmp/flo225          # criterion 1
echo '[{"level":3},{"level":3,"F_LO":225}]' > /tmp/flo.json                     # criterion 2
node tools/real/tune.js sweep /tmp/flo.json --scheme loso --side test --plaus folds-loso.json
node tools/real/labelled.js --root /tmp/flo225 --levels 1,2,3                  # criterion 3
node tools/eval/eval.js --quick --check --root /tmp/flo225                      # criterion 4
# criterion 5: npm test in a checkout with F_LO 225
```

(`folds-loso.json`: `tools/real/train.js --cv site --folds-out`, as in
docs/REAL_DATA.md, *Reproduce*.)

Data locations and fetching: tools/real/SOURCES.md and tools/real/benchmark.js.
