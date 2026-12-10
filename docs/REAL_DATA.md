# Validation and training on real recordings

`docs/EVALUATION.md` measures the detector on a physically parameterised
*synthetic* corpus. This document measures it on **real, published recordings**
and records what was learned from them. Sources, licences and pinned versions:
[`tools/real/SOURCES.md`](../tools/real/SOURCES.md). Everything here is
reproducible with the scripts in `tools/real/` (commands at the end).

**Read this first.** Until this revision every MozzBNN recording was cut in
half in time — first half for tuning, second half "held out". That puts the
same insects, room and phone on both sides, and the HumBug group, whose audio
this is, pointed out that it gives optimistic numbers. Every MozzBNN result is
now measured on **whole sites held out** (below). The numbers are worse; the
old ones are kept, labelled *superseded*, so the change can be checked.

## Data

| Recording (HumBug / MozzBNN, phone, 8 kHz) | Length | Site (`tools/real/splits.js`) | Used as |
|---|---|---|---|
| CDC culture *Ae. aegypti*, *Ae. albopictus*, *Cx. quinquefasciatus* (3 recordings) | 53 min | **cdc** — one site: one Alcatel 4009X phone, one day, one insectary | mosquito, species-labelled |
| Ifakara (Tanzania) cups: 72 announced clips in 2 sessions (Tascam recorder, then Alcatel phone) | 11.5 min | **ifakara** — one site, 2 recordings (cup numbers recur across sessions) | mosquito, species unlabelled (mostly *Anopheles*) |
| DR Congo: 71 announced clips, no device metadata | 12.6 min | **drc** — one site, 1 recording | mosquito, species unlabelled |
| Bus stop, construction site, indoor speech | 30 + 30 + 6 min | one site each | real non-mosquito background |
| ESC-50: 49 everyday classes (2,000 clips; Piczak 2015) | 3.3 h | — | **held-out** false-alarm test only |
| HumBug Culex, crowd-labelled (`MFCC_features`, 57 recordings) | 49.9 min | — | **held-out** human-labelled test only |

The 8 kHz audio is resampled to the app's 44.1 kHz with a polyphase
windowed-sinc filter (exact 441/80 ratio) and fed to the **unmodified** engine
exactly as the app does (2 s calibration, 8192-point frames, half-frame hop).
Each recording is streamed on its own from its start.

### How the recordings are split

`tools/real/splits.js` is the single source of truth (its header gives the
evidence for every assignment); `tests/real-splits.test.js` checks that no
recording and no site is ever on both sides, and that every real-data tool
takes its groups from it.

- A **recording** (one session on one device) is never split. A **site** groups
  recordings that may share a room, a phone, a day or insects. The HumBugDB
  metadata (`5065675`) shows all three CDC files were made on one day with one
  phone in one insectary, so they are **one** site, not three.
- **Leave one site out (LOSO)** — six folds, each site held out once — is the
  primary scheme. A **fixed dev/test split** (test = DRC + construction site,
  fixed before any grouped result was computed) gives a single held-out set
  for comparing two models.
- **What "held out" covers.** Per fold the learned plausibility model is
  refitted without the held-out site. The burst-accumulation operating points
  of each sensitivity level (θ, K, W, tol and the silence gap in `MN_LEVELS`)
  are shipped constants that were chosen earlier on the first half of *every*
  MozzBNN recording; they are not re-chosen here, so even the held-out numbers
  below keep that smaller leak and are, if anything, still optimistic. (The
  other gates were tuned on the synthetic corpus.)
- **Limits.** Six sites, three with mosquitoes: each held-out mosquito figure
  is one site. The 95 % intervals in brackets are sampling intervals *inside*
  the held-out audio (Wilson over 10-s windows, exact Poisson over events);
  they do not include site-to-site variation, which only the per-site values
  show — and with two field sites, one culture site and three backgrounds
  that variation is poorly known. No leave-one-device-out: the DRC and
  background devices are unknown, and CDC and Ifakara session 2 both used
  Alcatel phones.

"Audible mosquito" ground truth comes from a detector-independent estimator
(`tools/real/wingbeat_f0.py`, `tune.js:audibleFrames`): each frequency bin is
whitened by its own median over the recording (removing stationary lines),
then a harmonic sum H1 + 0.7 H2 + 0.5 H3 is maximised over 380–900 Hz; a frame
is tonal if the fundamental is ≥ 12 dB above its neighbourhood and its own
median, with nothing at f0/2. A 10-s window with ≥ 3 such frames is "audible";
**recall** is the share of audible windows with at least one detection.

## Findings

These are descriptive measurements of whole recordings with fixed engines;
nothing was fitted to them, so they need no split.

### 1. Real mosquitoes are audible in short bursts — and both engines missed them

| | Production engine (before this work) | v3 engine (synthetic-tuned) |
|---|---|---|
| CDC culture recordings (53 min, 3 species) | **0 detections** | **0 detections** |
| Field recordings (24 min) | 1 event | 7 events |
| Real backgrounds (45 min after speech exclusion) | 5 events (6.7/h) | 9 events (12/h) |

Instrumenting the tracker on the real recordings explained why. On
vote-eligible tracks of real *Aedes*/*Culex*:

| Gate | Requirement (synthetic-tuned) | Real mosquitoes (median) |
|---|---|---|
| Continuity | fundamental in ≥ 75 % of frames | **36–39 %** |
| Flight-modulation proof | computed only on frames ≥ 9 dB in-bin SNR, needs 8 | in-bin SNR **≈ 5 dB** → test never runs |
| Pitch rate | ≤ 43 Hz/s (+ noise allowance) | **64–67 Hz/s** |

And measuring the audible episodes directly (independent estimator):

| Recording | Median episode | 90th pct | Longest | Flight time in episodes ≥ 1.1 s |
|---|---|---|---|---|
| CDC *Ae. aegypti* | 0.19 s | 0.74 s | 2.8 s | 26 % |
| CDC *Ae. albopictus* | 0.09 s | 0.65 s | 2.5 s | 18 % |
| CDC *Cx. quinquefasciatus* | 0.09 s | 0.37 s | 0.74 s | 0 % |
| Ifakara field | 0.37 s | 1.49 s | 7.8 s | 53 % |
| DRC field | 0.37 s | 1.39 s | 4.2 s | 46 % |

The lock path needs a ≥ 1.1 s track and a 2-s vote: structurally it cannot fire
on sub-second episodes. The synthetic corpus modelled flight as continuous; real
recordings show it is not.

### 2. A stationary 284.5 Hz line in the culture-room recordings

Both CDC *Ae. aegypti* and *Cx. quinquefasciatus* recordings carry a
284.5 Hz ± 1 Hz line in essentially every frame — a room/recorder artefact, the
kind of interference real deployments face. It must be whitened away before any
wingbeat measurement (the engine's per-bin noise floor does this). It is also
one reason the three CDC recordings are treated as one site.

### 3. Real wingbeat frequencies (after whitening, whole recordings)

| CDC culture | Measured f0, median [IQR] | Catalogue value |
|---|---|---|
| *Ae. aegypti* | **697 Hz** [653–724], n = 299 frames | 617 [580–655] |
| *Ae. albopictus* | **658 Hz** [598–685], n = 409, second mode ≈ 425 Hz | 668 [640–705] |
| *Cx. quinquefasciatus* | **638 Hz** [622–692], n = 81 | 453 [428–482] |
| Ifakara field (mostly *Anopheles*) | modes ≈ 375–425 and 750–800 Hz | *An.* ≈ 390–450 |

The culture recordings do not record the sex of each insect (males beat
≈ 1.3–1.6× faster; the Ifakara 750–800 Hz mode looks like males) nor the room
temperature (f0 rises ≈ 1.5 %/°C). The species centres were therefore **not**
moved on this evidence; the *Ae. aegypti* and *Cx. quinquefasciatus* gaps are
open questions for sexed, temperature-logged recordings.

## What was trained on the real data

1. **A learned flight-plausibility model** (`tools/real/collect.js`, `train.js`):
   L2-regularised logistic regression on 13 shape/dynamics features
   (`MosquitoClassifier.plausVector` — the same function in training and in the
   app; f0 and loudness deliberately excluded). Positives: tracks in the real
   mosquito recordings whose instantaneous f0 followed the independent tone on
   ≥ 30 % of their frames. Negatives: real background tracks and
   synthetic-adversary tracks (speech, singing, whistling, music, machines,
   other insects; midges and male mosquitoes excluded). Class-balanced.
   The **shipped** weights were fitted on the first half of every MozzBNN
   recording: **60** positive tracks (17 CDC, 23 Ifakara, 20 DRC — earlier
   versions of this page said 1,401, which is the count *before* the tone-match
   filter), λ = 0.01. Strongest weights: continuity +3.4, harmonic comb −2.8,
   sub-harmonic, pitch- and level-modulation positive, harmonic richness
   negative. Refitting that recipe today reproduces the shipped weights exactly.
2. **Burst accumulation** (`MosquitoClassifier._burstDetection`): a short track
   (≥ 0.35 s) the model scores ≥ θ is a *burst*; K bursts within W seconds whose
   f0 agree within ±tol make a detection (`Detection.mode = 'burst'`). A burst
   must follow a silence at its pitch (`BURST_GAP_S`), so a continuous tone the
   tracker fragments is not mistaken for repeated passes. Burst confidence is
   **not** calibrated (too little labelled real data) and is capped at 0.9.

### How well the plausibility model generalises

Out-of-fold track AUC (a track's score = mean over its frames; each track
scored by a model fitted without its group). Rows of whole recordings: 114
mosquito tracks (CDC 24, Ifakara 56, DRC 34), 1,748 real-background tracks,
2,387 synthetic-adversary tracks. Intervals: stratified cluster bootstrap that
resamples whole groups (with three mosquito sites it is coarse).

| Cross-validation grouping | λ | OOF AUC (vs real background / vs synthetic) | 95 % interval | Per held-out group |
|---|---|---|---|---|
| *Superseded:* by track, first halves only (the published 0.78) | 0.01 | 0.78 (0.80 / 0.77) | — | — |
| By track, whole recordings (tracks of one recording on both sides) | 0.01 | 0.82 (0.83 / 0.81) | — | — |
| By recording (9; the CDC species straddle folds) | 0.03 (chosen) | 0.72 (0.73 / 0.72) | 0.63–0.80 | 0.57–0.84 |
| **By site (LOSO, 6), shipped λ** | 0.01 | **0.68** (0.68 / 0.68) | 0.63–0.72 | CDC 0.66, Ifakara 0.69, DRC 0.69; bus stop 0.74, construction 0.60, speech 0.63 |
| By site (LOSO), λ chosen by LOSO log-loss | 1 | 0.62 (0.61 / 0.63) | 0.55–0.69 | 0.54–0.70 |

The more completely a held-out group is separated from the training data, the
lower the AUC: most of the published 0.78 was recognising rooms and phones
already seen. Leaving one site out, the model still ranks a mosquito track
above a non-mosquito track about two times in three. LOSO prefers heavy
regularisation (λ = 1: calibrated but flatter); with four dev sites only it
picked λ = 0.03 — the choice is unstable with this few sites.

### Results on held-out sites (leave one site out)

Each site scored by the engine with the plausibility model refitted without
that site (λ = 0.01, the shipped value, so the burst thresholds θ keep their
meaning). Level 3: each site scored with the burst operating point its own
fold chose without it (nested; *Burst operating points chosen without the
held-out site*, below) — fully held out. Levels 1, 2 and 4 keep burst points
chosen on the first half of every MozzBNN recording, so their rows are not
fully held out. Level 5 has no burst path. Field = Ifakara and DRC; real
background = bus stop, construction site, indoor speech (all far noisier than
a bedroom). Engine after the onset-frame fix (`docs/CATALOGUE.md` §7.1).

| Sensitivity | CDC culture recall (162 audible windows) | Field recall (142 windows): DRC / Ifakara | Field events/h | Real-background false alarms/h (1.10 h): bus / construction / speech |
|---|---|---|---|---|
| 1 (burst points not held out) | 4.9 % [2.5–9.4] | 33.8 % [26.5–41.9]: 34.7 / 32.8 % | 39.8 [22.7–64.6] | 28.1 [19.1–39.9]: 20 / 30 / 59 |
| 2 (burst points not held out) | 5.6 % [3.0–10.2] | 24.6 % [18.3–32.3]: 25.3 / 23.9 % | 34.8 [19.0–58.4] | 18.2 [11.1–28.0]: 14 / 18 / 40 |
| **3 (default)** | 0 % [0–2.3] | **14.1 %** [9.3–20.8]: 10.7 / 17.9 % | 24.9 [11.9–45.7] | **9.1** [4.4–16.7]: 12 / 6 / 10 |
| 4 (burst point not held out) | 0 % [0–2.3] | 4.9 % [2.4–9.8]: 5.3 / 4.5 % | 9.9 [2.7–25.5] | 5.4 [2.0–11.9]: 8 / 4 / 0 |
| 5 (lock path only) | 0 % [0–2.3] | 2.8 % [1.1–7.0]: 2.7 / 3.0 % | 9.9 [2.7–25.5] | 1.8 [0.2–6.6]: 4 / 0 / 0 |

The CDC column is one site (three species, 0–7 of 29–77 windows each) and
the field column two sites; each background rate rests on 6–30 min of audio,
and the indoor-speech file (6 min) swings most. Sensitivities 1–2 detect
about 1.7–2.4× more audible field windows than the default, at 2.0–3.1× its
false alarms. In the culture cups the engine finds almost nothing at any
level. Level 4 keeps its earlier point: the re-chosen one (nested 10.6 %
field recall at 8.2 false alarms/h) passed the stated rule but raised more
false alarms than level 3 on tonal sounds (*Strictness order*, below).
The previous version of this table gave higher false-alarm rates at levels
1–2 (34.5 and 20.9/h) and higher field-event rates at levels 1–4; recall
was identical at every level. The engine before this revision (`fb6e21b`)
reproduces the present figures for the earlier points exactly with the same
fold models, so the onset-frame fix did not change them; the earlier figures
came from an earlier engine build or fold fit.

For comparison, the **shipped weights** on the same whole recordings (NOT
held out: fitted on the first half of each recording, the level-3 point
chosen on all of them and the other burst points on their first halves):
field recall 47.2 / 33.8 / 28.2 / 6.3 / 2.8 % and CDC recall
12.3 / 7.4 / 0.6 / 0 / 0 % at levels 1–5; real-background false alarms
25.4 / 14.5 / 8.2 / 5.4 / 1.8 per hour (28 / 16 / 9 / 6 / 2 events). The
difference between the two tables is roughly what the leaks are worth: at
the default level 28.2 % in sample against 14.1 % held out.

#### Fixed dev/test split (test = DRC + construction site)

The same comparison on one held-out set, for deciding whether to ship
refitted weights. *Candidate*: refitted on the dev sites only (CDC, Ifakara,
bus stop, indoor speech; λ = 0.03 chosen by leave-one-site-out inside them).
*Shipped*: the current weights, which saw the first half of both test
recordings. Measured with the engine of that decision (before the onset-frame
fix and the new level-3 burst point); kept as the record of it.

| Sensitivity | DRC recall (75 windows): candidate / shipped | DRC events/h: candidate / shipped | Construction false alarms/h: candidate / shipped |
|---|---|---|---|
| 1 | 34.7 % / 53.3 % | 57.0 / 52.2 | 24.0 / 22.0 |
| 2 | 25.3 % / 40.0 % | 57.0 / 61.7 | 14.0 / 8.0 |
| 3 | 9.3 % / 20.0 % | 23.7 / 33.2 | 4.0 / 4.0 |
| 4 | 5.3 % / 8.0 % | 19.0 / 23.7 | 4.0 / 4.0 |
| 5 | 2.7 % / 2.7 % | 9.5 / 9.5 | 0 / 0 |

Track AUC on the held-out tracks (34 DRC mosquito vs 535 construction):
candidate **0.63**, shipped 0.93 — the shipped model had seen these very
recordings.

#### Superseded: within-recording time split (leaky)

Test = the second half of every MozzBNN recording, with weights and operating
points chosen on the first halves. Re-run with the engine of that time; the
published field figures at levels 2–4 were one event (5/h) lower, from an
earlier build of the engine.

| Sensitivity | Field-recording events/h (published) | CDC audible-window recall | Real background FA/h |
|---|---|---|---|
| 1 | 84.5 (84.5) | 9.7 % | 27.2 |
| 2 | 74.6 (69.6) | 3.2 % | 12.7 |
| 3 (default) | 34.8 (29.8) | 0 % | 10.9 |
| 4 | 14.9 (9.9) | 0 % | 9.1 |
| 5 | 5.0 (5.0) | 0 % | 3.6 |

### Plausibility weights: kept, and why

The rule was to ship refitted weights only if their grouped held-out metrics
are at least as good as the current weights'. They are not: on the held-out
DRC + construction set the candidate detects fewer audible windows at every
level that uses it (25 % vs 40 % at sensitivity 2) with equal or more false
alarms, and its track AUC is 0.63 against 0.93. That comparison favours the
current weights, which saw both recordings, so it does not show the current
weights generalise better — only that no refit has been shown to be at least
as good. On the two sources neither model ever saw, the candidate is no better
either: on ESC-50 it gives the same six events at the default level (1.84/h)
and more at sensitivity 2 (5.51 vs 4.59/h); on the human-labelled Culex set
it finds the same 12 of 94 episodes at the default level and fewer at
sensitivities 1–2 (31 and 34 vs 36 and 35), with fewer or equal unlabelled
events (below). The current weights therefore stay; their MozzBNN numbers
are not held out, and the leave-one-site-out table above is the estimate to
quote for new sites. (These comparisons, too, used the engine of that time.)

### Burst operating points chosen without the held-out site

Until this revision the burst operating points of each sensitivity level —
θ (`BURST_THETA`), K (`BURST_K`), W (`BURST_W_S`), tol (`BURST_TOL`) and the
silence gap (`BURST_GAP_S`) in `MN_LEVELS` — were constants chosen on the
first half of every MozzBNN recording, so no MozzBNN figure was fully held
out for them (Stephen Roberts' point). Here they are chosen again by the
site-grouped protocol.

#### Rules (written and committed before any number of this section was computed)

- **Objective — the original one.** The original choice (`dd0d84c`;
  `tools/real/accumulate-sim.js` states it) took, per level, the point with
  the highest audible-window recall on the dev recordings, CDC and field
  windows pooled, among the points whose false alarms on the dev real
  backgrounds stayed within a budget. Its per-level budgets were not
  recorded. They are fixed here as a halving ladder: **40, 20, 10 and 5 false
  alarms/h for levels 1–4** (accumulate-sim's 20/10/5 plus one doubling for
  level 1; the shipped levels sit near them, 34.5 / 20.9 / 8.2 / 5.5 per hour
  held out, so each level keeps its meaning). Level 5 has no burst path and
  is not touched. Recall and false alarms are those of the whole engine at
  that level (lock and burst paths, events counted as the app counts them),
  as in the tables above.
- **Grid** — the original one plus the gap and "off": θ ∈ {0.5, 0.6, 0.7,
  0.8}; K ∈ {1, 2, 3, 4} (K = 1 only with W = 15 s and tol = 0.03, as in the
  original grid); W ∈ {15, 30} s; tol ∈ {0.03, 0.06}; gap ∈ {0.1, 0.3} s;
  and the burst path off (K = 0). 105 points per level, the four shipped
  points among them. Ties go to the lower dev false-alarm rate, then to the
  shipped point, then to the more conservative point (higher θ, higher K,
  shorter W, narrower tol, longer gap, in that order). If no point meets the
  budget, the point with the fewest dev false alarms is taken (then the
  highest dev recall).
- **Synthetic constraint, level 3 only.** The original kept the default
  level's synthetic false alarms unchanged (hence its 0.3-s gap). A level-3
  point is admissible only if its pooled false-alarm events on the synthetic
  **dev** seeds (`tools/eval/eval.js --quick --split dev`; never the test
  seeds) do not exceed those of the shipped level-3 point. It is checked down
  the dev ranking until a point passes.
- **Primary estimate: nested leave-one-site-out.** In each of the six folds
  the plausibility model is the fold's own (fitted without the held-out site,
  λ = 0.01, `train.js --cv site --folds-out`), the point of each level is
  chosen on the five other sites by the rules above, and only that point is
  scored on the held-out site. Pooled over the folds, every site is scored
  once, by a choice that never saw it: CDC recall, field recall (Wilson 95 %
  over 10-s windows), field events/h and real-background false alarms/h
  (exact Poisson). This estimates how the procedure does at a new site. The
  shipped points are scored the same way (fold models, points fixed) for
  comparison; they keep their leak.
- **Secondary: the fixed dev/test split.** Chosen on CDC, Ifakara, bus stop
  and indoor speech (plausibility model fitted on those, λ = 0.01); scored on
  DRC + construction site. Reported, not used in the decision.
- **What ships.** The same rules applied to all six sites with the shipped
  plausibility weights give the leakage-free choice N. At each level where N
  differs from the current point C, N ships only if at that level (a) the
  nested-LOSO held-out field recall is no lower than C's held-out field recall
  (same fold models) minus the lower half-width of C's 95 % interval, and
  (b) the nested-LOSO real-background false alarms/h are no higher than C's
  plus the upper half-width of C's 95 % interval; otherwise the level keeps
  C. (This is the rule proposed in review for the default level, applied to
  every level that would change.) Either way this document ends with the
  nested-LOSO figures as the held-out numbers, and where C is kept it says
  that C itself has no fully held-out MozzBNN figure.
- **Never used for choosing**, re-run at every level with the engine that
  ships (and with C where it differs): ESC-50 and the labelled Culex set.
- **Order.** F_LO (`docs/CATALOGUE.md` §1.4) is decided first, with the
  current burst points; the burst points are then chosen at the F_LO that
  ships.
- **How it is computed.** Scoring 105 points × 4 levels × 8 plausibility
  models with the engine would take days. `tools/real/burst-choose.js` runs
  the engine once per level and recording with the burst path held open
  (every eligible track scored on every frame and nothing accumulated;
  nothing else in the engine depends on the burst constants), records the
  lock-path detections and each track's model features, and replays the
  burst decisions for any point and model. It is used only if it reproduces
  `tune.js` exactly — events and detected windows of every recording — for
  the four shipped points under the shipped model and under a fold model;
  the held-out tables are then recomputed with `tune.js` itself for the
  chosen points.

#### Results

**F_LO first.** 225 Hz met three of its five stated conditions and failed two
(synthetic false alarms 5 → 8; two regression tests: voiced speech and
sub-harmonic bursts), so F_LO stays 262 Hz (`docs/CATALOGUE.md` §7.2).
Everything below is at 262 Hz, with the engine after the onset-frame fix of
`docs/CATALOGUE.md` §7.1.

**The replay is exact.** Events, audible and detected windows, genus and
species counts of every recording agreed in 198 of 198 comparisons with
`tune.js` running the engine: the four shipped points × 9 recordings under
the shipped model and under the DRC fold model (72, the stated check), and 7
grid points × 9 recordings at levels 2 and 3 under the construction-site fold
model (126). The pooled held-out figures below were then recomputed with
`tune.js` for every fold's chosen point and agree with the replay to the last
digit. `tests/burst-choose.test.js` holds the replay to the engine frame by
frame on a synthetic signal.

**What was chosen** (θ, K, W, tol, gap; * = no point met the budget, so the
fewest dev false alarms, then the highest dev recall):

| Level (budget) | Each LOSO fold, chosen on the other five sites: CDC · Ifakara · DRC · bus stop · construction · speech held out | Dev/test split | **N**: all six sites, shipped weights (dev recall, FA/h) | **C**: current point |
|---|---|---|---|---|
| 1 (40/h) | 0.8,1,15,3 %,0.1 · 0.5,1,15,3 %,0.1 · 0.5,1,15,3 %,0.1 · 0.5,2,30,3 %,0.1 · 0.5,1,15,3 %,0.1 · 0.5,1,15,3 %,0.1 | 0.5,1,15,3 %,0.1 | 0.5, 1, 15 s, 3 %, 0.1 s (92.4 %, 39.0) | 0.6, 3, 30 s, 6 %, 0.1 s |
| 2 (20/h) | 0.6,3,30,3 %,0.1 · 0.6,3,30,3 %,0.1 · 0.5,4,30,3 %,0.3 · 0.8,1,15,3 %,0.1 · 0.6,3,30,3 %,0.3 · 0.6,3,30,3 %,0.1 | 0.6,1,15,3 %,0.1 | 0.7, 2, 30 s, 3 %, 0.3 s (33.2 %, 19.1) | 0.6, 3, 15 s, 3 %, 0.1 s |
| 3 (10/h) | 0.7,4,30,3 %,0.1 · 0.8,3,30,3 %,0.1 · 0.8,3,30,3 %,0.3 · 0.8,3,30,3 %,0.1 · 0.8,3,30,3 %,0.1* · 0.7,4,30,3 %,0.1 | 0.8,3,30,3 %,0.3* | **0.8, 3, 30 s, 3 %, 0.1 s** (13.5 %, 8.2) | 0.7, 4, 30 s, 6 %, 0.3 s |
| 4 (5/h) | 0.7,4,30,3 %,0.3* · 0.8,2,15,6 %,0.1* · 0.6,4,30,3 %,0.1* · 0.7,2,30,3 %,0.3 · 0.5,4,30,3 %,0.3* · 0.7,4,30,3 %,0.1* | 0.6,4,30,3 %,0.1* | **0.8, 2, 15 s, 3 %, 0.3 s*** (15.5 %, 5.4) | 0.8, 4, 30 s, 6 %, 0.3 s |

At level 3 the synthetic constraint (dev seeds; the shipped level-3 point
gives 3 events) removed points higher in the ranking — for N: 0.8,2,15,3 %,0.1
(7 events), 0.7,3,30,3 %,0.3 (5) and 0.8,2,15,3 %,0.3 (6) — before N, with 3.
At level 4 the lock path alone already gives more than 5 false alarms/h on
most sets of dev backgrounds, so the fallback took the most sensitive point
at that floor. Of the 32 choices in the table, 31 took a pitch tolerance of
3 % (the level-4 Ifakara fold took 6 %).

**Held out, nested leave-one-site-out** (every site scored once, by the point
its own fold chose without it, with the fold's plausibility model; `tune.js`).
C is scored the same way (fold models, points fixed) and keeps its leak.
Wilson / exact Poisson 95 % intervals:

| Level | | CDC recall (162 windows) | Field recall (142 windows) | Field events/h (0.40 h) | Real-background false alarms/h (1.10 h) |
|---|---|---|---|---|---|
| 1 | nested choice | 30.2 % [23.7–37.7] | 94.4 % [89.3–97.1] | 37.3 [20.9–61.5] | 49.9 [37.6–65.0] (55) |
| | C | 4.9 % [2.5–9.4] | 33.8 % [26.5–41.9] | 39.8 [22.7–64.6] | 28.1 [19.1–39.9] (31) |
| 2 | nested choice | 10.5 % [6.7–16.2] | 31.0 % [24.0–39.0] | 32.3 [17.2–55.3] | 21.8 [14.0–32.4] (24) |
| | C | 5.6 % [3.0–10.2] | 24.6 % [18.3–32.3] | 34.8 [19.0–58.4] | 18.2 [11.1–28.0] (20) |
| 3 | **nested choice** | 0 % [0–2.3] | **14.1 %** [9.3–20.8] | 24.9 [11.9–45.7] | **9.1** [4.4–16.7] (10) |
| | C | 0 % [0–2.3] | 9.2 % [5.4–15.0] | 17.4 [7.0–35.9] | 8.2 [3.7–15.5] (9) |
| 4 | **nested choice** | 0 % [0–2.3] | **10.6 %** [6.5–16.7] | 19.9 [8.6–39.2] | **8.2** [3.7–15.5] (9) |
| | C | 0 % [0–2.3] | 4.9 % [2.4–9.8] | 9.9 [2.7–25.5] | 5.4 [2.0–11.9] (6) |

Per site, level 3, nested choice / C: Ifakara 12 / 6 of 67 windows, DRC 8 / 7
of 75; bus stop 6 / 6, construction 3 / 2, speech 1 / 1 events. Level 4:
Ifakara 7 / 3, DRC 8 / 4; bus stop 6 / 4, construction 3 / 2, speech 0 / 0.

**Decision by the stated rule** (C's 95 % interval: lower bound of field
recall, upper bound of false alarms):

| Level | (a) field recall ≥ C's lower bound | (b) false alarms ≤ C's upper bound | Standing gates (`npm test`, `eval:quick`) | Strictness order (added after measuring; below) | Ships |
|---|---|---|---|---|---|
| 1 | 94.4 % ≥ 26.5 %: yes | 49.9 > 39.9/h: **no** | — | — | **C** |
| 2 | 31.0 % ≥ 18.3 %: yes | 21.8 ≤ 28.0/h: yes | **fails** a regression test | — | **C** |
| 3 | 14.1 % ≥ 5.4 %: yes | 9.1 ≤ 15.5/h: yes | pass | holds | **N** |
| 4 | 10.6 % ≥ 2.4 %: yes | 8.2 ≤ 11.9/h: yes | pass | **broken** | **C** |

- **Level 1.** Firing on a single burst (K = 1) finds almost every audible
  field window at a new site (94 %), but the false alarms rise with it,
  beyond the stated bound: C stays.
- **Level 2.** N met the stated rule, but with K = 2 and ±3 % two unrelated
  short tones within 30 s agree in pitch by chance often enough to fire:
  `tests/detector-robustness.test.js` ("short tones at scattered pitches are
  not accumulated", 0.7-s tones every 3 s at random 350–800 Hz) failed (98
  burst frames). Over eight seeds of that signal N fired in 7, C in 1. The
  tests are a standing gate (as for F_HI, `docs/CATALOGUE.md` §7), so C stays.
  At levels 3 and 4 the new points fired in none of the eight; level 1 (C)
  fired in 3 — an existing weakness of the most sensitive level.
- **Level 3 ships N.** Against C: a higher score per burst (θ 0.8 instead
  of 0.7); fewer bursts (K 3 instead of 4); pitch agreement within 3 %
  instead of 6 %; and a 0.1-s silence gap instead of 0.3 s (a pass that
  follows a short pause at the same pitch now counts). On the synthetic test
  seeds (`npm run eval:quick`, never used here) level 3 gives 7 false-alarm
  events where C gave 5 (one singing and one TV event, both burst
  detections; threshold 10), with detection unchanged
  (SNR50 −19.7 dB, pDetectLoud 1); confidence Brier 0.047 → 0.063 because
  those two false detections join the confidence set as negatives (5 → 7)
  with uncalibrated burst confidences (mean of negatives 0.58 → 0.64).
  `npm run bench:quick`: its synthetic voiced speech, which no level-3 point
  had detected, now gives one burst detection (33 of 644 frames, the 3-s
  hold). Engine copies that return one constant to C's value each remove it
  (gap 0.3 s, K 4, or tol 6 % — the intermittency rule uses the same
  tolerance, so a wider one marks more tracks as continuations): successive
  syllables near one habitual pitch, separated by pauses longer than 0.1 s,
  now count as separate passes. On the real indoor-speech recording (held
  out) level 3 gives 1 event in 6 min, as with C, and ESC-50 is unchanged.
- **Level 4 keeps C.** N (0.8, 2, 15 s, 3 %, 0.3 s: K 2 instead of 4, W 15
  instead of 30 s, tol 3 instead of 6 %) passed the stated rule and the
  standing gates and was committed (`e0774f0`), then withdrawn: measured
  after the choice, it broke the strictness order (below). The sensitivity
  scale runs from "catch faint tones" to "fewest false alarms", so a user who
  moves from level 3 to level 4 must not get more false alarms on hummed,
  sung and played notes; that product invariant outranks the rule's pass.
  Level 4's MozzBNN figures are therefore C's, not held out.

**On the dev/test split** (secondary; DRC + construction site, models fitted
on the four dev sites): level 3 chosen 0.8,3,30,3 %,0.3 — DRC 8 of 75 windows
(10.7 %) vs C 7 (9.3 %), construction 2 events vs 2; level 4 chosen
0.6,4,30,3 %,0.1 — 12 vs 4 windows, 3 vs 2 events; levels 1–2 chose K = 1
(DRC 72 and 68 of 75 windows, 25 and 27 construction events in 0.5 h, vs C's
25 and 21 windows, 14 and 7 events).

**Never used for choosing** — ESC-50 (1,960 non-insect clips, 3.27 h) and the
94 human-labelled Culex episodes (49.9 min), for the engine that ships (bold
point) and for the other point where they differ:

| Level | Point | ESC-50 false alarms/h [Poisson 95 %] (events) | Labelled Culex episodes detected [cluster bootstrap 95 %] | Unlabelled events/h [95 %] |
|---|---|---|---|---|
| 1 | **C** | 6.12 [3.74–9.46] (20) | 36 / 94, 38.3 % [28.6–47.7] | 27.7 [15.9–41.1] |
| 2 | **C** | 4.59 [2.57–7.57] (15) | 35 / 94, 37.2 % [25.4–47.4] | 20.5 [10.0–31.5] |
| 3 | **N** | 1.84 [0.67–4.00] (6, the same classes) | **18 / 94, 19.1 %** [8.9–29.2] | 13.2 [6.1–21.6] |
| 3 | C | 1.84 [0.67–4.00] (6) | 12 / 94, 12.8 % [5.9–20.0] | 14.4 [7.3–23.1] |
| 4 | N (withdrawn) | 2.45 [1.06–4.83] (8) | 15 / 94, 16.0 % [8.5–23.3] | 15.6 [8.4–22.9] |
| 4 | **C** | 1.22 [0.33–3.14] (4) | 7 / 94, 7.4 % [2.1–13.3] | 10.8 [4.8–17.8] |
| 5 | **lock path only** | 0.92 [0.19–2.68] (3) | 6 / 94, 6.4 % [1.4–11.3] | 8.4 [3.5–14.5] |

**What the held-out figures are.** The nested figures estimate the choosing
procedure at a site it never saw; the point that ships at level 3 (N) was
chosen by the same procedure on all six sites with the shipped plausibility
weights, which were themselves fitted on the first half of every MozzBNN
recording (the weights were kept, see above). With six folds, three of them
mosquito sites, the estimate is coarse: each mosquito site's figure rests on
one site's choice. For levels 1, 2 and 4, which keep C, no MozzBNN figure is
fully held out; the C rows above are the best available and are optimistic
by an unknown amount.

#### Strictness order: why level 4 keeps C

**What N would have done at level 4.** On the held-out MozzBNN sites N was
stricter than level 3 (field recall 10.6 vs 14.1 %, false alarms 8.2 vs
9.1/h), but on ESC-50 it gave 8 events to level 3's 6, and on the labelled
set more unlabelled events (15.6 vs 13.2/h). On the synthetic test seeds of
`tools/eval` (the 14 hard in-band adversaries, 5 min each, 1.17 h; measured
after the choice and never used to choose) it gave 34 false-alarm events to
level 3's 23; C gives 10 at level 4 (level 3 with its own earlier point:
20). N's level-4 events were humming 8, singing 4, flute 4, birds 3, child
speech 2 and violin 2, plus fan, midge and TV events that level 3 also has.
N fires on two bursts within 15 s (K = 2), and repeated notes of a voice or
an instrument agree within 3 % easily: the weakness that stopped the level-2
point, which no test covered at level 4. The stated rule had a synthetic
condition only at level 3, so N passed it; the order of the levels is a
product invariant that outranks that pass, and C stays.

| Level 4 point | MozzBNN field recall, nested (C: fold models, point fixed) | Real-background FA/h | ESC-50 FA/h (events) | Labelled Culex | Synthetic hard set, test seeds, events in 1.17 h (level 3 ships 23) |
|---|---|---|---|---|---|
| N (withdrawn) | 10.6 % [6.5–16.7] | 8.2 [3.7–15.5] | 2.45 (8) | 16.0 % | 34 |
| **C** (ships) | 4.9 % [2.4–9.8] | 5.4 [2.0–11.9] | 1.22 (4) | 7.4 % | 10 |

**The standing gate.** `npm run eval:quick` now checks the order on every
run (`tools/eval/thresholds.json`, `levelOrder`). Stated before any of its
counts were measured: the tonal set is humming, singing, whistling, violin,
flute, child speech and TV (the voiced, sung, whistled, played and TV
classes of the hard set); run 0 of the dev split and of the test split,
1 min per class (the duration chosen by run time alone; it adds ≈ 17 s to
`eval:quick` on 4 workers, 24 → 41 s); false-alarm events pooled over the set, separately per split; in
each split, events must not rise from level 3 to 4 or from 4 to 5; 2 → 3
asserted only if it held today. As a positive control, an engine copy with N
at level 4 must fail it. Results:

| Engine | Split | Level 2 | Level 3 | Level 4 | Level 5 | Order |
|---|---|---|---|---|---|---|
| Ships (level 4 = C) | dev | 6 | 2 | 0 | 0 | holds |
| | test | 8 | 3 | 0 | 0 | holds |
| Control (level 4 = N) | dev | 6 | 2 | 4 | 0 | **fails** 3 → 4 |
| | test | 8 | 3 | 7 | 0 | **fails** 3 → 4 |

The control fails, so one minute per class detects this regression. The
order 2 → 3 holds in both splits and is asserted too; level 1 is not in the
check. With level 3 at 2–3 events and levels 4–5 at 0, the gate catches a
stricter level that adds events, not a small loss of margin.
`tests/level-order.test.js` (in `npm test`) keeps the gate and its
thresholds from being removed or weakened silently.

### Offline simulation: re-choosing the operating point without the held-out site

`tools/real/accumulate-sim.js` replays bursts from collected tracks and, per
fold, picks θ, K, W and tol on the other sites (highest recall with dev
real-background false alarms ≤ 10/h), then scores only that choice on the
held-out site. It omits the engine's intermittency rule, so its absolute
recall runs high; the drop from dev to held-out is the point.

| Held-out site | Chosen on the other sites (θ, K, W, tol) | Dev result | Held-out result |
|---|---|---|---|
| CDC | 0.8, 2, 30 s, 6 % | recall 70.4 %, 9.1 FA/h | CDC recall 16.0 % |
| Ifakara | 0.6, 4, 30 s, 6 % | recall 60.3 %, 7.3 FA/h | recall 40.3 % |
| DRC | 0.5, 4, 15 s, 3 % | recall 30.1 %, 7.3 FA/h | recall 26.7 % |
| Bus stop | 0.7, 2, 15 s, 3 % | 10.0 FA/h | 4.0 FA/h |
| Construction site | 0.6, 4, 30 s, 3 % | 5.0 FA/h | 10.0 FA/h |
| Indoor speech | 0.5, 4, 30 s, 3 % | 9.0 FA/h | 59.3 FA/h |

Pooled held-out: CDC 16.0 % [11.2–22.5], field 33.1 % [25.9–41.2], real
background 11.8 FA/h [6.3–20.2]. Five of the six choices lost recall or
gained false alarms on the new site (indoor speech: six-fold); only the bus
stop came out better than on the sites it was chosen on.

### Held-out household false alarms (ESC-50, 49 classes, 3.27 h, never used for any choice)

1,960 clips (the 40 *insects* clips excluded) cut from 1,498 freesound source
recordings. Intervals: exact Poisson on the count, and a bootstrap over the
source recordings (clips of one source share a microphone and a scene).

| Engine | False alarms/h [95 %: Poisson; source bootstrap] | Classes that fired |
|---|---|---|
| Previous production engine (`e46de8d`) | 7.35 [4.71–10.93; 4.01–11.03] (24 events) | siren 10, wind 4, church bells 4, 6 others |
| Shipped engine, sensitivity 1 | 6.12 [3.74–9.46; 3.47–9.15] (20) | mouse click 3, church bells 3, snoring 2, siren 2, door creak 2, 8 others |
| Shipped engine, sensitivity 2 | 4.59 [2.57–7.57; 2.41–7.34] (15) | mouse click 3, church bells 3, snoring 2, 7 others |
| **Shipped engine, sensitivity 3 (default)** | **1.84** [0.67–4.00; 0.60–3.38] (6) | church bells 2, snoring, siren, glass breaking, mouse click (the same with the previous level-3 burst point) |
| Shipped engine, sensitivity 4 | 1.22 [0.33–3.14; 0.30–2.50] (4) | mouse click, church bells, glass breaking, snoring (the withdrawn level-4 point N: 2.45/h, 8 events) |
| Shipped engine, sensitivity 5 | 0.92 [0.19–2.68; 0–2.13] (3) | mouse click, church bells, glass breaking |
| Refitted candidate weights, sensitivity 3 | 1.84 (the same six events) | as the shipped engine |
| Refitted candidate weights, sensitivity 2 | 5.51 [3.27–8.71; 3.05–8.37] (18) | the shipped engine's classes, plus one more each of cow, cat and door creak |

Six events is a small count: the default-level rate is known only to within
a factor of about six (0.6–4/h). It is still clearly below the previous
engine's (intervals do not overlap).

### What did not work

These were explored on the superseded time split (dev = first halves); the
figures are kept as they were measured then.

- Loosening the hand-set gates (continuity, modulation SNR, pitch rate, vote)
  traces a poor curve on real data: 28 % recall cost 22 false alarms/h, 81 %
  recall cost 51/h and destroyed genus accuracy (13 %).
- Burst accumulation with no intermittency rule matched the simulation on real
  data (dev CDC recall 17.5 %) but tripled synthetic false alarms (held notes
  and tones fragment into many "bursts"); kept only at sensitivities 1–2 with a
  0.1 s gap.
- The dev-split gains on the CDC *cup* recordings did not survive even the
  time split (48 % → 6.5 % at the most permissive simulated point). Leaving
  the CDC site out, the engine finds 0–6 % of its audible windows.

## Second round: crawling for more real data (independent, human-labelled)

**What exists and where.** A web search and a crawl of every public repository
named in the mosquito-acoustics literature found these labelled datasets:

| Dataset | Content | Hosted on | Reachable from the build environment |
|---|---|---|---|
| HumBugDB (Kiskin et al., NeurIPS 2021) | 20 h, 36 species | Zenodo 4904800 | no (network policy) |
| BioDCASE 2026 Task 5 (cross-domain species) | 271,380 clips, 9 species, 60.7 h | Zenodo 19095788 | no |
| Abuzz (Mukundarajan et al., eLife 2017) | 1,285 phone recordings, 20 species | Dryad 10.5061/dryad.98d7s (Zenodo mirror 4964774) | no |
| Tiny MosquitoSong (Supratak et al., PLOS ONE 2024) | 1,324 recordings, 4 species, **sexed** | Google Drive | no |
| Funchal bioacoustic set (Vasconcelos et al., Sci Data 2020) | Ae. aegypti, Culex, Culiseta | figshare | no |
| **HumBug `MFCC_features`** (Oxford) | **57 Culex phone recordings, 49.9 min, 8 kHz, 5,824 human 1-s presence labels** (HumBug Zooniverse) | GitHub | **yes** |
| **HumBug `classification-platform`** (Oxford) | An. arabiensis (30.7 s, 44.1 kHz), presence/no-presence test clips | GitHub | **yes** |

Allowing `zenodo.org` in the environment's network settings would unlock
HumBugDB, BioDCASE and the Abuzz mirror — over 80 h of labelled audio.

**Independence check.** The new Culex recordings were cross-correlated
against the MozzBNN CDC Culex recording used for tuning: maximum normalised
cross-correlation 0.24 (a shared recording scores ≈ 1). No parameter was
fitted or chosen on them, so they need no split. One caveat: the male
component of the species model (below) was added after looking at this set,
and it also widens the range of wingbeat frequencies the engine accepts, so
this set is not untouched by design choices. Their 57 ids are not in the
HumBugDB metadata, so whether they share a cage, phone or day is unknown.

### Held-out results against human labels (94 labelled Culex flight episodes, 49.9 min)

Intervals: cluster bootstrap over the 57 recordings (episodes of one recording
are not independent).

| Engine | Episodes detected | Detection events with no human label within ±2 s (upper bound on FA) |
|---|---|---|
| Previous production engine (`e46de8d`), sensitivity 3 | 4 / 94 (4.3 %) [1.0–8.1] | 9.6/h [3.5–17.4] |
| Shipped engine, sensitivity 1 | 36 / 94 (38.3 %) [28.6–47.7] | 27.7/h [15.9–41.1] |
| Shipped engine, sensitivity 2 | **35 / 94 (37.2 %)** [25.4–47.4] | 20.5/h [10.0–31.5] |
| **Shipped engine, sensitivity 3 (default)** | **18 / 94 (19.1 %)** [8.9–29.2] | 13.2/h [6.1–21.6] |
| Shipped engine, sensitivity 4 | 7 / 94 (7.4 %) [2.1–13.3] | 10.8/h [4.8–17.8] |
| Shipped engine, sensitivity 5 | 6 / 94 (6.4 %) [1.4–11.3] | 8.4/h [3.5–14.5] |
| Level 3 with the previous burst point (C) | 12 / 94 (12.8 %) [5.9–20.0] | 14.4/h [7.3–23.1] |
| Refitted candidate weights (dev sites only), sensitivity 3 / 2 / 1, earlier build | 12 / 34 / 31 of 94 (12.8 / 36.2 / 33.0 %) | 14.4 / 20.5 / 30.1 per h |

The shipped rows are the engine of this revision. An earlier build gave the
same episodes at sensitivities 1–3 with more unlabelled events (30.1, 25.3
and 16.8/h); the engine before this revision (`fb6e21b`) already gives the
present figures, so neither the onset-frame fix nor the burst points changed
them at levels 1–2.

Crowd labels miss faint insects, so the last column over-counts false alarms.
The 94 episodes come from 36 of the 57 recordings, so each figure rests on
about three dozen recordings; the intervals are correspondingly wide (the
default-level recall could be anywhere from about 9 % to 29 %). The
withdrawn level-4 point N found 15 episodes (16.0 %) with 15.6 unlabelled
events/h, more than level 3's 13.2/h.

Because the male component was added after looking at this set, the shipped
engine was re-run with it switched off (`labelled.js --no-male`): detection is
identical at every level (12, 35 and 36 of 94; same unlabelled events). Only
identification changes — Culex is a ≥ 20 % candidate in 21.6 % instead of
30.1 % of detected labelled frames at sensitivity 2 — so the detection figures
above are not inflated by that post-hoc change.

### Male mosquitoes explain the identification failures

On these Culex recordings the engine called most detections *Aedes* (and some
*Culiseta*). The wingbeat inside the human-labelled seconds is bimodal —
300–350 Hz and, dominant, **600–700 Hz** (median 641 Hz), matching the MozzBNN
CDC Culex (638 Hz). Published Cx. quinquefasciatus wingbeats: **females
≈ 365–500 Hz** (means 415–455 Hz), **males ≈ 485–720 Hz** (means 534–717 Hz)
(Sci Rep 2025, doi:10.1038/s41598-025-89608-7; J R Soc Interface 2022,
doi:10.1098/rsif.2022.0285). Culture-cage recordings are dominated by flying
males; a male Culex at ≈ 640 Hz is indistinguishable by wingbeat from a female
*Aedes*. (A missing-fundamental explanation was tested and largely rejected:
power at f/2 is only 1.7–3 dB above an unrelated control frequency.)

The species model now carries a **male component for every species**
(≈ 1.42× the female wingbeat, low prior 0.25 because males do not seek hosts),
and every detection reports `maleP`; the app says "could be a male mosquito —
males don't bite" when it matters. On the held-out Culex set (no location),
Culex is now a ≥ 20 % candidate in 30 % of detected labelled frames at
sensitivity 2 (14 % at the default); the top-1 genus remains mostly wrong
(0–4 % correct) — wingbeat alone cannot separate these, and
the app now shows that uncertainty instead of a confident wrong answer. The
synthetic regression gate still passes.

### A real recording through the real app

The HumBug An. arabiensis clip, played as the microphone into the app in
headless Chromium with an Ifakara (Tanzania) location: detected as
**Anopheles**, measured **423–425 Hz** (An. arabiensis females ≈ 400–450 Hz),
zero JS errors.

## Third round: pitch-matched recall, the noise floor and frame blanking

Engine unchanged in behaviour. This round adds two controls to the real-data
sweep, tests one hypothesis about the noise floor (false), finds what does
remove the frames in which a mosquito is audible (frame blanking), tests four
ways of keeping those frames (none adopted), and tabulates which plausibility
gates reject real mosquito tracks.

### Two controls beside the recall figure

Recall so far counted an audible 10-s window as found when it held a
detection at **any** pitch, so a false alarm inside a mosquito recording
scored as a hit. `tools/real/tune.js` now reports, per recording and pooled:

- **pitch-matched (f0-matched) recall**: the window counts only if a detection
  in it has its f0 within ±6 % of the tone f0 that the detector-independent
  estimator found in an audible frame of the same window. Windows whose only
  agreement is an octave (detection ≈ 2× or ≈ ½× the tone) are counted
  separately and are not hits. The estimator searches 380–900 Hz and the
  engine 262–900 Hz, so "½×" can be the engine on a fundamental the estimator
  cannot see, or a sub-harmonic error; the count shows how many.
- **chance rate**: the share of the 10-s windows of the real background
  recordings (bus stop, construction site, indoor speech; 394 windows) that
  hold one or more detections. It is the any-pitch statistic on audio without
  a mosquito. It is not a chance rate for a pitch-matched hit: a background
  window has no tone to match.

Every earlier field of the sweep output is unchanged (765 fields of the
earlier baseline file compared, 0 differ). Held out by site, fold models,
engine of this revision:

| Level | CDC any | CDC pitch-matched | Field any | Field pitch-matched | Field octave-only (of which ½×) | CDC + field pitch-matched | Field events/h | Background events (per h) | Chance rate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8/162 = 4.9 % | 8/162 = 4.9 % | 48/142 = 33.8 % | 37/142 = 26.1 % [19.5–33.8] | 8 (5) | 45/304 = 14.8 % [11.3–19.2] | 39.8 | 31 (28.1) | 75/394 = 19.0 % [15.5–23.2] |
| 2 | 9/162 = 5.6 % | 9/162 = 5.6 % | 35/142 = 24.6 % | 28/142 = 19.7 % [14.0–27.0] | 7 (3) | 37/304 = 12.2 % [9.0–16.3] | 34.8 | 20 (18.2) | 35/394 = 8.9 % [6.5–12.1] |
| 3 (default) | 0/162 | 0/162 | 20/142 = 14.1 % | 17/142 = 12.0 % [7.6–18.3] | 3 (2) | 17/304 = 5.6 % [3.5–8.8] | 24.9 | 10 (9.1) | 14/394 = 3.6 % [2.1–5.9] |
| 4 | 0/162 | 0/162 | 7/142 = 4.9 % | 6/142 = 4.2 % | 1 (0) | 6/304 = 2.0 % | 9.9 | 6 (5.4) | 7/394 = 1.8 % |
| 5 | 0/162 | 0/162 | 4/142 = 2.8 % | 3/142 = 2.1 % | 1 (0) | 3/304 = 1.0 % | 9.9 | 2 (1.8) | 2/394 = 0.5 % |

Brackets: Wilson 95 % over windows, which treats windows of one recording as
independent and is therefore too narrow. No CDC window was octave-only at any
level. Three field windows at level 1, and none at the other levels, held
only a detection at an unrelated pitch.

What the controls change:

- Of the 20 field windows found at the default level, 17 are at the tone's
  pitch and 3 are an octave away (2 at ½×, 1 at 2×). The pitch-matched field
  recall is **12.0 %**, not 14.1 %. At level 1 it is 26.1 %, not 33.8 %.
- Ifakara session 2 at the default level: 2 of 25 windows found, both an
  octave away, none at the pitch.
- At level 1 a fifth of the background windows hold a detection (19.0 %).
  The CDC any-pitch recall there (4.9 %) is lower than that, so the
  any-pitch count alone could not tell it from background activity. Two
  things do: all 8 windows are at the tone's pitch, and of the 153 CDC
  windows the estimator calls inaudible, 0–1 holds a detection at any level.

### Does the noise floor learn a mosquito as noise?

Hypothesis: the per-bin noise floor of `FarFieldTracker.process` follows a
persistent mosquito tone (strong-line rise of 4 %/s, the plain average with
τ = 9.3 s below four times the floor, the start-up calibration, the machine
flag with its notch) and so removes the tone it should detect.

**Rule, written before any number was measured.** Unit: the audible frames of
the independent estimator, each recording streamed whole at the default
level. At the tone's bin, compare the engine's floor with a shadow floor that
follows the same update rule but is frozen in every bin within ±2 bins of the
first three harmonics of a live track. The hypothesis is supported for a
recording if (D1) the median loss of whitened level against the frozen floor
is ≥ 3 dB, or (D2) ≥ 20 % of the audible frames lose ≥ 3 dB, or (D3) ≥ 10 %
of the audible frames are blanked, notched at the tone's bin, or on a track
flagged as a machine. 3 dB is a factor 2 in the engine's tone evidence; less
cannot turn a 0–5 % recall into a useful one.

| Recording | Audible frames | Floor under the tone above its neighbourhood, net of the recording's own spectrum: median / 90th pct (dB) | … first → last third of the recording (dB) | Level lost against the frozen floor: median / 90th / 99th pct (dB) | Frames losing ≥ 3 dB | Notched / machine track / in calibration |
|---|---|---|---|---|---|---|
| CDC *Ae. aegypti* | 777 | 0.2 / 2.1 | 1.1 → −0.1 | −0.1 / 0.3 / 0.8 | 0.0 % | 0.0 % / 0.0 % / 0.4 % |
| CDC *Ae. albopictus* | 959 | 0.3 / 2.7 | 1.3 → 0.0 | 0.0 / 0.4 / 1.0 | 0.0 % | 0.0 % / 0.0 % / 0.1 % |
| CDC *Cx. quinquefasciatus* | 219 | 0.3 / 2.2 | 0.8 → 0.1 | 0.0 / 0.4 / 0.7 | 0.0 % | 0.0 % / 0.0 % / 0.9 % |
| Ifakara session 1 | 1634 | 0.2 / 2.1 | 0.4 → 0.0 | −0.1 / 0.7 / 1.7 | 0.0 % | 0.0 % / 0.0 % / 0.2 % |
| Ifakara session 2 | 1164 | 0.3 / 3.6 | 1.6 → 0.2 | −0.5 / 0.4 / 1.1 | 0.0 % | 0.0 % / 0.0 % / 0.8 % |
| DRC | 2077 | 0.6 / 2.6 | 0.3 → 0.5 | 0.0 / 1.4 / 2.5 | 0.3 % | 0.0 % / 0.0 % / 0.4 % |

**Decision: the hypothesis is false for the floor.** D1 and D2 fail in all
six recordings. The floor under the tone stands 0.2–0.6 dB (median) above its
neighbourhood, and that excess falls during five of the six recordings
instead of growing. Freezing the floor under every live track would return
at most 0.0 dB at the median and 2.5 dB at the 99th percentile. No audible
frame is notched or on a machine-flagged track. The floor is not what
suppresses the culture-cup mosquitoes, and no engine change was made for it.

A second, non-causal reference was also computed (a floor held at its value
from before each tone began). It gives 0.0–1.7 dB at the median; in Ifakara
session 1, 20.7 % of the kept audible frames lose ≥ 3 dB against it. The net
excess over the neighbouring bins in that recording is 0.2 dB, so what rose
there is the level of the whole neighbourhood, which the local normaliser
divides out, not the line.

### Frame blanking discards the frames in which the mosquito is audible

The same rule, part D3. A frame whose mean local normaliser exceeds
`BLANK_NORM` = 2 is discarded whole: no bin adds evidence and every track
misses the frame.

| Recording | All frames blanked | Audible frames blanked | Blank runs: median / 90th pct / longest (s) | Tone above the local level in blanked audible frames: median / 10th pct (dB) | … in kept audible frames (dB) |
|---|---|---|---|---|---|
| CDC *Ae. aegypti* | 6.4 % | **39.6 %** | 0.19 / 0.74 / 2.88 | 17.4 / 11.3 | 12.2 / 6.4 |
| CDC *Ae. albopictus* | 5.1 % | **25.0 %** | 0.19 / 0.56 / 2.79 | 17.0 / 11.0 | 11.8 / 7.4 |
| CDC *Cx. quinquefasciatus* | 5.1 % | **21.5 %** | 0.19 / 0.56 / 2.97 | 16.4 / 10.5 | 11.6 / 4.4 |
| Ifakara session 1 | 41.5 % | **58.9 %** | 0.28 / 2.51 / 13.37 | 17.4 / 10.7 | 16.2 / 9.9 |
| Ifakara session 2 | 34.8 % | **41.9 %** | 0.65 / 1.76 / 3.53 | 16.1 / 10.4 | 13.3 / 6.3 |
| DRC | 26.7 % | **46.7 %** | 0.09 / 1.95 / 6.22 | 14.9 / 8.7 | 14.0 / 9.2 |
| Bus stop | 25.4 % | — | 0.19 / 0.56 / 6.13 | — | — |
| Construction site | 35.4 % | — | 0.19 / 0.93 / 13.75 | — | — |
| Indoor speech | 38.8 % | — | 0.19 / 1.21 / 6.50 | — | — |

**Decision: supported in all six recordings (limit 10 %).** Between a fifth
and three fifths of the audible frames are discarded before any gate sees
them. In the CDC recordings 5.1–6.4 % of all frames are blanked but
21.5–39.6 % of the audible ones: the frames in which the insect is audible
are the loud ones. The blank runs are short (median 0.09–0.65 s), so this is not a floor
that lags a step in level. In the blanked audible frames the tone stands
14.9–17.4 dB (median) above the local level, as far as or further than in
the audible frames that are kept. The frames are discarded for their
broadband level, not for want of a line.

### Keeping loud frames: four candidates, none adopted

**Rule, written before any candidate was run.** Four candidates, all
constants: `BLANK_NORM` 8 (A8) and 0, no blanking (A0); and a new constant
`BLANK_KEEP_W` of 8 (K8) or 16 (K16), which does not discard a loud frame but
lets a bin count only if its locally normalised level reaches that value,
every other bin and every track without such a line behaving as in a blanked
frame. The values were fixed beforehand (8 is 9 dB above the local level;
16 is 12 dB, the independent estimator's own threshold).

Choice, nested leave-one-site-out with the existing fold models: on each
fold's five development sites, at levels 1 and 3, a candidate is admissible
if its background events stay within 1.25× the baseline's at both levels and
its chance rate rises by no more percentage points than its pooled
pitch-matched recall; among admissible candidates the fold takes the highest
pitch-matched count, otherwise it keeps the baseline. The candidate chosen by
most folds would ship, and only if, on the held-out sites at levels 1–3:
(F1) pooled pitch-matched recall falls at no level and rises at one or more,
with neither CDC nor field falling by more than 2 windows, and a gain of 2
windows or fewer counting as no measurable effect; (F2) background events
rise by no more than 25 % (31 → ≤ 38, 20 → ≤ 25, 10 → ≤ 12); (F3) the chance
rate rises by no more points than the pooled pitch-matched recall; (F4)
`npm test` and `npm run -s eval:quick` pass with the thresholds unchanged;
(F5) background events at levels 4 and 5 do not rise.

**Choice on the development sites.** All six folds keep the baseline. Every
candidate fails both admissibility conditions in every fold: its background
events exceed 1.25× the baseline's at level 1 or 3, and its chance rate
rises by more points than its pitch-matched recall at level 1 or 3. So the
nested held-out estimate is the baseline table above.

**Held-out sites, each candidate fixed** (reported, not used for the choice;
fold models not refitted):

| Level | Engine | CDC pitch-matched (of 162) | Field pitch-matched (of 142) | CDC + field (of 304) | Background events (per h) | Chance rate (of 394) |
|---|---|---|---|---|---|---|
| 1 | baseline | 8 | 37 | 45 = 14.8 % | 31 (28.1) | 75 = 19.0 % |
| 1 | K16 | 18 | 32 | 50 = 16.4 % | 37 (33.6) | 86 = 21.8 % |
| 1 | K8 | 23 | 37 | 60 = 19.7 % | 36 (32.7) | 113 = 28.7 % |
| 1 | A8 | 25 | 39 | 64 = 21.1 % | 50 (45.4) | 128 = 32.5 % |
| 1 | A0 | 25 | 50 | 75 = 24.7 % | 49 (44.5) | 136 = 34.5 % |
| 2 | baseline | 9 | 28 | 37 = 12.2 % | 20 (18.2) | 35 = 8.9 % |
| 2 | K16 | 13 | 21 | 34 = 11.2 % | 20 (18.2) | 37 = 9.4 % |
| 2 | K8 | 13 | 20 | 33 = 10.9 % | 27 (24.5) | 45 = 11.4 % |
| 2 | A8 | 16 | 24 | 40 = 13.2 % | 28 (25.4) | 55 = 14.0 % |
| 2 | A0 | 17 | 29 | 46 = 15.1 % | 30 (27.2) | 60 = 15.2 % |
| 3 | baseline | 0 | 17 | 17 = 5.6 % | 10 (9.1) | 14 = 3.6 % |
| 3 | K16 | 3 | 13 | 16 = 5.3 % | 13 (11.8) | 18 = 4.6 % |
| 3 | K8 | 3 | 14 | 17 = 5.6 % | 15 (13.6) | 23 = 5.8 % |
| 3 | A8 | 4 | 18 | 22 = 7.2 % | 13 (11.8) | 25 = 6.3 % |
| 3 | A0 | 5 | 10 | 15 = 4.9 % | 16 (14.5) | 26 = 6.6 % |

**Decision: nothing ships.** `BLANK_NORM` stays 2 and `BLANK_KEEP_W` stays 0;
the engine's output is identical to the previous revision (the baseline sweep
re-run with the final code is byte-identical). On the held-out table each
candidate also fails F1, F2 and F3 on its own:

- Every candidate finds more of the culture-cup mosquitoes at every level
  (level 1: 8 → 18–25 of 162; level 3: 0 → 3–5), with no octave-only window
  and 0–2 of the 153 inaudible CDC windows detected. Blanking does cost CDC
  recall.
- Background events rise with every candidate at every level but one (K16 at
  level 2, equal), by up to 61 % (A8 at level 1, 31 → 50), and the chance
  rate rises by more points than the pooled pitch-matched recall at every
  level for every candidate.
- Field pitch-matched recall falls at levels 2 and 3 for K8 and K16 (28 →
  20–21 and 17 → 13–14), at level 1 for K16 (37 → 32), at level 2 for A8
  (28 → 24) and at level 3 without blanking (17 → 10). The cause was not
  investigated.
- Against the baseline's own curve through its five levels (false alarms/h
  against pooled pitch-matched windows), every candidate at levels 2 and 3
  lies below it, except A0 at level 2, which is 1.7 windows above (46
  against 44.3 interpolated at the same false-alarm rate). They move along
  the existing trade-off or fall short of it. At level 1 the candidates lie
  beyond the curve's last point, where there is nothing to compare with.

The blanked frames hold mosquito lines and, in the background recordings,
other lines that the present track evidence does not tell apart. Keeping
them is worth another test once the evidence can. The constant and its code
path stay in the engine, off, with a test (`tests/blank-keep.test.js`).

### Where an audible frame stops

Default level, fold models, share of each recording's audible frames. Each
frame is counted at the first stage that stops it.

| Stage | CDC *Ae. aegypti* | CDC *Ae. albopictus* | CDC *Cx. quinquefasciatus* | Ifakara session 1 | Ifakara session 2 | DRC |
|---|---|---|---|---|---|---|
| Audible frames | 780 | 960 | 221 | 1637 | 1173 | 2086 |
| In the 2-s start-up calibration | 0.4 % | 0.1 % | 0.9 % | 0.2 % | 0.8 % | 0.4 % |
| Excluded (speech label) | 2.4 % | 2.0 % | 10.4 % | 0.0 % | 0.0 % | 0.0 % |
| **Frame blanked** | 39.4 % | 24.3 % | 19.0 % | 58.8 % | 41.6 % | 46.5 % |
| No track at the tone: all four track slots held by other tracks | 14.7 % | 15.9 % | 13.6 % | 3.9 % | 10.0 % | 3.4 % |
| No track: statistic below 0.2 τ | 5.4 % | 4.8 % | 6.8 % | 1.2 % | 2.1 % | 2.8 % |
| No track at f0, one at f0/2 | 0.6 % | 3.2 % | 3.2 % | 2.3 % | 3.9 % | 0.4 % |
| No track: sub-harmonic veto, band edge, merged peak or association | 5.1 % | 4.8 % | 5.4 % | 1.4 % | 3.8 % | 1.0 % |
| Track at the tone, below τ | 4.0 % | 4.4 % | 10.4 % | 1.4 % | 2.0 % | 1.0 % |
| Track ≥ τ, younger than 0.35 s | 9.7 % | 10.8 % | 7.2 % | 8.3 % | 8.2 % | 5.8 % |
| **Track eligible** (≥ τ, ≥ 0.35 s) | 18.2 % | 29.7 % | 23.1 % | 22.5 % | 27.6 % | 38.7 % |
| … eligible frames on which every lock-path gate passes | 0 of 142 | 7 of 285 | 0 of 51 | 14 of 369 | 16 of 324 | 78 of 807 |
| … on a track marked a continuation (cannot count as a burst) | 42.3 % | 28.8 % | 23.5 % | 32.0 % | 42.9 % | 33.1 % |
| … model score ≥ 0.6 / ≥ 0.8 | 40.1 % / 9.9 % | 58.6 % / 25.6 % | 43.1 % / 17.6 % | 65.9 % / 40.1 % | 47.5 % / 7.1 % | 42.1 % / 10.9 % |
| Audible frames with a detection at the tone's pitch | 0.0 % | 0.0 % | 0.0 % | 2.2 % | 0.0 % | 1.2 % |

Three things stop audible frames, in this order of size: blanking (above);
the four track slots being held by other tracks, which costs 14–16 % of the
CDC audible frames (a mean of 3.4–3.8 of the 4 slots is in use in every
recording, and a new line does not displace a weaker track); and the
plausibility gates, which pass 0–10 % of the eligible frames on the lock
path.

### Which gates reject mosquito tracks

A track is a *mosquito track* if it sits at the estimator's tone on audible
frames, and a *background track* if it is in a background recording. Only
eligible frames count. Share of tracks that fail the gate on more than half
of their eligible frames, with the number of tracks, then the share failing
on every frame. The last column divides the background share of failing
track-frames by the mosquito share (CDC and field together): above 1 the
gate rejects background more than mosquitoes, below 1 the reverse.

| Lock-path gate | CDC mosquito tracks (23) | Field mosquito tracks (97) | Background tracks (2119) | Track-frames failing: CDC / field / background | Background ÷ mosquito |
|---|---|---|---|---|---|
| `short` (younger than 1.1 s) | 57 % (13) / 43 % | 47 % (46) / 35 % | 77 % (1623) / 60 % | 33 % / 31 % / 61 % | 1.56 |
| `gaps` (present in under 75 % of frames) | 65 % (15) / 52 % | 51 % (49) / 28 % | 87 % (1851) / 74 % | 72 % / 51 % / 87 % | 1.64 |
| `steady:n/a` (the modulation test cannot run) | 65 % (15) / 61 % | 46 % (45) / 38 % | 94 % (1982) / 87 % | 45 % / 31 % / 89 % | 1.87 |
| `steady` (the test ran and found no modulation) | 0 | 0 | 0 % (4) | 0 % / 0 % / 1 % | — |
| `pitch` (pitch moves faster than the limit) | 22 % (5) / 4 % | 38 % (37) / 21 % | 9 % (201) / 6 % | 35 % / 40 % / 11 % | **0.27** |
| `vibrato` | 17 % (4) / 17 % | 31 % (30) / 19 % | 28 % (594) / 20 % | 21 % / 27 % / 28 % | 0.99 |
| `h2>h1` (second harmonic above the first) | 0 | 23 % (22) / 16 % | 7 % (147) / 5 % | 0 % / 26 % / 7 % | **0.38** |
| `harmonic` (at 2× or 3× a stronger track) | 9 % (2) / 0 % | 11 % (11) / 3 % | 3 % (65) / 1 % | 7 % / 10 % / 4 % | **0.28** |
| `harmonic-comb` | 0 | 2 % (2) / 1 % | 17 % (365) / 12 % | 1 % / 6 % / 18 % | **10.34** |
| `sub` | 0 | 0 | 1 % (15) | 0 % / 0 % / 1 % | — |
| `pure` | 0 | 0 | 0 % (3) | 0 % / 0 % / 0 % | — |
| Machine gates | 0 | 0 | 0 | 0 % / 0 % / 0 % | — |
| One or more frames with every lock gate passing | 1 (4 %) | 14 (14 %) | 32 (2 %) | | |
| Locked | 0 | 3 | 9 | | |
| Burst path: a hard veto on every frame | 1 (4 %) | 7 (7 %) | 264 (12 %) | | |
| Burst path: marked a continuation (cannot count) | 3 (13 %) | 35 (36 %) | 299 (14 %) | | |
| Burst path: best model score ≥ 0.5 / 0.6 / 0.7 / 0.8 | 48 % / 39 % / 35 % / 26 % | 75 % / 67 % / 54 % / 34 % | 33 % / 21 % / 12 % / 5 % | | |
| Burst path: counted as a burst at this level | 6 (26 %) | 16 (16 %) | 90 (4 %) | | |
| Track length: median / 90th pct (s) | 1.02 / 2.04 | 1.39 / 5.20 | 0.84 / 2.04 | | |

When `harmonic` fails, the other gates are not evaluated for that frame, so
their shares are slightly understated. The CDC column rests on 23 tracks.

- `short`, `gaps` and `steady:n/a` reject most background tracks (77–94 %)
  and about half of the mosquito tracks (46–65 %). They are what stops a real
  mosquito on the lock path: its track is typically 1.0–1.4 s long, present
  in 59–73 % of its frames (median), and too short or too broken for the
  modulation test to run. Blanked runs longer than the 0.4 s a track survives
  cut tracks short, so these three gates and the blanking are not independent.
- `pitch`, `h2>h1` and `harmonic` reject mosquito track-frames 2.6 to 3.7
  times as often as background ones. The measured pitch rate of mosquito
  tracks is the same as that of background tracks (median 72 Hz/s CDC,
  63 Hz/s field, 68 Hz/s background). `h2>h1` fails only on field tracks
  (22 of 97): their ratio of second to first harmonic has median 0.42 and
  upper quartile 2.4, against 0.23 and 0.36 for the CDC tracks.
- `vibrato` does not discriminate (ratio 0.99).
- `harmonic-comb` is the one gate with a large ratio (10.3) at little cost in
  mosquito tracks (2 of 120).
- `sub`, `pure`, `steady` and the machine gates almost never fire on these
  recordings, on either side.
- The burst path's intermittency rule marks 36 % of field mosquito tracks as
  continuations of an earlier track, which cannot count; at level 1 it
  marks 58 % of the CDC (11 of 19) and 60 % of the field mosquito tracks
  (56 of 93).

The same tables for any level, constants or model:
`node tools/real/diagnose.js out.json --level 3 --plaus $O/folds-loso.json`.

## Bottom line

Measured on sites it never saw — neither the plausibility model nor the
burst operating point of the default level was chosen with the site being
scored — the engine at the default sensitivity detects about **one in seven**
audible mosquito windows in real field recordings (14.1 % [9.3–20.8]; DRC
10.7 %, Ifakara 17.9 %) and none in the CDC culture cups, at **9.1 false
alarms/h** [4.4–16.7] on street, construction and speech audio. Counting only
detections at the mosquito's own pitch, the field figure is **12.0 %**
[7.6–18.3] (17 of 142 windows; 19.7 % at sensitivity 2), and 3.6 % of the
10-s windows of that background audio hold a detection. Sensitivity 2
raises field recall to about **one in four** (24.6 %) at 18 false alarms/h,
but its burst operating point (and sensitivity 1's) is the one chosen on part
of every MozzBNN recording: the leakage-free choice failed its stated rule
there, so those two figures keep a small leak. The uncertainty is wide — two
field sites, one culture site, each held-out figure resting on one site's
choice — and none of these places is a bedroom. On the two sources no choice
ever touched, the default level gives **1.84 false alarms/h** on 49 classes
of household sound (ESC-50; 95 % 0.6–3.4) and detects **19.1 %**
(8.9–29.2 %) of human-labelled Culex flight episodes — **37.2 %** at
sensitivity 2 — against 4.3 % for the previous engine. Closing the gap needs
what these public sources lack: **phone recordings of free-flying, sexed,
temperature-logged mosquitoes at measured distances in real bedrooms, from
many rooms and phones**, plus tens of hours of real night-time household
audio — and access to the full HumBugDB audio and the BioDCASE 2026 set on
Zenodo, whose site and device metadata would allow leave-one-site and
leave-one-device-out tests with more than a handful of groups.

## Reproduce

```bash
eval "$(tools/real/fetch.sh ~/mosquito-real-data | tail -1)"   # clones pinned sources, exports paths
export REAL_CACHE=/tmp/mn-real; O=/tmp/mn-out; mkdir -p $O
node tools/real/tune.js cache
# Rows of every whole recording (tagged with recording and site), then the model fits
node tools/real/collect.js $O/rows.jsonl --min-age 0.35
node tools/real/collect.js $O/rows-synth-test.jsonl --min-age 0.35 --no-real --synth-seeds test
node tools/real/train.js $O/rows.jsonl --cv site --lambda 0.01 --folds-out $O/folds-loso.json   # LOSO, shipped λ
node tools/real/train.js $O/rows.jsonl --cv site                 # LOSO, λ chosen (1)
node tools/real/train.js $O/rows.jsonl --cv recording            # by recording
node tools/real/train.js $O/rows.jsonl --cv track --lambda 0.01  # old grouping, for comparison
node tools/real/train.js $O/rows.jsonl --scheme dev-test --cv site --out $O/candidate.json --folds-out $O/folds-devtest.json
# Engine on held-out sites
echo '[{"level":1},{"level":2},{"level":3},{"level":4},{"level":5}]' > $O/levels.json
node tools/real/tune.js sweep $O/levels.json --scheme loso --side test --plaus $O/folds-loso.json > $O/loso-refit.json
node tools/real/tune.js sweep $O/levels.json --scheme loso --side test > $O/loso-shipped.json     # not held out
node tools/real/tune.js sweep $O/levels.json --scheme dev-test --side test --plaus $O/folds-devtest.json > $O/devtest-candidate.json
node tools/real/tune.js sweep $O/levels.json --scheme dev-test --side test > $O/devtest-shipped.json
node tools/real/accumulate-sim.js $O/rows.jsonl $O/folds-loso.json --scheme loso --synth-test $O/rows-synth-test.jsonl
# Burst operating points without the held-out site (≈ 25 min record, minutes to choose).
# Run from a checkout of d16b4cc: the points current there (C) enter the ties and the
# level-3 synthetic reference.
node tools/real/train.js $O/rows.jsonl --scheme dev-test --cv site --lambda 0.01 --out $O/devtest-l001.json --folds-out $O/folds-devtest-l001.json
node tools/real/burst-choose.js record $O/bc --levels 1,2,3,4 --jobs 3
node tools/real/burst-choose.js validate $O/bc --levels 3                      # replay vs engine, shipped model
node tools/real/burst-choose.js validate $O/bc --levels 3 --plaus $O/folds-loso.json --fold drc
node tools/real/burst-choose.js choose $O/bc --loso $O/folds-loso.json --devtest $O/folds-devtest-l001.json --synth --json $O/choose.json
# then tune.js sweep per fold (--fold NAME, the fold's chosen points as configs) recomputes the nested table
# Third round: the sweep now also prints pitch-matched recall and the chance rate (same commands as above).
# Noise floor, blanking, funnel and per-gate tables (Markdown on stdout, numbers in the JSON):
node tools/real/diagnose.js $O/diagnose-L3.json --level 3 --plaus $O/folds-loso.json > $O/diagnose-L3.md
# Blanking candidates: chosen on each fold's development sites, reported on the held-out sites
echo '[{"level":1},{"level":1,"BLANK_KEEP_W":16},{"level":1,"BLANK_KEEP_W":8},{"level":1,"BLANK_NORM":8},{"level":1,"BLANK_NORM":0}]' > $O/blank-l1.json   # likewise levels 2 and 3
node tools/real/tune.js sweep $O/blank-l1.json --scheme loso --side dev  --plaus $O/folds-loso.json --jobs 4 > $O/blank-l1-dev.json
node tools/real/tune.js sweep $O/blank-l1.json --scheme loso --side test --plaus $O/folds-loso.json --jobs 4 > $O/blank-l1-test.json
# Held-out sources
node tools/real/realdata.js --only esc50 --level 3                  # household false alarms (also --level 1 … 5)
node tools/real/labelled.js --levels 1,2,3,4,5                      # human-labelled Culex (also --plaus $O/candidate.json, --no-male)
node tools/real/realdata.js --only esc50 --level 3 --root <checkout of e46de8d>   # ESC-50, previous engine
node tools/real/labelled.js --root <checkout of e46de8d> --levels 3   # same test, previous engine
# Superseded time-split table: run the same commands from a checkout of 1855bb5, as documented there
```
