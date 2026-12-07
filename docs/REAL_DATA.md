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
meaning); everything else is the shipped engine (see *What "held out" covers*).
Field = Ifakara and DRC; real background = bus stop, construction site, indoor
speech (all far noisier than a bedroom).

| Sensitivity | CDC culture recall (162 audible windows) | Field recall (142 windows): DRC / Ifakara | Field events/h | Real-background false alarms/h (1.10 h): bus / construction / speech |
|---|---|---|---|---|
| 1 | 4.9 % [2.5–9.4] | **33.8 %** [26.5–41.9]: 34.7 / 32.8 % | 62.1 [40–92] | 34.5 [24–47]: 28 / 32 / 79 |
| 2 | 5.6 % [3.0–10.2] | **24.6 %** [18.3–32.3]: 25.3 / 23.9 % | 52.2 [32–80] | 20.9 [13–31]: 18 / 18 / 50 |
| 3 (default) | 0 % [0–2.3] | **9.2 %** [5.4–15.0]: 9.3 / 9.0 % | 22.4 [10–43] | 8.2 [3.7–15.5]: 12 / 4 / 10 |
| 4 | 0 % | 4.9 % [2.4–9.8]: 5.3 / 4.5 % | 14.9 [5–33] | 5.5 [2.0–11.8]: 8 / 4 / 0 |
| 5 (lock path only) | 0 % | 2.8 % [1.1–7.0]: 2.7 / 3.0 % | 9.9 [3–26] | 1.8 [0.2–6.6]: 4 / 0 / 0 |

The CDC column is one site (three species, 0–7 of 29–77 windows each) and the
field column two sites; each background rate rests on 6–30 min of audio, and
the indoor-speech file (6 min) swings most. Sensitivities 1–2 detect about
2.7–3.7× more audible field windows than the default, at 2.5–4.2× its false
alarms. In the culture cups the engine finds almost nothing at any level.

For comparison, the **shipped weights** on the same whole recordings (NOT
held out: they were fitted on the first half of each): field recall 47.2 /
33.8 / 14.8 / 6.3 / 2.8 % and CDC recall 12.3 / 7.4 / 0 / 0 / 0 % at levels
1–5; false alarms 30.9 / 15.4 / 8.2 / 5.5 / 1.8 per hour. The difference
between the two tables is roughly what the leak was worth.

#### Fixed dev/test split (test = DRC + construction site)

The same comparison on one held-out set, for deciding whether to ship
refitted weights. *Candidate*: refitted on the dev sites only (CDC, Ifakara,
bus stop, indoor speech; λ = 0.03 chosen by leave-one-site-out inside them).
*Shipped*: the current weights, which saw the first half of both test
recordings.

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
points chosen on the first halves. Re-run with the current engine; the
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
quote for new sites.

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
| **Shipped engine, sensitivity 3 (default)** | **1.84** [0.67–4.00; 0.60–3.38] (6) | church bells 2, snoring, siren, glass breaking, mouse click |
| Shipped engine, sensitivity 2 | 4.59 [2.57–7.57; 2.41–7.34] (15) | mouse click 3, church bells 3, snoring 2, 7 others |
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
| **Shipped engine, sensitivity 3 (default)** | **12 / 94 (12.8 %)** [5.9–20.0] | 16.8/h [9.5–26.2] |
| Shipped engine, sensitivity 2 | **35 / 94 (37.2 %)** [25.4–47.4] | 25.3/h [14.4–37.2] |
| Shipped engine, sensitivity 1 | 36 / 94 (38.3 %) [28.6–47.7] | 30.1/h [17.8–45.2] |
| Refitted candidate weights (dev sites only), sensitivity 3 / 2 / 1 | 12 / 34 / 31 of 94 (12.8 / 36.2 / 33.0 %) | 14.4 / 20.5 / 30.1 per h |

Crowd labels miss faint insects, so the last column over-counts false alarms.
The 94 episodes come from 36 of the 57 recordings, so each figure rests on
about three dozen recordings; the intervals are correspondingly wide (the
default-level recall could be anywhere from about 6 % to 20 %).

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

## Bottom line

Measured on sites it never saw, the engine at the default sensitivity detects
about **one in ten** audible mosquito windows in real field recordings
(9.2 %, two sites: 9.0 % and 9.3 %) and essentially none in the CDC culture
cups, at 8 false alarms/h on street, construction and speech audio.
Sensitivity 2 raises field recall to about **one in four** (24.6 %) at
21 false alarms/h. These are lower than the figures published before
(which re-used each recording's first half), and even they keep a small
leak: the burst operating points were chosen on part of every MozzBNN
recording. Their uncertainty is wide — two field sites, one culture site —
and none of these places is a bedroom. On the two sources no choice ever
touched, the default level gives **1.84 false alarms/h** on 49 classes of
household sound (ESC-50; 95 % 0.6–3.4) and detects **12.8 %** (5.9–20.0 %)
of human-labelled Culex flight episodes — **37.2 %** at sensitivity 2 —
against 4.3 % for the previous engine. Closing the gap needs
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
# Held-out sources
node tools/real/realdata.js --only esc50 --level 3                  # household false alarms (also --level 2, --plaus $O/candidate.json)
node tools/real/labelled.js --levels 1,2,3                          # human-labelled Culex (also --plaus $O/candidate.json, --no-male)
node tools/real/realdata.js --only esc50 --level 3 --root <checkout of e46de8d>   # ESC-50, previous engine
node tools/real/labelled.js --root <checkout of e46de8d> --levels 3   # same test, previous engine
# Superseded time-split table: run the same commands from a checkout of 1855bb5, as documented there
```
