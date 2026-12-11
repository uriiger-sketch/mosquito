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

**The levels changed in the fifth round** (December 2026; section "Fifth
round: the sensitivity ladder"): there are now six, 0 ("Max") to 5, and
levels 1 and 3 have other burst operating points than in the tables of the
first four rounds, which describe the levels as they were when each was
written. Levels 2, 4 and 5 are unchanged.

**What the app shows changed in the sixth round** (section "Sixth round:
what reaches the user"): every detection the engine reports is now shown,
below 70 % confidence as a "possible mosquito". The engine figures of the
earlier rounds are not affected.

**The app preselects level 1 from version 3.6.0** (level 3 before; a saved
choice is kept). "The default level" in this document means level 3
throughout: the level the app preselected when each round was written, the
engine's own default and the reference level of `tools/eval`. Why level 1:
with each operating point chosen without the scored site it finds 92 of 304
audible mosquito windows at the mosquito's pitch where level 3 finds 24, and
47 of 94 labelled Culex episodes against 19, for 19 against 10 events on
ESC-50 (3.27 h) and 39 against 10 visible events on the street,
construction-site and speech recordings (1.10 h); its events that reach 70 %
and are shared number 1 on those recordings against 5 at level 3, and 11
against 9 on ESC-50 (fifth and sixth rounds). That choice was made after
those figures were known, on the owner's stated preference for more true
detections at the price of more false alarms; it is not the outcome of a
rule stated beforehand.

**The analysis geometry was tested in the seventh round** (section "Seventh
round: analysis window and hop") and stays at an 8192-point window every
4096 samples; every figure in this document is at that geometry unless its
table says otherwise.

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

## Fourth round: episodes and track management

Engine output unchanged at every sensitivity level (the baseline sweep of the
third round, re-run with the final code, is byte-identical). This round asks
whether a different **structure** of the track evidence — which tracks exist
and what counts as one burst — gives a better trade of recall against false
alarms than today's, with the operating point chosen without the held-out
site in every case. Three structures were compared with today's. At a budget
of 30 background events per hour all three find more audible windows at the
mosquito's pitch than today's structure does (93, 116 and 102 of 304 against
69); at 60 per hour none differs measurably (163, 154, 168 against 167); at
10 per hour none does either (33, 26, 20 against 28). The constants are in
the engine, off; no level uses them yet.

### What the third round left to test

The third-round funnel named three losses after blanking: the four track
slots are full (14–16 % of the CDC audible frames have no track for that
reason), a blank run longer than 0.4 s ends every track, and the burst
path's intermittency rule marks 58–60 % of mosquito tracks at sensitivity 1
as continuations of another track, which can never count. The third has a
cause that the rule's constant hides. The rule asks whether a strong track
(T ≥ τ/2) held the pitch in the `BURST_GAP_S` = 0.1 s before a track was
born. T is the integrated statistic, with a memory of 1.28 s per e-fold
(λ = 0.93 per frame), so a track remains strong after its tone has stopped
(for seconds, on a strong synthetic tone); the silence that the rule really
requires is that memory plus 0.1 s. A second track on the same pass, after
a blank run or beside the first, is a continuation, and a continuation
never counts, whatever the model says of it.

### Constants added (each defaults to today's behaviour)

| Constant | Default | What a non-default value does |
|---|---|---|
| `BURST_EPISODE` (`MN_PL`) | 0 | 1: the unit that may count as one burst is an **episode**, not a track. An episode is the set of tracks that follow one another at one pitch (±`BURST_TOL`) without `BURST_GAP_S` in which none of them is strong. Whichever of its tracks first qualifies earns the episode's one burst; today only a track with no predecessor can. A continuous tone that the tracker cuts into pieces is one episode, hence one burst, as today. |
| `BURST_MIN_FR` (`MN_PL`) | 1 | Number of frames, counted over the track (or over the episode), on which the model score reaches `BURST_THETA` before the burst counts. |
| `TRACK_BLANK_S` (`MN_DSP`) | 0 | > 0: a blanked frame does not count toward `TRACK_MISS_S`; a track ends after this many seconds of blanked frames on end; continuity (`pres`) is taken over the frames that were not blanked. |
| `MAX_TRACKS` (`MN_DSP`, existing) | 4 | 8 was measured. |

An episode's pitch is that of the latest frame in which one of its tracks is
strong **and** its line stands out (whitened level ≥ 4). A track that coasts
on the memory of a tone that has stopped reads the pitch of noise, and in
the first form of the rule it dragged the episode's pitch away and split one
continuous synthetic tone into several episodes; that was found on synthetic
tones before any real-data number of this round existed (amendment A1
below). `setSensitivity` now returns every constant that some level names to
its default before it applies a level, so that a level which names
`MAX_TRACKS` does not leave it set for the next one.

### Rules (written before any number of this section was computed)

Written to a scratch file before the first measurement of this round; the
third round's tables had been seen. Given here in substance.

**Structures.** Today's (**B0**) and three candidates, nested, no others:

- **E**: `BURST_EPISODE` 1, with `BURST_MIN_FR` ∈ {1, 3} as part of the grid.
- **ET**: E + `MAX_TRACKS` 8 + `TRACK_BLANK_S` 1.5; fold models refitted on
  rows collected with these constants.
- **ETK**: ET + `BLANK_KEEP_W` 8 (the third round's K8: a loud frame keeps the
  bins ≥ 8× the local level); fold models refitted. One blanking candidate
  only; K16, A8 and A0 were not compared.

Decided beforehand not to build: a lock path that votes on the learned
model (it is the burst path at K = 1 with `BURST_MIN_FR` > 1, which is in
the grid); loosening single lock-path gates; changing the `harmonic` rule.

**Operating points** (the same for every family): sensitivity "0" (level 1
with `TAU_BASE` 24, i.e. τ = 16.8), 1, 2, 3 × θ ∈ {0.5, 0.6, 0.7, 0.8, 0.9} ×
K ∈ {1, 2, 3, 4} × W ∈ {15, 30} s × tol ∈ {0.03, 0.06} × gap ∈ {0.1, 0.3} s
(K = 1 only with W = 15 s and tol = 0.03), plus "burst path off": 524
points; 1,044 for the candidates (× `BURST_MIN_FR` 1 and 3). Levels 4 and 5
were left out (≤ 6 of 304 windows today).

**Budget Bx.** Background events ≤ x per background hour **and** background
10-s windows with a detection ≤ 2.5 × that number of events. The second
clause was added beforehand because the event counter merges detections of
one genus less than 60 s apart: a detector that fires all the time shows few
events. 2.5 windows per event is today's level 1 (75 windows, 31 events). On
all three backgrounds (1.10 h): B10 = 11 events and 27 windows, B30 = 33 and
82, B60 = 66 and 165.

**Nested choice.** Per leave-one-site-out fold, with that fold's
plausibility model, on the fold's five development sites: the point within
budget with the most pitch-matched windows (CDC + field); ties → fewer
background events, fewer background windows, the more conservative point.
The point is scored on the held-out site. Pooled over the six folds (every
recording scored once, by a point and a model that never saw its site) this
is the family's **held-out frontier value** at the budget.

**Win condition** for a candidate family against B0's held-out value:

- W1: above B0 by more than 6 windows of 304 at B30 or at B60, and not below
  B0 by more than 6 at the other;
- W2: where the gain is claimed, the chance rate rises by no more
  percentage points than the pooled pitch-matched recall;
- W3: realised held-out background events no more than 25 % above B0's (or
  within the budget);
- W4: `npm test` and `eval:quick` pass with the constants at the delivered
  values, and a continuous tone cut into pieces is one burst with the
  structure on.

B10 is reported, not decided on. **Decision:** deliver the simplest family
that meets W1–W4 (E before ET before ETK); a more complex one replaces a
simpler qualifying one only if it is more than 6 windows better at one of
B30, B60 and not more than 6 worse at the other. If none qualifies the
constants stay in the engine, off. Levels 1–5 stay bit-identical in every
case.

**Replay.** The frontier is computed by replaying recorded burst-path traces
(`tools/real/frontier.js`, an extension of `burst-choose.js`), used only if
it agrees exactly with `tune.js` running the engine at ≥ 6 points × 9
recordings × 2 models per family; the chosen points are then run in the
engine and those numbers are reported.

**Amendment A1** (after debugging on synthetic tones, before any real-data
frontier number): the definition of an episode given above (lasts while a
track is strong; pitch from frames in which the line stands out; a track
joins on any frame). Rejected without measurement: ending an episode when
the line itself is absent for the gap, which would count a faint continuous
tone that flickers around the threshold as many passes.

**One change made after numbers were seen.** The rule's fallback when no
point is within budget said "the fewest events". For ETK at B10 that picked
a point that fires in 57 % of the background windows (few events because
they merge). The fallback now takes the fewest background windows, then
events. It affects B10 only (ETK on all six folds, the other families on
one), which is not decided on. Before the change ETK's B10 value was 295 of
304 at 16 background events, with 225 of the 394 background windows holding
a detection (on the development sites up to 393 windows in 14 events); after
it, 20 of 304.

### Replay against the engine

Identical detections-derived counts (events, windows, pitch-matched windows)
in every comparison: B0 54 of 54, E 72 of 72, ET 72 of 72, ETK 54 of 54
(recording × point × model). The 72 nested choices of the table below (4
families × 3 budgets × 6 folds) were then run in the engine by
`tune.js sweep`; all twelve pooled rows equal the replay's.

### Held-out frontier

Engine runs. Models: B0 and E use the fold models of the earlier rounds
(fitted on the five other sites' rows from today's tracker, λ = 0.01); ET
and ETK use fold models refitted the same way on rows collected with their
own tracker constants (ET: 130 mosquito tracks — CDC 43, Ifakara 54, DRC
33 — and 2,649 real-background tracks, out-of-fold track AUC by site 0.69
[0.58–0.76]; ETK: 109 and 3,682, 0.73 [0.65–0.81]). 304 audible windows
(CDC 162, field 142); 394 background windows in 1.10 h.

| Budget | Family | CDC + field pitch-matched | CDC | Field | Any pitch: CDC / field | Octave-only: CDC / field (of which ½×) | Background events (per h) | Chance rate | Inaudible CDC windows with a detection |
|---|---|---|---|---|---|---|---|---|---|
| B10 | B0 | 28/304 = 9.2 % | 0/162 | 28/142 = 19.7 % | 0 / 33 | 0 / 5 (3) | 11 (10.0) | 17/394 = 4.3 % | 0/153 |
| B10 | E | 33/304 = 10.9 % | 5/162 = 3.1 % | 28/142 = 19.7 % | 5 / 31 | 0 / 3 (2) | 13 (11.8) | 22/394 = 5.6 % | 0/153 |
| B10 | ET | 26/304 = 8.6 % | 9/162 = 5.6 % | 17/142 = 12.0 % | 9 / 23 | 0 / 6 (3) | 14 (12.7) | 19/394 = 4.8 % | 0/153 |
| B10 | ETK | 20/304 = 6.6 % | 7/162 = 4.3 % | 13/142 = 9.2 % | 7 / 15 | 0 / 2 (1) | 18 (16.3) | 28/394 = 7.1 % | 0/153 |
| **B30** | B0 | **69/304 = 22.7 %** | 28/162 = 17.3 % | 41/142 = 28.9 % | 32 / 51 | 3 / 8 (5) | 32 (29.0) | 62/394 = 15.7 % | 3/153 |
| **B30** | E | **93/304 = 30.6 %** | 33/162 = 20.4 % | 60/142 = 42.3 % | 36 / 68 | 0 / 6 (2) | 34 (30.9) | 105/394 = 26.6 % | 2/153 |
| **B30** | ET | **116/304 = 38.2 %** | 56/162 = 34.6 % | 60/142 = 42.3 % | 61 / 72 | 2 / 8 (5) | 37 (33.6) | 86/394 = 21.8 % | 3/153 |
| **B30** | ETK | **102/304 = 33.6 %** | 50/162 = 30.9 % | 52/142 = 36.6 % | 54 / 56 | 1 / 2 (1) | 35 (31.8) | 83/394 = 21.1 % | 4/153 |
| B60 | B0 | 167/304 = 54.9 % | 78/162 = 48.1 % | 89/142 = 62.7 % | 88 / 98 | 1 / 6 (2) | 58 (52.6) | 182/394 = 46.2 % | 19/153 |
| B60 | E | 163/304 = 53.6 % | 62/162 = 38.3 % | 101/142 = 71.1 % | 64 / 109 | 0 / 5 (1) | 50 (45.4) | 177/394 = 44.9 % | 12/153 |
| B60 | ET | 154/304 = 50.7 % | 65/162 = 40.1 % | 89/142 = 62.7 % | 70 / 100 | 0 / 9 (2) | 55 (49.9) | 168/394 = 42.6 % | 15/153 |
| B60 | ETK | 168/304 = 55.3 % | 73/162 = 45.1 % | 95/142 = 66.9 % | 78 / 102 | 2 / 2 (1) | 43 (39.0) | 208/394 = 52.8 % | 6/153 |

No interval is given: windows of one recording are not independent, and the
spread that matters here is that of the choice (see "Other budgets"). The
budget was met on the development sites by every fold's choice at B30 and
B60; at B10 by five of six folds for B0, E and ET and by none for ETK (its
points at sensitivity 3 all exceed 11 events on five sites; levels 4 and 5
were not in the grid). The realised held-out events exceed the budget for E,
ET and ETK at B30 (34, 37, 35 against 33) and for B0 not (32).

Per recording (pitch-matched / audible windows; background: events, windows
with a detection of 179, 179 and 36):

| Budget | Family | CDC *Ae. aegypti* | CDC *Ae. albopictus* | CDC *Cx. quinq.* | Ifakara s1 | Ifakara s2 | DRC | Bus stop | Construction site | Indoor speech |
|---|---|---|---|---|---|---|---|---|---|---|
| B10 | B0 | 0/56 | 0/77 | 0/29 | 18/42 | 0/25 | 10/75 | 6 ev, 9 w | 3 ev, 5 w | 2 ev, 3 w |
| B10 | E | 2/56 | 3/77 | 0/29 | 17/42 | 0/25 | 11/75 | 7 ev, 11 w | 4 ev, 6 w | 2 ev, 5 w |
| B10 | ET | 0/56 | 8/77 | 1/29 | 8/42 | 1/25 | 8/75 | 10 ev, 13 w | 4 ev, 6 w | 0 ev, 0 w |
| B10 | ETK | 2/56 | 4/77 | 1/29 | 6/42 | 1/25 | 6/75 | 8 ev, 12 w | 6 ev, 11 w | 4 ev, 5 w |
| B30 | B0 | 9/56 | 17/77 | 2/29 | 17/42 | 6/25 | 18/75 | 14 ev, 25 w | 9 ev, 23 w | 9 ev, 14 w |
| B30 | E | 8/56 | 23/77 | 2/29 | 22/42 | 10/25 | 28/75 | 15 ev, 29 w | 11 ev, 62 w | 8 ev, 14 w |
| B30 | ET | 23/56 | 28/77 | 5/29 | 20/42 | 11/25 | 29/75 | 22 ev, 52 w | 11 ev, 22 w | 4 ev, 12 w |
| B30 | ETK | 22/56 | 26/77 | 2/29 | 25/42 | 9/25 | 18/75 | 19 ev, 41 w | 10 ev, 24 w | 6 ev, 18 w |
| B60 | B0 | 23/56 | 42/77 | 13/29 | 34/42 | 18/25 | 37/75 | 25 ev, 63 w | 22 ev, 95 w | 11 ev, 24 w |
| B60 | E | 19/56 | 36/77 | 7/29 | 33/42 | 21/25 | 47/75 | 25 ev, 67 w | 17 ev, 90 w | 8 ev, 20 w |
| B60 | ET | 20/56 | 38/77 | 7/29 | 29/42 | 22/25 | 38/75 | 27 ev, 91 w | 20 ev, 62 w | 8 ev, 15 w |
| B60 | ETK | 28/56 | 38/77 | 7/29 | 35/42 | 18/25 | 42/75 | 21 ev, 85 w | 13 ev, 94 w | 9 ev, 29 w |

The points chosen at B30 (S = sensitivity, M3 = `BURST_MIN_FR` 3):

| Held-out site | B0 | E | ET | ETK |
|---|---|---|---|---|
| CDC | S3 θ0.6 K2 W30 tol0.03 gap0.3 | S3 θ0.8 K1 gap0.3 M3 | S3 θ0.6 K3 W30 tol0.03 gap0.1 | S3 θ0.5 K4 W30 tol0.03 gap0.1 |
| Ifakara | S1 θ0.5 K3 W30 tol0.03 gap0.1 | S1 θ0.6 K2 W30 tol0.03 gap0.1 M3 | S2 θ0.6 K3 W30 tol0.03 gap0.1 | S3 θ0.6 K3 W30 tol0.03 gap0.1 M3 |
| DRC | S0 θ0.5 K4 W30 tol0.03 gap0.1 | S0 θ0.5 K4 W30 tol0.03 gap0.1 | S0 θ0.5 K4 W30 tol0.03 gap0.1 M3 | S3 θ0.5 K4 W30 tol0.03 gap0.1 M3 |
| Bus stop | S2 θ0.5 K3 W30 tol0.03 gap0.1 | S2 θ0.5 K3 W30 tol0.03 gap0.1 | S3 θ0.5 K3 W30 tol0.06 gap0.1 M3 | S3 θ0.5 K4 W30 tol0.03 gap0.1 |
| Construction site | S3 θ0.5 K3 W30 tol0.03 gap0.1 | S0 θ0.6 K3 W30 tol0.03 gap0.1 | S2 θ0.6 K3 W30 tol0.03 gap0.1 M3 | S3 θ0.6 K4 W30 tol0.03 gap0.1 |
| Indoor speech | S2 θ0.8 K1 gap0.1 | S2 θ0.5 K2 W15 tol0.03 gap0.1 M3 | S3 θ0.5 K3 W30 tol0.03 gap0.1 M3 | S3 θ0.5 K4 W30 tol0.03 gap0.1 |

Three readings of these tables:

- **B30.** Every candidate is above B0 by more than the margin: E +24
  windows, ET +47, ETK +33. For ET the gain is in all six mosquito
  recordings and largest in the culture cups (CDC 28 → 56 of 162; field 41 →
  60 of 142). No more CDC windows are octave-only (3 → 2) and the inaudible
  CDC windows with a detection do not rise (3 → 3 of 153). The chance rate
  rises too: 15.7 % → 21.8 % for ET (+6.1 points against +15.5 points of
  recall), 21.1 % for ETK, and 26.6 % for E (+10.9 points against +7.9 of
  recall; 62 of the 105 windows are the construction site, where the fold
  chose sensitivity 0).
- **B60.** No candidate differs from B0 by more than the choice's own
  scatter: −4, −13, +1 windows. The chosen points are K = 1 to 3 at θ
  0.5–0.8: little accumulation is asked for, and an episode rule has little
  to merge. At this budget 43–53 % of the background windows hold a
  detection, and the any-pitch CDC recall (64–88 of 162 = 40–54 %) is about
  that share (a rough comparison: only 6–19 of the 153 inaudible CDC windows
  hold a detection, so the cups are quieter than the streets). "60 events
  per hour" on these recordings is a detector that is active in about half
  of all 10-s windows; the event count understates it because events merge.
- **B10.** No candidate differs measurably from B0 (+5, −2, −8). Today's
  structure finds no CDC window there and the candidates 5–9 of 162.
- For reference, today's level 1 held out by site is 45/304 at 31 events and
  a chance rate of 19.0 % (third round). B0's nested choice at B30, a
  different burst point per fold in the same structure, gives 69/304 at 32
  events and 15.7 %. Part of what a new level ladder can gain does not need
  the new structure.

### In-sample frontier (an upper bound, not a result)

The best point within budget chosen on all nine recordings, each recording
scored by the model that never saw its site. Pitch-matched windows of 304
(CDC + field), with the point's own background events and windows:

| Background events ≤ | B0 | E | ET | ETK |
|---|---|---|---|---|
| 11 | 23 (3 + 20; 11 ev, 20 w) | 33 (9 + 24; 11 ev, 23 w) | 32 (7 + 25; 11 ev, 15 w) | none within budget |
| 16 | 39 (8 + 31; 16 ev, 27 w) | 57 (16 + 41; 16 ev, 33 w) | 66 (31 + 35; 16 ev, 24 w) | 27 (8 + 19; 16 ev, 26 w) |
| 22 | 65 (19 + 46; 22 ev, 52 w) | 102 (46 + 56; 22 ev, 50 w) | 95 (43 + 52; 22 ev, 40 w) | 56 (22 + 34; 21 ev, 37 w) |
| 27 | 79 (29 + 50; 24 ev, 60 w) | 102 (46 + 56; 22 ev, 50 w) | 98 (42 + 56; 27 ev, 50 w) | 60 (23 + 37; 26 ev, 46 w) |
| 33 | 96 (41 + 55; 33 ev, 80 w) | 122 (51 + 71; 33 ev, 79 w) | 122 (56 + 66; 29 ev, 63 w) | 94 (43 + 51; 32 ev, 79 w) |
| 44 | 125 (59 + 66; 40 ev, 99 w) | 160 (82 + 78; 42 ev, 109 w) | 161 (79 + 82; 44 ev, 110 w) | 121 (50 + 71; 36 ev, 88 w) |
| 55 | 145 (67 + 78; 46 ev, 123 w) | 165 (84 + 81; 47 ev, 128 w) | 173 (76 + 97; 54 ev, 136 w) | 158 (65 + 93; 43 ev, 133 w) |
| 66 | 177 (78 + 99; 53 ev, 156 w) | 199 (93 + 106; 53 ev, 164 w) | 193 (89 + 104; 48 ev, 152 w) | 158 (65 + 93; 43 ev, 133 w) |

E and ET lie above B0 at every row, by 9–37 windows; ETK lies below B0 at
six of the seven rows it reaches and below ET at all of them. The points
behind each cell are in the output of `frontier.js choose`.

### Decision

**By the letter of the rule, ETK is the one family that qualifies.**

| Family | W1 (B30 / B60 against B0) | W2 at B30 (chance points ≤ recall points) | W3 (events against B0's) | Verdict by the rule |
|---|---|---|---|---|
| E | +24 / −4: met | +10.9 against +7.9: **not met** | 34 against 32 (+6 %) | fails W2 |
| ET | +47 / −13: **not met** (more than 6 below at B60) | +6.1 against +15.5 | 37 against 32 (+16 %) | fails W1 |
| ETK | +33 / +1: met | +5.3 against +10.9: met | 35 against 32 (+9 %) | qualifies |

W4 holds for all three: with the constants off the tests and `eval:quick`
pass unchanged, and the test of a continuous tone cut into pieces passes
with `BURST_EPISODE` 1, with ET's tracker constants and with ETK's
(`tests/burst-episode.test.js`).

**What is delivered deviates from that letter, and this is the reason.**
The rule compared single budgets with a margin of 6 windows. The numbers
show that the nested value at one budget scatters by more than that from
the choice alone: a larger budget cannot lower a frontier, yet ET's
held-out value is 154 at 40 events/h, 139 at 50 and 154 at 60 (next
section). ET fails W1 and ETK passes it on B60 differences of −13 and +1,
which that scatter does not separate; at B30 the order is the reverse (116
against 102). Two things do separate them: in sample ETK is below ET at
every budget and below today's structure at most, and ETK cannot meet B10
at any point of the grid. So:

- No level changes. Levels 1–5 are bit-identical. That is the conservative
  choice: the gain is at one budget, on three mosquito sites, and the points
  that realise it are not those of any current level.
- The constants of all three structures stay in the engine, off, with tests.
- The structure handed to the choice of levels is **ET**: `BURST_EPISODE` 1,
  `MAX_TRACKS` 8, `TRACK_BLANK_S` 1.5, with a plausibility model fitted on
  rows collected with those tracker constants. `BLANK_KEEP_W` stays 0: inside
  the new structure the third round's K8 shows no gain over ET at B30, held
  out or in sample.
- What is claimed: at about 30 background events per hour the structure
  finds more audible windows at the mosquito's pitch than today's (116
  against 69 of 304 for ET; 93 and 102 for the other two), with a chance
  rate 6 points higher. What is not claimed: a difference at 10 or at 60
  events per hour, or an order among E, ET and ETK.

A reader who holds to the letter takes ETK; its traces, models and scores
exist beside ET's and cost nothing more to use.

### Other budgets (computed after the table above had been seen)

Not part of the rule; shown because it is the evidence for the scatter. The
same nested choice at six budgets, and for unions of families (the fold
then also chooses the structure on its development sites):

| Budget (events/h) | B0 | E | ET | ETK | B0 ∪ ET | All four |
|---|---|---|---|---|---|---|
| 10 | 28 | 33 | 26 | 20 | 26 | 33 |
| 20 | 48 | 47 | 56 | 42 | 53 | 55 |
| 30 | 69 | 93 | 116 | 102 | 88 | 94 |
| 40 | 108 | 116 | 154 | 142 | 124 | 132 |
| 50 | 118 | 147 | 139 | 130 | 139 | 147 |
| 60 | 167 | 163 | 154 | 168 | 167 | 170 |
| Sum | 538 | 599 | 645 | 604 | 597 | 631 |

Pitch-matched windows of 304, replay. ET is above B0 at 20–50 events/h (by
8, 47, 46, 21), E at 30–50, ETK at 30–50. When each fold also chooses the
structure, the value at B30 is 88–94, not 116: with five development sites
the choice does not reliably find the structure that does best on the
sixth. The gain at B30 that survives that is +19 to +25 windows of 304
(at 37 and 41 background events and chance rates of 21.8 % and 32.5 %,
against 32 events and 15.7 %).

### Synthetic gate with the structure switched on

`eval:quick` (test seeds) with the constants forced on at **every** level and
the burst points of today's levels, which were not chosen for the structure:

| Engine | Pooled false-alarm events (limit 10) | Mean SNR50 (dB) | Level order (rise 2→3, 3→4, 4→5; limit 0) | Verdict |
|---|---|---|---|---|
| Today | 7 | −19.7 | −4, −2, 0 | pass |
| `BURST_EPISODE` 1 | 6 | −19.7 | −3, −2, 0 | pass |
| ET constants, shipped model | 11 | −20.9 | −3, −6, 0 | **fails** the false-alarm limit by 1 |
| ET constants, model fitted on ET rows of all nine recordings | 8 | −20.9 | −4, −2, 0 | pass |

`pDetectLoud` 1 and `preOnsetFalseFrames` 0 in all four. A level that turns
`MAX_TRACKS` 8 and `TRACK_BLANK_S` 1.5 on must carry the model fitted for
them: `pres` is then taken over other frames and twice as many tracks are
scored (CDC *Ae. aegypti* at sensitivity 1: 1,293 against 728).

### What did not work, and what was not tested

- **Nothing at B60 or B10.** The structure does not move either end of the
  frontier measurably. At B60 the best points are single tracks above θ.
- **Keeping loud frames (K8) inside the new structure** gives no gain over
  ET at B30 (102 against 116 held out, 94 against 122 in sample), is 14
  windows above ET at B60 held out and 35 below it in sample, and cannot
  reach B10 within the grid. K16, A8 and A0 were not re-tested.
- **Episodes alone (E)** raise the chance rate by more than the recall at
  B30 in the held-out table. In sample E equals ET at 33 events (122 and
  122); the held-out difference between them is one fold's choice
  (construction site).
- **The rule's margin** (6 windows at a single budget) was smaller than the
  scatter of the nested choice. A rule over several budgets (for example the
  sum above) would have been the better pre-statement; it was not the one
  written, and the sum is shown as description only.
- **Not tested:** `MAX_TRACKS` or `TRACK_BLANK_S` at other values, or each
  without the other; displacing the weakest track instead of more slots; the
  lock path's gates; the `harmonic` rule; an episode that ends when the line
  is absent; levels 4 and 5 as sensitivities of the grid.
- **Outside this round, seen on the way:** a continuous synthetic tone that
  steps between two pitches 5 % apart every 1.5 s gives several bursts and a
  burst detection at K = 3 under today's rule as well as under the episode
  rule (each step is a new pitch to both). The synthetic corpus has no such
  class.

## Fifth round: the sensitivity ladder

The fourth round left the engine untouched and a question open: which levels
should use the episode rule, and at which points. This round answers it and
changes the product. The ladder now has **six positions**: a new most
sensitive level **0 ("Max")** before levels 1–5. Levels 1 and 3 have new
burst operating points, both with the episode rule (`BURST_EPISODE` 1).
**Levels 2, 4 and 5 are exactly what they were** (level 2 not by intent: its
candidates failed a test, below). The default stays 3. No level changes
which tracks exist, and all six share the one plausibility model.

### The claim, and the rule (written before any number of this section)

For levels 1, 2 and 3 the claim to earn was: *more audible mosquito windows
found at the mosquito's own pitch, at no more false alarms on real
backgrounds than this level had.* The rule is implemented in
`tools/real/ladder.js`; in short:

- **Budget of level N** = what level N raised on the three real backgrounds
  pooled (1.10 h, 394 ten-second windows; table below, "before"): events no
  more than before **and** windows with a detection no more than 1.1 × before
  (31 events and 82 windows; 20 and 38; 10 and 15). The second clause is
  there because the event counter merges detections less than 60 s apart.
  **Level 0** has the fourth round's B60: at most 60 events/h (66) and 2.5
  windows per budgeted event (165).
- **Candidates**: the families B0 (today's burst rule), E (episodes) and ET
  (episodes, eight track slots, tracks waiting through blank runs, its own
  model) over the fourth round's grid and recorded traces. No new structure.
- **Honest estimate, `HO`**: nested leave-one-site-out. Per fold, the point
  with the most pitch-matched windows within the budget on the five other
  sites (budget scaled to their background hours), scored on the held-out
  site, pooled. Because one such value scatters by 15 windows or more from
  the choice alone (fourth round), a level is judged on the **median of the
  nested value at 0.8, 1.0 and 1.2 × its budget** (`HOmed`).
- **Shipped point, `IS`**: chosen on all six sites, every recording scored by
  the fold model that never saw its site; ties to fewer events, fewer
  windows, the stricter point.
- **A level is re-chosen** with a family only if all hold: `HOmed` − before
  > 6 windows and `HO` > before; `IS` − before > 6; the held-out chance rate
  rises by no more points than recall; held-out background events ≤ before +
  √before (36, 24, 13). Otherwise the level stays exactly as it is.
- **One structure** for levels 0–3: the simplest family (B0, then E, then
  ET) that is accepted wherever any is and whose `HOmed` is within 15
  windows of the best accepted family's at every level.
- **Hard constraints** on the shipped points: on the real recordings
  background events, windows with a detection and pitch-matched recall each
  fall (or stay) from every level to the next, 0 → 5; `npm run eval:quick`
  passes with **no limit changed** (the order check now runs at every step
  0 → 5: `levelOrder.rise01` and `rise12` were added, limit 0); the unit
  tests' invariants hold. A point that breaks one is passed over for the
  next best of its budget, at most three points per level, then the level
  stays as it was.
- **Confirmatory check**, fixed by the team lead beforehand and run once on
  the frozen ladder, on the two sources no choice ever touched: a re-chosen
  level ships only if its ESC-50 events ≤ max(1.5 × before, before + 4) and
  it detects at least (before − 3) of the 94 labelled *Culex* episodes;
  level 0 only if it detects more episodes than the new level 1.

### What the rule gave

`tools/real/ladder.js` on the fourth round's scores (no engine run; replay =
engine was re-checked, below). Pitch-matched windows of 304; "accepted" = all
four clauses.

| Level, budget | B0: `HO` at 0.8 / 1.0 / 1.2× → median; verdict | E | ET |
|---|---|---|---|
| 0, ≤ 66 ev, ≤ 165 w | 118 / 167 / 174 → 167 | 143 / 163 / 189 → 163 | 137 / 154 / 186 → 154 |
| 1, ≤ 31 ev, ≤ 82 w (before: 45) | 50 / 52 / 85 → 52; accepted | 71 / 92 / 97 → **92**; accepted | 68 / 116 / 130 → 116; **not accepted**: 37 held-out events, limit 36 |
| 2, ≤ 20 ev, ≤ 38 w (before: 37) | 48 / 47 / 50 → 48; accepted | 47 / 52 / 70 → 52; accepted | 68 / 56 / 58 → 58; accepted |
| 3, ≤ 10 ev, ≤ 15 w (before: 17) | 16 / 18 / 27 → 18; **not accepted** (+1 window) | 20 / 24 / 35 → **24**; accepted | 26 / 26 / 27 → 26; **not accepted**: 14 held-out events, limit 13 |

**Structure: E.** It is the simplest family accepted at every level at which
any is (B0 is not at level 3), and its median is within 15 windows of the
best accepted one everywhere (163 against 167, 92, 52 against 58, 24). ET's
value at level 1 is 24 windows higher, and ET is out there by one background
event against a limit written beforehand; that is how the rule reads, and ET
would also have needed a second model in the engine.

**Points the hard constraints passed over.**

- *Level 3.* The best point of the budget (θ 0.8, K 2, W 30 s, tol 0.03,
  gap 0.3 s, `BURST_MIN_FR` 3; 31 of 304 in sample) and the second (the same
  with gap 0.1 s) **fail `eval:quick`**: 15 pooled false-alarm events
  (limit 10; 7 before), confidence Brier 0.124 (limit 0.10). The third, the
  same with **W 15 s**, passes (9 events, Brier 0.079, ECE 0.090) and is
  level 3: 28 of 304 in sample.
- *Level 2.* The best point (θ 0.5, K 3, W 30 s, `BURST_MIN_FR` 3; 89 of 304
  in sample) fails `tests/detector-robustness.test.js`, "short tones at
  scattered pitches are not accumulated": one 0.7-s mosquito-like tone every
  3 s at a random pitch between 350 and 800 Hz, of which three fall within
  ±3 % of each other inside 30 s by chance. Over five seeds the old level 2
  fires on none and this point on four. A previous round used this test as a
  gate for level 2, so it was treated as an invariant, not edited. The next
  two points (K 4, W 30 s; 79 and 72 of 304) fire on the test's own seed and
  on none of the four others. Three points tried: **level 2 stays as it
  was.**
- *Levels 1 and 0, a constraint added after those numbers.* With level 2 at
  its old lock path (τ 25.5, 1.5 s vote window) the points first chosen for
  levels 1 and 0, which had level 3's lock path (τ 30, 2 s), would have made
  level 2 lock onto a faint steady tone that levels 1 and 0 miss. The rule
  had not foreseen a mixed ladder; the constraint was added at that moment,
  before looking at what it selects: the lock path (τ, vote quorum) may not
  be stricter at a more sensitive level. Level 1 changed from 112 to 110 of
  304 in sample, level 0 from 199 to 173 (at 47 background events instead of
  53). The nested estimates do not know this constraint, nor the synthetic
  gate: they estimate the unconstrained procedure.
- *Level 0* was to be added only if it finds more than the level 1 that
  ships, in sample and held out: 173 against 110, and 163 against 92.

### The ladder

"Before" for levels 1–5: the level as it was, held out by site with the fold
models (its point involves no choice on them). `HO`: the rule's nested
estimate. `IS`: the shipped point, each recording scored by a model that
never saw its site; an engine run of the six levels with the fold models
reproduces every `IS` figure exactly. Pitch-matched windows of 304 (CDC 162
+ field 142); background = bus stop, construction site, indoor speech.

| Level | Point | Held out, `HO` (CDC + field) | In sample, `IS` (CDC + field) | Background events (/h), `IS` | Chance: background windows with a detection, `IS` |
|---|---|---|---|---|---|
| **0, new** | level 1's lock path; θ 0.6, K 2, W 30, tol 0.03, gap 0.1, episodes | **163** = 53.6 % [48.0–59.1] (62 + 101), at 50 events and 177/394 = 44.9 % | **173** = 56.9 % [51.3–62.4] (85 + 88) | 47 (42.7) | 154/394 = 39.1 % |
| 1, before | θ 0.6, K 3, W 30, tol 0.06, gap 0.1 | 45 = 14.8 % (8 + 37) | 45 | 31 (28.1) | 75/394 = 19.0 % |
| **1, new** | θ 0.5, K 3, W 30, tol 0.03, gap 0.1, episodes, `BURST_MIN_FR` 3 | **92** = 30.3 % [25.4–35.6] (33 + 59), at 33 events and 66/394 = 16.8 % | **110** = 36.2 % [31.0–41.7] (51 + 59) | 30 (27.2) | 66/394 = 16.8 % |
| 2, unchanged | θ 0.6, K 3, W 15, tol 0.03, gap 0.1 | 37 = 12.2 % (9 + 28) | 37 | 20 (18.2) | 35/394 = 8.9 % |
| 3, before | θ 0.8, K 3, W 30, tol 0.03, gap 0.1 | 17 = 5.6 % (0 + 17) | 17 | 10 (9.1) | 14/394 = 3.6 % |
| **3, new (default)** | θ 0.8, K 2, W 15, tol 0.03, gap 0.3, episodes, `BURST_MIN_FR` 3 | **24** = 7.9 % [5.4–11.5] (3 + 21), at 13 events and 18/394 = 4.6 %; budget met on 5 of 6 folds | **28** = 9.2 % [6.4–13.0] (5 + 23) | 10 (9.1) | 14/394 = 3.6 % |
| 4, unchanged | θ 0.8, K 4, W 30, tol 0.06, gap 0.3 | 6 = 2.0 % (0 + 6) | 6 | 6 (5.4) | 7/394 = 1.8 % |
| 5, unchanged | lock path only | 3 = 1.0 % (0 + 3) | 3 | 2 (1.8) | 2/394 = 0.5 % |

Per recording, in sample, new level 0 / 1 / 3: CDC *Ae. aegypti* 30 / 19 / 1
of 56, *Ae. albopictus* 48 / 28 / 4 of 77, *Cx. quinquefasciatus* 7 / 4 / 0
of 29, Ifakara 26 / 18 / 12 of 42 and 15 / 6 / 0 of 25, DRC 47 / 35 / 11 of
75; background events bus stop 22 / 12 / 6, construction site 17 / 14 / 2,
speech 8 / 4 / 2. At any pitch the new levels find 186 / 116 / 31 windows
(before: 56 at level 1, 20 at level 3).

Read the table this way. **Level 1** finds about twice as many windows at
the same false alarms: 110 against 45 for the shipped point, 92 against 45
when the point is also chosen without the scored site, and it now finds a
third of the culture-cup windows (51 of 162; 8 before). **Level 3**, the
default, gains little: 28 against 17 in sample, 24 against 17 held out
(7 windows, one more than the rule's margin), still almost nothing in the
culture cups (5 of 162). **Level 0** finds more than half of the audible
windows and raises a detection in 39 % of all ten-second windows of street,
building-site and speech audio; it is for a quiet room and a person who
accepts being wrong often. The step from level 1 to level 2 is now large
(110 to 37) and the step from 2 to 3 small (37 to 28).

### Checks on the frozen ladder

| Check | Result |
|---|---|
| Order on real data, engine with fold models (= replay, exactly) | windows found 173 / 110 / 37 / 28 / 6 / 3; background events 47 / 30 / 20 / 10 / 6 / 2; background windows 154 / 66 / 35 / 14 / 7 / 2: all fall |
| The same with the shipped model (it saw half of every recording: description, not a result) | 200 / 134 / 53 / 51 / 8 / 3; 42 / 28 / 16 / 9 / 6 / 2; 159 / 63 / 26 / 13 / 7 / 2: all fall (at any pitch the field figure is 48 of 142 at level 2 and 50 at level 3) |
| `eval:quick`, limits unchanged | passes: 9 pooled false-alarm events (limit 10; 7 before: humming 3 instead of 1, birds 1, singing 0 instead of 1), mean SNR50 −19.667 dB (unchanged), Brier 0.079, ECE 0.090 |
| Strictness order on seven tonal classes, levels 0–5 | dev 19 / 8 / 6 / 5 / 0 / 0, test 29 / 12 / 8 / 4 / 0 / 0 events; rises −11, −2, −1, −4, 0 |
| Replay = engine after the grid's sensitivity labels were written out as constants | E 54 of 54, B0 36 of 36 comparisons identical |
| Unit tests | 240 tests: 238 pass, 1 skipped, 1 fails for a reason of the build container (`tests/csp-meta.test.js`, symlinks; it failed before) |

### Confirmatory check (one run, after the ladder was frozen)

| Level | Labelled *Culex* episodes detected, of 94 | Unlabelled events/h (upper bound on false alarms) | ESC-50 false alarms in 3.27 h (/h) [95 % Poisson] | Rule | Outcome |
|---|---|---|---|---|---|
| 0, new | **63** = 67.0 % [56.3–75.7] | 42.1 [27.1–60.3] | **58** (17.8) [13.5–23.0] | more episodes than level 1 | ships; the ESC-50 count is reported, not a criterion |
| 1 | 36 → **47** = 50.0 % [39.3–58.7] | 27.7 → 25.3 | 20 → **17** (6.12 → 5.20) [3.0–8.3] | ≤ 30 events, ≥ 33 episodes | ships |
| 2 | 35 → 35 | 20.5 → 20.5 | 15 → 15 (4.59) | unchanged level | identical, as it must be |
| 3 (default) | 18 → **19** = 20.2 % [11.5–29.3] | 13.2 → 15.6 | 6 → **10** (1.84 → 3.06) [1.5–5.6] | ≤ 10 events, ≥ 15 episodes | ships, with the ESC-50 count exactly at its limit |

No level reverted. Level 3's result on these two sources is the sober one:
one more labelled episode of 94, and ten household false alarms where there
were six (church bells 2, cat 2, and one each of mouse click, laughing,
glass breaking, snoring, rooster, siren; before: church bells 2, snoring,
siren, glass breaking, mouse click). Level 1 detects 11 more episodes with three fewer
household false alarms. Level 0's 58 household events come from 24 of the 49
classes (church bells 7, creaking door 7, mouse click 5, cat 4, fireworks,
snoring, clock tick and siren 3 each); ESC-50 at levels 4 and 5 was 4 and 3
and has not changed.

### What is not claimed

- **Not a held-out result for the shipped points.** They were chosen on all
  six sites. The held-out column is the rule's nested estimate, and for
  levels 0 and 1 and for level 3 it is the estimate of a slightly freer
  procedure than the one that produced the shipped point (no lock-path
  constraint, no synthetic gate).
- **Not "no more false alarms" in general.** The budget was met on three
  real backgrounds in sample (events 30 against 31, 10 against 10). Held out
  the rule gave 33 and 13 events. On household sounds level 3 raised 10
  against 6.
- **Not a nested ladder.** The burst rules of neighbouring levels move θ, K
  and W in different directions, as they did before for levels 2 and 3. On
  evenly repeated clean synthetic passes (0.7 s every 3 s at one pitch)
  level 3 reports in more frames than level 2 (131 against 66: two passes
  scoring ≥ 0.8 within 15 s against three scoring ≥ 0.6), and a steady tone
  at the edge of audibility can be reported at level 1 and not at level 0,
  or the reverse. What holds is the order of pooled counts in the tables
  above; `tests/ladder.test.js` asserts what holds sound by sound (the lock
  path's order, false alarms on unrelated short tones, levels 0 and 1 above
  the rest on repeated passes).
- **Not a measured chance correction at level 0.** With a detection in 39 %
  of background windows, some of the 173 pitch-matched windows are
  coincidences of pitch (±6 %); how many was not measured.
- **Not the best structure found.** ET at level 1 was 116 held out; it is
  out by one background event against a limit fixed beforehand.
- **Burst confidence.** A burst detection's `confidence` is 0.9 × the mean
  model score of its bursts, uncalibrated as before; lower θ at levels 0–2
  means lower values there. Only the app's own thresholds (0.5 to count,
  0.7 to share) decide what the user sees, and they were not re-examined
  in this round. The sixth round does: the 0.5 cut is gone, and an attempt
  to calibrate this confidence failed.
- **The full synthetic evaluation** (`npm run eval`, per-level SNR50 and
  false alarms on 14 classes) was not re-run; its levels table in
  `docs/EVALUATION.md` describes the ladder before this round.
- As before: three mosquito sites, none of them a bedroom.

## Sixth round: what reaches the user

The five rounds above count what the *engine* reports. The app did not show
all of it. Until this round `index.html` let a detection start an event only
from confidence 0.50 (`CONF_MIN`); a detection below it that joined no event
was dropped without a trace. An event read "Mosquito detected" and was
shared once its highest confidence reached 0.70 (`CONF_UPLOAD`). This round
measures what those two thresholds cost and changes what the app does with
a detection. The engine's decisions are untouched: no level, no tracker
constant and no burst rule changed, and a sweep of the six levels before and
after the round is byte-identical.

### The loss, measured before any change

Engine of commit 2b548b9, every recording scored by the plausibility model
fitted without its site. Windows are the 304 audible ten-second windows
(CDC 162 + field 142) with a detection within ±6 % of the independent tone;
backgrounds are 394 windows in 1.10 h. Events are formed as the app forms
them (one per engine track; a new track within ±10 % of the wingbeat of an
event heard less than 60 s ago joins it), which `tools/real/tune.js` now
mirrors (`appEvents`; `tests/possible-tier.test.js` runs it against the
app's own `handleDetections` on random streams).

| Level | Every engine detection: windows (CDC + field); background events, windows | Counted by the app (a new event needed ≥ 0.50) | Of those, "detected" and shared (≥ 0.70) |
|---|---|---|---|
| 0 | 173 (85 + 88); 84, 154 | 172 (85 + 87); 78, 146 | 50 (8 + 42); 9, 42 |
| 1 | 110 (51 + 59); 39, 66 | 101 (48 + 53); 25, 50 | 14 (1 + 13); 1, 11 |
| 2 | 37 (9 + 28); 22, 35 | 25 (9 + 16); 17, 25 | 7 (0 + 7); 4, 4 |
| 3 | 28 (5 + 23); 10, 14 | 24 (5 + 19); 8, 10 | 24 (5 + 19); 5, 5 |
| 4 | 6 (0 + 6); 6, 7 | **0**; 4, 5 | 0; 3, 3 |
| 5 | 3 (0 + 3); 2, 2 | **0**; 2, 2 | 0; 2, 2 |

(The background events of earlier sections, 47 / 30 / 20 / 10 / 6 / 2, join
by genus; the app joins by wingbeat and so counts 84 / 39 / 22 at levels 0
to 2 and the same from level 3 up.)

- **The 0.50 cut was cheap at levels 0 and 1** (172 of 173 and 101 of 110
  windows stayed visible) **and expensive above them**: 12 of 37 windows at
  level 2, 4 of 28 at level 3, and all of them at levels 4 and 5. There the
  true detections on the field recordings are lock-path detections with
  confidence below 0.50, while the events the app did count (4 and 2) are
  all on background recordings.
- **"Mosquito detected" holds a small part of what the engine finds below
  the default**: 50 of 173 windows at level 0, 14 of 110 at level 1, 7 of 37
  at level 2. At level 3 it holds 24 of 28, because that level's burst rule
  asks for scores ≥ 0.8 and the confidence is 0.9 × the mean score: every
  burst detection of the default is confident by construction.
- Dropping the 0.50 cut changes no confident event at any level on these
  recordings (9 / 1 / 4 / 5 / 3 / 2 background events with and without it).

### The rule (written before any candidate was measured)

1. **The possible tier ships whatever else happens.** The sensitivity level
   is the operating point; the app adds no second threshold. Every detection
   the engine reports starts or joins an event. Below 0.70 the event is a
   "possible mosquito": shown, kept in History, counted apart; never shared,
   never a training step. It alerts once, when its confidence first reaches
   0.50, so nobody is alerted more often than before; below that it is
   shown silently.
2. **One candidate for the burst confidence**, fitted once, no second
   candidate: a logistic of the logit of the mean score, ln of the number of
   agreeing bursts *n*, ln(1 + *r* − *n*) with *r* the bursts within ±6 % of
   the pitch in the last five minutes, and ln of the level's track threshold
   relative to level 3's; weights ≥ 0; firings of levels 0 to 4 pooled. No
   absolute level and no SNR. A firing is positive when it is on a mosquito
   recording within ±6 % of an audible tone, negative on a background
   recording, left out otherwise. Held out: plausibility model and
   calibrator both fitted without the scored site.
3. **It ships only if all of these hold, held out:** confident background
   events at level N no more than before at level N (and at level 0 no more
   than at level 1 before: 1 / 1 / 4 / 5 / 3 / 2); the share of confident
   events that are at the mosquito's pitch not below today's at levels 0 to
   3 (16/26, 5/7, 3/7, 11/16); confident windows not more than 6 below
   today's at any level and more than 15 above at one. Otherwise the
   confidence stays as it is and item 1 ships alone.
4. One run on the two untouched sources at the end, reported by tier; a
   veto on the confidence change if ESC-50 events reaching 0.70 rose by more
   than max(50 %, 3 events) at a level 1 to 3.

The prior this calibration would assume is that of the fit: cups that hold
insects throughout against street, building-site and speech recordings that
hold none, in the proportion in which they produce firings. It is not the
prior of a bedroom.

### The calibrated confidence failed, and is not shipped

Held out (`tools/real/burst-conf.js`, one run):

| Level | Confident windows of 304: today → candidate | Confident background events: today → candidate (limit) | Confident events at the mosquito's pitch / all: today → candidate |
|---|---|---|---|
| 0 | 50 → 96 | 9 → **32** (1) | 16/26 → **21/55** |
| 1 | 14 → 69 | 1 → **15** (1) | 5/7 → **18/35** |
| 2 | 7 → 17 | 4 → **13** (4) | 3/7 → 10/24 |
| 3 | 24 → 20 | 5 → 4 (5) | 11/16 → 7/11 |
| 4, 5 | 0 → 0 | 3, 2 → 3, 2 | 0/3, 0/2 unchanged |

It shares more true detections and pays for them with background events:
the limit is broken at levels 0, 1 and 2 and the share of confident events
that are right falls at every level 0 to 3. With the calibrator fitted on
all nine recordings and the fold models, background events are 17 / 9 / 13
/ 4 / 3 / 2.

Reliability of the 746 held-out firings (685 with a known label), positives
of known per bin of confidence:

| | Brier | [0, 0.3) | [0.3, 0.5) | [0.5, 0.7) | [0.7, 0.85) | [0.85, 1) |
|---|---|---|---|---|---|---|
| candidate | 0.336 | 47/59 | 66/98 | 107/200 | 136/224 | 33/104 |
| today, 0.9 × mean score | 0.245 | – | 2/6 | 327/603 | 60/76 | – |
| the fit sites' base rate | 0.352 | | | | | |

The candidate is not monotone (80 % positive in its lowest bin, 32 % in its
highest) and is worse than what it would replace. 159 of the 296 background
firings receive ≥ 0.70 (today 16), 169 of the 389 positive ones (today 60).

Why, looked at after the decision: on a site the fit has not seen, the
evidence of a firing hardly differs between the classes. Medians for CDC /
field / background firings: mean score 0.67 / 0.72 / 0.68; agreeing bursts
3 / 3 / 3; recurrences in five minutes 14 / 10 / 8. A bus stop and a
building site repeat their pitches too. With 57 to 81 % of the fit firings
positive, a model with nothing to separate on returns roughly the base rate,
which is above 0.70: the prior of "cups against backgrounds" becomes the
confidence. The score alone puts 278 of 296 background firings at ≥ 0.70;
adding *n* 198; adding *r* 158.

Accumulation over minutes could only be tested on the three CDC files
(17 minutes each of one cup). Ifakara and DRC are ten-second cups joined end
to end: a pitch that recurs there is another cup's insect, and the number of
bursts at other pitches is not clutter. Nothing about recurrence in those
two sites is evidence either way.

What stays in the engine from the attempt is the evidence itself, as an
additive field of a burst detection: `evidence: { bursts, recurrences,
score }`. Its confidence is 0.9 × the mean score, as before.

### What ships: the possible tier

| | Before | Now |
|---|---|---|
| A detection below 0.50 that joins no event | dropped silently | starts an event: "Possible mosquito", in History, counted as possible |
| Alert (toast, announcement) | when an event starts (≥ 0.50) | once per event, when its confidence first reaches 0.50 |
| "Mosquito detected", shared, a federated training step | event's highest confidence ≥ 0.70 | the same |
| Session, History and station summaries | one count of all events | confident detections, and possible ones apart |

Nothing new leaves the phone: the payload, the server and the 0.70 gate are
as they were, and the sharing client now also refuses a detection below
0.70 on its own (`tests/possible-tier.test.js`).

Held out, before → now (confident: unchanged, identical event for event):

| Level | Visible windows of 304 | Confident windows | Background events visible | Confident | Background windows with a visible detection, of 394 |
|---|---|---|---|---|---|
| 0 | 172 → 173 | 50 | 78 → 84 | 9 | 146 → 154 (39.1 %) |
| 1 | 101 → 110 | 14 | 25 → 39 | 1 | 50 → 66 (16.8 %) |
| 2 | 25 → 37 | 7 | 17 → 22 | 4 | 25 → 35 (8.9 %) |
| 3 | 24 → 28 | 24 | 8 → 10 | 5 | 10 → 14 (3.6 %) |
| 4 | 0 → 6 | 0 | 4 → 6 | 3 | 5 → 7 (1.8 %) |
| 5 | 0 → 3 | 0 | 2 → 2 | 2 | 2 → 2 (0.5 %) |

With the shipped model, which saw half of every recording (description, not
a result): visible 200 → 200, 131 → 134, 46 → 53, 47 → 51, 3 → 8, 0 → 3;
confident 96 / 21 / 16 / 47 / 3 / 0; background events visible 78 → 83,
24 → 37, 13 → 17, 6 → 9, 4 → 6, 2 → 2; confident 11 / 1 / 3 / 3 / 3 / 2.

The gain is what the 0.50 cut used to hide, no more: 9 windows at level 1,
12 at level 2, 4 at the default, and the first true detections a user of
levels 4 and 5 can see at all. Its price is the background events that the
cut also hid: 14 more at level 1, 5 at level 2, 2 at the default. They are
shown as possible, without an alert below 0.50.

### Confirmatory check (one run, after everything was frozen)

The two sources no choice ever touched, by tier. "Before" is the app's old
rule on the same engine output; the engine columns reproduce the fifth
round's figures (63 / 47 / 35 / 19 episodes; 58 / 17 / 15 / 10 events).

| Level | Labelled *Culex* episodes of 94 with a visible detection: before → now | … with a confident one | Unlabelled events, as the app forms them: visible before → now | … confident | ESC-50 events in 3.27 h, as the app forms them: visible before → now | … confident |
|---|---|---|---|---|---|---|
| 0 | 62 → **63** | 32 → 32 | 48 → 49 | 8 → 7 | 59 → 61 | 24 → 24 |
| 1 | 39 → **47** | 24 → 24 | 18 → 24 | 3 → 1 | 17 → 19 | 11 → 11 |
| 2 | 27 → **35** | 18 → 18 | 8 → 25 | 2 → 2 | 16 → 16 | 9 → 9 |
| 3 (default) | 15 → **19** | 14 → 14 | 7 → 16 | 7 → 6 | 10 → 10 | 9 → 9 |

- The user now sees every episode the engine detects: 8 more of 94 at
  levels 1 and 2, 4 more at the default, 1 at level 0. The share of them
  that is confident was 32/62, 24/39, 18/27, 14/15 and is 32/63, 24/47,
  18/35, 14/19.
- The confident events are the same events (29 / 16 / 14 / 17 on the
  labelled recordings, 24 / 11 / 9 / 9 on ESC-50). Fewer of them count as
  unlabelled only because an event now begins with its first detection,
  which for 1, 2 and 1 of them (levels 0, 1 and 3) lies inside a labelled
  episode.
- The price on the labelled recordings is in the unlabelled events, which
  are an upper bound on false alarms (unlabelled flight is common in these
  recordings): 17 more visible at level 2 and 9 more at the default, all as
  possible. On household sounds the tier adds 2 events at levels 0 and 1
  and none at levels 2 and 3.
- **The veto did not apply and would not have bitten**: no confidence
  changed, and ESC-50 events reaching 0.70 are 11 / 9 / 9 at levels 1 to 3
  before and after.
- These two sources say the same as the failed calibration, from data it
  never saw: at the default, 9 of the 10 household false alarms are
  "detected" (≥ 0.70) and so are 14 of the 19 detected episodes. The
  confidence does not tell a mosquito from a creaking door; the sensitivity
  level does the separating, and the tier only stops hiding what the level
  found.

### What is not claimed

- **Not a calibrated confidence.** The one attempt failed its rule. A burst
  detection's confidence is still 0.9 × the mean model score, and what
  separates "possible" from "detected" at levels 0 to 2 is that score
  against 0.78 (0.70 / 0.9), not a probability.
- **Level 0 does not meet the limit set for it.** The rule asked for no more
  confident background events at level 0 than level 1 had (1). Level 0 has
  9, as it had before this round. Only a change of confidence could have
  lowered it, and the one tried raised it to 32.
- **The lock path's confidence is the wrong way round on these recordings.**
  It is fitted on synthetic audio, where it is calibrated (Brier 0.079 in
  `eval:quick`). Held out on the real recordings, of the events made of
  lock-path detections only at level 4, the five at a mosquito's pitch have
  a highest confidence below 0.30 and the three at ≥ 0.70 are on background
  recordings; at level 5, three of three and two of two. It was not changed:
  outside this round's rule, and a handful of events.
- **"Possible" is not a probability either.** Held out at level 1, 28 of 77
  possible events are at a mosquito's pitch on a mosquito recording and 38
  are on a background recording; the mix in a room depends on the room.
- **Not more shared data.** Exactly the events that were shared before are
  shared now.
- As before: three mosquito sites, none of them a bedroom.

## Seventh round: analysis window and hop

Every round so far analysed an 8192-point spectrum (186 ms at 44.1 kHz,
5.4 Hz bins, Blackman window) once per 4096 new samples (93 ms). This round
asks whether another window or hop finds more real mosquitoes at the same
false alarms. Three other geometries were measured. One, the same window
read twice as often (8192 / 2048), passed the screening rule on the real
recordings; the ladder it gives then failed the synthetic gate, so it is
**not adopted** and the two report-only sets were not touched. A shorter
window (4096 points) lost at either hop. The app is unchanged: at
8192 / 4096 a sweep of the six levels is byte-identical before and after
this round.

### The physics, measured on the labels alone

From the detector-independent tone estimator (`tools/real/geometry.js
diag`), per recording at 8192 / 4096: the tone's pitch rate between
consecutive audible frames (frequency by parabolic interpolation of the tone
bin; pairs more than three bins apart are another tone and are left out;
estimator noise at the 12 dB the label requires is 6.5 Hz/s), and the runs
of consecutive audible frames.

| Recording | Audible seconds (share) | Pitch rate, Hz/s: quartile / median / quartile / 90th pct | Runs: number, median / 90th pct length | Runs of 1 frame / fewer than 4 / fewer than 8 (share of audible frames in them) |
|---|---|---|---|---|
| CDC *Ae. aegypti* | 72.4 (6.8 %) | 29 / 62 / 116 / 158 | 384, 93 / 372 ms | 58 % (29 %) / 87 % (61 %) / 97 % (85 %) |
| CDC *Ae. albopictus* | 89.2 (8.9 %) | 21 / 50 / 98 / 139 | 530, 93 / 372 ms | 64 % (35 %) / 90 % (69 %) / 99 % (95 %) |
| CDC *Cx. quinquefasciatus* | 20.5 (1.8 %) | 37 / 69 / 105 / 146 | 140, 93 / 279 ms | 71 % (45 %) / 94 % (76 %) / 98 % (89 %) |
| Ifakara, session 1 | 152.0 (35.2 %) | 27 / 65 / 115 / 161 | 609, 186 / 464 ms | 48 % (18 %) / 78 % (44 %) / 95 % (76 %) |
| Ifakara, session 2 | 108.9 (42.1 %) | 23 / 58 / 110 / 157 | 445, 186 / 557 ms | 43 % (16 %) / 77 % (47 %) / 96 % (83 %) |
| DR Congo | 193.7 (25.6 %) | 23 / 51 / 94 / 144 | 843, 186 / 464 ms | 47 % (19 %) / 78 % (48 %) / 97 % (85 %) |

Two readings.

- **Glide does not ask for a shorter window.** A tone gliding at rate *c*
  smears over *c* × (effective window length, about T/1.7 for Blackman);
  that equals the window's −3 dB resolution (1.68/T) at T² = 2.9/*c*:
  220 ms at 60 Hz/s (the median), 159 ms at 115 Hz/s (the upper quartile),
  139 ms at 150 Hz/s (the 90th percentile). The 186 ms window already sits
  there; a 93 ms window would suit glides above about 330 Hz/s.
- **Run length leaves room for more frames per second.** 43 to 71 % of the
  audible runs are a single frame and 77 to 94 % are shorter than the four
  frames (0.35 s) a track needs before the burst path scores it. With "a
  run of n frames is n × 93 ms of tone", at a hop of 2048 samples the runs
  shorter than four frames are those that are one frame today (43–71 %); at
  1024, none.

The same estimator at the other geometries (same thresholds; audible
windows counted against the 304 of 8192 / 4096):

| Recording | 8192 / 4096: audible s; pitch rate (median) | 8192 / 2048 | 4096 / 2048 | 4096 / 1024 |
|---|---|---|---|---|
| CDC *Ae. aegypti* | 72.4; 62 Hz/s | 73.1; 54 of the 56 windows; 65 | 55.2; 48 of 56; 196 | 55.0; 48 of 56; 207 |
| CDC *Ae. albopictus* | 89.2; 50 | 89.6; 73 of 77; 58 | 56.6; 63 of 77; 126 | 58.4; 62 of 77; 157 |
| CDC *Cx. quinquefasciatus* | 20.5; 69 | 20.2; 26 of 29; 68 | 13.0; 16 of 29; 133 | 12.4; 15 of 29; 140 |
| Ifakara 1 / 2, DR Congo | 152 / 109 / 194; 65 / 58 / 51 | 150 / 110 / 196; all 142; 70 / 69 / 62 | 128 / 89 / 146; all 142; 185 / 155 / 148 | 129 / 88 / 145; all 142; 210 / 185 / 185 |

With half the window the estimator hears 16 to 37 % fewer seconds of tone
(3 dB less gain per frame) and calls audible one 10-s window, in all six
recordings, that the long window does not. So the truth used below (the 304
windows of 8192 / 4096) does not hide passes that only a short window could
see. At the long window the pitch rate reads the same over 46 ms as over
93 ms (a drift); at the short window it reads two to three times higher at
either hop, which is the scatter of a less averaged estimate, not a faster
glide.

### What in the engine is in bins or frames

| What | Unit as written | At another window N or hop |
|---|---|---|
| Band edges, 210 Hz normalisation blocks, every time constant (track memory, noise floors, calibration, `TRACK_MISS_S`, history 4 s, vote and burst windows, gaps, holds) | Hz, seconds; converted when configured | Scales as written. (A block is 20 bins at N = 4096 against 39: the median is noisier.) |
| ±1 bin at harmonics and sub-harmonics (`_max3`), 3-bin signal sum, line width (±3 against 4 to 8 bins), comb spacing ≥ 5 bins, peaks > 3 bins apart, expected noise sum | bins | Correct as bins: the Blackman main lobe is six bins at any N. Their reach in Hz doubles at N = 4096 (a comb must be 54 Hz apart to be seen, not 27 Hz: a 50 Hz mains comb is no longer resolved). A cost of the short window, measured with it, not corrected. |
| Track statistic follows ±1 bin per frame; a peak joins a track within 2 bins | bins per frame | 58 and 116 Hz/s at 8192 / 4096; × (8192/N) × (4096/hop) elsewhere. This is what a geometry changes; no sub-bin form exists. |
| Track statistic gained per frame against the threshold τ | per frame | At one N a steady tone's statistic doubled when the hop halved. **Rescaled** (below). Between window lengths not: a tone gains in proportion to N per frame and noise frames come 1/hop per second; held comparable by the false-alarm budget, not by τ. |
| Pitch-rate feature: difference of adjacent frames / hop | per frame | At 75 % overlap adjacent frames share most samples: the difference is estimator noise over a short time. **Rescaled.** |
| Modulation test (`_steadiness`): `STEADY_MIN_N` 8, `BURST_MIN_N` 5, `STEADY_EDGE` 2 frames; variance model for independent frames | frames | **Rescaled.** |
| `BURST_MIN_FR` (frames at or above θ) | frames | **Rescaled.** |
| `AMBIENT_GATE_DB` −18, the noise-floor read-out | mean dB per bin | Rises 3 dB per halving of N under the analyser's 1/N scaling. Not rescaled; the gate is 40 dB above any of these recordings. A shorter window, if ever used, needs −10 log₁₀(8192/N). |
| `PLAUS_MODEL`, `CONF`, estimator-noise formulas (0.47 bin/√SNR; 62/(SNR + 3) dB²) | fitted or measured at 8192 / 4096 | The plausibility model was refitted per geometry. `CONF` (lock path, synthetic) and the noise formulas were not re-measured. |

The four rescalings use one number, OV = frames per half window
(round(N / 2 hop), at least 1; 1 in the app). The per-frame code assumes
frames half a window apart, which under a Blackman window are nearly
independent. At OV = 2: the track statistic adds (harmonic sum − bias)/OV
per frame; the pitch rate is the difference over OV frames; the modulation
test takes every OV-th frame of the history; `BURST_MIN_FR` counts OV
frames as one. A steady synthetic tone then settles at the same statistic
at 8192 / 2048 as at 8192 / 4096 (`tests/geometry.test.js`; unscaled it is
twice as high). At OV = 1 the arithmetic is the same expression as before:
the sweep of the six levels (leave one site out, fold models) is
byte-identical to the sixth round's, and a digest of every detection and
track feature of a synthetic scene is pinned in the test. The engine now
takes the hop from `engine.hopSamples` (the app's audio engine already
carries it, = fftSize / 2).

### The rule (written before any number of a candidate)

- **Candidates**, a 2 × 2 in window and overlap: 8192 / 2048 (denser hop
  alone), 4096 / 2048 (shorter window alone, the engine's native 50 %
  overlap), 4096 / 1024 (both; to be run only if one of the first two
  passed, or summed to more than +15 over the four budgets).
- **Held fixed**: the truth (the 304 audible windows, the tone pitches and
  the 394 background windows of 8192 / 4096; a frame takes the label of the
  8192 / 4096 frame it lies in), window function and scaling, the model's
  features and λ (refitted per geometry, leave one site out), the grid of
  operating points of the fourth round, the four sensitivity labels. τ is
  not tuned per geometry.
- **Pass**, for family E (episodes, the structure of levels 0, 1 and 3),
  held out with the point chosen per fold on the five other sites, at
  budgets of 10, 20, 30 and 60 background events per hour with the windows
  clause: pitch-matched windows exceed 8192 / 4096's by more than 15 at two
  or more budgets, are not more than 15 below at any, the chance rate rises
  by no more points than recall at the budgets counted, and the replay
  equals the engine on a sample. (15 windows is what one nested value
  scatters by from the choice alone, fourth round.) Family B0 is reported
  and decides nothing.
- **Then**, for the single best: the fifth round's ladder rule unchanged at
  that geometry, including the synthetic gate with every limit unchanged
  and at most three points tried per level; a simulation of the app's read
  timing; one run on ESC-50 and the labelled *Culex* set with a veto
  (ESC-50 events at levels 1 and 3 ≤ max(1.5 ×, + 4) of today's, labelled
  episodes ≥ today's − 3, and more than 5 gained at level 0 or 1).

### Screening, held out

Pitch-matched windows of 304 (CDC + field); background events in 1.10 h and
10-s background windows with a detection of 394 (chance rate). Point chosen
per fold on the five other sites; fold models; replay (identical to the
engine on 27 of 27 recording × point × model comparisons at 8192 / 2048 and
at 4096 / 2048; at 4096 / 1024 the check was cut short after 7 identical
ones when its spectra were deleted, and it had failed the rule by then).

| Family E | ≤ 10 events/h | ≤ 20 | ≤ 30 | ≤ 60 |
|---|---|---|---|---|
| 8192 / 4096 (today) | 33 (5 + 28); 13 ev; 22 = 5.6 % | 47 (13 + 34); 32 ev; 60 = 15.2 % | 93 (33 + 60); 34 ev; 105 = 26.6 % | 163 (62 + 101); 50 ev; 177 = 44.9 % |
| **8192 / 2048** | **51** (16 + 35); 18 ev; 29 = 7.4 % | **93** (27 + 66); 26 ev; 44 = 11.2 % | **115** (42 + 73); 38 ev; 90 = 22.8 % | **181** (89 + 92); 51 ev; 193 = 49.0 % |
| 4096 / 2048 | 33 (15 + 18); 14 ev; 22 = 5.6 % | 73 (32 + 41); 26 ev; 57 = 14.5 % | 75 (32 + 43); 27 ev; 92 = 23.4 % | 139 (72 + 67); 45 ev; 160 = 40.6 % |
| 4096 / 1024 | 40 (22 + 18); 19 ev; 35 = 8.9 % | 68 (37 + 31); 21 ev; 42 = 10.7 % | 70 (34 + 36); 28 ev; 67 = 17.0 % | 136 (75 + 61); 45 ev; 150 = 38.1 % |

| Family B0 (reported) | ≤ 10 | ≤ 20 | ≤ 30 | ≤ 60 |
|---|---|---|---|---|
| 8192 / 4096 | 28 (0 + 28); 11 ev; 17 | 48 (11 + 37); 25 ev; 47 | 69 (28 + 41); 32 ev; 62 | 167 (78 + 89); 58 ev; 182 |
| 8192 / 2048 | 50 (11 + 39); 17 ev; 25 | 63 (17 + 46); 23 ev; 38 | 79 (17 + 62); 39 ev; 82 | 160 (71 + 89); 51 ev; 146 |
| 4096 / 2048 | 36 (19 + 17); 16 ev; 21 | 67 (27 + 40); 32 ev; 63 | 80 (30 + 50); 32 ev; 78 | 134 (69 + 65); 39 ev; 172 |
| 4096 / 1024 | 35 (10 + 25); 12 ev; 19 | 69 (38 + 31); 21 ev; 49 | 107 (57 + 50); 34 ev; 86 | 124 (58 + 66); 49 ev; 128 |

Octave-only windows are 1 to 3 at 8192 / 2048, 3 to 8 today, 3 to 13 at the
4096 window. Model fit, held out by site: 114 tone-matched mosquito tracks
and track AUC 0.68 (bootstrap interval 0.63 to 0.72) today; 95 and 0.73
(0.48 to 0.86) at 8192 / 2048; 64 and 0.56 (0.42 to 0.67) at 4096 / 2048;
56 and 0.66 (0.41 to 0.82) at 4096 / 1024.

By the rule:

- **8192 / 2048 passes**: +18, +46, +22, +18 against today; the chance rate
  rises by 1.8 points where recall rises by 5.9 (≤ 10), falls at ≤ 20 and
  ≤ 30, and rises by 4.1 against 5.9 at ≤ 60. Its held-out background
  events exceed the nominal budget at ≤ 10 (18 against today's 13, budget
  11) and ≤ 30 (38 against 34, budget 33).
- **4096 / 2048 fails**: 0, +26, −18, −24. **4096 / 1024 fails**: +7, +21,
  −23, −27. With the short window the culture-cup recordings gain and the
  field recordings lose (at ≤ 60: CDC 72 and 75 against 62, field 67 and
  61 against 101).

So halving the hop helps and halving the window does not: what the
labels suggested.

**A caution, computed after the rule was applied.** The in-sample frontier
(point chosen on all nine recordings, every recording scored by the model
that never saw its site: an upper bound, not a result) does not show the
same gain. Family E at ≤ 10 / 20 / 30 / 60: today 33 / 102 / 122 / 199,
8192 / 2048 49 / 87 / 134 / 178. By background events allowed (≤ 11, 16,
22, 27, 33, 44, 55, 66): today 33, 57, 102, 102, 122, 160, 165, 199;
8192 / 2048 49, 74, 87, 94, 134, 156, 175, 178. The denser hop is ahead
by more than the 15-window noise only up to 16 events; above that the lead
changes hands (today +15 at 22 and +21 at 66, the denser hop +12 at 33 and
+10 at 55). Today's nested values sit far below
its own in-sample frontier at ≤ 20 and ≤ 30 (47 against 102, 93 against
122); the denser hop's sit near it (93 against 87, 115 against 134). Much
of the held-out difference is therefore that the points chosen on five
sites carried over to the sixth better at the denser hop. With six folds
that can be a property of the geometry or luck; this round cannot tell.

### The app's read timing

Without a capture worklet the app reads the analyser at the first display
frame at or after each hop (`index.html` `_frame`): spectrum *i* starts at
the next multiple of 735 samples (60 Hz at 44.1 kHz) after *i* × hop, so at
a hop of 2048 the true hops are 2205 (79 %) and 1470 samples, and at 4096,
4410 and 3675. Offline (`MN_JITTER`), the engine was run on spectra taken
that way, with the points and fold models chosen at exact hops:

| Family E, held out | ≤ 10 | ≤ 20 | ≤ 30 | ≤ 60 |
|---|---|---|---|---|
| 8192 / 4096, exact hops | 33; 13 ev | 47; 32 ev | 93; 34 ev | 163; 50 ev |
| 8192 / 4096, read at 735-sample display frames | 28; 11 ev | 50; 32 ev | 92; 32 ev | 159; 53 ev |
| 8192 / 2048, exact hops | 51; 18 ev | 93; 26 ev | 115; 38 ev | 181; 51 ev |
| 8192 / 2048, read at 735-sample display frames | 58; 16 ev | 90; 29 ev | 99; 40 ev | 181; 52 ev |
| 8192 / 2048, read every 800 samples (the pattern of 48 kHz at 60 Hz) | 58; 12 ev | 88; 23 ev | 111; 36 ev | 176; 48 ev |

The difference between the two geometries is +18, +46, +22, +18 at exact
hops and +30, +40, +7, +22 with both read at display frames. The display
timing costs neither geometry anything measurable, so a denser hop would
not need an AudioWorklet: `hopSamples = fftSize / 4` on the existing
AnalyserNode path gives these figures. (Not simulated: a 30 Hz display,
where a 2048-sample hop cannot be kept, and a tab in the background.)

### The ladder at 8192 / 2048, and why it stops there

`tools/real/ladder.js` with the fifth round's rule unchanged, on the
8192 / 2048 scores, takes family E at every level:

| Level | Point at 8192 / 2048 | Held out, nested: k of 304, events, windows | In sample | Today's level, in sample |
|---|---|---|---|---|
| 0 | label 2 lock path; θ 0.5, K 2, W 30 s, tol 0.06, gap 0.1 s, 3 frames | 181 (89 + 92), 51, 193 | 176, 43 ev, 158 w | 173, 47 ev, 154 w |
| 1 | label 2; θ 0.6, K 2, W 30, tol 0.03, gap 0.1, 3 frames | 96 (27 + 69), 33, 79 | 118, 31, 80 | 110, 30, 66 |
| 2 | label 3; θ 0.5, K 3, W 30, tol 0.03, gap 0.3, 3 frames | 89 (27 + 62), 23, 40 | 86, 20, 38 | 37, 20, 35 |
| 3 | label 3; θ 0.8, K 2, W 30, tol 0.03, gap 0.1, 3 frames | 51 (21 + 30), 11, 19 | 41, 10, 14 | 28, 10, 14 |

That ladder, with the model fitted on all six sites at 8192 / 2048
(`tools/real/geometry-8192-2048.json`), then has to pass the synthetic gate
(`npm run -s eval:quick`, limits unchanged). It does not:

| Level 3 point | Synthetic false alarms (limit 10) | Brier (limit 0.10) | Level-order rise 2 → 3 (limit 0) | SNR50 (limit −18.5 dB) |
|---|---|---|---|---|
| Today, 8192 / 4096 | 9 | 0.079 | −1 | −19.667 |
| Try 1: the rule's point (W 30, gap 0.1) | 13 | 0.139 | +2 | −18.417 |
| Try 2: W 30, gap 0.3, 3 frames | 13 | 0.139 | +2 | −18.417 |
| Try 3: W 15, tol 0.06, gap 0.3, 1 frame | 15 | 0.154 | +4 | −18.417 |
| Today's level-3 point at 8192 / 2048 (W 15, tol 0.03, gap 0.3, 3 frames) | 12 | 0.136 | +1 | −18.417 |
| 8192 / 2048, burst path off | 1 | 0.059 | | −18.417 |
| 8192 / 4096, burst path off | 5 | 0.067 | | −19.667 |
| 8192 / 4096 with a model refitted the same way (all six sites) | 9 | 0.079 | −2 | −19.667 |

Three points tried, three failures; by the rule the level then keeps
today's point, which at 8192 / 2048 fails the same limits. Two things are
behind it. The burst path at the denser hop adds 11 to 14 false alarms
on the synthetic hummed, sung and played notes, a child's voice and
television where today's adds 4; the cause is the geometry and not the
way the model was refitted (last row). And the lock path at the denser hop
is stricter than today's (1 false alarm against 5; 1.25 dB less sensitive
on the synthetic tones), which alone misses the SNR50 limit at every
burst point. The level-order limit is one that is never loosened.

No ladder at 8192 / 2048 therefore satisfies the rule, there is no frozen
configuration to confirm, and **ESC-50 and the labelled *Culex* set were
not run**. The veto was not evaluated.

For scale: today's ladder points run at 8192 / 2048 with its model find,
in sample, 145 / 92 / 35 / 25 windows at levels 0 to 3, where they find
173 / 110 / 37 / 28 at 8192 / 4096. A denser hop is not a gain without its
own operating points, and its own points at the default level are the ones
the synthetic sounds reject.

### Decision

- **Nothing changes in the app**: 8192 / 4096, the six levels and the model
  stay. No capture worklet is called for.
- **Kept, inert at 8192 / 4096**: the engine reads `engine.hopSamples` and
  rescales the four per-frame quantities by OV; a geometry table
  (`MN_GEOMETRY`, empty) from which a classifier takes its ladder by window
  and hop; the tools' geometry parameter (`MN_FFT`, `MN_HOP`, `MN_JITTER`,
  `REAL_LABELS`, `MN_GEOMETRY_JSON`).

### What is not claimed

- **Not that the denser hop is useless.** Held out it found more at every
  budget, and in sample at the strictest budgets (49 against 33 at ≤ 11
  background events). What it lacks is a default-level point that the
  synthetic adversaries accept, and a lock path re-tuned for it. Both are
  work on the model and the gates, not on the geometry.
- **Not that the held-out gain is established.** See the caution above: in
  sample the two frontiers cross.
- **Nothing about real household false alarms at 8192 / 2048**: ESC-50 was
  not run. The synthetic result predicts a rise on tonal household sound.
- **Only three alternatives**, all with the Blackman window and powers of
  two; no 16384 window (the glide estimate does not favour one), no
  multi-resolution analysis, no change of the tracker's ±1 bin per frame.
- The estimator-noise formulas and the lock-path confidence were not
  re-measured at the other geometries; unit tests with their own frame
  loop still assume a half-window hop.
- As before: three mosquito sites, 8 kHz phone recordings, none a bedroom.

## Bottom line

**Analysis window and hop (seventh round).** Three other analysis
geometries were measured against the app's 8192-point window read every
4096 samples, with the truth, the model recipe and the false-alarm budgets
held fixed and the rule written first. A 4096-point window lost at either
hop: with half the window the independent estimator itself hears 16 to
37 % fewer seconds of tone, and the tone's glide (median 50 to 69 Hz/s)
is already matched by 186 ms. The same window read twice as often
(8192 / 2048) passed the screening: held out by site it found 51, 93, 115
and 181 of 304 audible windows at the mosquito's pitch where today's
geometry finds 33, 47, 93 and 163, at 10, 20, 30 and 60 background events
per hour, and the gain survives the app's display-frame read timing, so
it would need no capture worklet. It is not adopted. The ladder the fifth
round's rule gives at that geometry fails the synthetic gate at the
default level on all three points tried and on today's point (12 to 15
synthetic false alarms where the limit is 10 and today has 9; the order of
levels 2 and 3 reversed), and its lock path is 1.25 dB less sensitive on
synthetic tones. In sample the two frontiers cross (the denser hop is
clearly ahead only up to about 16 background events), so part of the held-out
difference may be chance. ESC-50 and the labelled *Culex* recordings were
not run. The app's analysis is unchanged.

**What reaches the user (sixth round).** Until this round the app dropped a
detection below 50 % confidence that joined no event. Held out, that hid 9
of the 110 windows the engine finds at level 1, 12 of 37 at level 2, 4 of
28 at the default, and every true detection at levels 4 and 5. Now every
detection is shown: below 70 % as a "possible mosquito", counted apart,
never shared, without an alert below 50 %. On the untouched labelled
*Culex* recordings the user sees 47 of 94 episodes at level 1 where the app
showed 39, and 19 at the default where it showed 15. "Mosquito detected"
and what is shared are exactly what they were: 14 of those 110 windows at
level 1, 24 of 28 at the default. One attempt to turn the evidence of a
burst detection (scores, agreeing bursts, recurrence over five minutes)
into a calibrated confidence was measured by a rule written beforehand and
failed it: held out it gave 15 confident background events at level 1
where there is 1, and was less reliable than the figure it would have
replaced (Brier 0.336 against 0.245). The confidence shown is therefore
still not a probability, and at the default 9 of 10 household false alarms
read "detected".

**The ladder as it ships (fifth round).** There are six positions, 0
("Max") to 5; the default is 3. Levels 1 and 3 were re-chosen, each held to
the false alarms it had before on the real backgrounds; level 0 is new;
levels 2, 4 and 5 are as they were. Counted by audible windows found at the
mosquito's own pitch, of 304 (CDC cultures 162, field 142):

- **Level 1** finds **110** where it found 45, at 30 background events
  where it raised 31 (the shipped point, scored by models that never saw the
  site); with the point also chosen without the scored site, **92**. On the
  sources no choice touched it detects **47 of 94** labelled *Culex*
  episodes (36 before) and raises 17 household false alarms in 3.27 h (20
  before).
- **Level 3, the default,** finds **28** where it found 17, at 10 events as
  before; chosen without the scored site, 24. That is a small gain, and on
  the untouched sources it is smaller still: 19 labelled episodes of 94
  (18 before) and **3.06 household false alarms/h** (10 events; 1.84/h, 6
  events, before). The default still finds almost nothing in the culture
  cups (5 of 162 windows).
- **Level 0 ("Max")**, new, finds **173** (163 chosen without the scored
  site) and detects **63 of 94** labelled episodes. Its price: 47 events in
  1.10 h of street, building-site and speech audio (43/h, a detection in
  39 % of all ten-second windows) and 58 household false alarms in 3.27 h
  (17.8/h, about ten times the default's former rate). The app says so beside the
  control.
- **Level 2** is unchanged because each of the three best points of its
  budget made a detection out of unrelated short tones in a regression test.

The structure with more track slots (ET) was not used: at level 1 its
held-out false alarms were one event over a limit fixed beforehand. The
levels are an order of pooled counts, not a nested family of rules; and the
default did not move, so a user who changes nothing hears little
difference. Whether the default should move to a more sensitive level is a
product decision this round did not take.

**Before the fifth round** (levels 2, 4 and 5 are still these levels; the
figures for the default and for sensitivity 1 in this paragraph are those of
the points they had then).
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

The fourth round changed none of these figures. It found that counting
episodes instead of tracks, with eight track slots and tracks that wait
through blank runs, finds **116 of 304** audible windows at the mosquito's
pitch where today's structure finds **69**, each at the point chosen without
the scored site for about 30 background events per hour (chance rate 21.8 %
against 15.7 %); at 10 and at 60 events per hour there was no measurable
difference.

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
# Fourth round: frontier of an engine structure (per structure ≈ 1.5 min record, 20 s score, on four cores)
T='{"MAX_TRACKS":8,"TRACK_BLANK_S":1.5}'; TK='{"MAX_TRACKS":8,"TRACK_BLANK_S":1.5,"BLANK_KEEP_W":8}'
node tools/real/frontier.js record $O/fr --struct base
node tools/real/frontier.js record $O/fr --struct T  --cfg "$T"
node tools/real/frontier.js record $O/fr --struct TK --cfg "$TK"
# rows and fold models of a structure that changes which tracks exist (TK likewise)
node tools/real/collect.js $O/T-rows.jsonl --min-age 0.35 --cfg "$T"
node tools/real/train.js $O/T-rows.jsonl --cv site --lambda 0.01 --folds-out $O/T-folds-loso.json --out $O/T-model-all.json
for f in "B0:base:0:1:$O/folds-loso.json" "E:base:1:1,3:$O/folds-loso.json" "ET:T:1:1,3:$O/T-folds-loso.json:$T" "ETK:TK:1:1,3:$O/TK-folds-loso.json:$TK"; do
  node tools/real/frontier.js score $O/fr --family "$f"
  node tools/real/frontier.js validate $O/fr --family "$f" --n 6 --models drc,speech-background   # replay vs engine
done
node tools/real/frontier.js choose $O/fr --families B0,E,ET,ETK --json $O/frontier.json > $O/frontier.md
node tools/real/frontier.js choose $O/fr --families B0,E,ET,ETK,B0+ET,B0+E+ET+ETK --budgets 10,20,30,40,50,60
node tools/real/frontier.js configs $O/fr --families B0,E,ET,ETK --out $O/fr-cfg
# then per family and fold: tune.js sweep $O/fr-cfg/FAMILY-FOLD.json --scheme loso --fold FOLD --side test --plaus <the family's folds file>
# Fifth round: the ladder (seconds; reads the frontier scores above). The first line is the rule alone;
# the second passes over what the synthetic gate (two level-3 points) and a unit test (level 2) ruled out.
node tools/real/ladder.js $O/fr --json $O/ladder-rule.json > $O/ladder-rule.md
node tools/real/ladder.js $O/fr --skip 3:2,2:today --json $O/ladder.json > $O/ladder.md
echo '[{"level":0},{"level":1},{"level":2},{"level":3},{"level":4},{"level":5}]' > $O/levels6.json
node tools/real/tune.js sweep $O/levels6.json --scheme loso --side test --plaus $O/folds-loso.json --jobs 4 > $O/ladder-fold.json   # = the replay
node tools/real/tune.js sweep $O/levels6.json --scheme loso --side test --jobs 4 > $O/ladder-shipped.json                            # shipped model: not held out
# Every sweep above that names {"level":1} or {"level":3} meant those levels as they were before the
# fifth round: run rounds 1-4 from a checkout of 3847060. frontier.js is not affected (it writes
# the lock path and threshold of its sensitivity labels out as constants).
# Sixth round: what reaches the user. The sweep prints, per level, `tiers` (all / confident / old /
# oldConfident: the app's event rule without and with the old 0.50 cut); burst-conf.js replays the
# failed calibration from traces (≈ 2 min record, seconds to fit); labelled.js and realdata.js
# print the same tiers for the two held-out sources below.
node tools/real/burst-choose.js record $O/tr --levels 0,1,2,3,4,5
node tools/real/burst-choose.js validate $O/tr --levels 0,1,2,3,4,5 --plaus $O/folds-loso.json --fold drc
node tools/real/burst-conf.js $O/tr --loso $O/folds-loso.json --ablate --out $O/burst-conf
# Seventh round: another analysis geometry (window MN_FFT, hop MN_HOP samples). The truth stays that of
# 8192 / 4096: write its labels once, then give every tool the geometry, a cache made at it, and the labels.
node tools/real/geometry.js diag                                      # label-side table at 8192 / 4096
node tools/real/tune.js labels $O/labels0
G="MN_FFT=8192 MN_HOP=2048 REAL_CACHE=/tmp/mn-real-8192-2048 REAL_LABELS=$O/labels0"; D=$O/g1; mkdir -p $D
env $G node tools/real/tune.js cache                                  # ≈ 3 min, 0.8 GB
env $G node tools/real/geometry.js diag                               # the estimator at that geometry
env $G node tools/real/collect.js $D/rows.jsonl --min-age 0.35
env $G node tools/real/train.js $D/rows.jsonl --cv site --lambda 0.01 --folds-out $D/folds-loso.json
env $G node tools/real/train.js $D/rows.jsonl --cv site --lambda 0.01 --out $D/model-all.json
env $G node tools/real/frontier.js record $D/fr --struct base         # ≈ 8 min on four cores
for f in "B0:base:0:1:$D/folds-loso.json" "E:base:1:1,3:$D/folds-loso.json"; do env $G node tools/real/frontier.js score $D/fr --family "$f"; done
env $G node tools/real/frontier.js validate $D/fr --family "E:base:1:1,3:$D/folds-loso.json" --n 3
env $G node tools/real/frontier.js choose $D/fr --families B0,E --budgets 10,20,30,60 --json $D/choose.json   # today's: the same on $O/fr
# (4096 / 2048 and 4096 / 1024 likewise.) The app's read timing: a cache whose spectra start at display frames,
# then the engine on each fold's chosen points (frontier.js configs → tune.js sweep --fold … --side test, as in the fourth round)
env $G MN_JITTER=735 REAL_CACHE=/tmp/mn-real-8192-2048-j735 node tools/real/tune.js cache
# The ladder at 8192 / 2048 and the synthetic gate on it (tries 2, 3 and "today's point": edit level 3 in the JSON)
env $G node tools/real/ladder.js $D/fr --families B0,E
MN_FFT=8192 MN_HOP=2048 MN_GEOMETRY_JSON=tools/real/geometry-8192-2048.json npm run -s eval:quick
MN_FFT=8192 MN_HOP=2048 MN_TUNE='{"BURST_K":0}' node tools/eval/eval.js --quick --check --only detect,fa   # lock path alone
# Held-out sources
node tools/real/realdata.js --only esc50 --level 3                  # household false alarms (also --level 0 … 5)
node tools/real/labelled.js --levels 0,1,2,3,4,5                    # human-labelled Culex (also --plaus $O/candidate.json, --no-male)
node tools/real/realdata.js --only esc50 --level 3 --root <checkout of e46de8d>   # ESC-50, previous engine
node tools/real/labelled.js --root <checkout of e46de8d> --levels 3   # same test, previous engine
# Superseded time-split table: run the same commands from a checkout of 1855bb5, as documented there
```
