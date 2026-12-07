# Identifier benchmark on labelled real recordings — and Albert's challenge

Prof. Jörg Albert (Oldenburg) bets that, with "1000 individuals of the 9 main
mosquito vector species (of three genera)", a wingbeat-frequency classifier is
"only marginally better than chance". Prof. Stephen Roberts (Oxford, HumBug)
requires that evaluation splits fall between recordings or sites, never within
a recording. This document measures MosquitoNet's **identifier**
(`SpeciesModel.posterior` in `js/detector.js`, catalogue `js/species.js`) on
the labelled real recordings we could obtain, grouped by recording, site,
device and domain, against honest chance baselines.

**After this benchmark** the catalogue was refit to these recordings, with
nested leave-one-site-out validation, a male model from the literature and a
claims policy that switches off the species and genus claims (no level met its
held-out target): [`docs/CATALOGUE.md`](CATALOGUE.md). The numbers below are
for the catalogue as it was (commit 2f46b07), and the sex-ratio remark in §6
compares with its `MALE_RATIO` (1.42; now per genus: *Anopheles* 1.44,
*Culex* 1.51, *Aedes* 1.60).

Every result number below was printed by one run of `tools/real/benchmark.js`
(the command is in §8; its full output is §9). Sizes and checksums come from
`stat`, `md5sum` and `sha256sum` on the files used, the Zenodo timeline from
the probe log. The only numbers we did not measure are the BioDCASE
organisers' baseline figures in §2.4, marked as quotes.

## 1. Bottom line

- **Data.** Albert's nine species are the nine of the BioDCASE 2026 Task 5
  set: *Ae. aegypti*, *Ae. albopictus*, *An. arabiensis*, *An. dirus*,
  *An. gambiae*, *An. minimus*, *An. stephensi*, *Cx. pipiens*,
  *Cx. quinquefasciatus*. We tested all nine on two independent bodies of
  audio. (a) **HumBug + Abuzz**: 3689 labelled clips, of which 2742 have a
  confident f0, in **258 recordings at 7 sites**, on 12 devices.
  (b) **BioDCASE development set**: a stratified subset of 6918 of its 271,380
  clips (≤ 500 per species × domain). 5577 of them have a confident f0, in
  **5 recording domains**. That is fewer than Albert's 1000 individuals: the
  number of insects per recording is not labelled.
- **The identifier as shipped is not better than chance on these
  recordings.**
  - *Genus* (3 genera), HumBug + Abuzz: top-1 **20.6 %** with the site's
    location (95 % CI over recordings 12.6–29.3 %) and **19.8 %** without.
    Chance is 33.3 % (uniform) and 68.9 % (majority genus). Balanced accuracy
    is 33.5 % / 29.3 %, at or below chance (33.3 %).
  - *Catalogue species* (6 classes with a catalogue entry): **4.1 %** /
    3.3 %, against a uniform chance of 16.7 %.
  - *BioDCASE*: genus 33.7 % (majority 43.1 %), balanced 38.4 %
    [32.1–39.6] against 33.3 %; species 12.5 % against 16.7 %.
  - The failure is concentrated in one place. Lab *Anopheles* colonies fly at
    medians of 524–639 Hz, but the catalogue places *An. gambiae* s.l. at
    406 Hz and *An. stephensi* at 388 Hz (females at 26 °C). As a result,
    1766 of 1888 *Anopheles* clips are called *Aedes*.
- **f0 alone carries little transferable information.** A classifier
  *fitted* to f0 on the other groups (one log-normal per class) reaches, for
  the nine species:
  - 23.7 % balanced accuracy with whole recordings held out;
  - 26.5 % with phone models held out;
  - 22.5 % with BioDCASE domains held out.

  Chance is 11.1 % in every case. With whole sites held out it falls to
  **13.5 %**. For the three genera it reaches 40–49 % against 33.3 %.
- **Answer to Albert (§5): he is right.** On nine species and three genera,
  under grouped evaluation:
  - the shipped f0 identifier is at or below chance;
  - the best f0-only classifier fitted to the same data is about twice
    chance, wrong on three clips of four;
  - when the test site is new it is only marginally above chance
    (+2.4 points).

  Sex could not be tested: the 21 sexed clips come from one recording.

## 2. Data

All audio stays under `/home/user/mosquito-real-data/<dataset>/`, never in
the repository, and nothing from those directories is executed.

### 2.1 Zenodo: what happened

`tools/real/fetch-zenodo.sh` pins three records: HumBugDB **4904800**, the
BioDCASE 2026 Task 5 development set **19095788**, and Abuzz **4964774**.

**Outage.** From 11:10 UTC on 2026-12-06, Zenodo's record pages, API and
file routes answered **504 after ≈ 60 s**. A prober made one request at a
time, with no more than two connections at once. Between 11:12 and 12:07 UTC
it made **60 requests**: 51 answered 504, 2 answered 500, and 7 succeeded.
The successes were:

- the Abuzz record page at 11:44;
- from 12:03, the HumBugDB file listing;
- a HEAD and a 64 KiB Range request on `humbugdb_neurips_2021_1.zip`;
- the BioDCASE and Abuzz API entries;
- the legacy HumBugDB page.

**GitHub fallback.** The GitHub-hosted HumBug copies (§2.3) had been fetched
before the outage. For about 53 minutes, from the first 504 to the first
success at 12:03, they were the only audio available, and they remain part of
the benchmark. Meanwhile the Zenodo downloads were retried with
`curl --retry 5 --retry-delay 20 --retry-all-errors -C -`, with at most two
transfers at once.

**Downloads that completed.**

- The nine Abuzz archives arrived between 11:48 and 12:45 UTC, after 40
  retried 5xx responses.
- BioDCASE's 3.8 GB archive completed at 12:26, after 5.
- Every file matches the record's MD5 and its size.
- In total, 4,438,435,613 bytes were downloaded from Zenodo, against a
  25 GB budget.

### 2.2 Zenodo records used

| Record | Files | Bytes | Licence | Used in the benchmark |
|---|---|---:|---|---|
| Abuzz, Mukundarajan et al. 2017, *eLife* 6:e27854 (Zenodo copy of Dryad doi:10.5061/dryad.98d7s), **4964774** | the 9 per-species `.rar` archives of the nine species (names, MD5 and SHA-256 in §8) | 504,553,266 | **CC0 1.0** | 300 WAV recordings (4.89 h) → 3517 windows of 5 s |
| BioDCASE 2026 Task 5 development set, **19095788** (v1) | `Development_data.zip` (MD5 `dbf35b9066e82cdee5461fca138f4986`) | 3,799,065,219 | **CC BY 4.0** | 271,380 clips (the record states 60.66 h) in 5 domains; a seeded subset of 6918 |
| HumBugDB, Kiskin et al. NeurIPS 2021, **4904800** | listing only: `humbugdb_neurips_2021_1..4.zip` (1,042,703,724 / 1,095,871,595 / 1,324,057,029 / 592,810,668 B; MD5 `888d3157…`, `93012a49…`, `84931b88…`, `5312bb0c…`) | 0 (4,055,443,016 listed) | **CC BY 4.0** | not downloaded (§7); metadata from GitHub |

Two further Abuzz archives were downloaded by an earlier version of the fetch
loop: *Ae. mediovittatus* (1,768,569 B) and *Ae. sierrensis*
(133,048,559 B). Both are outside the nine species, and they were not
extracted or used. `fetch-zenodo.sh` now takes only the nine by default
(`ABUZZ_ALL=1` takes all 20 archives).

### 2.3 GitHub-hosted HumBug sources

These are fetched by `tools/real/fetch.sh` at pinned commits. The HumBugDB
metadata is cloned by `fetch-zenodo.sh humbugdb`.

| Source (commit) | File(s) used | Format | Bytes | Licence | Benchmark items |
|---|---|---|---:|---|---|
| HumBug-Mosquito/**MozzBNN** (`8a808ea`): HumBugDB recordings copied in the repo | `Code/lib/VAD-Humbug/input/CDC_Ae-aegypti.wav`, `CDC_Ae-albopictus.wav`, `CDC_Cx-quinquefasciatus.wav`; `Code/data/R4_cleaned recording_17-10-17.wav` (Oxford Zoology, *Cx. quinquefasciatus*) | 8 kHz (CDC) and 44.1 kHz (Oxford), 16-bit | 17,007,404; 15,934,124; 17,865,644; 57,866,630 | MIT (repository); HumBugDB data CC BY 4.0 | 165 segments of 4 recordings, cut at the HumBugDB segment times in `SQLqueries/fine_path_species_label.csv` (231,476 B); the three CDC files grouped as `tools/real/splits.js` groups them (one site, one phone, one day) |
| HumBug-Mosquito/**HumBugDB** (`5065675`) | `data/metadata/neurips_2021_zenodo_0_0_1.csv` | CSV | 1,523,791 | MIT (metadata) | species, sex, site and device labels; §2.4 |
| HumBug-Mosquito/**classification-platform** (`4e043c1`) | `lib/storage/anoph_arabien.wav` (*An. arabiensis*) | 44.1 kHz 24-bit | 4,056,362 | none stated; evaluation only, not redistributed | 7 pieces of ≤ 5 s, one recording |
| HumBug-Mosquito/**MFCC_features** (`152a1e0`) | `mfcc_weak - Culex/inputs/label.csv` + 57 `audio/*.wav` | 8 kHz 16-bit | 267,869 + 47,868,364 | none stated; evaluation only | 94 crowd-labelled *Culex* episodes in 36 recordings (genus only; the "all acoustic" set, not the nine-species set) |
| Yuanbo2020/**CD-MSC** (`a7b36f5`), the BioDCASE 2026 Task 5 baseline | `framework/metadata.py` (species and domain coding of file names) | — | — | see repository | coding for the BioDCASE manifest; §2.4 quotes |

### 2.4 What else the data hold (not measured by us, or not used)

**HumBugDB audio.** From its metadata alone (§9, first table), HumBugDB holds
4436 clips of all nine species, 668 min in 1819 recordings at 6 sites. That
would bring the test much closer to Albert's 1000 individuals. Only 7 of its
species occur at more than one site.

**BioDCASE organisers' baseline.** These figures are quoted from CD-MSC
`a7b36f5`; they are not our measurement. A CNN on full spectrograms reports a
species balanced accuracy of 0.879 on seen domains and **0.185 on unseen
domains**, against 1/9 = 0.111. So a full-spectrum model is also only
marginally better than chance once the domain changes.

**BioDCASE domain sizes.** The release's `split_summary.json` names an unseen
domain for each species. Its D5 holds 265,652 of the 271,380 clips.

## 3. Method

### 3.1 f0 from confidently tonal frames only (`tools/real/benchmark-f0.js`)

The f0 step is independent of the detector: the app's tracker is never
called.

1. **Tonal-frame screen.** This applies the rule of `tools/real/tune.js`
   `audibleFrames` to app-length frames: 8192 samples at 44.1 kHz = 0.186 s,
   taken from `splits.js`, with a half hop, a Blackman window and ×2 zero
   padding, at the clip's own sample rate.
   - The harmonic sum H1 + 0.7 H2 + 0.5 H3 is taken over 250–1100 Hz
     (`F_LO`, `F_HI`).
   - The fundamental must stand ≥ 12 dB (`H1_DB`) above the median of its
     ±150 Hz neighbourhood (`NB_HZ`).
   - H2 or H3 must stand ≥ 10 dB (`HARM_DB`) above its own neighbourhood.
   - There must be nothing at f0/2 (≤ 0.3 ×, `SUB_RATIO`).
   - Stationary lines of the source recording are masked and notched out
     (zero-phase biquad, Q = 30). A stationary line is a bin whose median over
     the whole recording stands ≥ 10 dB (`LINE_DB`) above its neighbourhood.
2. **Refinement.** `tools/real/transit-f0.js` `estimateF0` (subharmonic
   summation with octave guards and a harmonic least-squares fit) runs on up
   to 16 tonal frames (`MAX_REFINE`). A frame is **confident** only if it
   agrees with the screen's candidate within 3 % (`AGREE`). Octave
   disagreements are dropped, not "corrected".
3. **Clip f0.** The clip's f0 is the median over its confident frames.
   - At least 2 confident frames are required (`MIN_FRAMES`). One is enough
     for clips shorter than three frames.
   - Clips shorter than 0.05 s are skipped.
   - A clip steadier than a machine is rejected as a stationary line: robust
     CV < 0.25 % over ≥ 8 frames.

All thresholds and the method version (`a54b04943b`) are printed at the top
of every run (§9) and stored in both results files. Clips without a confident
f0 are excluded and counted. In the nine-species set that is 947 of 3689
clips: 533 had too few confident frames, 412 no tonal frame, and 2 were
stationary lines.

### 3.2 Items, labels and groups (`tools/real/benchmark-data.js`)

- **Abuzz.** The archive layout is `<Genus species [strain]>/<Lab>[_colony]_<Phone>/<recording>.wav`,
  or `<species>/<Phone>/…` for the phone-comparison recordings.
  - Each WAV is one **recording**, the group that is never split. It is cut
    into 5 s windows; a last partial window is kept only if it is ≥ 2.5 s.
  - **Site** is the lab: CDC (Atlanta), UCD (two colonies, one site
    "UC Davis"), Auburn, and San Mateo County MVCD. The phone-comparison
    recordings, which name no lab, form one site with no location.
  - **Device** is the phone model. Spellings of the same model are merged:
    SamsungT209 = T209, GoogleNexus = Nexus, SonyXperia = Xperia.
  - "Snipped" sub-folders (2 excerpts of UC Davis recordings) are left out,
    so nothing is counted twice.
  - The folder names carry no sex.
  - Sample rates: 123 of the 300 recordings are at 8 kHz, 165 at 44.1 kHz and
    12 at 48 kHz.
- **HumBugDB copies.** These are segments at the HumBugDB metadata times,
  with that metadata's species, sex, site and device. The three CDC culture
  files take their recording ids and device from `tools/real/splits.js`,
  which is the repository's single source of truth for how they are grouped.
  At run time the benchmark checks that no `splits.js` site becomes two
  benchmark sites.
  - The CDC lab appears in both HumBugDB and Abuzz. It is treated as **one
    site**, which is conservative for leave-one-site-out.
- **BioDCASE.** Species and domain come from the file name
  `S_<species>_D_<domain>_<clip>`, coded as in CD-MSC `metadata.py`.
  - The release does not identify source recordings, so the **domain** is
    the finest group that is never split: recording = site = device = domain.
  - D5 alone holds 265,652 clips, so the run keeps a seeded random subset of
    ≤ 500 clips per species × domain: `--max-per-stratum 500 --cap-datasets
    biodcase`, which keeps 6918 clips.
  - There is no location and no sex.
  - Sample rates were checked on a census of up to 30 clips per species ×
    domain. D2, D3 and D5 were all 8 kHz; D1 and D4 also had 44.1 and
    48 kHz clips. 25 *An. stephensi* D4 clips are 64-bit float WAVs, which
    the reader handles.
  - BioDCASE is **never pooled** with HumBug or Abuzz, because its sources
    are not identified and may include the same recordings.
- **Albert's nine-species set** pools HumBug and Abuzz clips whose label is
  one of the nine. HumBugDB's *An. gambiae* s.s./s.l. and *An. coluzzii*
  count as *An. gambiae*, and its "Cx. pipiens complex" counts as
  *Cx. pipiens*.

### 3.3 The identifier

The benchmark runs the real `SpeciesModel.posterior(f0, ctx)`, loaded with
the app's engine (`tools/lib/load-engine.js`):

- all 12 catalogue species are enabled;
- time of day is unknown;
- temperature is unknown, so the model's N(26, 3.5²) °C marginalisation
  applies;
- each clip is scored twice: once with the site's coordinates, so the
  native-range prior applies, and once with no location.

Each clip is scored on three tasks:

- **Genus**: the top-1 genus (`genus[0]`).
- **Catalogue species**: the top-1 entry (`post[0]`). It counts as correct if
  it is the catalogue entry for the label:
  - the *An. gambiae* complex maps to `anopheles`;
  - *An. stephensi* maps to `anopheles_stephensi`;
  - *Cx. quinquefasciatus* maps to `culex`;
  - *Cx. pipiens* maps to `culex_pipiens`;
  - *An. dirus* and *An. minimus* have no entry and are scored at genus
    level only.
- **Sex**: male if `maleP > 0.5`.

Also reported:

- whether the app would report the clip at all (f0 in 262–900 Hz and
  zMin ≤ 3.5);
- whether it would *name* a species (posterior ≥ 0.6);
- the same scores at **recording level**, using the median clip f0 per
  recording × label × sex.

### 3.4 Grouping and confidence intervals

**Folds.** Groups are recordings, sites, devices and (for BioDCASE) domains.
No split ever falls inside a recording. Every leave-one-group-out fold is
built by `splits.js` `cvFolds`. The benchmark asserts that no group is on both
sides of any fold.

**Confidence intervals.** The catalogue model is not fitted, so it is scored
on every clip. Its 95 % intervals come from a **cluster bootstrap**
(`clusterBootstrap` in `tools/real/benchmark-eval.js`): whole recordings, or
whole sites, are resampled with replacement 2000 times, with seed 20261206.
With 5–7 sites, the site-level intervals are crude and wide. The fitted
comparator has no interval.

### 3.5 Chance baselines

K is the number of true classes present in the evaluated set.

- **Uniform** = 1/K. This is also the chance level of *balanced* accuracy for
  any classifier that ignores its input.
- **Prior-matched** = Σ p_train(c) · p_test(c), a random guess drawn with the
  class frequencies.
- **Majority**: always answer the most frequent class.

For the unfitted catalogue model, the prior-matched and majority baselines
are read from the test set itself. That makes them an oracle, generous to
chance.

For the fitted comparator, every baseline is computed per fold from that
fold's own training groups (`logoChance`). When a site is held out, the
training majority is often absent from the test group, so that baseline can
fall near 0 %. Compare balanced accuracy with 1/K there.

### 3.6 Fitted comparator

`GaussianF0` fits one log-normal per class, with equal priors, on the
training groups only. It is run leave-one-recording-out,
leave-one-site-out and leave-one-device-out; `logoFitted` throws if any group
appears on both sides.

A held-out class never seen in training is counted wrong. The number of clips
whose class *was* seen in training, and the balanced accuracy over those
clips, are reported separately.

### 3.7 Tests (`node --test tests/benchmark-*.test.js`, synthetic data only)

**`benchmark-eval.test.js`** checks:

- leave-one-group-out folds never put a group on both sides (by recording and
  by site);
- a within-recording time split is detected as a leak;
- the fitted model sees only training groups;
- an unseen class is counted wrong;
- accuracy, balanced accuracy and confusion match hand counts;
- the three chance baselines are right, analytically and by simulation;
- per-fold chance is right;
- the cluster bootstrap only ever produces whole-group statistics;
- the robust log statistics are right;
- f0 work is partitioned by recording.

**`benchmark-f0.test.js`** checks:

- f0 is within 1 % at 8 kHz and 44.1 kHz from 292 to 980 Hz;
- there is no octave error with a weak or missing fundamental;
- noise, a lone sinusoid and a steady machine tone give no f0;
- a CDC-like 284.5 Hz line is masked, and the mosquito underneath is
  recovered;
- the short-clip rules hold.

**`benchmark-data.test.js`** checks, on a generated Abuzz-like tree:

- windows keep their recording as the group, and two colonies of one lab are
  one site;
- partial windows follow the ≥ half-window rule;
- folds by recording and by site never split a recording or a lab.

## 4. Results (all from §9)

### 4.1 Albert's nine species, HumBug + Abuzz

The set has 2742 clips with f0, 258 recordings and 7 sites.

| task | K | identifier, site location: accuracy [95 % CI: recordings; sites] | identifier, no location | balanced acc. (location / none) [CI: recordings] | chance: uniform / prior-matched / majority | fitted f0, balanced acc. holding out recording / site / device |
|---|---:|---|---|---|---|---|
| genus | 3 | **20.6** [12.6–29.3; 4.4–38.6] | **19.8** [11.5–28.4; 2.8–36.3] | 33.5 [28.5–37.4] / 29.3 [24.7–32.1] | 33.3 / 53.0 / 68.9 | **44.1 / 40.3 / 49.3** (chance 33.3) |
| species | 6 catalogue (2177 clips) / 9 fitted | **4.1** [1.9–7.4; 0.4–11.2] | **3.3** [1.5–6.0; 0.6–5.3] | 8.1 [4.6–12.2] / 4.9 [2.4–7.8] | 16.7 / 25.5 / 41.6 | **23.7 / 13.5 / 26.5** (chance 11.1) |
| sex (21 clips, 1 recording) | 2 | 47.6 | 47.6 | 50.0 / 50.0 | 50.0 / 50.1 / 52.4 | — |

**Holding out a site.** With a whole site held out, only 1400 of the 2742
clips belong to a species that was recorded at another site. On those clips,
species balanced accuracy is 30.3 % over the classes they belong to; the
other 1342 clips cannot be right.

**Recording level** (median clip f0 per recording):

| task | units | identifier accuracy (location / none) | chance: uniform / majority |
|---|---:|---|---|
| genus | 260 | 10.4 / 11.2 | 33.3 / 80.4 |
| species | 173 | 3.5 / 2.9 | 16.7 / 37.0 |

**Genus confusion, site location (clips):**

| true \ predicted | *Aedes* | *Anopheles* | *Culex* | *Culiseta* | *Toxorhynchites* |
|---|---:|---:|---:|---:|---:|
| *Aedes* | **489** | 10 | 29 | 10 | 57 |
| *Anopheles* | 1766 | **34** | 69 | 15 | 4 |
| *Culex* | 102 | 32 | **43** | 69 | 13 |

The catalogue-species confusion is in §9. *An. stephensi* is never called
`anopheles_stephensi` (0 of 418). Most of the *Anopheles* complex clips are
called `aedes_vexans` (320) or `culex_pipiens` (316).

**App behaviour.** The app would report 98.8 % of these clips. It would name a
species (posterior ≥ 0.6) for only 4.6 %.

**Per site** (genus accuracy with location / without, and clip f0 median
[IQR]):

| site | clips (recordings) | genera | genus acc. | f0 median [IQR] Hz |
|---|---|---|---|---|
| CDC insect cultures, Atlanta (HumBug + Abuzz) | 1289 (47) | *Aedes*, *Anopheles*, *Culex* | 33.8 / 34.5 | 575 [537–605] |
| Abuzz phone-comparison lab (unnamed) | 1065 (179) | *Anopheles* | 2.4 / 2.4 | 621 [571–735] |
| San Mateo County MVCD | 214 (18) | *Culex* | 14.0 / 2.8 | 477 [351–545] |
| UC Davis | 73 (7) | *Aedes* | 8.2 / 8.2 | 302 [299–357] |
| Auburn University | 58 (5) | *Aedes* | 86.2 / 91.4 | 540 [510–557] |
| Oxford Zoology | 38 (1) | *Culex* | 34.2 / 2.6 | 495 [402–598] |
| HumBug *An. arabiensis* (site unknown) | 5 (1) | *Anopheles* | 100 / 100 | 421 [419–427] |

### 4.2 BioDCASE development set (stratified subset)

The set has 5577 clips with f0 of 6918, in 5 domains. There is no location,
so all figures are "no location".

| task | K | identifier accuracy [95 % CI: domains] | balanced acc. [CI] | chance: uniform / prior-matched / majority | fitted f0, leave-one-domain-out, balanced acc. |
|---|---:|---|---|---|---|
| genus | 3 | **33.7** [21.2–46.5] | 38.4 [32.1–39.6] | 33.3 / 34.8 / 43.1 | **40.2** (chance 33.3) |
| species | 6 catalogue (5115 clips) / 9 fitted | **12.5** [3.1–16.1] | 11.9 [2.8–16.3] | 16.7 / 19.8 / 30.8 | **22.5** (chance 11.1) |

**Recording level** (29 domain × species units): genus 31.0 % against 33.3 %
(uniform) and 48.3 % (majority).

**Per domain.** Genus accuracy is 18.9 % (D1), 62.0 % (D2), 35.3 % (D3),
15.4 % (D4) and 37.8 % (D5).

**Genus confusion** (rows are the true genus; full table in §9):

| true genus | n | correct | called *Aedes* |
|---|---:|---:|---:|
| *Aedes* | 1583 | 1446 | 1446 |
| *Anopheles* | 2405 | 167 | 2009 |
| *Culex* | 1589 | 269 | 942 |

The app would name a species for 1.5 % of clips.

### 4.3 Other sets

**Abuzz alone** (2606 clips, 253 recordings, 5 sites):

- Genus accuracy is 18.3 % / 17.8 %, against a majority baseline of 72.3 %.
- Fitted species balanced accuracy is 26.3 % holding out a recording, 8.7 %
  holding out a site (below the chance of 11.1 %) and 30.2 % holding out a
  device.

**All acoustic clips** (adds 30 crowd-labelled *Culex* clips; 2772 clips,
274 recordings, 8 sites):

- Genus accuracy is 20.4 % / 19.6 %, against a majority baseline of 68.1 %.
- Fitted genus balanced accuracy is 44.0 % / 38.7 % / 48.7 % holding out a
  recording, site or device.

## 5. The answer to Albert

**Albert is right, for the identifier as shipped and for f0 alone.**

- **The identifier as shipped.** On 258 recordings of the nine vector
  species at 7 sites, the identifier is not better than chance under
  recording- and site-grouped evaluation.
  - Genus balanced accuracy is 33.5 % [28.5–37.4] with location and 29.3 %
    without, against 33.3 %. Top-1 accuracy is 20.6 %, against 68.9 % for
    always answering the majority genus.
  - Species is below uniform chance (4.1 % against 16.7 %).
  - BioDCASE's five domains give the same picture: genus is marginally above
    chance in balanced accuracy (38.4 % against 33.3 %) but below majority;
    species is below chance.
  - Sex cannot be tested: no source here labels sex beyond a single
    recording.
- **f0 alone.** Albert's claim is about f0 itself, not our catalogue. A
  classifier fitted to these recordings' own f0, and scored only on held-out
  groups, is the fairest test of what f0 alone can do.
  - **Nine species**: 22–27 % balanced accuracy when recordings, phones or
    BioDCASE domains are held out, about **twice the 11.1 % chance**. Most
    identifications are still wrong.
  - **New sites**: 13.5 % (**+2.4 points**). This is the setting a field app
    is in.
  - **Genus**: 40–49 % against 33.3 %, a margin of 7–16 points.
  - This agrees with the organisers' own quoted baseline: a full-spectrum CNN
    falls to 0.185 against 0.111 on unseen domains.

**Why f0 transfers so poorly.** Within one species, the medians of different
labs and domains differ by as much as the medians of different species.
*Ae. aegypti* runs from 302 Hz (UC Davis) to 710 Hz (CDC, HumBug), while the
species medians run from 366 to 639 Hz (§6). Unknown temperature, sex mix,
colony, phone and container all move f0 by amounts comparable to the gaps
between species.

**Limits of this verdict.** It does not cover:

- 1000 identified individuals: we have 258 recordings, and 1819 more
  HumBugDB recordings were not downloaded;
- free-flying wild mosquitoes: these are lab colonies, cages and cups;
- an identifier whose catalogue is fitted to such data.

The genus result in particular is dominated by one fixable mismatch. The
catalogue's *Anopheles* centres (388–406 Hz) lie far below the pooled
HumBug + Abuzz medians of every *Anopheles* species (524–639 Hz) and below
every BioDCASE *Anopheles* domain median (453–771 Hz). The one exception is
the single HumBug *An. arabiensis* recording (421 Hz, called correctly 5 of
5). Even with that
mismatch fixed, however, the fitted comparator, which has no such mismatch,
bounds what f0 alone can reach on these data.

## 6. Empirical f0 distributions: `tools/real/results/f0-distributions.json`

The file holds derived statistics only, no audio. It has two sets of rows:

- **`bySpeciesSex`**: HumBug + Abuzz pooled, under canonical species names,
  with the raw dataset labels listed.
- **`bySpeciesSexSite`**: one row per species × sex × site × dataset,
  including the BioDCASE domains.

Each row gives:

- the number of clips and recordings;
- the median, quartiles and 5/95 % quantiles of f0 in Hz;
- on ln f0: the median, the robust SD (1.4826 × MAD), IQR/1.349, the mean and
  the SD;
- the same statistics over per-recording medians, when there are ≥ 2
  recordings;
- the catalogue's female centre at 26 °C and its CV.

The file also records the licences of the contributing sources, the f0
method parameters, the method version and the generating command.
Temperature is unknown for every source.

| species × sex | clips (recordings) | median f0 [IQR], Hz | robust SD of ln f0, clips | recording medians: median, robust SD | catalogue ♀ centre at 26 °C |
|---|---|---|---:|---|---:|
| *Ae. aegypti*, sex not labelled | 351 (21) | 564 [485–593] | 0.095 | 544, 0.101 | 617 |
| *Ae. albopictus* ♀ (HumBug, 1 cage) | 10 (1) | 473 [449–495] | 0.077 | — | 668 |
| *Ae. albopictus* ♂ (same cage) | 11 (1) | 652 [643–671] | 0.039 | — | 668 |
| *Ae. albopictus*, not labelled | 223 (8) | 601 [577–622] | 0.057 | 594, 0.016 | 668 |
| *An. arabiensis* | 381 (14) | 524 [501–602] | 0.108 | 509, 0.072 | 406 (*An. gambiae* s.l.) |
| *An. dirus* | 182 (37) | 567 [500–704] | 0.236 | 578, 0.171 | — (no entry) |
| *An. gambiae* | 524 (50) | 569 [545–595] | 0.064 | 559, 0.075 | 406 |
| *An. minimus* | 383 (50) | 639 [587–781] | 0.184 | 641, 0.124 | — (no entry) |
| *An. stephensi* | 418 (58) | 628 [599–736] | 0.095 | 632, 0.089 | 388 |
| *Cx. pipiens* | 115 (8) | 539 [501–555] | 0.055 | 537, 0.042 | 594 |
| *Cx. quinquefasciatus* | 144 (12) | 366 [341–506] | 0.167 | 354, 0.064 | 453 |
| *Culex* sp. (crowd labels) | 30 (16) | 495 [341–660] | 0.510 | 420, 0.295 | — |

**Per-site medians** (`bySpeciesSexSite`) show the between-site spread
within one species:

- *Ae. aegypti*: UC Davis 302, Auburn 540, CDC 579 (Abuzz) and 710 (HumBug);
  BioDCASE D1/D3/D4/D5 568/538/528/580 Hz.
- *Ae. albopictus*: CDC 598 (Abuzz) and 645 (HumBug); BioDCASE D1/D2/D3/D5
  640/608/513/805 Hz.
- *An. gambiae*: CDC 569, phone-comparison lab 560; BioDCASE D1 537 and
  D5 771 Hz.
- *Cx. quinquefasciatus*: San Mateo 353, Oxford 495, CDC 619; BioDCASE
  D1/D4/D5 480/365/455 Hz.

**Sex ratio.** The one sexed cage (HumBug *Ae. albopictus*) gives a male/female
median ratio of 652/473 = 1.38, against the catalogue's `MALE_RATIO` of 1.42.
It is a single cage with mixed-sex labels, so this is an indication only.

## 7. Caveats and open issues

- **UC Davis *Ae. aegypti* at 302 Hz.** These are 7 recordings of two
  colonies on one Samsung T209 phone, at 8 kHz. Their f0 is about half that
  of every other *Ae. aegypti* source (528–710 Hz), and the screen found a
  fundamental with harmonics there, not a sub-harmonic.
  - The cause is not established. A stored sample rate of half the true one
    would produce exactly this, but that hypothesis is untested.
  - The recordings are kept and flagged. They are 73 of 2742 clips, and they
    explain the 8.2 % genus accuracy at UC Davis.
- **Lab colonies, cages and cups, not free flight.** The CDC culture
  recordings hold many insects at once. The Abuzz recordings are of insects
  near a phone. Strains are lab strains: *An. arabiensis* Dongola and
  Rufisque; *An. gambiae* Akron, Kisumu and RSP.
- **Temperature unknown** for every source. f0 rises about 1.5 %/°C, and the
  identifier marginalises over N(26, 3.5²) °C.
- **Sex unknown** for almost everything: Abuzz and BioDCASE carry no sex
  labels. A share of males, at about 1.4× the female f0, would raise the
  medians. This is one possible reason for the high lab *Anopheles* and
  BioDCASE D5 values.
- **8 kHz phone audio vs the 44.1 kHz app.**
  - 123 of 300 Abuzz recordings, the CDC HumBug copies and most BioDCASE
    clips are 8 kHz phone captures, with a Nyquist frequency of 4 kHz and
    phone AGC and noise suppression.
  - The app analyses 44.1 kHz microphone audio.
  - The f0 step is tested at both rates (§3.7), but these devices are not the
    app's microphone path.
- **Label noise.**
  - HumBugDB labels belong to the culture, not the clip, and its sex labels
    in a mixed cage are cage annotations.
  - The crowd-labelled *Culex* set is genus-only, and its spread (robust SD
    0.51) suggests mixed or mislabelled seconds.
  - The Abuzz species come from folder names.
- **Possible overlap between BioDCASE and HumBug/Abuzz.** BioDCASE sources
  are not identified, which is why it is scored separately and never pooled.
- **BioDCASE subset.** 6918 of 271,380 clips: ≤ 500 per species × domain,
  seeded. Its group is the whole domain, so there are 5 groups, and its
  intervals and fitted results rest on 5 folds.
- **Selection.** Only clips with a confident f0 are scored: 74.3 % of the
  nine-species clips and 80.6 % of the BioDCASE subset. This favours the
  identifier.
- **Location priors for colonies outside the native range.** Lab colonies
  are scored with their lab's location, but the native-range prior assumes
  wild mosquitoes.
- **Confounding.** In the HumBug + Abuzz set, three *Anopheles* species
  (*An. dirus*, *An. minimus*, *An. stephensi*) occur at one site only (the
  phone-comparison lab), as do *Cx. pipiens* (San Mateo) and *Ae. albopictus*
  (CDC). That is why leave-one-site-out species results can only score 1400
  clips.
- **Open issues.**
  - (a) HumBugDB audio (4.06 GB; listing verified) was not downloaded in this
    session. `fetch-zenodo.sh humbugdb` fetches it, and the default benchmark
    run then includes it.
  - (b) Two non-target Abuzz archives were downloaded but are unused.
  - (c) The UC Davis anomaly above.
  - (d) The catalogue's *Anopheles* centres disagree with nearly all
    *Anopheles* f0 measured here. This is for the identifier's owners to review; nothing in
    the app was changed.
  - (e) Zenodo was unreliable throughout (§2.1). `fetch-zenodo.sh` resumes
    and verifies.

## 8. Reproduce

```sh
DEST=/home/user/mosquito-real-data
tools/real/fetch.sh "$DEST"                           # MozzBNN, MFCC_features, classification-platform (GitHub, pinned)
MAX_GB=0 tools/real/fetch-zenodo.sh "$DEST" humbugdb  # HumBugDB metadata @5065675 only (budget 0 skips the 4.06 GB audio)
tools/real/fetch-zenodo.sh "$DEST" biodcase abuzz     # resumable, MD5-verified, SHA256SUMS written; manifests built
node tools/real/benchmark.js --jobs 2 --max-per-stratum 500 --cap-datasets biodcase \
  --json tools/real/results/benchmark-summary.json \
  --distributions tools/real/results/f0-distributions.json      # §9; add --cache <dir> to keep f0 between runs
node --test tests/benchmark-*.test.js
```

- The f0 cache lives outside the repository (`--cache`, default
  `$TMPDIR/mn-benchmark-cache`) and is keyed by the f0 method version.
- With the HumBugDB audio present, the default run adds the `humbugdb`
  dataset. To reproduce this document's numbers exactly, pass
  `--datasets humbugdb-github,humbug-platform,humbug-culex,biodcase,abuzz`.

SHA-256 of the files used:

```
bf50fc2de9a56603fb6840f2e993f3a914e91fed2574a534b93b068117e0d513  abuzz/Aedes aegypti.rar            (MD5 f0d5a12aa87111f7aad8267d856f80c2, 38,217,065 B)
cbe01aa0a695767e415f636fadbe3b36484464dc3901d8a02c5ad0348c7b3e1d  abuzz/Aedes albopictus.rar         (MD5 49939d76eb5d69fcf4d460cb23d5d830, 30,090,736 B)
50d2be5a3baf5412b7eaf40446deace364806825a0d738a0bfe1584111620912  abuzz/Anopheles arabiensis.rar     (MD5 07f945f3678898f3b2e44415aa9f7b04, 63,891,886 B)
bae0370044e925a51b5de383ccd9cfdf5f7d78cd0200d946cd7029e08ebaacb1  abuzz/Anopheles dirus.rar          (MD5 1cf10bf9de8e98987d146b267a7913ea, 49,678,035 B)
8611babd1577b7bcef1291de1918bbc549e3d3a793d71f9702176f931be0f6a0  abuzz/Anopheles gambiae.rar        (MD5 1cbb81a92667cc4f26f277d9e44231e0, 100,769,456 B)
079460396a0ad5994e6661ce12a2f6b97f39c4edf5d134034c633188d7c0cf2f  abuzz/Anopheles minimus.rar        (MD5 f8c7813236bb67a4d18af310ff961c19, 86,385,069 B)
96cd2b7a700eecee7624985a373cbd3db1683789981c0ff3774aec4254ac1bb1  abuzz/Anopheles stephensi.rar      (MD5 173e2d49ac9926155b12b21831a33676, 81,737,548 B)
47257b1bf5df72a91f53e2b95ec56def82ea47ea9f506bec2f6c58b56b0a6fd1  abuzz/Culex pipiens.rar            (MD5 dc16032da24b3ca031e00ec025cd0a97, 25,933,985 B)
eabdf32a65dae9231b4f810a552e86051bdb8023fdbd75e8173986f8d8cfd152  abuzz/Culex quinquefasciatus.rar   (MD5 c4f64a5da25b802b2641bd0010d8e420, 27,849,486 B)
bbd59aaee09d688013c462214477befd61c65072a7d2195babd704a0b42571e9  biodcase/Development_data.zip      (MD5 dbf35b9066e82cdee5461fca138f4986, 3,799,065,219 B)
39ca4a9d24f245ec2e04c595ad955531128753cda0b442245dc3de3a00c1e879  mozzbnn/Code/lib/VAD-Humbug/input/CDC_Ae-aegypti.wav
216fe8520a2e44c7df74ad34dea7780592d68c762e119871d69ce8d53bd23dff  mozzbnn/Code/lib/VAD-Humbug/input/CDC_Ae-albopictus.wav
e44d5573a20d73ce79fa531575cce3152c4df963dce57c2f0b411aa2fed1dd8e  mozzbnn/Code/lib/VAD-Humbug/input/CDC_Cx-quinquefasciatus.wav
2447b6a6361d13a290c2b0150a14ef8fc08cc420ce97484aacf2b6b0eb3a80a8  mozzbnn/Code/data/R4_cleaned recording_17-10-17.wav
d5cb9ca42f849704d9922b78e75f3463138361ebc7b779d08958afa8eee45e54  mozzbnn/SQLqueries/fine_path_species_label.csv
fd5a6e7df3ddd125d0ef4b941ab27090eec5414bf11ffcdadb74f0b9518b1aa9  humbugdb/meta/data/metadata/neurips_2021_zenodo_0_0_1.csv
19738bc900f280ba341c22a74e41c818234026df0b6a3faeb3492e5a540c8dc4  classification-platform/lib/storage/anoph_arabien.wav
6bfb0fe9f9df181ce420382b6ea89dcc1f33b424f52ea86e805c4a8019b1da60  MFCC_features/mfcc_weak - Culex/inputs/label.csv
4ce4616736b2d1f09e486e250e68f4d7d17612769fa4b60a8a9d8e4f0ff36f56  MFCC_features/mfcc_weak - Culex/inputs/audio/*.wav (concatenated, name order)
```

## 9. Full benchmark output

This is the verbatim output of the benchmark command in §8, with headings
demoted one level.


f0 method version a54b04943b; tonal-frame thresholds: {"FRAME_S":0.18575963718820862,"HOP_FRAC":0.5,"PAD":2,"F_LO":250,"F_HI":1100,"NB_HZ":150,"H1_DB":12,"HARM_DB":10,"SUB_RATIO":0.3,"LINE_DB":10,"AGREE":0.03,"MAX_REFINE":16,"MIN_FRAMES":2,"MIN_CLIP_S":0.05,"STATIONARY_CV":0.0025,"STATIONARY_MIN":8,"REFINE_MAX_HZ":4000}

- humbugdb: no audio directory /home/user/mosquito-real-data/humbugdb/audio (Zenodo 4904800 not downloaded)
- humbugdb-github (MozzBNN copies of 4 HumBugDB recordings): 165 segments
- classification-platform: An. arabiensis, 7 pieces of ≤ 5 s
- humbug-culex: 94 crowd-labelled episodes in 36 recordings (genus only)
- biodcase: 271380 labelled clips
- abuzz: 3517 windows of 5 s from 300 recordings (4.89 h)
- --max-per-stratum 500 (biodcase): 10701 of 275163 clips kept (seeded random subset per dataset × species × sex × site)

### HumBugDB metadata: what its audio would give for the nine species (no audio used)

| species | clips | minutes | recordings | ♀ / ♂ labelled clips | sites (location type) | devices |
|---|---:|---:|---:|---|---|---|
| Anopheles arabiensis | 1985 | 315.6 | 934 | 820 / 11 | CDC insect cultures, Atlanta (culture); Ifakara (cup); Ifakara (field) | Alcatel 4009X; tascam; itel A16 |
| Anopheles gambiae | 832 | 51.9 | 401 | 784 / 6 | CDC insect cultures, Atlanta (culture); Ifakara (cup); USAMRU-K (culture); LSTMH Culture cages, London (culture) | Alcatel 4009X; tascam; Alcatel 4015X; olympus |
| Culex quinquefasciatus | 678 | 124.6 | 40 | 0 / 0 | CDC insect cultures, Atlanta (culture); Oxford Zoology (culture); Oxford Zoology (cup) | Alcatel 4009X; Alcatel; Telinga |
| Culex pipiens | 545 | 136.0 | 336 | 528 / 17 | Ifakara (cup) | tascam |
| Anopheles dirus | 129 | 15.2 | 48 | 110 / 0 | CDC insect cultures, Atlanta (culture); field site near Pu Teuy Village (cup) | Alcatel 4009X; olympus |
| Aedes aegypti | 123 | 22.2 | 50 | 89 / 0 | CDC insect cultures, Atlanta (culture); Ifakara (cup) | Alcatel 4009X; tascam |
| Aedes albopictus | 79 | 0.7 | 1 | 19 / 11 | CDC insect cultures, Atlanta (culture) | Alcatel 4009X |
| Anopheles stephensi | 45 | 1.2 | 2 | 3 / 2 | CDC insect cultures, Atlanta (culture); LSTMH Culture cages, London (culture) | Alcatel 4009X; olympus |
| Anopheles minimus | 20 | 1.0 | 7 | 8 / 0 | CDC insect cultures, Atlanta (culture); field site near Pu Teuy Village (cup) | Alcatel 4009X; olympus |

4436 clips of 9 of the nine species at 6 sites; 7 species occur at more than one site, so a leave-one-site-out species test can only score those.

### All acoustic labelled clips (microphone/phone; BioDCASE separately)

3783 labelled clips; f0 measured on 2772 (73.3 %) in 274 recordings at 8 site(s): CDC insect cultures, Atlanta; Oxford Zoology; unknown (HumBug); HumBug Culex culture (MFCC_features); Auburn University; UC Davis; Abuzz phone-comparison lab (unnamed); San Mateo County MVCD.
Clips without f0: too few confident frames 575, no tonal frame 434, stationary line 2.

#### Catalogue identifier (SpeciesModel.posterior, unfitted), clip level

| task | location | n clips | recordings | sites | K | top-1 accuracy [95 % CI: recordings; sites] | balanced acc. [CI: recordings] | chance: uniform 1/K | prior-matched | majority |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| genus | site location | 2772 | 274 | 8 | 3 | **20.4** [12.3–29.4; 4.2–36.2] | 33.0 [28.0–36.7] | 33.3 | 52.1 | 68.1 |
| genus | no location | 2772 | 274 | 8 | 3 | **19.6** [11.4–28.7; 2.8–36.0] | 29.2 [24.8–32.1] | 33.3 | 52.1 | 68.1 |
| catalogue species | site location | 2177 | 171 | 7 | 6 | **4.1** [1.9–7.4; 0.4–11.2] | 8.1 [4.6–12.2] | 16.7 | 25.5 | 41.6 |
| catalogue species | no location | 2177 | 171 | 7 | 6 | **3.3** [1.5–6.0; 0.6–5.3] | 4.9 [2.4–7.8] | 16.7 | 25.5 | 41.6 |
| sex (maleP > 0.5) | site location | 21 | 1 | 1 | 2 | **47.6** [n/a (1 group); n/a (1 group)] | 50.0 [n/a (1 group)] | 50.0 | 50.1 | 52.4 |
| sex (maleP > 0.5) | no location | 21 | 1 | 1 | 2 | **47.6** [n/a (1 group); n/a (1 group)] | 50.0 [n/a (1 group)] | 50.0 | 50.1 | 52.4 |

#### Catalogue identifier, recording level (median clip f0 per recording; one individual per cup recording)

| task | location | n recordings | sites | K | top-1 accuracy [95 % CI: sites] | balanced acc. | chance: uniform | prior-matched | majority |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| genus | site location | 276 | 8 | 3 | 9.8 [1.5–36.8] | 25.4 | 33.3 | 60.3 | 75.7 |
| genus | no location | 276 | 8 | 3 | 10.5 [2.3–37.3] | 27.2 | 33.3 | 60.3 | 75.7 |
| catalogue species | site location | 173 | 7 | 6 | 3.5 [1.4–11.1] | 8.0 | 16.7 | 27.4 | 37.0 |
| catalogue species | no location | 173 | 7 | 6 | 2.9 [1.3–8.3] | 5.2 | 16.7 | 27.4 | 37.0 |
| sex (maleP > 0.5) | site location | 2 | 1 | 2 | 50.0 [n/a (1 group)] | 50.0 | 50.0 | 50.0 | 50.0 |
| sex (maleP > 0.5) | no location | 2 | 1 | 2 | 50.0 [n/a (1 group)] | 50.0 | 50.0 | 50.0 | 50.0 |

Confusion, genus (site location), clips:

| true \ predicted | Aedes | Anopheles | Culex | Culiseta | Toxorhynchites |
|---|---:|---:|---:|---:|---:|
| Aedes | 489 | 10 | 29 | 10 | 57 |
| Anopheles | 1766 | 34 | 69 | 15 | 4 |
| Culex | 118 | 32 | 43 | 82 | 14 |

Confusion, catalogue species (site location), clips:

| true \ predicted | aedes_aegypti | aedes_albopictus | aedes_japonicus | aedes_vexans | anopheles | anopheles_stephensi | culex | culex_pipiens | culiseta_annulata | mansonia_uniformis | ochlerotatus_caspius | toxorhynchites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aedes_aegypti | 17 | 25 | 0 | 56 | 0 | 1 | 10 | 170 | 16 | 0 | 0 | 56 |
| aedes_albopictus | 77 | 36 | 0 | 14 | 0 | 0 | 16 | 99 | 1 | 0 | 0 | 1 |
| anopheles | 128 | 44 | 3 | 320 | 4 | 2 | 47 | 316 | 9 | 17 | 13 | 2 |
| anopheles_stephensi | 161 | 43 | 88 | 13 | 4 | 0 | 3 | 52 | 5 | 32 | 16 | 1 |
| culex | 4 | 2 | 0 | 20 | 0 | 15 | 0 | 21 | 70 | 0 | 0 | 12 |
| culex_pipiens | 0 | 0 | 0 | 66 | 2 | 5 | 0 | 33 | 8 | 0 | 0 | 1 |

Confusion, sex (maleP > 0.5) (site location), clips:

| true \ predicted | female |
|---|---:|
| female | 10 |
| male | 11 |

Reportable by the app (f0 in 262–900 Hz and zMin ≤ 3.5): 98.7 % of clips; genus accuracy among them (no location) 19.8 %. A species would be NAMED (posterior ≥ 0.6) for 4.9 % of clips.

| site | clips | recordings | genus acc. (location) | genus acc. (none) | genera present | catalogue-species acc. (none) | f0 median [IQR] Hz |
|---|---:|---:|---:|---:|---|---:|---|
| CDC insect cultures, Atlanta | 1289 | 47 | 33.8 | 34.5 | Aedes, Culex, Anopheles | 4.2 | 575 [537–605] |
| Oxford Zoology | 38 | 1 | 34.2 | 2.6 | Culex | 5.3 | 495 [402–598] |
| unknown (HumBug) | 5 | 1 | 100.0 | 100.0 | Anopheles | 80.0 | 421 [419–427] |
| HumBug Culex culture (MFCC_features) | 30 | 16 | 0.0 | 0.0 | Culex | — | 495 [341–660] |
| Auburn University | 58 | 5 | 86.2 | 91.4 | Aedes | 1.7 | 540 [510–557] |
| UC Davis | 73 | 7 | 8.2 | 8.2 | Aedes | 0.0 | 302 [299–357] |
| Abuzz phone-comparison lab (unnamed) | 1065 | 179 | 2.4 | 2.4 | Anopheles | 0.0 | 621 [571–735] |
| San Mateo County MVCD | 214 | 18 | 14.0 | 2.8 | Culex | 5.1 | 477 [351–545] |

#### Fitted f0-only comparator (one log-normal per class, equal priors), leave-one-group-out

| task | held-out group | groups | n | K | accuracy | balanced acc. | n with class seen in training | balanced acc. (seen) | chance: uniform | prior-matched (train folds) | majority (train folds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| genus | recording | 274 | 2772 | 3 | 59.3 | **44.0** | 2772 | 44.0 | 33.3 | 51.6 | 68.1 |
| genus | site | 8 | 2772 | 3 | 49.5 | **38.7** | 2772 | 38.7 | 33.3 | 42.8 | 68.1 |
| genus | device | 13 | 2772 | 3 | 60.1 | **48.7** | 2772 | 48.7 | 33.3 | 51.1 | 68.1 |
| species (dataset label) | recording | 258 | 2742 | 9 | 24.8 | **23.7** | 2742 | 23.7 | 11.1 | 12.3 | 19.1 |
| species (dataset label) | site | 7 | 2742 | 9 | 17.5 | **13.5** | 1400 | 30.3 | 11.1 | 3.1 | 3.0 |
| species (dataset label) | device | 12 | 2742 | 9 | 25.5 | **26.5** | 2742 | 26.5 | 11.1 | 11.9 | 13.8 |

### Albert's challenge: the nine BioDCASE vector species (Aedes, Anopheles, Culex), HumBug + Abuzz recordings

3689 labelled clips; f0 measured on 2742 (74.3 %) in 258 recordings at 7 site(s): CDC insect cultures, Atlanta; Oxford Zoology; unknown (HumBug); Auburn University; UC Davis; Abuzz phone-comparison lab (unnamed); San Mateo County MVCD.
Clips without f0: too few confident frames 533, no tonal frame 412, stationary line 2.

#### Catalogue identifier (SpeciesModel.posterior, unfitted), clip level

| task | location | n clips | recordings | sites | K | top-1 accuracy [95 % CI: recordings; sites] | balanced acc. [CI: recordings] | chance: uniform 1/K | prior-matched | majority |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| genus | site location | 2742 | 258 | 7 | 3 | **20.6** [12.6–29.3; 4.4–38.6] | 33.5 [28.5–37.4] | 33.3 | 53.0 | 68.9 |
| genus | no location | 2742 | 258 | 7 | 3 | **19.8** [11.5–28.4; 2.8–36.3] | 29.3 [24.7–32.1] | 33.3 | 53.0 | 68.9 |
| catalogue species | site location | 2177 | 171 | 7 | 6 | **4.1** [1.9–7.4; 0.4–11.2] | 8.1 [4.6–12.2] | 16.7 | 25.5 | 41.6 |
| catalogue species | no location | 2177 | 171 | 7 | 6 | **3.3** [1.5–6.0; 0.6–5.3] | 4.9 [2.4–7.8] | 16.7 | 25.5 | 41.6 |
| sex (maleP > 0.5) | site location | 21 | 1 | 1 | 2 | **47.6** [n/a (1 group); n/a (1 group)] | 50.0 [n/a (1 group)] | 50.0 | 50.1 | 52.4 |
| sex (maleP > 0.5) | no location | 21 | 1 | 1 | 2 | **47.6** [n/a (1 group); n/a (1 group)] | 50.0 [n/a (1 group)] | 50.0 | 50.1 | 52.4 |

#### Catalogue identifier, recording level (median clip f0 per recording; one individual per cup recording)

| task | location | n recordings | sites | K | top-1 accuracy [95 % CI: sites] | balanced acc. | chance: uniform | prior-matched | majority |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| genus | site location | 260 | 7 | 3 | 10.4 [1.6–42.0] | 25.4 | 33.3 | 66.6 | 80.4 |
| genus | no location | 260 | 7 | 3 | 11.2 [2.4–43.0] | 28.7 | 33.3 | 66.6 | 80.4 |
| catalogue species | site location | 173 | 7 | 6 | 3.5 [1.4–11.1] | 8.0 | 16.7 | 27.4 | 37.0 |
| catalogue species | no location | 173 | 7 | 6 | 2.9 [1.3–8.3] | 5.2 | 16.7 | 27.4 | 37.0 |
| sex (maleP > 0.5) | site location | 2 | 1 | 2 | 50.0 [n/a (1 group)] | 50.0 | 50.0 | 50.0 | 50.0 |
| sex (maleP > 0.5) | no location | 2 | 1 | 2 | 50.0 [n/a (1 group)] | 50.0 | 50.0 | 50.0 | 50.0 |

Confusion, genus (site location), clips:

| true \ predicted | Aedes | Anopheles | Culex | Culiseta | Toxorhynchites |
|---|---:|---:|---:|---:|---:|
| Aedes | 489 | 10 | 29 | 10 | 57 |
| Anopheles | 1766 | 34 | 69 | 15 | 4 |
| Culex | 102 | 32 | 43 | 69 | 13 |

Confusion, catalogue species (site location), clips:

| true \ predicted | aedes_aegypti | aedes_albopictus | aedes_japonicus | aedes_vexans | anopheles | anopheles_stephensi | culex | culex_pipiens | culiseta_annulata | mansonia_uniformis | ochlerotatus_caspius | toxorhynchites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aedes_aegypti | 17 | 25 | 0 | 56 | 0 | 1 | 10 | 170 | 16 | 0 | 0 | 56 |
| aedes_albopictus | 77 | 36 | 0 | 14 | 0 | 0 | 16 | 99 | 1 | 0 | 0 | 1 |
| anopheles | 128 | 44 | 3 | 320 | 4 | 2 | 47 | 316 | 9 | 17 | 13 | 2 |
| anopheles_stephensi | 161 | 43 | 88 | 13 | 4 | 0 | 3 | 52 | 5 | 32 | 16 | 1 |
| culex | 4 | 2 | 0 | 20 | 0 | 15 | 0 | 21 | 70 | 0 | 0 | 12 |
| culex_pipiens | 0 | 0 | 0 | 66 | 2 | 5 | 0 | 33 | 8 | 0 | 0 | 1 |

Confusion, sex (maleP > 0.5) (site location), clips:

| true \ predicted | female |
|---|---:|
| female | 10 |
| male | 11 |

Reportable by the app (f0 in 262–900 Hz and zMin ≤ 3.5): 98.8 % of clips; genus accuracy among them (no location) 20.0 %. A species would be NAMED (posterior ≥ 0.6) for 4.6 % of clips.

| site | clips | recordings | genus acc. (location) | genus acc. (none) | genera present | catalogue-species acc. (none) | f0 median [IQR] Hz |
|---|---:|---:|---:|---:|---|---:|---|
| CDC insect cultures, Atlanta | 1289 | 47 | 33.8 | 34.5 | Aedes, Culex, Anopheles | 4.2 | 575 [537–605] |
| Oxford Zoology | 38 | 1 | 34.2 | 2.6 | Culex | 5.3 | 495 [402–598] |
| unknown (HumBug) | 5 | 1 | 100.0 | 100.0 | Anopheles | 80.0 | 421 [419–427] |
| Auburn University | 58 | 5 | 86.2 | 91.4 | Aedes | 1.7 | 540 [510–557] |
| UC Davis | 73 | 7 | 8.2 | 8.2 | Aedes | 0.0 | 302 [299–357] |
| Abuzz phone-comparison lab (unnamed) | 1065 | 179 | 2.4 | 2.4 | Anopheles | 0.0 | 621 [571–735] |
| San Mateo County MVCD | 214 | 18 | 14.0 | 2.8 | Culex | 5.1 | 477 [351–545] |

#### Fitted f0-only comparator (one log-normal per class, equal priors), leave-one-group-out

| task | held-out group | groups | n | K | accuracy | balanced acc. | n with class seen in training | balanced acc. (seen) | chance: uniform | prior-matched (train folds) | majority (train folds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| genus | recording | 258 | 2742 | 3 | 59.4 | **44.1** | 2742 | 44.1 | 33.3 | 52.5 | 68.9 |
| genus | site | 7 | 2742 | 3 | 49.7 | **40.3** | 2742 | 40.3 | 33.3 | 43.9 | 68.9 |
| genus | device | 12 | 2742 | 3 | 60.0 | **49.3** | 2742 | 49.3 | 33.3 | 52.1 | 68.9 |
| species (dataset label) | recording | 258 | 2742 | 9 | 24.8 | **23.7** | 2742 | 23.7 | 11.1 | 12.3 | 19.1 |
| species (dataset label) | site | 7 | 2742 | 9 | 17.5 | **13.5** | 1400 | 30.3 | 11.1 | 3.1 | 3.0 |
| species (dataset label) | device | 12 | 2742 | 9 | 25.5 | **26.5** | 2742 | 26.5 | 11.1 | 11.9 | 13.8 |

### Abuzz (Mukundarajan et al. 2017): every species, lab colonies, phones

3517 labelled clips; f0 measured on 2606 (74.1 %) in 253 recordings at 5 site(s): Auburn University; CDC insect cultures, Atlanta; UC Davis; Abuzz phone-comparison lab (unnamed); San Mateo County MVCD.
Clips without f0: too few confident frames 501, no tonal frame 408, stationary line 2.

#### Catalogue identifier (SpeciesModel.posterior, unfitted), clip level

| task | location | n clips | recordings | sites | K | top-1 accuracy [95 % CI: recordings; sites] | balanced acc. [CI: recordings] | chance: uniform 1/K | prior-matched | majority |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| genus | site location | 2606 | 253 | 5 | 3 | **18.3** [10.5–27.7; 3.8–34.9] | 32.5 [27.3–36.7] | 33.3 | 56.7 | 72.3 |
| genus | no location | 2606 | 253 | 5 | 3 | **17.8** [9.9–27.1; 2.7–35.2] | 29.1 [24.1–32.2] | 33.3 | 56.7 | 72.3 |
| catalogue species | site location | 2041 | 166 | 5 | 6 | **2.7** [1.4–4.5; 0.1–11.0] | 6.3 [3.8–8.6] | 16.7 | 27.5 | 44.1 |
| catalogue species | no location | 2041 | 166 | 5 | 6 | **1.9** [1.0–2.9; 0.1–3.9] | 3.3 [1.9–4.6] | 16.7 | 27.5 | 44.1 |

#### Catalogue identifier, recording level (median clip f0 per recording; one individual per cup recording)

| task | location | n recordings | sites | K | top-1 accuracy [95 % CI: sites] | balanced acc. | chance: uniform | prior-matched | majority |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| genus | site location | 253 | 5 | 3 | 9.1 [1.3–38.1] | 25.2 | 33.3 | 69.2 | 82.2 |
| genus | no location | 253 | 5 | 3 | 9.9 [2.3–41.6] | 28.9 | 33.3 | 69.2 | 82.2 |
| catalogue species | site location | 166 | 5 | 6 | 1.8 [0.0–7.5] | 4.4 | 16.7 | 28.8 | 38.0 |
| catalogue species | no location | 166 | 5 | 6 | 1.2 [0.0–3.8] | 1.9 | 16.7 | 28.8 | 38.0 |

Confusion, genus (site location), clips:

| true \ predicted | Aedes | Anopheles | Culex | Culiseta | Toxorhynchites |
|---|---:|---:|---:|---:|---:|
| Aedes | 417 | 10 | 15 | 10 | 57 |
| Anopheles | 1766 | 29 | 69 | 15 | 4 |
| Culex | 87 | 32 | 30 | 52 | 13 |

Confusion, catalogue species (site location), clips:

| true \ predicted | aedes_aegypti | aedes_albopictus | aedes_japonicus | aedes_vexans | anopheles | anopheles_stephensi | culex | culex_pipiens | culiseta_annulata | mansonia_uniformis | ochlerotatus_caspius | toxorhynchites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aedes_aegypti | 15 | 2 | 0 | 55 | 0 | 1 | 9 | 170 | 16 | 0 | 0 | 56 |
| aedes_albopictus | 65 | 8 | 0 | 10 | 0 | 0 | 3 | 97 | 1 | 0 | 0 | 1 |
| anopheles | 128 | 44 | 3 | 320 | 0 | 2 | 46 | 316 | 9 | 17 | 13 | 2 |
| anopheles_stephensi | 161 | 43 | 88 | 13 | 4 | 0 | 3 | 52 | 5 | 32 | 16 | 1 |
| culex | 0 | 0 | 0 | 14 | 0 | 15 | 0 | 5 | 53 | 0 | 0 | 12 |
| culex_pipiens | 0 | 0 | 0 | 66 | 2 | 5 | 0 | 33 | 8 | 0 | 0 | 1 |

Reportable by the app (f0 in 262–900 Hz and zMin ≤ 3.5): 98.7 % of clips; genus accuracy among them (no location) 18.0 %. A species would be NAMED (posterior ≥ 0.6) for 4.6 % of clips.

| site | clips | recordings | genus acc. (location) | genus acc. (none) | genera present | catalogue-species acc. (none) | f0 median [IQR] Hz |
|---|---:|---:|---:|---:|---|---:|---|
| Auburn University | 58 | 5 | 86.2 | 91.4 | Aedes | 1.7 | 540 [510–557] |
| CDC insect cultures, Atlanta | 1196 | 44 | 30.4 | 31.1 | Aedes, Anopheles | 2.3 | 573 [537–600] |
| UC Davis | 73 | 7 | 8.2 | 8.2 | Aedes | 0.0 | 302 [299–357] |
| Abuzz phone-comparison lab (unnamed) | 1065 | 179 | 2.4 | 2.4 | Anopheles | 0.0 | 621 [571–735] |
| San Mateo County MVCD | 214 | 18 | 14.0 | 2.8 | Culex | 5.1 | 477 [351–545] |

#### Fitted f0-only comparator (one log-normal per class, equal priors), leave-one-group-out

| task | held-out group | groups | n | K | accuracy | balanced acc. | n with class seen in training | balanced acc. (seen) | chance: uniform | prior-matched (train folds) | majority (train folds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| genus | recording | 253 | 2606 | 3 | 62.8 | **45.2** | 2606 | 45.2 | 33.3 | 56.2 | 72.3 |
| genus | site | 5 | 2606 | 3 | 47.8 | **23.4** | 2392 | 35.1 | 33.3 | 47.6 | 72.3 |
| genus | device | 9 | 2606 | 3 | 63.2 | **49.4** | 2606 | 49.4 | 33.3 | 56.2 | 72.3 |
| species (dataset label) | recording | 253 | 2606 | 9 | 21.6 | **26.3** | 2606 | 26.3 | 11.1 | 12.8 | 20.1 |
| species (dataset label) | site | 5 | 2606 | 9 | 15.7 | **8.7** | 848 | 39.0 | 11.1 | 3.1 | 3.1 |
| species (dataset label) | device | 9 | 2606 | 9 | 23.0 | **30.2** | 2606 | 30.2 | 11.1 | 12.5 | 14.5 |

### BioDCASE 2026 Task 5 development set (9 species, 5 domains)

6918 labelled clips; f0 measured on 5577 (80.6 %) in 5 recordings at 5 site(s): D1; D3; D4; D5; D2.
Clips without f0: too few confident frames 864, no tonal frame 464, stationary line 12, too short 1.

#### Catalogue identifier (SpeciesModel.posterior, unfitted), clip level

| task | location | n clips | recordings | sites | K | top-1 accuracy [95 % CI: recordings; sites] | balanced acc. [CI: recordings] | chance: uniform 1/K | prior-matched | majority |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| genus | no location | 5577 | 5 | 5 | 3 | **33.7** [21.2–46.5; 21.2–46.5] | 38.4 [32.1–39.6] | 33.3 | 34.8 | 43.1 |
| catalogue species | no location | 5115 | 5 | 5 | 6 | **12.5** [3.1–16.1; 3.1–16.1] | 11.9 [2.8–16.3] | 16.7 | 19.8 | 30.8 |

#### Catalogue identifier, recording level (median clip f0 per recording; one individual per cup recording)

| task | location | n recordings | sites | K | top-1 accuracy [95 % CI: sites] | balanced acc. | chance: uniform | prior-matched | majority |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| genus | no location | 29 | 5 | 3 | 31.0 [22.0–42.3] | 38.1 | 33.3 | 36.7 | 48.3 |
| catalogue species | no location | 23 | 5 | 6 | 8.7 [0.0–14.3] | 11.1 | 16.7 | 16.8 | 17.4 |

Confusion, genus (no location), clips:

| true \ predicted | Aedes | Anopheles | Culex | Culiseta | Toxorhynchites |
|---|---:|---:|---:|---:|---:|
| Aedes | 1446 | 74 | 57 | 3 | 3 |
| Anopheles | 2009 | 167 | 206 | 14 | 9 |
| Culex | 942 | 311 | 269 | 43 | 24 |

Confusion, catalogue species (no location), clips:

| true \ predicted | aedes_aegypti | aedes_albopictus | aedes_japonicus | aedes_vexans | anopheles | anopheles_stephensi | culex | culex_pipiens | culiseta_annulata | mansonia_uniformis | ochlerotatus_caspius | toxorhynchites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aedes_aegypti | 78 | 85 | 118 | 145 | 34 | 10 | 66 | 58 | 5 | 80 | 91 | 3 |
| aedes_albopictus | 107 | 54 | 371 | 34 | 8 | 2 | 16 | 59 | 0 | 65 | 94 | 0 |
| anopheles | 84 | 37 | 461 | 367 | 55 | 18 | 213 | 83 | 9 | 96 | 144 | 8 |
| anopheles_stephensi | 107 | 29 | 50 | 40 | 10 | 1 | 28 | 50 | 9 | 31 | 13 | 0 |
| culex | 56 | 15 | 18 | 90 | 148 | 48 | 381 | 52 | 45 | 36 | 26 | 24 |
| culex_pipiens | 218 | 221 | 34 | 10 | 13 | 14 | 13 | 68 | 4 | 36 | 19 | 0 |

Reportable by the app (f0 in 262–900 Hz and zMin ≤ 3.5): 96.6 % of clips; genus accuracy among them (no location) 31.9 %. A species would be NAMED (posterior ≥ 0.6) for 1.5 % of clips.

| site | clips | recordings | genus acc. (location) | genus acc. (none) | genera present | catalogue-species acc. (none) | f0 median [IQR] Hz |
|---|---:|---:|---:|---:|---|---:|---|
| D1 | 1599 | 1 | 18.9 | 18.9 | Aedes, Culex, Anopheles | 9.4 | 521 [449–594] |
| D3 | 498 | 1 | 35.3 | 35.3 | Aedes, Culex, Anopheles | 6.3 | 619 [531–736] |
| D4 | 188 | 1 | 15.4 | 15.4 | Aedes, Culex, Anopheles | 1.0 | 596 [475–653] |
| D5 | 2747 | 1 | 37.8 | 37.8 | Aedes, Culex, Anopheles | 17.1 | 609 [493–764] |
| D2 | 545 | 1 | 62.0 | 62.0 | Aedes, Culex, Anopheles | 2.3 | 623 [562–991] |

#### Fitted f0-only comparator (one log-normal per class, equal priors), leave-one-group-out

| task | held-out group | groups | n | K | accuracy | balanced acc. | n with class seen in training | balanced acc. (seen) | chance: uniform | prior-matched (train folds) | majority (train folds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| genus | recording | 5 | 5577 | 3 | 37.5 | **40.2** | 5577 | 40.2 | 33.3 | 33.7 | 43.1 |
| genus | site | 5 | 5577 | 3 | 37.5 | **40.2** | 5577 | 40.2 | 33.3 | 33.7 | 43.1 |
| genus | device | 5 | 5577 | 3 | 37.5 | **40.2** | 5577 | 40.2 | 33.3 | 33.7 | 43.1 |
| species (dataset label) | recording | 5 | 5577 | 9 | 25.3 | **22.5** | 5577 | 22.5 | 11.1 | 10.8 | 9.4 |
| species (dataset label) | site | 5 | 5577 | 9 | 25.3 | **22.5** | 5577 | 22.5 | 11.1 | 10.8 | 9.4 |
| species (dataset label) | device | 5 | 5577 | 9 | 25.3 | **22.5** | 5577 | 22.5 | 11.1 | 10.8 | 9.4 |

### Albert's challenge — margin over chance

| set | task | model | metric | value | best chance baseline | margin (points) | 95 % CI of value (group bootstrap) |
|---|---|---|---|---:|---:|---:|---|
| albert9 | genus | catalogue (site location) | accuracy | 20.6 | 68.9 | -48.2 | recordings 12.6–29.3; sites 4.4–38.6 |
| albert9 | genus | catalogue (site location) | balanced acc. | 33.5 | 33.3 | 0.2 | recordings 28.5–37.4 |
| albert9 | genus | catalogue (no location) | accuracy | 19.8 | 68.9 | -49.1 | recordings 11.5–28.4; sites 2.8–36.3 |
| albert9 | genus | catalogue (no location) | balanced acc. | 29.3 | 33.3 | -4.1 | recordings 24.7–32.1 |
| albert9 | genus | fitted f0, leave-one-recording-out | balanced acc. | 44.1 | 33.3 | 10.8 | — |
| albert9 | genus | fitted f0, leave-one-site-out | balanced acc. | 40.3 | 33.3 | 7.0 | — |
| albert9 | genus | fitted f0, leave-one-device-out | balanced acc. | 49.3 | 33.3 | 16.0 | — |
| albert9 | species | catalogue (site location) | accuracy | 4.1 | 41.6 | -37.4 | recordings 1.9–7.4; sites 0.4–11.2 |
| albert9 | species | catalogue (site location) | balanced acc. | 8.1 | 16.7 | -8.5 | recordings 4.6–12.2 |
| albert9 | species | catalogue (no location) | accuracy | 3.3 | 41.6 | -38.3 | recordings 1.5–6.0; sites 0.6–5.3 |
| albert9 | species | catalogue (no location) | balanced acc. | 4.9 | 16.7 | -11.8 | recordings 2.4–7.8 |
| albert9 | species | fitted f0, leave-one-recording-out | balanced acc. | 23.7 | 11.1 | 12.6 | — |
| albert9 | species | fitted f0, leave-one-site-out | balanced acc. | 13.5 | 11.1 | 2.4 | — |
| albert9 | species | fitted f0, leave-one-device-out | balanced acc. | 26.5 | 11.1 | 15.3 | — |
| albert9 | sex | catalogue (site location) | accuracy | 47.6 | 52.4 | -4.8 | recordings n/a (1 group); sites n/a (1 group) |
| albert9 | sex | catalogue (site location) | balanced acc. | 50.0 | 50.0 | 0.0 | recordings n/a (1 group) |
| albert9 | sex | catalogue (no location) | accuracy | 47.6 | 52.4 | -4.8 | recordings n/a (1 group); sites n/a (1 group) |
| albert9 | sex | catalogue (no location) | balanced acc. | 50.0 | 50.0 | 0.0 | recordings n/a (1 group) |
| biodcase | genus | catalogue (no location) | accuracy | 33.7 | 43.1 | -9.4 | recordings 21.2–46.5; sites 21.2–46.5 |
| biodcase | genus | catalogue (no location) | balanced acc. | 38.4 | 33.3 | 5.1 | recordings 32.1–39.6 |
| biodcase | genus | fitted f0, leave-one-recording-out | balanced acc. | 40.2 | 33.3 | 6.8 | — |
| biodcase | genus | fitted f0, leave-one-site-out | balanced acc. | 40.2 | 33.3 | 6.8 | — |
| biodcase | genus | fitted f0, leave-one-device-out | balanced acc. | 40.2 | 33.3 | 6.8 | — |
| biodcase | species | catalogue (no location) | accuracy | 12.5 | 30.8 | -18.3 | recordings 3.1–16.1; sites 3.1–16.1 |
| biodcase | species | catalogue (no location) | balanced acc. | 11.9 | 16.7 | -4.7 | recordings 2.8–16.3 |
| biodcase | species | fitted f0, leave-one-recording-out | balanced acc. | 22.5 | 11.1 | 11.4 | — |
| biodcase | species | fitted f0, leave-one-site-out | balanced acc. | 22.5 | 11.1 | 11.4 | — |
| biodcase | species | fitted f0, leave-one-device-out | balanced acc. | 22.5 | 11.1 | 11.4 | — |
