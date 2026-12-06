# FarmSense sexed *Anopheles gambiae*: what our identifier does with it

Prof. Eamonn Keogh (UC Riverside; FarmSense) shared optical-sensor recordings
of laboratory *An. gambiae*, one sensor unit per sex, "to test on", and said
they should be sexable at > 95 %. Prof. Jörg Albert (Oldenburg) argues that
species and sex from wingbeat alone are near chance across species. This
document measures what MosquitoNet's **identifier** (`SpeciesModel` in
`js/detector.js`, catalogue in `js/species.js`) does with these clips. Every
number below was produced by `tools/real/farmsense.js` (command at the end).

**Bottom line**

- The clips are clean: a harmonic f0 was found in 480 / 511 female and
  320 / 332 male clips; the two channels agree within 1 % on 96.0 % / 97.5 %
  of them, and the firmware's own `wbf` agrees within 2 % on 96.0 % (female)
  and 80.9 % (male) of clips. Every disagreement was arbitrated in our
  favour (second channel and harmonic support); 18 are firmware octave
  errors (see *f0 against the firmware*).
- Female median **627 Hz** [IQR 604–647], male median **980 Hz** [833–1012].
- **The identifier never names *Anopheles*** for any clip, with or without
  an *An. gambiae*-native location. Females are called *Aedes* (87.3 % with a
  Kenyan or Burkinabè location, 100 % without one), males *Aedes* (100 %).
  The catalogue puts female *An. gambiae* at 406 Hz; 627 Hz is 5.4 σ from it
  and 0.2 σ from female *Ae. aegypti*. No plausible temperature closes the gap
  (it would need 55–62 °C).
- The identifier's **sex call** is right for 100 % of females and 88.1 % of
  males (AUC 0.997), but for the wrong reason: it reads the females as female
  *Aedes* and the males as male *Aedes*.
- **69.1 % of male clips lie above the detector's band** (F_HI = 900 Hz): the
  phone detector could not even track them.
- Within this one species, lab and sensor, a single f0 threshold (≈ 682 Hz)
  sexes the clips at **98.9 %** (leave-one-out; 95 % CI 97.9–99.4 %) and
  **98.4 %** when whole recording sessions are held out — consistent with
  Keogh's > 95 %. This is an upper bound for one species in one lab, not the
  field problem.
- Even with the catalogue centred exactly on this colony (in-sample what-if),
  *An. gambiae* is the top species for only 29.8 % of female clips (median
  posterior 0.235) and the top genus stays *Aedes*: in the 550–700 Hz band
  wingbeat alone does not separate these genera — Albert's point, in our own
  model.

## Data, provenance and terms

**FarmSense / E. Keogh, UC Riverside** (shared for testing; not
redistributable; further data under NDA). The audio is never committed or
copied into this repository; the tool reads it from a local directory
(`$FARMSENSE_DIR`, default `/home/user/mosquito-real-data/farmsense`).
Original archives (SHA-256, as received):

```
f2187e5b9e0d7872e1fb3230583d077a748634224674e3776fd1a8934b9d99db  keogh_female.zip
cbcfb34d8ae894304abea375b6fc3d751a63034eaf1ba87fdbe3f169e200ede9  keogh_male.zip
```

| | Female | Male |
|---|---|---|
| Directory | `2023-08-15_330019_Gambiae_female` | `2023-10-02_330018_Gambie_male` |
| Sensor unit | 330019 | 330018 |
| Clips logged (firmware log clock) | 2023-08-14 16:43 – 2023-08-15 14:18 | 2023-09-30 02:52 – 2023-10-02 09:46 |
| WAV files / empty (0 bytes, skipped) / non-empty | 519 / 8 / 511 | 334 / 2 / 332 |
| Recording folders with clips | 10 | 4 |
| Clip length, ms: median [min–max] | 40.6 [34.8–180.0] | 37.7 [34.8–174.1] |
| Temperature | unknown (SHT20 sensor failure lines in the log: 18) | unknown (5) |

Each clip is one **transit of an insect through an optical sensor** (44.1 kHz,
stereo, 16-bit; Keogh: "pick either channel"). Each unit's `log.txt` holds,
per clip, the firmware's wingbeat estimate (`harmcherry … wbf <Hz>`), three
firmware classifier outputs (semantics not documented to us; not used) and a
fan action. The n-th non-empty clip of folder *k* is the n-th firmware event
after "Creating folder *k*": every non-empty clip (511 / 511, 332 / 332)
matched an event, and the number before the file name equals the logged fan
action for every clip. The empty files have no log event (each was the last
file of its folder). The firmware marked 13.5 % of female and 95.2 % of male
transits "doing nothing (bad signal)"; we found a harmonic f0 in 65 / 69 and
304 / 316 of those.

**Confounds that cannot be removed:** sex is completely confounded with sensor
unit and recording dates; temperature is unknown for both; both are lab
colonies (strain not stated to us).

## What this tests, and what it does not

- It tests the **identifier only**: given a measured f0, what does
  `SpeciesModel.posterior(f0, ctx)` say? It does **not** test the microphone
  detector: the clips are ≈ 40 ms optical transits, while the detector needs a
  track of at least `MIN_TRACK_S` = 1.1 s from a phone microphone, at a far
  lower signal-to-noise ratio. (Keogh's argument that acoustic sensing is
  100–1000× harder than his optical sensor is about exactly that gap; these
  data cannot test it.)
- The wingbeat itself is the same mechanical motion whichever sensor sees it,
  so an optical f0 is a fair input to an f0-based identifier.
- Run settings: all 12 species enabled (the app's default), `tod = null`,
  three locations: Kisumu, western Kenya (−0.10, 34.75), Bobo-Dioulasso,
  Burkina Faso (11.18, −4.30), and none. Both locations have the same native
  set in `getNativeSpecies` (*An. gambiae*, *Ae. aegypti*, *Ae. albopictus*,
  *Cx. quinquefasciatus*, *Ma. uniformis*, *Cx. pipiens*, *Tx. brevipalpis*),
  so their results are identical.

## Method

**f0 per clip and channel** (`estimateF0` in `tools/real/farmsense.js`):

1. DC removed, Hann window over the whole transit, zero-padded to 2¹⁶ points
   (0.67 Hz grid); spectrum in dB above a local floor (median within
   ±250 Hz), clipped at 0.
2. Subharmonic summation (Hermes 1988), S(f) = Σₕ 0.84^(h−1) L(h·f),
   h ≤ 15, h·f ≤ 8 kHz; coarse maximum over 250–1600 Hz (wide enough for
   either sex of any catalogued species).
3. Explicit octave guards: halve f if the odd multiples of f/2 carry real
   energy; double f if all odd harmonics of f are empty while its even ones
   are strong (then the true period is 1/2f). On these clips the guards never
   fired; the tests show they correct a forced octave error in both
   directions.
4. Sub-bin refinement: each harmonic's peak (±3 % search, parabolic
   interpolation in dB, ≥ 10 dB above the floor) enters a weighted
   least-squares fit of f_h ≈ h·f0 (weight h² × dB above threshold); peaks
   farther than 2.5 % of f0 from h·f0 are dropped one at a time. A clip has
   an f0 only if ≥ 2 consistent harmonics remain, the lowest being H1–H3.

The fundamental itself is often split or shifted on real transits — it was
kept in the fit for 69.2 % of female and 84.4 % of male clips; otherwise f0
rests on H2 and above (median harmonics in fit: 5 female, 4 male). On
synthetic transits (`tests/farmsense-f0.test.js`: weak, missing and split
fundamentals, even-dominant "octave trap" spectra, a lone line at f0/2, a
genuinely higher-pitched source, noise only) the estimator passes with
tolerances of 0.1 % on clean clips, 0.5 % on the hard cases and 1 % on short,
noisy ones, and returns nothing on noise. **Channel 0 is primary**;
channel 1 is used as an independent check.

**Firmware comparison**: relation of our f0 to `wbf` (≤ 2 % agree, 2–5 %
close, ×2, ×½, ×3, ×⅓, ×1.5, ×⅔ within 4 %, other). Disagreements are
arbitrated by *harmonic support*: which of H1…H8 of a candidate have a clear
peak within ±1.5 % in the channel-0 spectrum, and whether channel 1
independently agrees with us.

**Identifier**: the real `SpeciesModel` loaded as the page runs it
(`tools/lib/load-engine.js`); top-1 species and genus, `maleP`, `zMin`; the
display rule of `MosquitoClassifier._detection` (species named only if its
posterior ≥ 0.6, else "*Genus* sp."); "reportable" = f0 inside
F_LO..F_HI (262–900 Hz) and `zMin` ≤ 3.5, the two gates a real detection must
pass. AUC of `maleP` with males positive (Mann–Whitney; 2,000-sample seeded
bootstrap CI).

**Within-species sexing**: threshold on f0 (male if above), chosen on the
training clips to maximise balanced accuracy; leave-one-out and
leave-one-recording-folder-out (14 folders) cross-validation; Wilson 95 % CI
on the held-out count.

## Results

### f0

| | Female | Male |
|---|---|---|
| f0 found, channel 0 | 480 (93.9 %) | 320 (96.4 %) |
| f0 ch0, Hz: median [IQR] | 627 [604–647] | 980 [833–1012] |
| f0 ch0, Hz: 5–95 % | 563–672 | 709–1051 |
| f0 ch1, Hz: median [IQR] | 628 [605–649] | 983 [835–1012] |
| Channels within 1 % / 2 % (both estimated: 473 / 319) | 96.0 % / 98.5 % | 97.5 % / 99.4 % |
| Channels an octave apart | 1 | 1 |
| Median \|ch0 − ch1\| | 0.4 Hz | 0.6 Hz |

Per recording folder (folders with ≥ 5 clips; firmware log clock, time zone
unknown):

| Sex | Folder | Clips | f0 median [IQR] Hz |
|---|---|---|---|
| ♀ | 001 (08-14 16:43 – 08-15 06:01) | 361 | 629 [608–647] |
| ♀ | 002 (08-15 06:39 – 08:50) | 43 | 649 [625–664] |
| ♀ | 005, 006, 009, 011, 017 (08-15 09:23 – 10:47) | 8, 6, 24, 6, 5 | 622, 617, 618, 636, 625 |
| ♀ | 018 (08-15 11:01) | 5 | 566 [562–571] |
| ♀ | 019 (08-15 11:14 – 14:18) | 21 | 594 [578–601] |
| ♂ | 003 (09-30 02:52 – 08:02) | 67 | 831 [767–895] |
| ♂ | 005 (09-30 11:07 – 21:21) | 207 | 1003 [983–1027] |
| ♂ | 007 (10-01 14:55 – 10-02 09:46) | 44 | 747 [709–770] |

Male f0 differs strongly between sessions (folder medians 747–1003 Hz;
folder 006, 2 clips, 678 Hz); female sessions are tighter (566–649 Hz). With
temperature unknown we cannot say whether this is temperature, time of day,
age or which males flew.

### f0 against the firmware

| | Female (480) | Male (320) |
|---|---|---|
| Agree (≤ 2 %) | 461 (96.0 %) | 259 (80.9 %) |
| Close (2–5 %) | 13 (2.7 %) | 9 (2.8 %) |
| Ours ≈ 2 × firmware | 0 | 18 (5.6 %) |
| Ours ≈ 1.5 × firmware | 0 | 2 (0.6 %) |
| Other | 6 (1.3 %) | 30 (9.4 %) |
| Firmware failed (`Too few harmonics`, wbf 0) | 0 | 2 (0.6 %) |
| Signed difference where within 5 %: median [IQR] | −0.11 % [−0.56 to 0.33] | −0.02 % [−0.32 to 0.39] |

Where both agree there is no bias between them. The 58 disagreements beyond
5 %:

| Sex: relation | n | ch1 agrees with ours (≤ 2 %) | Support of ours: median harmonics (H1 present) | Support of firmware value: median (H1 present) | Firmware value better supported |
|---|---|---|---|---|---|
| ♂ other | 30 | 29 | 5 (29) | 1 (6) | 0 |
| ♂ ours ≈ 2 × firmware | 18 | 18 | 5.5 (18) | 4 (1) | 0 |
| ♀ other | 6 | 5 | 4.5 (5) | 1 (5) | 0 |
| ♂ firmware failed | 2 | 2 | 4.5 (1) | 0 (0) | 0 |
| ♂ ours ≈ 1.5 × firmware | 2 | 2 | 5 (2) | 1.5 (0) | 0 |

The 18 "×2" cases are **firmware octave errors**: the firmware value (half
our f0) has a peak at its own frequency in 1 of 18 clips, its support comes
only from even multiples that coincide with our harmonics, and channel 1
agrees with us in all 18. In no disagreement is the firmware value better
supported than ours. The firmware's errors are concentrated in the males,
which is also why the firmware `wbf` sexes worse than our f0 (below): of the
35 males its threshold calls female (leave-one-out), 26 have a firmware `wbf`
more than 5 % from our f0, 18 of them octave errors.

### Identifier (`SpeciesModel.posterior`, f0 from channel 0)

| | ♀, Kenya or Burkina Faso | ♂, Kenya or Burkina Faso | ♀, no location | ♂, no location |
|---|---|---|---|---|
| n | 480 | 320 | 480 | 320 |
| Top-1 genus | *Aedes* 87.3 %, *Mansonia* 7.7 %, *Culex* 5.0 % | *Aedes* 100 % | *Aedes* 100 % | *Aedes* 100 % |
| Top-1 species | *Ae. aegypti* 40.4 %, *Ae. albopictus* 32.7 %, *Cx. pipiens* 16.3 %, *Ma. uniformis* 10.6 % | *Ae. albopictus* 85.3 %, *Ma. uniformis* 5.9 %, *Ae. aegypti* 5.3 %, *Cx. pipiens* 3.4 % | *Ae. aegypti* 40.4 %, *Ae. albopictus* 32.7 %, *Cx. pipiens* 16.3 %, *Ma. uniformis* 6.5 %, *Ae. caspius* 3.3 %, *Ae. vexans* 0.8 % | *Ae. japonicus* 64.4 %, *Ae. albopictus* 30.0 %, *Ae. aegypti* 5.3 %, *Cx. pipiens* 0.3 % |
| What the app would display | "*Aedes* sp." 87.3 %, "*Mansonia* sp." 7.7 %, "*Culex* sp." 5.0 % | "*Aedes* sp." 95.0 %, "*Aedes albopictus*" 5.0 % | "*Aedes* sp." 100 % | "*Aedes* sp." 99.7 %, "*Aedes japonicus*" 0.3 % |
| Top-1 = *An. gambiae* | 0 % | 0 % | 0 % | 0 % |
| P(*An. gambiae*), median | 0.041 | 1.8 × 10⁻⁶ | 0.035 | 1.2 × 10⁻⁶ |
| `maleP`, median [IQR] | 0.103 [0.098–0.113] | 1.000 [0.954–1.000] | 0.133 [0.124–0.147] | 0.998 [0.764–1.000] |
| Sex correct (`maleP` > 0.5 ⇒ male) | 100 % | 88.1 % | 100 % | 81.9 % |
| f0 outside F_LO..F_HI (262–900 Hz) | 0 % | **69.1 %** | 0 % | **69.1 %** |
| Rejected by `zMin` > 3.5 | 0 % | 0 % | 0 % | 0 % |
| Reportable (in band and `zMin` ≤ 3.5) | 100 % | 30.9 % | 100 % | 30.9 % |

| Sex from `maleP` | With location | No location |
|---|---|---|
| Accuracy, pooled / balanced | 95.3 % / 94.1 % | 92.8 % / 90.9 % |
| AUC (male positive) [95 % CI] | 0.997 [0.993–1.000] | 0.997 [0.994–1.000] |

Distances in the model's own units (log f0; σ includes the between-individual
CV 6 %, the unknown-temperature spread and measurement error), for the two
medians (626.8 and 980.2 Hz):

| Catalogue component | Centre Hz | σ (log) | z of ♀ median | z of ♂ median |
|---|---|---|---|---|
| *An. gambiae* ♀ | 406 | 0.0799 | **5.44** | 11.03 |
| *An. gambiae* ♂ (× 1.42) | 577 | 0.1062 | 0.79 | **5.00** |
| *Ae. aegypti* ♀ | 617 | 0.0798 | **0.20** | 5.80 |
| *Ae. aegypti* ♂ | 876 | 0.1062 | −3.15 | 1.06 |
| *Ae. albopictus* ♀ | 668 | 0.0798 | −0.80 | 4.80 |
| *Ae. albopictus* ♂ | 949 | 0.1062 | −3.90 | **0.31** |
| *Ae. japonicus* ♂ | 1037 | 0.1062 | −4.74 | −0.53 |
| *Cx. pipiens* ♀ | 594 | 0.0798 | 0.67 | 6.28 |
| *Ma. uniformis* ♀ | 570 | 0.0798 | 1.19 | 6.79 |

(This confirms, from the model itself, the figures quoted in the discussion:
≈ 5.5 σ from female *An. gambiae*, ≈ 0.2 σ from female *Ae. aegypti*,
≈ 0.8 σ from male *An. gambiae*.) The female clips are closer to *male An. gambiae* than to
female *An. gambiae*, yet `maleP` stays low for them because several female
catalogue components (*Ae. aegypti*, *Cx. pipiens*, *Ae. albopictus*) sit even
closer and the male prior is 0.25.

### Within-species sexing upper bound (one species, one lab, one sensor per sex)

| Feature | Cross-validation | n | Accuracy [95 % CI] | Balanced | ♀ / ♂ recall | Threshold, Hz (median over folds) |
|---|---|---|---|---|---|---|
| f0 ch0 | leave-one-out | 800 | **98.9 %** [97.9–99.4] | 98.8 % | 99.4 / 98.1 % | 682.2 |
| f0 ch0 | leave-one-folder-out | 800 | **98.4 %** [97.2–99.0] | 98.3 % | 98.5 / 98.1 % | 682.2 |
| f0 ch1 | leave-one-out | 804 | 98.3 % [97.1–99.0] | 98.0 % | 99.2 / 96.9 % | 683.5 |
| f0 ch1 | leave-one-folder-out | 804 | 98.1 % [96.9–98.9] | 97.9 % | 99.2 / 96.6 % | 694.5 |
| firmware `wbf` | leave-one-out | 841 | 95.5 % [93.9–96.7] | 94.4 % | 99.4 / 89.4 % | 685.4 |
| firmware `wbf` | leave-one-folder-out | 841 | 95.4 % [93.7–96.6] | 94.3 % | 99.4 / 89.1 % | 685.4 |

AUC of f0 itself (male positive): 0.997 [0.994–1.000] (ch0), 0.992
[0.983–0.999] (ch1), 0.921 [0.889–0.949] (firmware `wbf`).

This is an **upper bound** for a much easier problem than the app's: one
species, one lab colony, an optical sensor with high signal-to-noise, and sex
perfectly confounded with sensor unit and recording dates (so part of the
separation could be unit or condition). The nine leave-one-out errors on
channel 0: all six male errors are in the low-f0 sessions (folder 007: 5,
folder 006: 1), whose f0 approaches the female upper tail; three female clips
(folder 001: 2, folder 017: 1) lie above the threshold.

### Catalogue reconciliation

- Catalogue: female *An. gambiae* 406 Hz at T_REF 26 °C, β = 1.5 %/°C,
  room-temperature prior N(26, 3.5²) °C; male = × 1.42 = 576.5 Hz.
- Observed: female 626.8 Hz, male 980.2 Hz; male/female ratio of medians
  **1.564** [95 % bootstrap 1.536–1.580] against the model's 1.42
  (log-SD 0.07; z = 1.38).
- Temperature needed to map 406 Hz onto the female median: **62.3 °C** with
  the model's linear form (ΔT = 36.3 °C, 10.4 prior SD) or **55.0 °C** with an
  exponential form; for the males (vs 576.5 Hz) 72.7 °C / 61.4 °C.
  **Implausible**: no insectary or bedroom runs at such temperatures. The
  unknown temperature cannot explain the gap; the catalogue centre does not
  describe this colony.
- Conversely, for a room anywhere in 19–33 °C (T_MEAN ± 2 SD) this colony's
  median implies a female centre (at 26 °C) of **567–700 Hz**.

### What-if (in memory only; in-sample, so not a validation)

The tool temporarily moves the *An. gambiae* female centre to the observed
627 Hz (A), and additionally sets every species' male ratio to the observed
1.564 (B); `js/species.js` is not modified.

| Variant | Location | Sex | *An. gambiae* top-1 | P(*An. gambiae*) median | Top-1 genus | Sex correct |
|---|---|---|---|---|---|---|
| A | Kenya | ♀ | 29.8 % | 0.235 | *Aedes* 87.3 %, *Mansonia* 7.7 %, *Culex* 5.0 % | 100 % |
| A | Kenya | ♂ | 4.4 % | 0.230 | *Aedes* 100 % | 87.2 % |
| A | none | ♀ | 29.8 % | 0.196 | *Aedes* 100 % | 100 % |
| B | Kenya | ♀ | 29.0 % | 0.239 | *Aedes* 89.4 %, *Mansonia* 9.0 %, *Culex* 1.7 % | 100 % |
| B | Kenya | ♂ | 30.9 % | 0.228 | *Aedes* 91.3 %, *Culex* 8.8 % | 83.4 % |
| B | none | ♂ | 30.9 % | 0.186 | *Aedes* 100 % | 80.0 % |

Even when the catalogue is fitted to these very clips, *An. gambiae* gets
about a quarter of the posterior: *Ae. aegypti*, *Ae. albopictus*,
*Cx. pipiens* and *Ma. uniformis* all sit within about 1 σ, and *Aedes* wins
the genus vote by having more species in the band.

## Interpretation

1. **Keogh is right about this data:** within one species, one lab and one
   optical sensor, f0 alone sexes *An. gambiae* at 98–99 % under
   cross-validation, including when whole sessions are held out.
2. **Albert is right about our identifier:** across species, f0 alone does
   not identify *An. gambiae* here — not with the current catalogue (never
   named) and not even with a catalogue centred on this colony (top species
   for 29.8 % of females). The 550–700 Hz band holds female *Aedes*, *Culex*,
   *Mansonia* and, on this evidence, female lab *An. gambiae*; the 800–1050 Hz
   band holds male *Aedes* and male *An. gambiae*.
3. **The identifier's good sex numbers are accidental.** `maleP` separates
   the sexes (AUC 0.997, the same as f0 itself) because it reads 627 Hz as a
   female *Aedes* and 980 Hz as a male *Aedes*. With `F_HI` = 900 Hz the
   detector would not track 69.1 % of these males at all.
4. **Temperature (air density)** matters — the model already marginalises
   over an unknown room temperature — but these data cannot test it: the
   sensor failed on both units. No plausible temperature reconciles 406 Hz
   with 627 Hz.
5. **Caveats:** optical sensor, not a phone; ≈ 40 ms transits, not
   free-flight tracks; lab colony of unstated strain, age and size (body size
   raises flight tone — Cator et al. 2010 and Wekesa et al. 1998, abstracts
   below); unknown temperature; sex confounded with unit and date; male f0
   varies strongly between sessions.

## Published *An. gambiae* wingbeat values

Full texts could not be read from this environment (`pmc.ncbi.nlm.nih.gov`
and `www.ebi.ac.uk` are outside its network policy); only search-engine
snippets and abstract records were available. **No published value below is
verified**, and none was used for any number above.

| Source | What could be seen | Status |
|---|---|---|
| Somers J. *et al.* (2022) *Sci. Adv.* 8:eabl4844, "Hitting the right note at the right time" (Albert lab) | Search snippet of figure data: ♀ ≈ 547 Hz out of swarm time, ≈ 556 Hz at swarm time; ♂ ≈ 751 Hz, rising to ≈ 844 Hz at swarm time (≈ 1.5 × the female); males but not females raise flight tone at swarm time. Temperature not seen. | **unverified** |
| Wekesa J.W., Brogdon W.G., Hawley W.A., Besansky N.J. (1998) *Physiol. Entomol.* 23:289–294 | Abstract (AGRIS record): F1 of wild western-Kenyan *An. gambiae* and *An. arabiensis*; wild distributions resemble lab colonies; species differ significantly but overlap for both sexes; wing length correlates positively with flight tone; flight tone "of limited use" for species identification. No Hz values seen. | abstract only; values **unverified** |
| Brogdon W.G. (1998) *J. Med. Entomol.* 35:681–684 | Abstract: sympatric *An. gambiae*-complex members separable; males considerably higher than females; up to seven harmonics. No Hz values seen. | abstract only; values **unverified** |
| Cator L.J. *et al.* (2010) *Behav. Ecol.* 21:1033–1039 | Abstract: larger individuals produce significantly higher flight tones. No Hz values seen. | abstract only; values **unverified** |
| Pennetier C. *et al.* (2010) *Curr. Biol.* 20:131–136 | Bibliographic record only (doi:10.1016/j.cub.2009.11.040). | **unverified** |

If the Somers snippet is right, an acoustic lab colony sits between the
catalogue's 406 Hz and this colony's 627 Hz, and male *An. gambiae* f0 depends
on time of day — consistent with the large between-session spread of the
males here. The catalogue's 406 Hz could not be traced to a specific source.

## Recommendations for the catalogue refit

(For the teammate doing the refit; nothing in `js/` was changed here.)

1. **Do not keep female *An. gambiae* at 406 Hz with the default 6 % CV as if
   it were well established.** It is 5.4 σ from the only sexed
   *An. gambiae* data we hold, and closing that by temperature needs 55–62 °C.
   For this colony the consistent centre is 567–700 Hz (any room 19–33 °C).
   Before moving it, obtain and verify the full texts above (Brogdon 1998,
   Wekesa 1998, Somers 2022) and reconcile with the field *Anopheles*
   evidence in `docs/REAL_DATA.md` (Ifakara modes, HumBug *An. arabiensis*),
   which points lower than this colony. Until then, prefer a wider
   *An. gambiae* spread (larger `freqSigma`) over a confident new centre.
2. **Male ratio:** observed 1.564 [1.536–1.580] for *An. gambiae* vs the
   global 1.42 (z = 1.38). Consider a per-genus ratio for *Anopheles* near
   1.56 and a larger `MALE_RATIO_SD`: male f0 here moved between 747 and
   1003 Hz between sessions.
3. **Band:** `F_HI` = 900 Hz is below the model's own male components
   (*Ae. albopictus* ♂ 949 Hz, *Ae. japonicus* ♂ 1037 Hz) and excludes
   69.1 % of these male clips (95th percentile 1051 Hz). If males are to be
   flagged rather than missed, raise `F_HI` to ≈ 1100 Hz — then re-run
   `npm run eval:quick` and the real-data held-out tests, since a wider band
   admits more tonal false alarms.
4. **Genus claims in 550–700 Hz:** even a perfectly centred catalogue gives
   *An. gambiae* ≈ 0.2–0.24 there and the genus vote goes to *Aedes* by
   species count. The app should present detections in this band as
   "mosquito — genus uncertain" unless location or other evidence breaks the
   tie, and should not present the identifier's sex call as evidence about
   species.
5. **Temperature:** keep marginalising over an unknown room temperature; if a
   temperature becomes available (user entry, a sensor), condition f0 on it
   (β ≈ 1.5 %/°C, as the model already assumes). Ask FarmSense for clips with
   a working temperature sensor: they would test β directly.

## Reproduce

```bash
cd /home/user/mosquito-real-data/farmsense && sha256sum -c SHA256SUMS && cd -   # archives as received
FARMSENSE_DIR=/home/user/mosquito-real-data/farmsense \
  node tools/real/farmsense.js --json /tmp/farmsense.json --clips /tmp/farmsense-clips.csv
node --test tests/farmsense-f0.test.js        # estimator on synthetic clips (no real data)
```

The run takes about 45 s on one core and prints every table above (Markdown)
to stdout; `--json` writes the aggregates, `--clips` a per-clip CSV (keep both
outside the repository: they are derived from non-redistributable data).
Bootstrap CIs use fixed seeds, so reruns are identical.
