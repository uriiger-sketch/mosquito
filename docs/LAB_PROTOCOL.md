# Lab and field recording protocol

A protocol a lab team can run in **one session of about 3 hours** and repeat
on later days. It measures, on real mosquitoes and real phones, what has so far
only been measured on simulated audio (`docs/EVALUATION.md`) or on published
recordings made with other equipment (`docs/REAL_DATA.md`).

**Recordings are made with an ordinary recorder app on lab phones, not with
the MosquitoNet app.** The app's promise — sound is analysed on the phone and
discarded, nothing is recorded — is untouched. The recordings are analysed
afterwards, offline, on a lab computer by `tools/real/lab.js`, which feeds them
to the app's unmodified detection engine. Nothing is uploaded.

Contents: 1 Objectives · 2 Covariates and why · 3 Design · 4 Sample size and
power · 5 Equipment · 6 Session plan · 7 How to record · 8 File naming and
metadata · 9 Analysis · 10 Biosafety · 11 Data terms · 12 Outdoor addendum ·
13 Open questions for the lab

---

## 1. Objectives

| | Question | Measured as |
|---|---|---|
| **O1 Range** | How far from a phone is a flying mosquito detected, per phone model and background? | Detection probability vs distance (5–160 cm) per phone model × background, with 95 % CIs; the distance of 50 % detection (**d50**) from a logistic fit, with a 95 % CI. |
| **O2 Wingbeat f0** | Do two *Culex pipiens* colonies differ in wingbeat frequency, after allowing for sex and temperature? How strongly does f0 change with temperature? What is the male/female ratio? | ln f0 ~ colony + sex + temperature; colony effect in % with a 95 % CI; temperature coefficient in %/°C; male/female f0 ratio. |
| **O3 Lab false alarms and recorders** | Does the engine report events with no mosquito present (empty cages, empty room)? Do the phones' recorders alter a steady tone? | Events per hour on negative controls (exact Poisson CI); level drift and spread of a steady 600 Hz tone per phone. |
| **O4 Outdoors** (§12) | What does the engine report at real breeding sites and at control sites, and how do wind and other sound sources affect it? | Events per hour by site type × wind class; f0 of tonal frames; tally of other sound sources. |

Why these, in the app's terms:

* **O1.** The app's detection range has only been estimated on a synthetic
  corpus, assuming a mosquito level and a phone microphone sensitivity that
  "both vary by ±10 dB" (`docs/EVALUATION.md`, Limitations). A measured d50 per
  phone model replaces that assumption.
* **O2.** The identifier models each species by a female f0 at 26 °C, a
  between-individual CV of 6 %, a temperature coefficient of 1.5 %/°C and a
  male/female ratio of 1.42 (`js/species.js` `WINGBEAT_MODEL`,
  `js/detector.js`). These come from literature ranges (CV 4–8 %: Brogdon
  1994; Villarreal et al. 2017; Kiskin et al. 2021. Temperature 1–2 %/°C:
  Unwin & Corbet 1984; Villarreal et al. 2017. Males 1.3–1.6 × females: Gibson
  & Russell 2006; Cator et al. 2009; Pennetier et al. 2010). The two colonies
  test whether a lab colony kept for many years still represents the species.
  They also give the first local measurement of all three parameters.
* **O3.** A lab is not a home, so this cannot measure the product's
  false-alarm target (≤ 0.2 per hour, `docs/EVALUATION.md`). Zero events in *T*
  hours gives an exact 95 % upper limit of 3.69/*T* per hour, so showing
  ≤ 0.2/h would need about 18.4 event-free hours. The controls are there to
  catch lab-specific sources (fans, air handling, equipment hum, the insectary
  itself) and to keep the range and colony results honest.
* *Culex perexiguus* has no colony yet and no entry in the app's species
  catalogue. When material becomes available, it enters this design as one more
  colony level, with no other change.

## 2. Covariates and why

Wingbeat frequency depends on genetics, sex, temperature and neuromodulatory
state (circadian phase; octopamine and serotonin signalling), and a large part
of the variation between individuals is unexplained. Expert reviewers asked for
these to be recorded, not assumed away. They also pointed out that the
temperature effect is partly a physical effect of air density (and viscosity),
so conditioning on temperature alone may not be enough. Every trial therefore
records:

| Covariate | Column(s) | Why |
|---|---|---|
| Colony / strain, species | `colony`, `species` | The comparison of interest (O2). |
| Sex | `sex` | Males fly at a markedly higher f0. |
| Age after emergence | `age_days` | Physiological state changes with age. Test cohorts in a fixed window (3–7 days is suggested). |
| Time of day | `start_time`, `lights_on` | Gives zeitgeber time (ZT) for circadian effects. Colonies are interleaved within each session, so ZT is balanced between them. |
| Feeding status | `fed_status` | Sugar-fed cohorts only, unless the lab decides otherwise. |
| Body size (optional) | `wing_length_mm` | Size is one of the sources of individual f0 differences named in the catalogue's CV. |
| Air temperature, humidity | `temp_c`, `rh_pct` | Temperature adjustment. With station pressure, gives air density. |
| Station pressure (optional) | `pressure_hpa` | Air density. At about 800 m elevation, station pressure — and so air density at the same temperature — is roughly 9 % below sea level, so it matters when lab and field sites at different altitudes are compared. |
| Phone | `phone_model`, `os`, `browser`, `phone_id` | Microphones, signal processing and sample clocks differ between phones. |
| Recorder | `recorder_app`, `recorded_format`, `sample_rate_hz`, `voice_processing` | Lossy coding and voice processing alter the signal (§7). |
| Microphone orientation | `mic_orientation` | Phones have their microphone ports in different places. |
| Background | `background`, `background_dba` | Range depends on the masking noise. |

## 3. Design

### Factors

| Factor | Levels | Notes |
|---|---|---|
| Phone | 3–6 test phones (`role = test`) + 1 reference recorder `R0` (`role = reference`) | Prefer the models the intended users have. Two units of the same model show unit-to-unit spread. |
| Distance (range block) | 5, 10, 20, 40, 80, 160 cm | Microphone port to cage centre. A doubling ladder: the fit is on ln distance. |
| Background (range block) | `quiet`; one noise condition per session, alternating `fan` / `speech_tv` | Noise sources at a fixed position and setting, the same in every session (§5). |
| Colony | e.g. `CxP-A` (long-term colony), `CxP-B` | Codes chosen by the lab. Must not contain `_`. |
| Sex | female, male | Single-sex cages. |
| Temperature | one set-point per session, e.g. 22, 26, 30 °C on different days | Logged per trial. See §4 for why at least 3 set-points, and why replicating them helps. |
| Replicate | cage (`cage_id`) | **The cage is the biological replicate.** Phones recording the same cage are repeated measurements of it, not replicates. |

### Cages

Use **all-mesh cages** (netting on every side, on a wire or printed frame).
Plastic walls block and reflect sound, so a closed plastic cup is not
acceptable; a cup whose side walls are cut away and covered with netting is.
For the 5 cm position the cage must be at most about 8 cm across: a mesh
cylinder of about 8 cm diameter for every caged trial. If the lab's smallest
cage is wider, drop 5 cm and add 320 cm instead (the analysis accepts any
distances).

* **Range cages:** 3 females each, the same cage through the 6 rotations of a
  block. A new cage for each block.
* **Colony cages:** 5–10 single-sex insects from one colony. Each cage is
  recorded in one trial only.
* **Empty cages** (`n_mosquitoes = 0`, `sex = none`): identical cage, no
  insects. This is the negative control and the whitening reference for f0
  (§9).

### Layout and randomisation (range block)

The cage stands near one end of a bench at least 2 m long. Tape lines fan out
from the cage centre at least 20° apart, one line per test phone, with marks at
5, 10, 20, 40, 80 and 160 cm. Phones lie flat on the bench with their bottom
edge (the main microphone on most phones) toward the cage
(`mic_orientation = flat_bottom_toward_cage`). The reference recorder `R0` lies
at 5 cm on its own line, on the opposite side, and **never moves**. Its
recordings show whether the insects were flying in each trial (§9).

Rotation *r* = 0…5 puts test phone *j* at distance D[(*j* + *r*) mod 6], so
over the 6 rotations of a block every phone visits every distance once (a
Latin-square rotation). With fewer than 6 phones, some distances are empty in
each rotation; every phone still visits every distance. Randomise before each
session (dice or any random-number generator), and write the result on the
session sheet:

* which phone goes on which line, and the starting rotation;
* which range cage is used with which background;
* the colony-block order: 3 blocks of 4 cages (one per colony × sex) in random
  order within each block, with the empty cage at a random position;
* which cohort cages are drawn for the session.

A second person labels the colony cages (C01, C02, …) so the operator does not
know the colony during trials (optional; cheap). Both colonies should be reared
side by side under the same conditions (temperature, photoperiod, larval
density and diet) for at least one generation before testing. Otherwise
rearing differences are confounded with the colony.

## 4. Sample size and power

**Primary comparison: colony effect on f0.** The unit is a cage. Its value is
the mean over phones of each recording's median ln f0. The model is
ln f0 = colony + sex + temperature.

Assumptions:

* Individual f0 CV of 6 % (the catalogue value, mid-range of the published
  4–8 %).
* A cage recording's median averages several flying insects. With an
  effective 4 insects, the between-cage SD is 6 %/√4 = **σ = 3 %**. 4.5 %
  corresponds to about 2 effective insects or extra cage-to-cage (cohort)
  variation; 6 % is a single insect.
* The estimator's own error is small by comparison: per-recording medians
  were within 0.6 % of the true f0 on synthetic recordings (`tests/lab-tool.test.js`).
* **Target difference Δ = 3 %**, half the within-species CV. A smaller shift
  would barely change the identifier's species likelihoods, which already
  allow 6 %.
* Two-sided α = 0.05, power 0.80. Δ and σ are on the ln scale (for small
  values, fractions: 0.03 ≈ 3 %; ln 1.03 = 0.0296).

Normal approximation: *n* per colony = 2 (z₀.₉₇₅ + z₀.₈₀)² (σ/Δ)² =
15.70 (σ/Δ)². The exact column uses the noncentral *t* with df = 2*n* − 4
(intercept, colony, sex and temperature terms).

| σ (between-cage SD) | Δ = 2 % | Δ = 3 % | Δ = 5 % |
|---|---|---|---|
| 3 % | 36 / **37** | 16 / **17** | 6 / **7** |
| 4.5 % | 80 / 81 | 36 / 37 | 13 / 14 |
| 6 % | 142 / 143 | 63 / 64 | 23 / 24 |

*Cages per colony, normal approximation / exact t.*

**Design value.** 6 cages per colony per session (3 female + 3 male), 3
sessions, gives **18 cages per colony**. That is at least the 17 needed for
Δ = 3 % at σ = 3 %. With 36 cages, the SE of the colony difference is
σ √(2/18) = 1.0 %, so the 95 % CI is about ±2.0 % (t₃₂ = 2.04). If the
colonies do not differ, a CI inside ±3 % is the result that says "no
difference that matters for the app". If the first 3 sessions show σ nearer
4.5 %, the half-width is about ±3.1 %; 37 cages per colony (about 7 sessions)
restore the target.

Pooling males and females in one colony term assumes the colony difference in
% is the same in both sexes. The report gives f0 by colony × sex, so this can
be checked.

**Temperature.** A 1 °C mean temperature imbalance between colonies would
shift their f0 by about 1.5 % at the assumed 1.5 %/°C — half the target
difference. Hence the temperature term, and interleaving colonies within each
session. With set-points of 22, 26 and 30 °C (SD 3.27 °C) and 36 cages, the SE
of the slope is σ / (3.27 √36). That gives a 95 % CI of ±0.30 %/°C at σ = 3 %
and ±0.45 %/°C at σ = 4.5 %, enough to tell 1.0 from 1.5 or 2.0 %/°C.

**Caveat: temperature and day are confounded.** With one set-point per
session, a day-to-day difference is indistinguishable from a temperature
effect. The colony comparison is not affected, because both colonies are
recorded in every session; the report also gives a sensitivity model with
session fixed effects. To separate the two, run each set-point on two days in
random order (6 sessions), or vary temperature within a session if the room
allows.

**Range.** Per session each test phone gives 6 trials per background (one per
distance), so 18 quiet-background trials after 3 sessions. Phones of the same
model are pooled. How tightly d50 is fixed depends on how steep the detection
curve is, which is unknown until the first session. On the synthetic study in
the tests (12 trials per phone), the 95 % CI ran from about 0.4× to 2.7× d50.
The CI width on the log scale shrinks roughly as 1/√n, so 4 times as many
trials halve it.

## 5. Equipment

| Item | Purpose | Notes |
|---|---|---|
| Test phones (3–6) + reference phone | Recording | Charged. Airplane mode, do-not-disturb, no other apps running. |
| Recorder app that saves uncompressed WAV | Recording | §7 |
| Thermometer/hygrometer data logger | `temp_c`, `rh_pct` | At cage height, logging every minute, the same logger every session. Read the value at each trial's start. |
| Barometer (optional) | `pressure_hpa` | **Station** pressure, not sea-level corrected: a phone barometer app (phones with a pressure sensor) or the nearest weather station's station pressure. |
| Tape measure, masking tape, protractor or angle template | Layout | |
| All-mesh cages (§3) | Holding insects | |
| Stopwatch or kitchen timer | Trial timing | Not one of the test phones. |
| Small speaker + a device playing a 600 Hz tone file | Device check | E.g. `ffmpeg -f lavfi -i "sine=frequency=600:duration=90" tone600.wav`, or any audio editor's tone generator. |
| Household fan | `fan` background | Fixed position about 2 m from the cage, pointing away from the cage and phones (moving air disturbs the insects and causes wind noise). Fixed speed setting. |
| Speaker playing a fixed speech/TV file | `speech_tv` background | The same file and volume every session. Use broadcast or audiobook material, not live conversation in the lab. |
| Sound-level meter app (optional) | `background_dba` | A-weighted reading at the cage position. Phone microphones are uncalibrated, so treat the readings as relative. |
| Laptop with Node.js ≥ 20 and this repository | Offloading, renaming, checks | `ffmpeg` is useful but not required (§7). |
| Printed session sheet + `tools/real/lab-metadata.template.csv` | Metadata | |

## 6. Session plan (≈ 3 h)

| Clock | Block | `experiment` | What |
|---|---|---|---|
| 0:00–0:20 | Setup | | Logger running. Phones set up (§7), labelled P1…, R0. Bench layout. Randomisation written on the sheet. Noise sources positioned. |
| 0:20–0:30 | Device check | `device_check` | Speaker at the cage position, all phones at 20 cm, `tone_hz = 600`. Start the recorders, then the stopwatch and the tone (90 s). Stop at 85 s. Score 15–75 s. |
| 0:30–0:55 | Range, quiet | `range` | 6 rotations with range cage A + 1 empty cage. About 3.5 min per trial. |
| 0:55–1:20 | Range, noise | `range` | `fan` (odd sessions) or `speech_tv` (even sessions): 6 rotations with range cage B + 1 empty cage. |
| 1:20–1:25 | Pause | | Check the sheet, swap the bench to colony layout: all test phones and R0 at 10 cm, on separate lines. |
| 1:25–2:10 | Colony | `colony` | 12 colony cages in the randomised block order + 1 empty cage. About 3.5 min per trial. |
| 2:10–2:45 | Free flight (only in a room approved for loose adults, §10) | `free_flight` | 10 min empty room (`n_mosquitoes = 0`, `sex = none`): this is the control and the f0 whitening reference. Then release 20 females, wait 2 min, record 10 min. Recapture and count. Phones at fixed, recorded positions (`position`, `mic_orientation`). Dim light (`light = dim`). Without such a room, use this time for 8 more colony cages. |
| 2:45–3:00 | Close | | Copy files to the laptop. Rename (§8). Write checksums. Fill in `metadata.csv`. Run `node tools/real/lab.js <folder> --validate-only` and fix what it reports before leaving. |

**Timeline of every caged trial** (`range`, `colony`, empty cages):

1. Start the recorders in a fixed order, within about 10 s. Then start the
   stopwatch (stopwatch 0 = `start_time`). Step back and stay silent.
2. **0–20 s:** room only, no cage on the bench. This is each recording's own
   noise reference (`room_only_until_s = 20`).
3. **At 20 s:** put the cage down at its mark (this disturbs the insects into
   flight) and step back.
4. **Scoring window: 45–125 s of file time** (`score_from_s = 45`,
   `score_to_s = 125`). Because a file started up to 10 s before stopwatch 0,
   file time 45 s is at least 15 s after the cage was placed; file time 125 s
   is before anyone touches a phone. Note `flight_observed` (yes / no / unknown)
   for the scoring window.
5. **At 130 s:** stop the recorders in the same order. Remove the cage and
   rotate the phones.

The device check, free-flight and outdoor recordings have no room-only lead
(`room_only_until_s = 0`). Their scoring windows are in the template. Every
scoring window starts at least 2 s into the file, because the app calibrates
for its first 2 s.

## 7. How to record

* **Format: WAV (uncompressed PCM, 16- or 24-bit), at 44.1 or 48 kHz.** Mono
  if the app offers it; stereo is accepted (channels are averaged). Write the
  sample rate set in the app in `sample_rate_hz`. The analysis flags a file
  whose header disagrees.
* **Voice processing OFF.** Turn off noise suppression or reduction, automatic
  gain control, "voice enhancement", wind-noise reduction, "skip silence" and
  auto-pause.
  * On Android, if the recorder lets you choose the audio source, choose an
    *unprocessed* (raw) source; Android defines one since version 7. Otherwise
    choose *voice recognition*: Android's compatibility requirements oblige
    that source to have noise reduction and automatic gain control disabled.
  * On iOS, the system's "measurement" audio mode minimises system processing.
    Use it if the recorder app exposes it.
  * The steady-tone **device check** (§6) verifies the settings on every phone
    in every session, whatever an app claims.
* **Lossy formats only as a fallback.** iOS Voice Memos, for example, saves
  `.m4a`. If a phone cannot record WAV, record `.m4a` at the highest quality,
  set `recorded_format = m4a`, and convert to WAV *without changing the sample
  rate* before analysis:
  `ffmpeg -n -i "<file>.m4a" -c:a pcm_s16le "<file>.wav"`.
  `lab.js` prints this command (or alternatives when `ffmpeg` is not
  installed) for every non-WAV file it finds. A converted file keeps
  `recorded_format = m4a`, because the coding loss already happened; the
  report flags it.
* **Input gain:** keep the app's default unless the device check clips; then
  reduce it, keep it fixed for the session, and note it.
* **Do not touch the phones during scoring.** No calls or notifications
  (airplane mode). Same orientation all session.
* **Why "processing off" mirrors the app:** the app asks the browser for audio
  with echo cancellation, noise suppression and automatic gain control
  switched off (`js/audio-engine.js`). A recorder with its processing off is
  the closest available stand-in. Whether each phone's browser honours those
  requests is not tested by this protocol.

## 8. File naming and metadata

**File name: `<session_id>_<trial_id>_<phone_id>.wav`**, e.g. `S01_T07_P3.wav`.
Codes use letters, digits and `-` only, never `_`. A trial ID is shared by all
phones recording that trial.

After each session:

1. Copy the recorder's files to `raw/` and make them read-only. Never edit
   originals.
2. Copy and rename into the session folder. Put the recorder's own name in
   `original_file`.
3. Write `sha256sum *.wav > SHA256SUMS`.
4. Add one row per file to `metadata.csv`, starting from
   `tools/real/lab-metadata.template.csv`. Delete the example rows.

`metadata.csv` may use `,`, `;` or tab as separator. With `;` or tab, a decimal
comma is accepted. A file saved from Excel (UTF-8 with BOM, CRLF line ends)
reads fine. Enumerated values are case-insensitive. The tool reports every
problem at once, with its line and column.

Each cell's requirement is one of:

* **always** — every row must have it.
* **required for …** — the tool refuses the file without it.
* **recommended** — missing values produce a warning, and the row drops out of
  the analyses that need it.

| Column | Required | Values | Meaning |
|---|---|---|---|
| `file` | **always** | text | Recording file name inside the recordings folder: `<session_id>_<trial_id>_<phone_id>.wav` |
| `original_file` | optional | text | File name the recorder app gave it (traceability) |
| `session_id` | **always** | code: letters, digits, `-` | Session code, e.g. S01 |
| `trial_id` | **always** | code: letters, digits, `-` | Trial code, unique within the session, shared by all phones recording that trial, e.g. T07 |
| `date` | **always** | `YYYY-MM-DD` | Recording date (local) |
| `start_time` | **always** | `HH:MM` (24 h) | Local time at stopwatch zero of the trial |
| `lights_on` | recommended for `range`, `colony`, `free_flight` | `HH:MM` (24 h) | Lights-on time of the colony photoperiod (gives zeitgeber time ZT) |
| `experiment` | **always** | one of: `device_check`, `range`, `colony`, `free_flight`, `outdoor` | Block of the protocol |
| `role` | **always** | one of: `test`, `reference` | test = phone under evaluation; reference = fixed close recorder (flight evidence) |
| `phone_id` | **always** | code: letters, digits, `-` | Lab label of the physical phone, e.g. P3 |
| `phone_model` | **always** | text | Manufacturer and model as in the phone settings |
| `os` | **always** | text | Operating system and version, e.g. Android 14 |
| `browser` | optional | text | Browser the MosquitoNet app would run in on this phone (not used for recording) |
| `recorder_app` | **always** | text | Recorder app name and version |
| `recorded_format` | **always** | one of: `wav`, `m4a`, `other` | Format the phone SAVED (a converted m4a stays m4a) |
| `sample_rate_hz` | **always** | whole number, 8000 to 192000 | Sample rate set in the recorder app |
| `voice_processing` | **always** | one of: `off`, `on`, `unknown` | Noise suppression / AGC / voice enhancement in the recorder |
| `mic_orientation` | **always** | one of: `flat_bottom_toward_cage`, `flat_screen_up`, `upright`, `other` | Phone placement |
| `position` | optional | text | Position label on the layout (e.g. ray B) |
| `distance_cm` | required for `range`, `colony`, `device_check` | number, 0.5 to 2000 | Microphone port to cage centre (tone source for device_check), cm |
| `background` | **always** | one of: `quiet`, `fan`, `speech_tv`, `hvac`, `outdoor`, `other` | Background condition |
| `background_dba` | optional | number, 0 to 130 | A-weighted level at the cage centre (sound-level meter app), dB |
| `room` | optional | text | Room label |
| `light` | optional | one of: `light`, `dim`, `dark` | Room light during the trial |
| `species` | required when lab insects are present (`n_mosquitoes` > 0) | text | Binomial, e.g. Culex pipiens |
| `colony` | required when lab insects are present | text | Lab colony / strain code |
| `sex` | required for `range`, `colony`, `free_flight` | one of: `female`, `male`, `mixed`, `none` | none = no insects (empty-cage / empty-room control) |
| `n_mosquitoes` | required for `range`, `colony`, `free_flight` | whole number, 0 to 100000 | Number in the cage / released; 0 = negative control |
| `cage_id` | required for `range`, `colony` (empty cages too) | text | Physical cage = biological replicate (empty control cages too) |
| `age_days` | recommended when lab insects are present | number, 0 to 120 | Days since emergence (cohort median) |
| `fed_status` | recommended when lab insects are present | one of: `sugar`, `blood_fed`, `unfed`, `unknown` | Feeding status |
| `wing_length_mm` | optional | number, 1 to 10 | Mean wing length of the cage, mm |
| `temp_c` | recommended (all but `device_check`); trials without it leave the temperature-adjusted model | number, -5 to 50 | Air temperature at cage height during the trial, °C |
| `rh_pct` | recommended (all but `device_check`) | number, 0 to 100 | Relative humidity, % |
| `pressure_hpa` | optional | number, 700 to 1100 | STATION barometric pressure (not sea-level corrected), hPa |
| `room_only_until_s` | optional | number, 0 to 86400 | Seconds from file start with no cage present (blank = 0) |
| `score_from_s` | **always** | number, 2 to 86400 | Scoring starts (s from file start; ≥ 2, the app calibrates for 2 s) |
| `score_to_s` | optional | number, 2 to 86400 | Scoring ends (blank = end of file) |
| `flight_observed` | recommended for caged trials with insects | one of: `yes`, `no`, `unknown` | Observer saw flight during the scoring window |
| `tone_hz` | recommended for `device_check` | number, 100 to 5000 | device_check: frequency of the steady test tone, Hz |
| `site_type` | required for `outdoor` | one of: `breeding_site`, `control_site` | Outdoor only |
| `wind_ms` | recommended for `outdoor` | number, 0 to 40 | Mean wind speed at phone height, m/s |
| `distance_to_water_m` | recommended for `outdoor` | number, 0 to 100000 | Phone to nearest breeding water, m |
| `other_sources` | optional | `;`-separated, from: `midges`, `crickets`, `cicadas`, `frogs`, `birds`, `bees_flies`, `traffic`, `water`, `voices`, `aircraft`, `wind`, `other` | Semicolon-separated other sound sources heard |
| `lat` | optional | number, -90 to 90 | Latitude (2 decimals), for the engine location prior |
| `lng` | optional | number, -180 to 180 | Longitude (2 decimals) |
| `operator` | optional | text | Initials |
| `notes` | optional | text | Free text |

Further checks:

* `sex = none` if and only if `n_mosquitoes = 0`.
* `score_to_s` > `score_from_s`, and `room_only_until_s` ≤ `score_from_s`.
* Each (session, trial, phone) appears once.
* Every listed file exists. With `--skip-missing`, missing files are skipped
  with a warning instead.
* Recordings of one trial must agree on trial-level fields (colony, cage,
  temperature, …), and one phone must keep its model, OS and recorder. A
  disagreement is a warning.

## 9. Analysis (`tools/real/lab.js`)

```
node tools/real/lab.js <recordings-dir> [--meta <metadata.csv>] [--out <prefix>]
     [--levels 3] [--f0-band 250,1100] [--min-tonal 10] [--min-ref-tonal 10]
     [--ref-colony <code>] [--boot 2000] [--seed 1] [--skip-missing] [--validate-only]
```

The tool writes `lab-report.md` and `lab-report.json` into the recordings
folder (or `--out <prefix>`). It is deterministic: the same files give a
byte-identical report. It uses no network and copies no audio. The report
records the SHA-256 of the engine files it ran, so results can be tied to an
engine version.

**Detections.** Each recording is fed to the unmodified engine
(`js/species.js`, `js/detector.js`) exactly as `tools/real/realdata.js`
does: resampled to 44.1 kHz, 8192-point frames every 4096 samples, the app's
2 s start-up calibration. Events are counted as the app counts them
(`index.html` `handleDetections`):

* every detection the engine reports starts or joins an event (through app 3.5.0 a
  new event needed confidence ≥ 0.5; `lab.js` reads the rule from `index.html`);
* a new track within ±10 % of the wingbeat frequency of an insect heard in the
  last 60 s is that insect, re-acquired;
* an event is "shared" if its confidence reached 0.7 (the app then sends one
  row for it: a presence row, or a species row where the public identification
  names a species).

Only events inside the scoring window count. The default sensitivity level is
3 (the app's default, "Balanced"); `--levels 1,3,5` reports several (0, "Max", to 5). A
recording is **detected** if it has at least one event.

**Independent f0.** This is the project's detector-independent estimator
(`tools/real/tune.js` `audibleFrames`, `tools/real/wingbeat_f0.py`):

* each frequency bin is whitened by a reference median;
* a harmonic sum H1 + 0.7 H2 + 0.5 H3 is maximised;
* a frame is **tonal** if the fundamental is ≥ 12 dB above its ±150 Hz
  neighbourhood and its bin's reference, with nothing at f0/2;
* the peak is refined parabolically.

The search band is 250–1100 Hz (`--f0-band`) so that males are inside it.
The whitening reference is, in order of preference:

1. the recording's own room-only lead (≥ 20 frames ≈ 1.9 s);
2. the matched empty control (same session, phone and background);
3. the scoring window itself.

The order matters. A caged insect can fly for most of a trial, and whitening
by a window that contains it removes the insect. A synthetic tone present
throughout gave 0–7 of 202 frames tonal when whitened by its own window, and
202 of 202 at the right f0 with a 20-s room-only lead.

Each recording's f0 is the median of its tonal frames (IQR reported). It is
used if it has at least 10 tonal frames (`--min-tonal`).

**Report sections:**

* **Range.** For each sensitivity level × phone model × background: detection
  proportion per distance with a Wilson 95 % CI, and the median time to first
  detection.
  * The fit is a logistic regression of detected ~ ln distance, fitted by
    Firth's penalised likelihood, which stays finite when all near trials
    detect and all far ones miss. It gives d50 = exp(−b₀/b₁) with a
    profile-likelihood 95 % CI, and the odds ratio per doubling of distance.
    A d50 outside the tested distances is flagged as extrapolated.
  * Only trials with **evidence of flight** enter: the observer saw flight,
    or the reference recorder `R0` had ≥ 10 tonal frames
    (`--min-ref-tonal`). An inactive cage is not a miss. If no trial has
    either kind of evidence, all trials are kept, with a warning.
* **False alarms.** Events per hour on empty cages and empty rooms, with exact
  (Garwood) Poisson 95 % CIs. Also the proportion of control recordings with
  any event (Wilson CI).
* **Free flight and outdoor.** Event rates per hour with exact CIs. Outdoors,
  by site type × wind class, plus a tally of the other sound sources heard.
* **f0 by colony × sex:** number of cages, median and IQR as measured, and
  f0 at 26 °C using the fitted temperature slope. The slope is 1.5 %/°C (the
  app's assumption) if temperature could not be fitted.
* **Colony model.** OLS of the cage's ln f0 on colony + sex + temperature.
  * The colony effect is in % with a 95 % CI from a **cluster bootstrap over
    cages**: 2000 resamples, stratified by colony × sex, seeded. A
    cluster-robust (CR1) CI is shown alongside.
  * Also reported: the temperature coefficient (%/°C), the male/female ratio
    and the residual SD (σ, for the next power calculation).
  * The reference colony is the alphabetically first code, unless
    `--ref-colony` names one.
  * Sensitivity analyses: session fixed effects (§4), and an air-density
    model when RH and pressure are on every trial. In one lab at one altitude,
    density varies mainly through temperature, so the two are nearly
    collinear there; separating them needs sites at different altitudes.
  * Balance table: temperature, ZT, age and feeding status per colony.
  * A warning if any colony × sex has fewer than 5 cages.
* **Phone f0 bias.** Each phone's f0 minus the mean across phones of the same
  trial (same insects). This exposes sample-clock errors: a −0.4 % clock error
  was recovered in the tests. Also the engine's f0 against the independent f0
  per model.
* **Device check.** Level of the 600 Hz tone per phone, drift between the
  first and last 5 s, and spread (5th–95th percentile). "Steady" means
  |drift| ≤ 3 dB and spread ≤ 6 dB. An unsteady phone most likely has gain control or
  noise suppression active (or the tone source moved); its range results are
  suspect until the check passes.
* **Warnings.** Missing covariates (count per column), clipping, sample-rate
  mismatch with the metadata, low or unusual sample rate, silent or very quiet
  files, DC offset, short files or windows, compressed (possibly lossy) source
  format, voice processing on or unknown, short room-only lead, an f0 spread suggesting
  mixed pitches (mixed sexes, or a harmonic picked where the fundamental is
  weak), self-whitened recordings, too few cages, inconsistent trial or phone
  fields, and file names that break the convention. Non-WAV files are
  skipped, with the conversion command.

**Validation of the tool** (`tests/lab-tool.test.js`, synthetic recordings
with known truth: two colonies 4 % apart, males 1.45×, 1.5 %/°C, two phones
with different noise and a −0.4 % clock error):

* colony effect recovered as +3.8 % [2.9, 4.5];
* temperature slope as 1.51 %/°C;
* male/female ratio as 1.446;
* d50 ordered as the phones' noise levels;
* zero events on empty controls;
* every planted data-quality problem flagged.

The statistics match reference values computed with `scipy`, and the f0
estimator reproduces `tune.js` frame for frame.

## 10. Biosafety

* **The lab's own biosafety rules and approvals govern every step.** This
  protocol adds no procedure beyond holding colony insects in cages near
  phones and, optionally, a free-flight release in an approved room.
* Colony insects only: sugar-fed, never blood-fed or infected for this
  protocol. No human or animal hosts.
* **Cages stay sealed throughout.** Cages are checked for holes before each
  session and carried in a secondary container between insectary and bench.
* **Free flight only in a room approved for loose adults:** door closed and
  marked, vents screened. Count the insects released and recaptured, and
  follow the lab's procedure for any that are not recaptured.
* **No insect leaves the lab, and none is released outdoors.** At the end,
  insects are returned to the colony or killed according to the lab's rules.
* Phones on the bench count as lab equipment for the session (surface wipe
  if the lab's rules require it).

## 11. Data terms

* **The lab owns and keeps the raw recordings and metadata.** The MosquitoNet
  team receives a copy for analysis.
* **Results go both ways.** Reports from `lab.js` and any further analysis are
  shared with the lab, and the lab can rerun them (the tool is in this
  repository).
* **Credit:** authorship and acknowledgement follow the contributions, agreed
  in advance. Publications or presentations using the data include the lab.
* **No public release** of raw recordings, metadata or results that identify
  the lab or its colonies **without the lab's written consent**. This
  includes this repository: lab data are not committed here.
* Recordings may capture voices. Staff stay silent during trials, and the
  `speech_tv` background is played from a broadcast file. A recording with
  identifiable speech of a person is not shared without that person's
  consent.
* Field data (§12): exact site coordinates stay with the field team. The
  metadata carries `lat`/`lng` to 2 decimals at most, which is enough for the
  engine's location prior.

## 12. Outdoor addendum

For the field team's breeding sites (*Culex* spp., *Aedes albopictus*). The
question is what the engine reports where mosquitoes really are, and what
else outdoors sounds like a mosquito to it. `docs/EVALUATION.md` already lists
non-biting midges among the known confounders.

**Sessions and timing.**

* *Culex* sessions start at dusk; the catalogue marks *Cx. pipiens* as
  night-active.
* *Ae. albopictus* sessions are in the late afternoon (the catalogue marks
  it as day-active; the field team's knowledge of local peak times decides).
* Record `start_time`; there is no `lights_on` outdoors.

**Paired sites.** Each visit records a `breeding_site` and a `control_site`
in the same hour. The control site has no known breeding water within a
chosen distance (100 m is suggested). This is a protocol choice: it does not
guarantee that the site is free of mosquitoes, because adults disperse.
Negative-control phones are placed only at control sites, away from the
breeding sites.

**Phones.**

* On a stake or tripod at a fixed height (about 1 m is suggested; note it),
  shaded, `mic_orientation` recorded.
* `distance_to_water_m` to the nearest breeding water.
* Recordings of 15 min (template: score 30–900 s). The team starts the
  recorders, then withdraws at least 10 m and stays silent. Passers-by speech
  is tagged `voices`.

**Wind.**

* Measure with a handheld anemometer at phone height for 1 min at the start
  and at the end; `wind_ms` is the mean of the two.
* Wind noise is broadband in gusts, so the report groups outdoor rates by wind
  class.
* A windscreen changes the acoustics. Either use the same one on every phone
  and in every session, or none; note which.

**Other sound sources.** Note every source heard, in `other_sources`, as
`;`-separated tags: `midges`, `crickets`, `cicadas`, `frogs`, `birds`,
`bees_flies`, `traffic`, `water`, `voices`, `aircraft`, `wind`, `other`.

**What was present.** Use the field team's usual methods: larval dipping
confirms breeding; an adult trap run the same evening, or a resting or
sweep-net collection afterwards, shows which adults were around. Record them in
`notes`. **No human landing catches** for this protocol.

**Covariates:** `temp_c`, `rh_pct`, `pressure_hpa` (station),
`site_type`, `wind_ms`, `distance_to_water_m`, `other_sources`, `light`, and
`lat`/`lng` at 2 decimals.

**Biosafety and permits.** No insects are collected or transported live
unless the field team's permits cover it. Sites on private or protected land
need the owner's or authority's permission.

## 13. Open questions for the lab

1. **Colonies:** origin, years and generations in culture, form within the
   *Cx. pipiens* complex (where known), and current rearing conditions. Can
   both be reared side by side under the same conditions for one generation
   before testing?
2. **Cages:** can all-mesh cages of about 8 cm diameter be made? If not, what
   is the smallest all-mesh cage, so the distance ladder can be adjusted?
3. **Temperature:** can the room be held at 22, 26 and 30 °C (or other
   set-points) on different days, and how stable is it over 3 hours? Could a
   set-point be repeated on a second day?
4. **Photoperiod:** lights-on time and the ZT window that suits sessions,
   given night-active *Culex*.
5. **Free flight:** is there a room approved for loose adults, and what is
   the recapture procedure?
6. **Phones:** which phone models are available, and may recorder apps be
   installed on them under institutional device policy? Which of them save
   WAV?
7. **Wing length:** can it be measured (it requires the insects after the
   session)?
8. **Data terms (§11):** who is the data custodian, and who signs off? What
   authorship do you expect?
9. ***Cx. perexiguus:*** when might a colony or field material be available?
10. **Trap surveillance:** contact and data format for the comparison
    designed in `docs/TRAP_VALIDATION.md`.

## References

Statistics used by `tools/real/lab-stats.js`:

* Wilson EB 1927, J Am Stat Assoc 22:209 — Wilson interval.
* Garwood F 1936, Biometrika 28:437 — exact Poisson interval.
* Firth D 1993, Biometrika 80:27 — penalised logistic regression.
* Heinze G & Schemper M 2002, Stat Med 21:2409 — profile CIs under separation.
* Cameron AC & Miller DL 2015, J Hum Resour 50:317 — cluster-robust inference.
* Alduchov OA & Eskridge RE 1996, J Appl Meteorol 35:601 — Magnus formula for
  saturation vapour pressure (used for air density).

Biology: as in `docs/EVALUATION.md` (Brogdon 1994; Cator et al. 2009; Gibson &
Russell 2006; Kiskin et al. 2021; Pennetier et al. 2010; Unwin & Corbet 1984;
Villarreal et al. 2017).
