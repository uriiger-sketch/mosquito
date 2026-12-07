# Room temperature and the species identifier

A mosquito's wingbeat frequency rises with temperature, by about 1–2 % per °C
(Unwin & Corbet 1984, *Physiol Entomol* 9:115; Villarreal et al. 2017,
*J Med Entomol* 54:1116). Across a normal range of room temperatures that
shift is as large as the gap between neighbouring species in the 515–670 Hz
cluster. Until now the identifier averaged over an assumed room temperature
of 26 ± 3.5 °C. It now uses the temperature of the room when it has one.
This follows a point made by Prof. Eamonn Keogh in his published work and
in correspondence (condition wingbeat frequency on temperature, or more
exactly on air density), and by Prof. Jörg Albert.

## 1. Model (js/detector.js `SpeciesModel`, js/species.js `WINGBEAT_MODEL`)

**Female wingbeat frequency.** For species *s* the female wingbeat f0 is
log-normal. Its mean is the catalogue frequency f_s at T_REF = 26 °C, shifted
linearly with temperature:

```
ln f0 | s, T ~ N( ln(f_s · (1 + β_s (T − T_REF))),  cv_s² + (β_s σ_T)² + MEAS² )
```

The terms are:

- **β_s** is `freqTempCoef`, the fractional change per °C. The default is 0.015/°C for every species.
- **cv_s** is `freqSigma / freq`: within- plus between-colony spread, 0.09–0.25 for the species refit to public recordings, 0.116 for the others (docs/CATALOGUE.md §4); 0.06 only for an entry without `freqSigma`.
- **MEAS** is 0.004, the f0 estimator's own error.
- **T** and **σ_T** are the room temperature and its uncertainty.

**Males.** The mean is the female one plus ln r, r the genus' published male/female ratio (`maleRatio`: *Anopheles* 1.44, *Aedes* 1.60, *Culex* 1.51, *Toxorhynchites* 1.00, others 1.53). The variance gains 0.10² (docs/CATALOGUE.md §3).

**What is given as T and σ_T:**

| Source | T | σ_T |
|---|---|---|
| none (default) | T_MEAN = 26 | T_SD = 3.5, the previous behaviour |
| `ctx.tempC`, `ctx.tempSD` | the value given | the SD given |

Giving only one of the two, a non-finite value or σ_T ≤ 0 counts as "none".
Without a temperature the arithmetic is bit-for-bit what it was before. A test
compares every posterior against a verbatim copy of the old code
(`tests/temperature.test.js`).

Treating T as Gaussian and β as linear makes the temperature term add
(β σ_T)² to the log variance. That is exact for the mean shift and a
first-order approximation for the spread. At 1.5 %/°C and |T − 26| ≤ 14 °C
the linear factor stays between 0.79 and 1.21.

**Engine API.** These are additive and documented in the contract header of
`js/detector.js`:

- `MosquitoClassifier.setTemperature(tempC, tempSD, source)`:
  - Accepts 10 ≤ tempC ≤ 40 and 0 < tempSD ≤ 10, with `source` 'manual' or 'climate'.
  - Anything else, including `setTemperature(null)`, clears it back to the default.
- Every `Detection` reports `tempC`, `tempSD` and `tempSource` ('manual' | 'climate' | 'default').
- `MosquitoClassifier.context({ temperature })` returns the context `analyze()`
  evaluates the posterior in; `{ temperature: false }` leaves the temperature out.
- `MosquitoClassifier.identify(f0, ctx)` returns a Detection's identification
  fields (species, genus, taxonLevel, posterior, …) for f0 in a given context,
  by the same rules. The app uses it for the published identification (§6).

**Air density (TODO in js/species.js).** Air density, not temperature as such,
sets the aerodynamic load.

- Indoors, temperature is the main driver of density. That part is already
  inside β, which was measured in ordinary air at different temperatures.
- Density from altitude is not modelled: about −10 % per 1000 m.
- Density from weather is not modelled either: about ±3 % with pressure systems.
- We found no verified mosquito-specific coefficient for f0 against density at
  constant temperature, so none is used. A made-up one would bias every
  highland identification.
- Once one is measured (lab sessions with logged temperature and pressure), it
  belongs in `WINGBEAT_MODEL`, with an extra variance term in `SpeciesModel._params`.

## 2. Where the temperature comes from (js/climate.js, index.html)

The sources are tried in priority order:

1. **Manual**: Settings → Advanced → Room temperature → "Set".
   - Accepted from 10 to 40 °C, kept to the nearest 0.5 °C: a typed 23.7
     becomes 23.5, and the field shows the kept value once it is left. A value
     saved by an older version to 0.1 °C is rounded the same way when loaded.
     The reading's own SD is 1 °C, so nothing is lost, and a distinctive value
     cannot single out one user's reports (§6).
   - Used with σ_T = 1 °C, which allows for a room thermometer read by the user.
   - The app has no unit setting, so it is in °C only.
   - The setting persists in `localStorage` (`tempMode`, `tempC`) and overrides everything else.
   - Out-of-range input shows an error and keeps the last valid value.
   - Choosing "Set" without a value changes nothing until a reading is typed,
     because an estimate is not a measurement.
2. **Climate** (the default "Auto" mode, once the location is known). The
   long-term monthly mean outdoor temperature, interpolated to today, is turned
   into a night-time room temperature by the indoor model in §4. It is looked
   up at the point the device's detections share (the ~2 km grid cell moved by
   the install's secret offset: `FederatedLearningClient.sharedPoint`), never
   at the precise fix (§6). The two are at most ~3.5 km apart (half a grid
   cell's diagonal, with the hysteresis that keeps an install in its cell,
   plus the ≤ 1.5 km offset; 3.47 km at the equator).
3. **Default**: N(26, 3.5²), the engine's built-in assumption, used with no
   location, with no shared point (a browser that cannot keep the secret
   offset shares no location at all), outside the data, or when the data
   cannot be read.

The app re-applies the temperature on every location fix, once a minute, and
whenever the setting changes.

## 3. Climate data (assets/climate-normals.json, tools/build_climate_data.py)

**Dataset.** CPC Global Land Surface Air Temperature Analysis (GHCN_CAMS),
version 3.01.

- Monthly, 0.5°, land only; Antarctica is not included.
- Produced by NOAA NCEP Climate Prediction Center.
- Distributed by NOAA Physical Sciences Laboratory:
  - file: `https://downloads.psl.noaa.gov/Datasets/ghcncams/air.mon.mean.nc`
  - sha256 `8dbe8e8c…70802b`, recorded in full in the data file
  - page: https://psl.noaa.gov/data/gridded/data.ghcncams.html
- Citation: Fan, Y. & van den Dool, H. (2008), *A global monthly land surface
  air temperature analysis for 1948–present*, J. Geophys. Res. 113, D01103,
  doi:10.1029/2007JD008470.

**Licence.** It is a work of the US Government (NOAA) and not subject to
copyright in the US (17 U.S.C. §105).

- The netCDF file carries no usage restriction.
- PSL asks users to acknowledge PSL and cite the dataset. The data file's
  `source` block and this page do both.
- **Open item:** the PSL dataset page itself could not be fetched from the
  build environment. Its "Restrictions" line should be confirmed once by hand.

**Why this dataset.** Its public-domain status is the clearest. It also covers
the 1991–2020 WMO normal period at 0.5°.

- We compared it with University of Delaware v5.01 (1981–2010 normals).
- The two disagree by an RMS of 2.7 °C over land (mean +0.7 °C).
- That disagreement is one reason the indoor SD is never below 2.5 °C.

**Processing.**

- Normals are 1991–2020 monthly means.
- A cell is kept only if every month has ≥ 24 of the 30 years. That leaves 68 529 land cells.
- Values are stored as the annual mean on the 0.5° grid plus 12 monthly
  anomalies on a 2° grid, both quantised to 1 °C.
- On the device, the anomaly is interpolated bilinearly between valid 2° blocks.
- Each row is a string with one printable character per cell, delta-coded; a
  space means no data.

**Size and accuracy.**

| | |
|---|---|
| Raw | 326 KB |
| Gzipped | 52 KB |
| Reconstruction error against the full 0.5° monthly normals | RMS 0.53 °C, 99th percentile 1.6 °C, worst cell 10.5 °C (a steep mountain edge) |

- Both hosts (GitHub Pages and the backend) serve it gzip-compressed.
- It is plain JSON because the backend's static whitelist serves `.json`.

**Lookup.**

- Monthly means are read as mid-month values and interpolated linearly by UTC
  date, so December wraps to January continuously.
- A point off the land grid (coast, small island) uses the nearest land cell
  within 2 cells (≤ 1°).
- Open sea, Antarctica and other points without data get no estimate, and the
  default is used.

**Delivery and offline use.**

- The file is fetched from the app's own origin, so there is no third-party request.
- It is fetched only in Auto mode once a shared location is known, in idle
  time, never during start-up. A failed fetch is retried at most every 5 minutes.
- A damaged file (bad regeneration, corrupted cache entry) never stops
  listening: one whose structure is unusable (no grid origin, a row that is not
  a string) is refused on load, a lookup that fails or decodes to impossible
  values (outside −90…60 °C) returns no estimate, and `App.applyTemperature`
  catches anything else. In each case the default is used.
- The service worker precaches it, so it works offline.
- No CSP change was needed: `connect-src 'self'` already allows it.

## 4. Indoor model (js/climate.js `ROOM_TEMP`, `roomTempFromMonthly`)

Mosquitoes are mostly heard at night, indoors, in bedrooms. None of the
following numbers is fitted to data. They are stated assumptions, and the SD
is deliberately wide.

- **Unconditioned room:** T_free = T_out + 1.5 °C. Here T_out is the 24-h
  climatological mean for the date. Thermal mass and occupants keep a room at
  night near, and slightly above, the daily mean outdoors.
- **Heating:**
  - P(heated) = 1 / (1 + exp((T_coldest − 10) / 3)), where T_coldest is the
    location's coldest monthly mean. Half of homes are heated where the coldest
    month averages 10 °C.
  - A heated bedroom is kept at ≥ 19 °C.
- **Air conditioning:** 10 % of rooms are cooled to ≤ 26 °C when T_free is above that.
- **Mixture:** heated or not and cooled or not are combined and moment-matched
  into one Gaussian:
  ```
  mean = T_free + P_heat·max(0, 19 − T_free) − 0.1·max(0, T_free − 26)
  var  = 2.5² + P_heat(1 − P_heat)·max(0, 19 − T_free)² + 0.1·0.9·max(0, T_free − 26)²
  ```
  The 2.5 °C base SD covers:
  - climatology against this house's site, including elevation inside a 0.5° cell;
  - this year's weather against the 30-year normal;
  - differences between houses and between rooms;
  - the GHCN/UDel disagreement above.
- **Clamp:** the result is clamped to 10–40 °C. The distance moved is added to
  the SD, and the SD is capped at 6 °C.

Examples (15 January and 15 July):

| Place | Outdoor Jan / Jul | Room Jan | Room Jul |
|---|---|---|---|
| Jerusalem | 11.1 / 27.3 | 15.3 ± 4.0 | 28.4 ± 2.6 |
| Kinshasa | 25.5 / 22.5 | 26.9 ± 2.5 | 24.0 ± 2.5 |
| Oslo | −1.7 / 16.8 | 18.6 ± 3.7 | 19.0 ± 2.5 |
| London | 5.5 / 17.1 | 16.8 ± 5.3 | 18.9 ± 2.5 |
| Delhi | 16.1 / 32.8 | 17.8 ± 2.5 | 33.5 ± 3.5 |
| Bangkok | 27.0 / 30.0 | 28.2 ± 2.6 | 30.9 ± 3.0 |

The outdoor values are means over the 0.5° cell. Jerusalem's cell includes
lower, warmer ground than the city, which is about 9.5 °C in January.

## 5. What the user sees

**Settings → Advanced → Room temperature:**

- **Auto** (default). The help text reads, for example: "Auto: about 28 °C
  (± 3), estimated for a room at night from this month's climate at the coarse
  location your detections share, never your exact position." Before a
  location is known it reads: "Auto: 26 °C (± 3.5) until your location is
  known…"; in a browser that keeps no site data: "… no location is shared and
  no climate estimate is made."
- **Set.** A °C field (10–40, step 0.5):
  - With a valid value: "Using 22.5 °C, as entered (to the nearest 0.5 °C).
    Your detections share it to 0.5 °C with the service's operator only; it
    never changes the species shown on the public map."
  - Invalid: "Enter a room temperature from 10 to 40 °C."
- About → Privacy says the same in its "Room temperature" item.

**History, CSV and JSON export.**

- Every detection records `tempC`, to 0.1 °C (a manual reading is already
  kept to 0.5 °C), and `tempSource` (manual | climate | default).
- History, the exports and the result card keep the device's own,
  temperature-conditioned identification, also with a manual reading.
- They appear in the JSON export and as the CSV columns `temp_c`, `temp_source`.
- A refined detection updates them.

## 6. Server and privacy

**What is uploaded.** `/detection` accepts two optional fields:

- `tempC`: a number from 0 to 50, stored rounded half-up to 0.5 °C.
- `tempSource`: one of `manual`, `climate`, `default`, case-insensitive.

**How the server handles them.**

- Invalid values are dropped like any optional field and listed in `dropped`.
  The detection is kept.
- Valid values are stored with the detection and survive restarts. They are
  visible in the operator's admin view. After `RETENTION_DAYS` (30) a stored
  row loses its device hash, eventId, exact time and sent location
  (DEPLOY.md); `tempC` and `tempSource` stay with it as science data, which,
  with no device hash left, no longer ties to an install.
- They are **never published**: not in `/log`, `/log.txt`, `/hotspots` or the
  map, because the public row is an allowlist.

**The temperature value itself.** The client sends:

- `manual`: the user's own reading, kept to 0.5 °C. It is not derived from the location.
- `default`: the constant 26.
- `climate`: the estimate the identification used, which was computed **at the
  coarsened, offset location that the detection shares**, never at the
  device's precise fix (`App.currentTemperature`).
  - It is therefore a deterministic function of the shared point and the
    date. Anyone holding the shared point could compute it.
  - A value from the precise fix could, near the edge of a climate grid cell,
    reveal which side of the edge the home is on.
  - A detection without a shared location sends no climate temperature at all.

**The published identification.** A species row carries the species, genus
and top-3 species probabilities (`posterior`, to 3 decimals), and the model is
open source: whatever the probabilities were conditioned on can be read back
from them. (A presence row, below, carries none of them.) So they are computed from shared data only
(`FederatedLearningClient._publicIdentification`, with the engine's
`identify()`, so species, genus and probabilities agree):

- **Location priors.** The identifier's native-range and time-of-day priors,
  and the list of native species that decides which species are enabled, use
  the shared point too (`App.priorLocation`), not the fix. The native ranges
  are drawn at the scale of degrees, so the ≤ ~3.5 km shift changes nothing a
  user notices.
- **No shared location** (a browser that cannot keep the secret offset). The
  device then evaluates its priors and its native list at the fix, for its own
  results only. The published identification uses none of that: no location
  prior, no time-of-day prior and no native list, only the species the user
  turned off. Two fixes either side of a native range's edge publish the same
  row.
- **Climate and default.** The published identification is the device's own:
  it already depends on shared data only.
- **Manual.** The published species, genus and probabilities are computed for
  the same wingbeat and context **without** the temperature (the default
  26 ± 3.5 °C). Otherwise a distinctive reading such as 23.7 °C could be read
  back from the probabilities and link one user's public rows across days
  (species rows carry a pseudonym per UTC day, presence rows one per row:
  neither links days, a readable reading would). The device keeps the sharper, conditioned
  result for its own display, History and exports. The reading itself is kept
  and shared to 0.5 °C, and only the operator sees it.

**Species rows and presence rows** (docs/CATALOGUE.md §6). A detection is
uploaded at the level of its **published** identification, never the
device's (`FederatedLearningClient.publicRow`): a species row where that
names a species (`FederatedLearningClient.speciesLevel`: the engine's
`taxonLevel`, `MosquitoClassifier.claimLevel`, top species probability
≥ `SPECIES_P`), and otherwise a presence row — no species, name, disease,
risk, genus or probabilities. The gate is the same for every temperature
source: peak confidence ≥ `CONF_UPLOAD` (0.70), once per event, with the
upload cooldowns, and, for a presence row, a shared location.

**This build claims no species** (`SPECIES_P` and `GENUS_P` are off: no level
met its held-out target, docs/CATALOGUE.md §5), so every confident detection
with a shared location is uploaded as a presence row, whatever the
temperature source, and nothing it says depends on the temperature:

- A presence row has no identification for a reading to shape.
- Its acoustic fields — `confidence`, `range`, `snr`, `f0` — come from the
  engine's track statistics. The confidence used to depend on the assumed
  temperature: the engine's species-range gate, which drops a track whose f0
  is outside every enabled species' band, ran at that temperature, and the
  tracks it dropped changed the busyness and votes that the confidence is
  computed from (and whether a detection existed at all). The range gate now
  runs at the default temperature (js/detector.js `analyze`), so these fields
  are identical for manual, climate and default temperatures and any reading;
  the identification itself still uses the temperature.
- A lost track rejoins its insect's event by wingbeat (± 10 %), no longer by
  the best genus, which depended on the temperature.

**A build that claims species.** The tests run the rule with the earlier
threshold (0.6) and the refit catalogue:

- With a shared location and Auto or the default the two identifications are
  the same, so a detection is a species row exactly when the device names a
  species.
- With a manual reading the published identification lacks the reading's
  sharper evidence and is sometimes only genus-level (with the earlier
  catalogue 23–33 % of the device's species-level identifications, by place,
  for wingbeats from 250 to 800 Hz at 22–30 °C; with the refit, 37 % in
  Bangkok and 6–7 % in Rome and Miami, at threshold 0.6 and no time-of-day
  prior). Such a detection is uploaded as a presence row: naming the species
  would name one the public data does not support, and would mark the row as
  coming from a phone with a manual reading. Conversely, a detection the
  device leaves below species level is still a species row if the published
  identification names one. Until 3.3 the first case was not uploaded at all,
  so whether a row existed carried one weak bit about the reading; that bit
  is gone.
- With no shared location the published identification uses no location, so
  it is more often genus-level; such a detection is a species row only where
  it still names a species, and otherwise not uploaded (a presence row needs
  a location).

**What can still be inferred (accepted).**

- The probabilities of a species row can reveal which 0.5° climate cell
  (about 55 km) the already-offset shared point lies in, and which side of a
  native-range boundary it is on. The public coarse location (the server's
  own offset and ~5 km grid on top of the shared point) nearly gives that
  anyway. A presence row has no probabilities.
- A manual reading changes neither whether a detection is uploaded nor any
  field of the row, so a row does not show which source its phone used (only
  the operator sees `tempSource`). In a build that claims species, Auto
  (climate) and the default can give different levels for one wingbeat; both
  are computed from shared data.
- The enabled species (the user's own species toggles, and the native list
  from the shared point) limit which tones count as mosquitoes at all, as
  they limit what the device can detect.

**Tests.** `tests/presence-privacy.test.js` (the engine's acoustic fields are
identical across temperature sources, readings and places; a session's rows
are identical across Auto, default and manual 16–34 °C and across two precise
fixes in one shared cell; the grid cell moves only with a queued row; one
event, one row; no federated update without a label),
`tests/temperature-privacy.test.js` (this build's claims policy uploads every
confident detection as the same presence row, for any pitch, room, place and
time of day; the climate is looked up only at the shared point, even 30 m
from a climate-cell edge; the published identification with a manual, climate
or default temperature and without a shared location; with manual readings
from 22 to 30 °C the reading never decides whether a row is sent or what it
says; with no shared location two fixes either side of a native range's edge
publish the same rows; the 0.5 °C step) and `tests/location-privacy.test.js`
(`sharedPoint` is exactly the report's location, to 4 decimals — there is no
per-report jitter — null when storage throws, and moves the grid cell only on
a report; a presence row's exact fields).

**Data file.** The climate data is fetched from the app's own origin and
looked up on the device. No third party, and no request carries the location.

## 7. What is and is not validated

**Validated, by tests:**

- **Implementation:**
  - The posterior is unchanged without a temperature, bit for bit.
  - Direction and exact magnitude of the shift: a hot room raises every
    species band by the factor 1 + β(T − 26).
  - Range checks and clearing.
  - The Detection fields.
- **Climatology:** plausible values for Jerusalem January and July, Kinshasa,
  Oslo January, Sydney and Yakutsk. Sea, poles, Antarctica and bad input
  return null. Coastal fallback and longitude wrap work.
- **Indoor model:** stays in range and moves the right way.
- **Damaged data:** a file without a grid origin, with rows that are not
  strings, or with impossible values is refused or gives no estimate, and
  never throws (`tests/temperature.test.js`).
- **Privacy:** see §6.
- **App (Playwright):**
  - The Auto → climate → classifier → History/CSV/JSON path, on a pinned date
    (Bangkok, 6 December: exactly the estimate at the shared point, ≈ 28.3 ± 2.6 °C).
  - The manual setting saves, survives a reload and overrides the climate.
  - The built site serves the data offline from the service worker, with no CSP violations.
  - Damaged climate data: listening starts and restarts, at the default temperature.
  - The detection tests (`detection.e2e.js`, `site.e2e.js`) pin the room
    temperature to 26 °C (set by hand) and the clock (23:00 local solar time).
    In Auto their (unclaimed) best match would follow the date and hour.
- **Server:** pytest covers validation, storage, restart, admin and non-publication.

**What it is worth, on synthetic data only.** Run
`node tools/eval/temperature-gain.js`. It measures the bare f0 posterior:
females of all 12 species, no location prior, using the evaluation's own
ground-truth population, where β varies per species within 1–2 %/°C and is
unknown to the identifier.

| Rooms | no temperature | estimate ± 4 | estimate ± 2.5 | thermometer ± 1 |
|---|---|---|---|---|
| eval corpus, N(26, 3²) | 42.3 % | 39.8 % | 44.5 % | 48.0 % |
| wide, U(16, 34) | 33.9 % | 39.3 % | 44.0 % | 47.4 % |

These are top-1 species accuracy with the refit catalogue (docs/CATALOGUE.md;
with the earlier one: 47.9 / 43.5 / 50.3 / 56.4 % and 35.7 / 43.3 / 49.9 /
55.9 %). The refit's wider, between-colony spreads leave less for the
temperature to sharpen. On real recordings from other labs the identifier is
at chance for the species and the genus (docs/CATALOGUE.md §5), so none of
this is an identification the app claims. Two things follow:

- A thermometer reading is worth about 6–14 points (on synthetic data).
- A climate estimate helps a lot wherever rooms are far from 26 °C. Where the
  old 26 ± 3.5 °C assumption already fits, an estimate whose error is ±4 °C
  makes things worse.
- **The value of the climate estimate therefore rests on its error, which has
  not been measured.**

The full evaluation (`npm run eval:quick`) is unchanged, because its trials
pass no temperature.

**Not validated:**

- **β itself.** 0.015/°C is a mid-literature value used for all species. It
  has to be measured per species in the planned lab sessions, by recording f0
  with a logged room temperature, and ideally pressure as well (see air
  density above).
- **The indoor model.** None of its numbers is fitted: heating probability,
  setpoints, AC share or the night offset. It should be checked against
  logged bedroom temperatures from field users. Recording `tempC`/`tempSource`
  with every detection is the first step. A user-entered thermometer reading
  next to the climate estimate would give its error directly.
- **Real recordings.** No real recording with a known room temperature has
  been evaluated yet.

## 8. Rebuilding the data

```
/home/user/.mn-venv/bin/python -I tools/build_climate_data.py                # downloads ~190 MB once to tools/.cache/
/home/user/.mn-venv/bin/python -I tools/build_climate_data.py --source air.mon.mean.nc
```

The build needs numpy and netCDF4. It prints the cell count, the size and the
reconstruction error, and records the source, sha256 and retrieval date in
the output.
