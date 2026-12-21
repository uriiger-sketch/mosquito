# MosquitoNet — acoustic mosquito surveillance

**Turn a phone into a mosquito detector.** MosquitoNet listens through the
microphone for the wingbeat tone of mosquitoes (≈ 290–730 Hz plus harmonics),
and tells you when a mosquito is probably in the room. It also shows which
catalogued species the measured wingbeat is *consistent with*, labelled
unconfirmed: tested on recordings from other labs, the wingbeat could not tell
the species, or even the genus, better than chance, so the app names neither
(see [What sound can and cannot tell you](#what-sound-can-and-cannot-tell-you)).
Confident detections are added pseudonymously to a global map (with a coarsened
location, if the user allows location): as species where the app names one,
otherwise as "a mosquito was heard here" with no species at all — which, in
this version, is every detection.

- Installable PWA, no app store, no account. Works offline once loaded.
- All audio analysis runs on the device. **No audio is ever recorded or uploaded.**
- A catalogue of 12 species — the main malaria (*Anopheles*), dengue/Zika
  (*Aedes*) and West Nile (*Culex*) vectors among them — used as hypotheses for
  the measured wingbeat, with location-aware priors and local names; never as
  an identification. Six are refit to public lab recordings
  ([`docs/CATALOGUE.md`](docs/CATALOGUE.md)).
- A screening and awareness tool, not a replacement for traps or professional
  surveillance.

Live app: https://mosquito.charity (also https://uriiger-sketch.github.io/mosquito/)

---

## What sound can and cannot tell you

- **Presence** — whether a flying mosquito is audible — is what the app can
  detect, and it works best with the mosquito close to the phone in a quiet
  room. Further away, or with fans, music, TV or traffic, it misses mosquitoes
  or raises false alarms, and other small insects (e.g. non-biting midges) can
  sound the same.
- **Species, genus and sex** cannot be told from the wingbeat alone. Wingbeat
  frequency depends on temperature, on the individual, on the colony, on sex
  (males beat 1.4–1.6× faster) and on physiological state (age, feeding,
  circadian rhythm); the species' ranges overlap. A male *Culex* can be
  indistinguishable from a female *Aedes*, and colonies of one species recorded
  in different labs differ by as much as species do. Tested on held-out sites
  of public lab recordings, the identifier was no better than chance for the
  genus or the species, and none of the 186 species it would have named was
  right ([`docs/CATALOGUE.md`](docs/CATALOGUE.md)).
- So the app names neither. It leads with presence and the measured wingbeat,
  shows the species only as "consistent with: …" with their posterior
  probabilities, marked **unconfirmed**, and says plainly that sound can't tell
  the species or the genus ("Genus uncertain: …" when the candidates span
  genera). Disease information appears only for a claimed level, as a
  conditional ("If this is *Aedes aegypti*, it can carry …"); this version
  claims none. History exports carry `identification: acoustic_unconfirmed`
  and `taxon_level: presence` on every record.
- MosquitoNet is a **screening and awareness tool**. It does not replace traps,
  specimen identification or professional vector surveillance.
- Measured performance on real recordings, including the failures:
  [`docs/REAL_DATA.md`](docs/REAL_DATA.md).

## How detection works

1. **Capture** (`js/audio-engine.js`) — Web Audio at the device's real sample
   rate (44.1 kHz preferred, native-rate fallback), 8192-point spectra every
   4096 samples (~10.8 analyses/s).
2. **Detect** (`js/detector.js`) — a harmonic track-before-detect tracker
   follows up to four tonal tracks at once on a whitened spectrum. A track may
   vote only if it looks like a *flying insect*: continuous fundamental, smooth
   pitch, nothing below f0 and no harmonic comb from a lower-pitched source
   (voices, bees, flies, fans), fundamental-dominant harmonic series, no musical
   vibrato, and positive evidence of flight modulation (pitch/level wander
   beyond estimator noise). Steady lines are classified as machines and
   notched out.
3. **Identify** — a Bayesian posterior over the enabled species from the
   measured f0 (H1–H3, sub-bin precision), per-species wingbeat spread, the
   room temperature (wingbeats rise ≈ 1.5 %/°C: the user's thermometer reading
   if set, else an estimate from the local monthly climate, looked up on the
   device, else 26 ± 3.5 °C — [`docs/TEMPERATURE.md`](docs/TEMPERATURE.md)),
   location priors and a mild time-of-day prior.
   The app shows the leading candidates (and genera) with their probabilities
   as "Consistent with: …", always labelled unconfirmed — a hypothesis, not an
   identification (see above). One claims rule
   (`MosquitoClassifier.claimLevel`) decides whether a result names a species,
   a genus or only presence; its thresholds are set by nested grouped
   cross-validation against a pre-stated target (80 % precision at 5 %
   coverage, on held-out sites), and since no level met it, both are off.
4. **Confidence** — `confidence` is a calibrated probability that the track
   is a real mosquito (logistic model; Brier 0.044, ECE 0.058 on the
   synthetic test split; a burst detection carries 0.9 × its mean model
   score instead, not calibrated). The sensitivity level is the operating
   point: every detection the engine reports at it reaches the user, with
   no second threshold. Below 70 % it is a "Possible mosquito" — on the
   dial, in History, counted apart from detections, never shared, never a
   training step, and below 50 % shown without an alert; from 70 % "Mosquito
   detected" (through 3.5.0 a new event below 50 % was dropped silently, which
   hid 12 of 37 audible mosquito windows at level 2 and all of them at
   levels 4 and 5: docs/REAL_DATA.md, "Sixth round"). Finds ≥ 70 % are confident — shared with the
   map, as a species row where the public identification names a species and
   as a presence row otherwise (every find, in this version), and one training
   step for the shared model where the find names at least a genus (none in
   this version, so no model update is sent).

The engine ⇄ UI contract is documented at the top of `js/detector.js`.

## Accuracy — current status

Measured with the seeded evaluation harness in `tools/eval/` (full method,
tables and limitations: [`docs/EVALUATION.md`](docs/EVALUATION.md)). The
table is that full evaluation, of build `d79f1de` (October 2026); the engine
has changed since (catalogue refit, burst path, re-chosen level-3 burst
point), and so has the corpus, which draws each female at the catalogue
centre.

| Metric (synthetic test split, sensitivity 3) | Previous engine (`e46de8d`) | Build `d79f1de` |
|---|---|---|
| False alarms / hour, pooled over 33 adversary classes | 55.2 | **17.5** |
| P(detect), loud mosquito | 0.86 | **0.99** |
| Range at equal false-alarm rate | — | **≈ 1.6×** |
| Confidence calibration (Brier / ECE) | 0.225 / 0.190 | **0.044 / 0.058** |
| Reported frequency | catalogue value | **measured f0** |
| `analyze()` cost (mean, Node) | 5.6 ms | **2.5 ms** |

Re-run in full on the engine of `e8b82a2` (`npm run eval`, same split and
level, current corpus): **18.5 false alarms/h** pooled over the 33 classes
(16.1–21.3), P(detect) for a loud mosquito **0.99**, mean SNR50 −20.0 dB,
confidence Brier **0.060** / ECE **0.042**. On the 14 hard in-band
adversaries, false alarms fall at every step of sensitivity: 63, 41, 20, 8.6
and 3.4 per hour at levels 1 to 5 (the levels as they were then: since
December 2026 there are six, 0 to 5, levels 1 and 3 have other burst points,
and the full run has not been repeated; the quick check on seven tonal
classes counts 48, 20, 14, 9, 0 and 0 false alarms at levels 0 to 5). The
previous engine was not re-run on
this corpus, and `analyze()` cost depends on the machine, so neither is
compared here.

**On real recordings** ([`docs/REAL_DATA.md`](docs/REAL_DATA.md); HumBug/MozzBNN
phone recordings from CDC cultures, Tanzania and the DRC, plus two sources
never used for any choice: the ESC-50 everyday-sound benchmark and HumBug's
crowd-labelled Culex recordings). MozzBNN results are measured on **whole
recording sites held out** (`tools/real/splits.js`). Earlier figures split each
recording in time, first half for tuning and second half for testing, which
the HumBug group pointed out is optimistic; the old figures are kept in
`docs/REAL_DATA.md`, marked superseded.

- Everyday sounds (ESC-50, 49 classes): **3.06 false alarms/h** at the default
  sensitivity (10 events in 3.27 h; 95 %: 1.5–5.6), versus 7.35/h (4.0–11.0)
  for the previous engine. It was 1.84/h (6 events) until the default's burst
  point was re-chosen in December 2026 (next item).
- Real mosquito flight is mostly audible in **sub-second bursts**; the previous
  engine detected none of 53 min of CDC culture recordings. A burst-accumulation
  path with a plausibility model learned from the real recordings finds them.
  Its operating points form a ladder of **six sensitivity levels**, 0 ("Max")
  to 5. From version 3.6.0 the app preselects **level 1** (level 3 before; a
  saved choice is kept). "The default sensitivity" in the figures of this
  file still means level 3, the level they were measured at and the engine's
  reference level. Levels 0, 1 and 3 were chosen on these recordings under a
  rule stated beforehand: a level may raise no more false alarms on street,
  construction-site and speech audio than it did before, and is counted by the
  audible ten-second mosquito windows in which it reports the mosquito's own
  pitch (304 windows: 162 culture, 142 field). Scored by plausibility models
  that never saw the scored site:

  | Level | Windows found, of 304 | False alarms/h on that audio | Was |
  |---|---|---|---|
  | 0 "Max" (new) | 173 (57 %) | 43, a detection in 39 % of ten-second windows | — |
  | **1 (preselected by the app)** | **110 (36 %)** | **27** | 45 windows at 28/h |
  | 2 (unchanged) | 37 (12 %) | 18 | |
  | 3 (reference level; the app's default through 3.5.0) | 28 (9 %) | 9 | 17 windows at 9/h |
  | 4, 5 (unchanged) | 6, 3 | 5, 2 | |

  The points were chosen on all six sites. With the point also chosen
  without the scored site, the rule finds 163, 92 and 24 windows at levels
  0, 1 and 3 (at 45, 30 and 12 false alarms/h). The default gains little and
  still misses almost every culture-cup burst (5 of 162 windows); the gain is
  at levels 1 and 0, and level 0 is wrong often wherever there are voices,
  music or street noise, which the app says beside the control. Level 2 kept
  its earlier point because its candidates failed a regression test.
- The plausibility model ranks a mosquito track above a non-mosquito one with
  out-of-fold AUC **0.68** when whole sites are held out (0.60–0.74 per site),
  not the 0.78 published before. Refitting it under that scheme did no better
  on held-out data, so the shipped weights are unchanged.
- **Held-out, human-labelled test** (94 Culex flight episodes in 36
  recordings, never used for a choice): the default sensitivity detects
  **20.2 %** (19 episodes; 95 %: 11.5–29.3) vs 4.3 % for the previous engine;
  sensitivity 2 detects **37.2 %** (25.4–47.4), sensitivity 1 **50.0 %**
  (39.3–58.7; 38.3 % before its re-choice) and sensitivity 0 **67.0 %**
  (56.3–75.7), the last at 17.8 household false alarms/h on ESC-50.
- **Identification**, on public lab-colony recordings (HumBugDB, Abuzz,
  BioDCASE), whole sites held out, no location
  ([`docs/CATALOGUE.md`](docs/CATALOGUE.md)): genus balanced accuracy
  **31.9 %** (95 %: 5.8–41.1) and **33.3 %** (32.0–33.7) in the two bodies of
  data, against 33.3 % chance; species 2.4 % and 20.5 %, against 16.7 %. The
  earlier rule named a species for 186 of these clips and was right for none.
  So the app now claims neither a species nor a genus.
- Those cage recordings are dominated by **male** Culex (≈ 640 Hz, which a
  wingbeat alone cannot tell from a female *Aedes*). The identifier now models
  male wingbeats for every species and tells the user when a detection is
  probably a male (males don't bite). That model was added after looking at
  this set; with it switched off, detection on the set is unchanged.
- How uncertain this is: there are only three mosquito sites (two field, one
  culture), so each held-out figure rests on one or two sites and could differ
  widely at a new one. The burst points of sensitivities 0, 1 and 3 were
  chosen on all six sites (the table's figures are therefore in-sample for
  the point, held out for the model; the fully held-out estimate is given
  under it). Those of sensitivities 2 and 4 were chosen earlier on part of
  every MozzBNN recording, so their figures may be optimistic: a leakage-free
  choice failed a regression test at 2, and at 4 it raised more false alarms
  on hummed, sung and played notes than the default did. A stricter
  sensitivity must never do that; `npm run eval:quick` checks it at every
  step from 0 to 5. The levels are ordered by pooled counts, not nested:
  single sounds exist that one level reports and its more sensitive
  neighbour does not.
- The synthetic figures above are an upper bound; real-world performance must be
  re-measured on phone recordings of free-flying mosquitoes in bedrooms.
- Not yet measured on phones: battery use overnight, how often a normal
  bedroom reads "Noisy", and the distance at which a real mosquito is heard.
  Station mode's end-of-night summary measures the first two on the phone
  (battery where the browser can tell; Chromium, not Safari or Firefox), and
  its **Copy summary** text (counts per hour, no detection times, no place)
  is meant to be collected from field tests.
- Known weak spots: hummed notes, pop-music pads, AC units, traffic and small
  fans still produce false alarms (church bells and snoring occasionally, in
  ESC-50); at the default level a run of syllables near one pitch can add up
  to a burst detection (synthetic voiced speech, `npm run bench:quick`);
  non-biting midges are detected as mosquitoes; male mosquitoes are
  flagged but still counted;
  loud TV or speech masks a mosquito.

## Privacy

- No audio leaves the device; there is no account.
- A confident detection (≥ 70 %, once per detected insect) is uploaded at the
  level of its **public** identification (docs/CATALOGUE.md §6): a **presence
  row** — "a mosquito was heard here", with no species, name, disease, risk,
  genus or probabilities — unless that identification names a species, which
  this version never does. A presence row is sent with a shared location, at
  most one per minute per device — or, when location is off (refused or not
  available) and the phone has no fix at all, with only the country of its
  time zone and no point (app 3.8+). Both kinds carry the confidence, wingbeat
  frequency, signal-to-noise ratio, near/far estimate, app version and a
  location **snapped to a
  fixed ~2 km grid and moved by a secret per-device offset of up to ~1.5 km**
  (the same point for every report from that cell: no per-report jitter),
  so many reports from home never average back to the
  home — not even across wiped browser storage, except that a home within a few
  hundred metres of a cell edge can then alternate between two cells. Before anything is published the
  server adds a second secret offset and snaps to its ~5 km grid. A phone's
  public point stays the same each day, but the grid makes many phones share it.
- What the server publishes (`/log`, `/log.txt`, `/hotspots`) of a row: its
  time **to the UTC hour** only, and only once that hour (of its arrival) has
  ended — polling the public outputs no longer dates a detection to the minute,
  so it does not give a phone's bedtime, waking or nights away (nothing public
  moves before then, and the rows released together get shuffled public ids);
  the app version as major.minor; a **pseudonym per row** for presence rows
  (per UTC day for species rows), so the pseudonym no longer groups one phone's
  rows; and a ~5 km square on the presence map only while **3 phones on 3
  different networks** have been heard there within 30 days
  (`PRESENCE_MIN_INSTALLS`, `PRESENCE_WINDOW_DAYS`; the server counts a keyed
  tag of each sender's /24, never published, kept at most 30 days). A presence
  row shows a location only if its square was on the map when the row was
  published: rows published below the threshold stay without a location even
  after the square appears, so other phones joining never reveal where a phone
  was before. They are still counted in the totals. A phone's own detections
  are always drawn on its own map.
- The server keeps a row's stable device hash, eventId, exact time and sent
  location (and its network tag) for **30 days** (`RETENTION_DAYS`); after that the row is rewritten
  to what was published (the hour, the public point, the pseudonym) plus its
  acoustic fields and the room temperature, which, with no device hash left,
  no longer ties to a phone.
- It also carries the room temperature the identifier assumed and its source
  (manual, climate or default), to 0.5 °C. The server stores it for the
  operator's admin view but never publishes it. Whether a detection is
  uploaded, and everything it publishes, depend on shared data only — the sound,
  the shared point, the user's own settings (sensitivity, species toggles) —
  never on the precise fix, the native-species list at the fix or a manual
  reading (tests/presence-privacy.test.js):
  - a **manual** reading is kept and shared rounded to 0.5 °C, and never
    changes what an uploaded detection says: the published species, genus
    and probabilities are computed without it (the device keeps its sharper
    result);
  - a **climate** estimate is computed only at the coarsened, offset location
    the detection shares, never at the precise fix (none without a shared
    location), and the identifier's location priors (native range, time of
    day) and the native-species list use that same point; the climate data is
    bundled with the app and looked up on the device. With no shared location
    the published identification uses no location, no time of day and no
    native list;
  - the row's level is the published identification's, never the device's:
    a detection is a species row only where the published identification
    names a species, and a presence row otherwise, so a manual reading
    decides neither whether a detection is uploaded nor what it says. The
    confidence, too, is computed without it (the engine's range gate uses the
    default temperature);
  - what remains: a species row's probabilities can reveal which 0.5°
    climate cell the already-offset shared point lies in, about what the public coarse location
    shows anyway. See `docs/TEMPERATURE.md` §6.
- **Statistics context** (app 3.8+), private like the room temperature: each
  uploaded detection also carries the country of the phone's time zone, the
  device class (OS family, phone / tablet / desktop, browser family, installed
  or not — never a model or version), the sensitivity level, the audio sample
  rate and the UTC offset (for the local hour of the find). Each is a closed
  set; anything else is dropped. A row with a shared point carries no
  time-zone country: the server looks the country up at the point itself
  (`server_data/country-grid.json.gz`, Natural Earth, built by
  `tools/build_country_grid.py`); the time-zone country is sent, and used,
  only on a row without one. None of it is published: the
  operator sees it in the admin view, in per-country / per-device counts
  (`/admin/stats`) and in a CSV export (`/admin/export.csv`: no device hash
  or eventId, and each row's time, point and version only in their public
  form, since a downloaded file has no retention). After `RETENTION_DAYS` a
  row keeps only its country, OS and form factor (and its UTC offset if it
  has no point): the rest would fingerprint an install at its public point
  and link its rows again once the hash is gone.
- **Sharing can be switched off** (Settings → Share detections, app 3.10+; on
  by default, after the introduction has said what is shared). Off, no
  detection is reported or kept in the queue for later, no model update is
  sent, and the heartbeat carries neither the device ID nor the session.
- While the app is open it sends a heartbeat (no location: just that it is open).
  Small noise-added updates to the detector's model are shared only after
  training on a find whose genus or species the app names; this version names
  neither, so it trains nothing and sends no updates.
- Detection history is stored only on the device and can be exported (CSV or
  JSON, with the species marked `acoustic_unconfirmed`) or cleared.
- The operator's admin view (server `ADMIN_PASSWORD`, see `DEPLOY.md` → *Admin
  view*) shows the stored detections and the locations shared with them, as
  sent (as published, once older than `RETENTION_DAYS`); there is no list of
  connected or listening devices. Heartbeats carry no location.

## Map data

`map-data.json` is the map's layer of documented vector records, built by
`tools/build_map_data.py` and checked by `tests/map-data.test.js`. As of
December 2026 it holds 1,404 records:

- **258 curated sites** (WHO, PAHO, ECDC, CDC and the papers named in the
  script), eight of them first detections reported in 2025 and 2026: Iceland's
  first mosquitoes (*Culiseta annulata*, Kjós, October 2025), *Aedes albopictus*
  in Soyo (Angola) and on Saint Barthélemy, *Aedes aegypti* found breeding in
  east London (UKHSA, September 2026) and its eggs near Heathrow, its first
  reported introduction in Luxembourg (ECDC/EFSA, April 2026), and its first
  finds in Vacaville and Hayward, California (2026).
- **1,146 records of 2025 and 2026 from [GBIF.org](https://www.gbif.org)**, in
  85 countries: observations from surveillance programmes, collections and
  verified citizen science, and the status that ECDC/EFSA VectorNet gave each
  administrative region (shown at the region's centre and named "(region)").
  One record per species per half-degree square (three degrees for native
  species that are everywhere in their range), placed to about 1 km, with the
  province and country but never the locality. Each names its dataset; the 38
  datasets are listed in the file with DOI and licence, and the map shows the
  dataset and licence in every popup.

**A vector only where the disease is transmitted** (version 3.9.0). Being
present is not the same as spreading a disease: *Ae. albopictus* lives across
most of Europe, but dengue has appeared there only in isolated clusters. Each
record carries its country (`cc`) and, where the disease its species carries
is endemic or caught locally in most seasons of 2015–2025, that disease (`tx`:
malaria, dengue or West Nile fever; `focal` where transmission covers only
parts of the country). The areas are a curated, cited, deliberately
conservative table in `tools/transmission.py` (WHO World Malaria Report, WHO
and PAHO dengue surveillance, ECDC, CDC ArboNET), drawn as whole countries or
as boxes around the affected region; isolated outbreaks and malaria-free
certified countries are not listed, and species without proven field
transmission (*Ae. japonicus*, *Ae. vexans*, *Mansonia*, nuisance species)
are never marked. The map draws only marked records as vectors (327 of
1,404); the others appear as hollow grey rings only when the user switches
them on in the legend. `python3 tools/build_map_data.py --annotate` re-marks
the file after the table changes, without fetching anything.

Only records under **CC0 and CC BY 4.0** are included. Records under CC BY-NC
(most of iNaturalist and several national surveillance programmes) would add
about 1,390 squares and 48 countries, mostly in the Americas, Asia and
Australia; `--nc` adds them, and whether this project's use is non-commercial
is its owner's call. The records show where a species was looked for and
found: an empty area is not an absence.

```bash
pip install shapely
python3 tools/build_map_data.py --recent        # curated + GBIF 2025-2026 (needs api.gbif.org)
python3 tools/build_map_data.py --recent --nc   # ... including CC BY-NC records
```

## Repository layout

```
index.html               UI (design system, App, map, history, spectrogram)
js/species.js            species catalogue, regional priors, local names/disease
js/audio-engine.js       microphone capture
js/detector.js           detection + identification engine (pure DSP, runs in Node too)
js/climate.js            room temperature for the identifier: climate lookup + indoor model
assets/climate-normals.json  1991-2020 monthly land temperature normals (NOAA GHCN_CAMS, ~52 KB gzipped)
map-data.json            documented vector records for the map (tools/build_map_data.py)
sw.js                    service worker (network-first app code, cached tiles)
vendor/, assets/fonts/   self-hosted Leaflet and fonts (no third-party CDNs)
federated_server.py      Flask backend: detections, map hotspots, federated model
tools/eval/              accuracy evaluation harness + regression thresholds
tests/                   unit/contract tests, tests/server (pytest), tests/e2e (Playwright: detection + app↔server)
docs/EVALUATION.md       evaluation method and results
docs/TEMPERATURE.md      room-temperature conditioning: model, climate data + licence, privacy
tools/build_climate_data.py  rebuilds assets/climate-normals.json from the NOAA source
server_data/country-grid.json.gz  the server's country lookup (Natural Earth, public domain)
tools/build_country_grid.py  rebuilds it; tools/build_tz_country.py: the app's time zone → country table
docs/REAL_DATA.md        real recordings: sources, held-out results, findings
tools/real/              real-data fetch, tuning, training and held-out evaluators
native/                  App Store wrapper: the built site in a native iOS shell (Capacitor project + Xcode project)
appstore/                App Store launch checklist, listing text, App Privacy answers, review notes, screenshots
tools/build-native.sh    builds the site into native/www and syncs the Xcode project
privacy.html, support.html  the privacy policy and support pages the store listing links to
DEPLOY.md                backend and Pages deployment guide
OUTREACH.md              launch and outreach copy
```

## Development

No build step. Serve the folder over HTTP (the mic needs a secure context;
`localhost` counts):

```bash
npm run serve                      # http://localhost:8080
npm test                           # unit + engine contract tests (~15 s)
npm run eval:quick                 # accuracy regression gate (~30 s on 4 cores)
npm run test:e2e                   # real app in headless Chromium, WAV files as the mic
pip install -r requirements.txt -r requirements-dev.txt && pytest   # server suite
```

CI (`.github/workflows/ci.yml`) runs all of the above plus a Docker smoke
test; the GitHub Pages deploy only publishes after CI passes, and publishes
only the static site.

## App Store build (iOS)

The App Store app is the same site inside a native shell: `native/` is a
[Capacitor](https://capacitorjs.com) project whose iOS app serves the build of
`tools/build-site.sh` from its own bundle (`capacitor://localhost`) — no remote
code, no service worker. Inside it (`NativeApp` in `index.html`) the page takes
its position from the shell's location plugin, so iOS asks once and in the
app's name; the shell keeps the screen on for station mode; and the install
instructions, other platforms' steps and the operator console are not shown.
The backend accepts that origin for writes, never for `/admin/*`.

```bash
npm ci && (cd native && npm ci)    # Node 24+ for the Capacitor CLI
BUILD=1 tools/build-native.sh      # site → native/www → Xcode project; version X.Y.<BUILD>
open native/ios/App/App.xcodeproj  # on a Mac: sign, run on a device, archive, upload
```

`.github/workflows/ios.yml` compiles it for the simulator, unsigned, on every
change to the wrapper. Everything else — what is done, what only the account
holder can do, the listing text, the App Privacy answers and the notes for App
Review — is in [`appstore/README.md`](appstore/README.md).

## Deployment

See [`DEPLOY.md`](DEPLOY.md). In short: the PWA deploys to GitHub Pages from
`main`; the backend runs anywhere Docker or a Python 3.12 buildpack runs, with
`DATA_DIR` on a persistent volume. The app calls the backend endpoints in
`SERVER_URLS` in order (overridable with the repository variable `SERVER_URLS`,
no code change); if it shows "Offline", see *The app shows "Offline"* in
`DEPLOY.md`.
