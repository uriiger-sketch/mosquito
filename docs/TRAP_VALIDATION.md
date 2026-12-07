# Comparing app detections with national trap surveillance — design

**Status: design only.** Nothing in this document is built or running. The
aggregated export in §8 is built only after a formal agreement with the
Ministry of Health. All trap data, trap-site locations and schedules belong to
the Ministry and are used only as that agreement allows.

## 1. Question, and what a comparison can show

Does the app's detection rate rise and fall with the mosquito abundance that
the national adult-trap network measures, across sites and across weeks?

The two instruments measure different things:

* **Traps** count insects drawn to the trap's lure and caught over the trap
  period. For lured traps these are mostly host-seeking females, identified
  to species.
* **The app** counts flight tones within its acoustic range (d50 from
  `docs/LAB_PROTOCOL.md`). That includes males, which the app counts as
  mosquitoes. Most identifications are at genus level.

So the comparison is about **association, not agreement**. A strong
association supports using app detections as an index of relative abundance.
Even then, app counts cannot be converted into trap-equivalent numbers.
Comparisons are made **genus to genus**: app *Culex* events against trap
*Culex* counts, and likewise for *Aedes*. The primary genus is fixed before
the data are seen, once the trap programme's species composition is known.

## 2. Prerequisites

1. **Lab results** (`docs/LAB_PROTOCOL.md`): d50 per phone model, the false
   alarms seen in the lab, and the colony and temperature f0 results that
   support the identifier.
2. **Outdoor results** (LAB_PROTOCOL §12): event rates at breeding vs control
   sites, and how wind, midges and other sources affect them.
3. **A fixed engine for the season.** The app is a PWA that updates itself.
   Every History export and every upload carries `APP_VERSION`. Engine
   changes during the study are announced, the affected weeks are marked, and
   the analysis is stratified by version.
4. **A formal agreement with the Ministry** covering:
   * access to trap counts and site locations;
   * purpose, retention and publication rules;
   * who may see what.
5. **Ethics and privacy review** of the volunteer and staff arrangements, as
   the participating institutions require.
6. **Logistics:** phones, power, enclosures, and staff time for weekly
   exports.
7. **Trap programme details** (§10): trap type and lure, nights per week,
   identification level, data format.

## 3. Design A — co-located phones at trap sites (primary)

**Sites.**

* A subset of trap sites, stratified to span expected abundance (using
  earlier seasons' counts if the Ministry shares them) and habitat.
* One phone per site, of the same model at all sites if possible, otherwise
  with model as a covariate. Run by programme staff or opt-in volunteers who
  agree in writing.

**Phone-nights matched to trap-nights.** The phone listens from trap set-up
to collection on every trap night, at sensitivity level 3 (the default), the
same on every phone.

**Placement pilot.** Fan-driven traps make noise. Before the season, the trap
noise is measured in the lab:

* The trap runs in a room without mosquitoes, with phones on a recorder app at
  0.5, 1 and 2 m (LAB_PROTOCOL §7).
* The recordings are analysed with `tools/real/lab.js`, which gives events per
  hour and the 400–900 Hz band level.
* The site distance is the closest at which the trap produces no events and
  the band level stays within 3 dB of the room without the trap. The 3 dB
  margin is a protocol choice.

**Enclosure.**

* Weather and theft protection with an acoustically open (mesh) front.
* Its effect is measured first, by a lab range block with the phone inside
  the enclosure as an extra phone condition.
* Shaded: phones in sun or heat throttle or shut down.

**Power.** While listening, the app holds a screen wake lock. Its analysis
loop is driven by screen refreshes (`requestAnimationFrame`), which browsers
pause for hidden pages, so the page must stay visible. A night of listening therefore
needs mains power or a power bank sized for a full night with the screen on.
The pilot checks this.

**Data from each phone.** The app's on-device History export (JSON) contains:

* **events:** time, genus or species, confidence, f0, range class, SNR, and
  location rounded to 0.01°;
* **sessions:** start, end and number of detections;
* the app version.

History keeps the most recent 500 events and 100 sessions, so it is exported
**at least weekly**, and more often when counts are high. Sessions shorter
than 5 s are not kept, and a session cut off when the browser is killed may
not be stored. **A night with no session record is missing data, not a
zero.**

**Effort.** Listening hours are the session time overlapping the trap night.
The app rate is events per listening hour.

**Units.** The base unit is the phone-night (events, listening hours) matched
to its trap-night (count per genus or species). These are aggregated to the
**site-week**: trap count and trap-nights, app events and listening hours.

## 4. Design B — community phones at cell level (secondary, exploratory)

This design uses what the server already receives; the app is not changed.

**What the server has:**

* Uploads of confident detections (confidence ≥ 0.7), once per detected
  insect: species rows (at most one per species per minute per device) where
  the app names a species, and otherwise presence rows — "a mosquito was
  heard here", no taxon, at most one per minute per device, only with a
  location (docs/CATALOGUE.md §6). Since the claims policy of
  docs/CATALOGUE.md no level is claimed, so every upload from 3.3 on is a
  presence row; Design B then compares presence counts, not genera.
* Each upload is placed at the device's 0.02° grid cell (≈ 2.2 km), shifted
  by a fixed per-install offset of up to about 1.5 km.
* Heartbeats carry **no location**, so there is no listening-effort
  denominator per cell.
* The private log keeps the stable device hash for the operator only.

**What can be compared:** counts of confident detections, and of distinct
contributing devices, per cell and week, against trap counts in the same
cell.

* The location fuzzing is comparable to the cell size, so cells must be
  coarse: the server's 0.05° grid (≈ 5.5 km north–south), or a buffer around
  each trap.
* Detections per contributing device is only a crude effort proxy.
* Volunteers self-select.

The result is therefore descriptive, and it is subject to the ecological
fallacy. It is only done through the aggregated export (§8).

## 5. Analysis plan (fixed before data are seen)

**Primary model (Design A): negative-binomial GLMM of trap counts.** For site
*s* and week *w*, with Y the trap count of the primary genus:

```
Y_sw ~ NegBin(μ_sw, θ)
log μ_sw = log(trap-nights_sw) + β0 + β1 · log(r_sw + c)
           + Σ_{k=1,2} [a_k sin(2πk·w/52) + b_k cos(2πk·w/52)] + u_s,
u_s ~ N(0, τ²)
```

* r_sw is app events per listening hour.
* c is half the smallest non-zero r_sw (a fixed choice, so that weeks with
  zero app events stay in the model).
* Reported: 2^β1, the ratio of trap counts per doubling of the app rate,
  with a 95 % CI and a likelihood-ratio test against the model without the
  app term.
* Fitted with R `glmmTMB` (family `nbinom2`) or equivalent.

**Reverse direction (sensitivity).** App events are modelled as negative
binomial with offset log(listening hours), with log(Y + 1) and the same
season and site terms. This asks whether the app hears more when the traps
catch more, with app effort handled explicitly.

**Rank correlations** (Spearman) between the app rate and trap count per
trap-night:

* pooled over site-weeks;
* within sites: per-site correlations combined by Fisher z;
* between sites: season means;
* after removing the seasonal harmonics from both series. A shared season
  alone makes any two seasonal series correlate, so this de-seasonalised
  value is the one that shows the app tracks abundance beyond the calendar.

**Lags.** App rate at week *w* against trap count at *w* + *k*, for
*k* = −2…+2. Lag 0 is primary; the other lags are descriptive.

**Night level.** P(any app event on a phone-night) ~ log(trap count + 1),
as a logistic GLMM with a site random effect.

**Sensitivity analyses:**

* excluding weeks with an app-version change;
* excluding nights with strong wind, where weather data exist;
* by phone model;
* excluding nights with less than a set listening time.

## 6. Sample size

**Independent site-weeks.** For a correlation ρ (Fisher z, two-sided
α = 0.05, power 0.80), n = ((z₀.₉₇₅ + z₀.₈₀) / atanh ρ)² + 3 site-weeks:

| ρ | 0.3 | 0.4 | 0.5 |
|---|---|---|---|
| independent site-weeks | 85 | 47 | 30 |

**Autocorrelation.** Weeks within a site are autocorrelated. For two AR(1)
series with coefficients φx and φy, the large-sample variance of their
correlation is inflated by about (1 + φxφy)/(1 − φxφy). The inflation for the
mean of one AR(1) series, (1 + φ)/(1 − φ), is a cruder, more conservative
bound. φ = 0.5 is an illustrative assumption, to be replaced by estimates from
the pilot or from earlier trap seasons. With **10 sites × 20 weeks = 200
site-weeks** and φ = 0.5:

| Inflation used | Effective n | Smallest detectable ρ |
|---|---|---|
| (1 + φ²)/(1 − φ²) = 1.67 | 120 | ≈ 0.25 |
| (1 + φ)/(1 − φ) = 3 | 67 | ≈ 0.34 |

Weather shared across sites adds correlation that neither figure includes,
so both are optimistic. The GLMM's site and season terms absorb part of it.

**Between sites.** 10 site means detect only ρ ≈ 0.79 with 80 % power, so the
between-site comparison is descriptive unless many more sites take part.

**Plan:** at least 10 sites × 20 weeks, preceded by a **pilot of 3 sites × 4
weeks**. The pilot tests:

* trap noise and placement, power and the enclosure;
* the export routine;
* the fraction of nights lost;
* the variance and autocorrelation needed to recompute the numbers above.

## 7. Privacy

**Design A.**

* Site phones are dedicated devices run by staff or opt-in volunteers. The
  app records no audio: it analyses sound on the phone and discards it.
* History exports contain detections at 0.01°, effectively the trap site,
  whose location is the Ministry's information. Exports go only to the
  analysts named in the agreement.
* Trap-site coordinates are never committed to this repository or published
  more finely than agreed.

**Design B.**

* Uses only data the server already stores. The app's location coarsening is
  unchanged: a 0.02° cell plus a fixed per-install offset on the client, and
  a 0.05° grid with daily pseudonyms on public endpoints.
* No individual-level records are exported.
* **Small-cell suppression:** a cell-week with fewer than *k* distinct
  devices is suppressed or merged. *k* is set in the privacy review.

## 8. Aggregated export (to build later, only after the agreement)

An admin-only export on the server, behind the existing admin login. It
reads from the durable detection log, because the in-memory window is
bounded. Each row:

| Field | Meaning |
|---|---|
| `cell` | 0.05° cell identifier (or the trap-buffer identifier agreed for Design A sites) |
| `iso_week` | ISO year-week |
| `level`, `genus`, `species` | as uploaded: `presence` rows carry no genus or species |
| `detections` | count of confident detections |
| `devices` | number of distinct contributing devices |
| `app_versions` | versions contributing |

The export contains no device identifiers, no times finer than a week, no
raw or offset coordinates, and no cells below the suppression threshold.

Building it is an admin-API change, so it goes through the project's
security review, and its retention rules follow the agreement. Until the
agreement exists it is not built.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Trap fan noise masks mosquitoes or causes false events | Placement pilot (§3); the band level is logged. |
| Phones overheat, are stolen or run flat | Shade, enclosure, mains power, a nightly check by staff; missing nights are recorded as missing. |
| App update changes sensitivity mid-season | Announced updates, version in every export, stratified analysis. |
| Midges and other insects near water inflate app counts | Outdoor addendum results; genus-matched comparison; midge-heavy sites flagged. |
| Different quantities measured (lured females vs all flight tones) | Interpret as association; males counted by the app are expected to add noise. |
| Spatial mismatch: a trap samples a wider area than the phone hears | Phone at the trap; Design B only at coarse cells. |
| Low winter counts give many zeros | The season is the analysis window; the NB model handles zeros; c is pre-specified. |
| Small cells in Design B re-identify participants | k-suppression, coarse cells, admin-only export. |
| Selection of volunteers (Design B) | Treated as descriptive. |

## 10. Open questions for the Ministry

1. Trap types and lures, trap nights per week, and the season length at each
   site.
2. Identification level of trap counts (species or genus; sexes), and how the
   data are delivered (format, delay).
3. Can earlier seasons' counts be shared to stratify site selection and to
   estimate autocorrelation?
4. Can programme staff host phones at sites and export weekly?
5. Requirements for the agreement: purpose, retention, publication, and who
   may see site coordinates.
