# Beating the hardware limits: an innovation portfolio

**Status: research.** Prototypes live in `tools/innovation/`, and their tests in
`tests/innovation-*.test.js`. Nothing here changes the app. Every number below
comes from a run listed in §9, or from a calculation stated where it is used.
Inputs that are assumed, or that we could not check against a source, are
marked *(assumed)* or *(unverified)*.

## 1. The two objections, in physics terms

**SNR and range.** A phone microphone hears a mosquito against the whole
room's noise. In our own field and culture recordings (`docs/REAL_DATA.md` §1),
flight is audible in episodes with a median length of 0.09–0.37 s, at an
in-bin SNR of about 5 dB. The app's flight-modulation test needs 9 dB. An
optical sensor reads the shadow of the wings, so it does not have this problem.

**Information.** The app reads one number per insect: the wingbeat
fundamental f0. Species and sexes overlap in f0, and a female of one species
can sit on top of a male, or a female, of another. For any per-detection
identifier, the Bayes accuracy is then close to chance. This is a property of
the f0 distributions, not of the classifier. §3 puts numbers on it.

Neither objection can be removed by better software on the same signal. What
can change the outcome is:

- changing the **geometry** (bring the insect closer);
- changing the **question** (estimate composition, not identity);
- adding **information** (priors from surveys, a second microphone, a probe);
- or using a **different channel** (light, ultrasound).

## 2. Ranked portfolio

Each idea is scored 1–5 on four axes, and the score is their product (maximum
625):

- **I** (impact on the objection);
- **F** (feasibility in a PWA on today's phones);
- **C** (cost; 5 = no new hardware);
- **P** (privacy; 5 = no new data leaves or enters the phone).

| # | Idea | I | F | C | P | Score | Key number (source) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **B. Proximity**: user guidance + a lure "station" | 5 | 4 | 5 | 5 | **500** | 1 m → 10 cm: **+18.9 dB** in a 30 m³ room. A tone at in-bin 5 dB at 1 m goes from **22 % to 99 %** detected (§4) | Build now |
| 2 | **A. Population composition** by mixture deconvolution | 4 | 5 | 5 | 4 | **400** | At Δ/σ = 0.5 (60 % individual accuracy), the composition is known to **±0.05 with 1,655 detections**. Ae. aegypti ♀ vs an An. gambiae ♀ at 620 Hz needs **108,419**, which in practice means never (§3) | Build now, identifiable groups only |
| 3 | **F. Survey priors** (hierarchical) | 4 | 3 | 4 | 5 | **240** | Right survey, N = 20: L1 **0.91 → 0.12**, top-1 **35.5 % → 58.5 %**. A wrong survey caps L1 at about 0.4 (§5) | Build where surveys exist |
| 4 | **D1. Near-field level test** (2 microphones on one phone) | 3 | 3 | 5 | 5 | **225** | Level difference **7.6 dB at 10 cm vs 0.4 dB at 3 m**. **71 %** of the harness's false alarms come from normally distant classes (§6) | Prototype, after a support check |
| 5 | **D2. Two-phone coincidence** | 2 | 3 | 4 | 5 | **120** | Independent false alarms drop from 17.5 /h to **0.011 /h**. A shared source (TV, fan) is **not** removed (§6) | Only with D1 |
| 6 | **H. Ultrasonic micro-Doppler** (new) | 3 | 2 | 5 | 3 | **90** | Echo SNR **30–40 dB at 10 cm, 2–12 dB at 50 cm** (inputs unverified) (§7) | Lab first |
| 7 | **C. Rolling-shutter optical wingbeat** | 2 | 2 | 4 | 3 | **48** | ≤ 8 mm from the lens: **72–94 %** of frames within 2 %. At 30 mm: **0 %** at 400–600 Hz. Needs ≥ 100 cd/m² (§7) | Only as a trap-entrance sensor |
| 8 | **G. Clip-on microphone / horn** | 1 | 4 | 2 | 5 | **40** | A horn needs a **9.1 cm** mouth radius at 600 Hz. A resonator raises the noise as much as the tone (§7) | Dropped on physics (except as a proximity aid) |
| 9 | **E. Active playback probing** | 3 | 1 | 4 | 3 | **36** | A protocol, not a number: 62 flights per arm detect a response of 0.3 vs 0.1 (§7) | Lab experiment |
| — | Joint room-temperature estimation from one night's detections | — | — | — | — | dropped | Multi-species pools: median **\|T̂ − T\| = 4.9–9.4 °C**, 10–30 % interval coverage (§3.5) | Dropped: use a thermometer or climatology |

The top two ideas work together. Proximity mainly fixes **detection** (the SNR
objection). Composition estimation fixes **what can honestly be said about
species and sex** (the information objection). Survey priors and a second
microphone come next. The rolling shutter, ultrasound and playback are
physically sound but narrow. They need lab work before any app code.

## 3. A. Population composition instead of individual identity

### Physics and model

Each detection gives x = ln f0. A pool is all detections in a room-night or in
a map cell × season. Its density is a mixture,

  p(x) = Σₖ ρₖ gₖ(x),

where:

- gₖ is the app's own per-species, per-sex log-normal (`SpeciesModel`, with
  temperature);
- ρ is the composition of the **detected** pool;
- the **population** composition is πₖ ∝ ρₖ / wₖ, where wₖ is the fraction of
  component k inside the tracker's 262–900 Hz band (band truncation, times
  efficiency).

`tools/innovation/mixture.js` provides:

- the MLE by EM, with SQUAREM acceleration;
- observed and expected Fisher information, and the Cramér–Rao bound (CRLB);
- a Bayesian posterior, by data augmentation plus a Metropolis–Hastings step
  on ρ (needed for mixing when components overlap);
- an **identifiable partition**, which merges components until every reported
  group has SE ≤ 0.10;
- empirical-Bayes priors for individual calls;
- a joint-temperature fit.

A test checks that the components agree with `SpeciesModel` to 1e-9.

Overlap does not stop proportion estimation. It only raises its cost: the
per-detection Fisher information falls with the separation Δ/σ. Classify and
count is biased toward 0.5. The mixture estimate is not.

### Two components (`mixture-eval.js two`; σ = 0.06, π = 0.30, N = 1,000, 400 pools)

| Δ/σ | Individual accuracy (Bayes, 50/50) | SE per detection | N for ±0.05 | Mixture bias / SD (CRLB) | 95 % coverage | Classify & count (true 0.30) |
|---|---|---|---|---|---|---|
| 0 | 50.0 % | ∞ | **never** (not identifiable) | — | — | — |
| 0.1 | 52.0 % | 10.0 | 40,053 | 0.029 / 0.266 (0.316) | 97 % | 0.492 |
| 0.5 | 59.9 % | 2.03 | **1,655** | 0.005 / 0.064 (0.064) | 99 % | 0.462 |
| 1 | 69.1 % | 1.07 | 457 | 0.001 / 0.035 (0.034) | 95 % | 0.424 |
| 2 | 84.1 % | 0.63 | 160 | −0.001 / 0.020 (0.020) | 97 % | 0.363 |
| 3 | 93.3 % | 0.52 | 107 | 0.000 / 0.016 (0.016) | 97 % | 0.326 |

The rule of thumb is N(±0.05) ≈ 400 · SE₁². The estimator reaches the CRLB,
and its intervals cover.

### Catalogue pairs (`mixture-eval.js pairs`; 50/50, room temperature unknown, σ_T 3.5 °C)

| Pair | Hz at 26 °C | Δ/σ | Individual accuracy | N for ±0.05 | N for ±0.05, T known ±1 °C |
|---|---|---|---|---|---|
| Ae. aegypti ♀ vs **An. gambiae ♀ at 620 Hz** (hypothetical) | 617 / 620 | 0.06 | 51.2 % | **108,419** | 65,384 |
| An. gambiae ♂ vs Ma. uniformis ♀ | 577 / 570 | 0.12 | 57.2 % | 2,561 | 1,381 |
| Ae. aegypti ♀ vs Cx. pipiens ♀ | 617 / 594 | 0.48 | 59.4 % | 1,862 | 1,158 |
| Cx. quinquefasciatus ♂ vs Ae. aegypti ♀ | 643 / 617 | 0.44 | 60.6 % | 1,323 | 847 |
| An. gambiae ♀ vs An. stephensi ♀ | 406 / 388 | 0.57 | 61.2 % | 1,337 | 843 |
| Ae. aegypti ♀ vs Ae. albopictus ♀ | 617 / 668 | 0.99 | 69.1 % | 495 | 331 |
| An. gambiae ♀ vs Cx. quinquefasciatus ♀ | 406 / 453 | 1.37 | 75.4 % | 299 | 212 |
| Female vs male of one species | ×1.42 | 3.73 | 97.1 % | 110 | 104 |

The male-vs-female row reflects only the catalogue's assumed ×1.42 male ratio.
Real male f0 can lie outside the tracker band. Band truncation is handled by w,
but only if the male distribution is right.

### Where composition is NOT identifiable (`mixture-eval.js catalogue`)

The condition number of the per-detection information matrix, with room
temperature unknown, is:

- **4 × 10¹⁵ with no location** (24 components; numerically singular);
- 7.1 × 10⁶ for Rome;
- 1.0 × 10⁹ for Tel Aviv;
- 1.3 × 10⁸ for Accra;
- 1.7 × 10⁸ for Mumbai.

Knowing the temperature to ±1 °C lowers these by 1–2 orders of magnitude.

The overall **female share is not identifiable** in multi-species pools. At
N = 1,000 its SE is:

- 10.1 for Rome;
- 68 for Tel Aviv;
- 9.1 for Accra;
- 12.3 for Mumbai;
- ∞ with no location.

The cause is that every male overlaps some other species' female.

These are the groups that can be reported, i.e. groups with SE ≤ 0.10 at
N = 1,000 and temperature unknown:

| Location | Groups | Typical merged groups (not separable by f0) |
|---|---|---|
| No location | 8 of 24 | {An. gambiae ♂ + Ae. aegypti ♀ + Ma. uniformis ♀ + Cx. pipiens ♀}, {Ae. albopictus ♀ + Cx. quinquefasciatus ♂ + Ae. japonicus ♀} |
| Rome | 8 of 12 | {An. gambiae ♂ + Cx. pipiens ♀}, {Ae. vexans ♀ + Ae. caspius ♀} |
| Tel Aviv | 7 of 14 | {Ae. aegypti ♀ + Cx. pipiens ♀}, {Ae. albopictus ♀ + Cx. quinquefasciatus ♂} |
| Accra | 8 of 14 | {An. gambiae ♀ + Tx. brevipalpis ♂}, {Ae. aegypti ♀ + Cx. pipiens ♀} |
| Mumbai | 8 of 16 | {An. gambiae ♀ + An. stephensi ♀ + Tx. brevipalpis ♂}, {Ae. aegypti ♀ + Cx. pipiens ♀} |

At N = 10,000 the number of groups rises to 10–13, but **Ae. aegypti ♀ + Cx.
pipiens ♀** stays merged in Tel Aviv, Accra and Mumbai. Full tables are printed
by the command.

### Synthetic pools (`mixture-eval.js synthetic`; ground truth from `tools/eval/population.js`, 40 pools per N)

| Location | N | Groups | Mean abs. error / group | 95 % coverage: statistical / ⊕ ±0.05 systematic | Species top-1: flat prior / pool's own estimate / true composition |
|---|---|---|---|---|---|
| Rome | 100 | 6 of 12 | 0.051 | 96.5 % / 99.1 % | 58.0 / 63.4 / 72.4 % |
| Rome | 1,000 | 8 | 0.042 | 80.3 % / 96.6 % | 57.5 / 64.7 / 72.1 % |
| Rome | 3,000 | 10 | 0.042 | **63.4 %** / 80.5 % | 58.0 / 61.6 / 71.8 % |
| Accra | 1,000 | 8 of 14 | 0.036 | 87.5 % / 99.1 % | 59.2 / 59.1 / 62.9 % |
| Mumbai | 1,000 | 9 of 16 | 0.029 | 95.4 % / 100 % | 49.1 / 56.1 / 68.3 % |
| Mumbai | 3,000 | 9 | 0.034 | 71.5 % / 98.6 % | 48.5 / 56.8 / 68.0 % |

**The error stops falling at about 0.03–0.04 per group**, and the
statistical-only coverage collapses at large N. The ground-truth generator is
not identical to the identifier's Gaussian components: males are U(1.3, 1.6) ×
female, while the components assume ×1.42 ± 0.07. When groups overlap, a small
shape error becomes a bias that no amount of data removes.

We tried free component centres. This gave no coverage gain and doubled the
error (a negative result, recorded in `mixture.js`). The honest report is
therefore:

**estimate ± (statistical ⊕ 0.05 systematic)**

The 0.05 systematic term is calibrated on these runs. It must be re-measured on
real sexed recordings (§9).

Using the pool's own estimate as a prior for individual calls helps a little:
4–8 points in Rome and Mumbai, and nothing in Accra. A *true* composition prior
would add 4–20 points. That gap is what survey priors (§5) aim at.

### 3.5 Shared room temperature: dropped

All detections in one room-night share one temperature. Estimating it jointly
looked attractive (`mixture-eval.js night`, Rome, 60 nights per row):

| Detections per night | L1 error, T marginal (app today) | L1, T estimated jointly | L1, T known ±0.5 °C | median \|T̂ − T\| | T in its 95 % interval |
|---|---|---|---|---|---|
| 20 | 0.882 | 1.469 | 0.800 | 4.91 °C | 30.0 % |
| 150 | 0.701 | 1.417 | 0.578 | 9.44 °C | 10.0 % |

In a multi-species pool, a common shift of all frequencies can be traded
against the composition, so T is not identifiable. The joint fit is worse than
marginalising. A test shows that it works only when the composition cannot
absorb the shift (a single species). **A thermometer or climatology reading
(Part D) is the useful input**: L1 0.701 → 0.578.

### Risks and next experiment

- **Main risk: wrong components.** Any mismatch in a component's shape becomes
  bias once groups overlap. Real male distributions, colony-to-wild
  differences and regional populations are the main sources.
- The mixture was also run on privately shared optical-sensor test data.
  Those results are unpublished pending permission.
- **Next:** refit components on lab recordings of sexed mosquitoes
  (`docs/LAB_PROTOCOL.md`). Then re-measure the systematic term by
  leave-one-colony-out. The pipeline is ready: run `mixture-eval.js clips
  --clips <json>` on any labelled f0 list.

## 4. B. Proximity: bring the insect to the microphone

### Physics

A beating wing is, to first order, an acoustic **dipole** *(assumed;
measuring it is in "Next experiment")*. On axis,
|p| ∝ (1/r)·√(1 + 1/(kr)²). Close in, the near-field term adds to the
inverse-distance law.

The room's noise does not change when the phone moves. The mosquito's own
reverberant field sets a floor beyond the critical distance
r_c = 0.057·√(QV/T60).

`tools/innovation/budgets.js` computes, for a dipole at 600 Hz in an assumed
bedroom (30 m³, T60 0.4 s, Q = 3, r_c = 0.85 m):

| Distance | 50 cm | 30 cm | 20 cm | 10 cm | 5 cm |
|---|---|---|---|---|---|
| Free-field dipole gain vs 1 m | +6.1 dB | +10.8 | +14.8 | **+22.6** | +32.3 |
| With room reverberation | +3.6 | +7.5 | +11.2 | **+18.9** | +28.6 |
| Monopole (1/r) for comparison | +6.0 | +10.5 | +14.0 | +20.0 | +26.0 |

### Effect on detection (evaluation harness)

The harness's SNR (fundamental power / broadband room noise) maps onto an
in-bin SNR as follows. This was measured on the harness's own room noise (44.1
kHz, N = 8192, Blackman). The in-bin SNR equals harness SNR + 26.0 dB at
400 Hz, + 27.5 dB at 600 Hz and + 29.8 dB at 900 Hz.

Combined with the mean P(detect | SNR) curve of the full test (12 species,
10 s bouts, mean SNR50 −19.7 dB), this gives:

| In-bin SNR at 1 m | 1 m | 50 cm | 30 cm | 20 cm | 10 cm |
|---|---|---|---|---|---|
| 0 dB | 0 % | 5 % | 53 % | 85 % | 99 % |
| **5 dB** (the field level of §1) | **22 %** | 63 % | 89 % | 97 % | **99 %** |
| 10 dB | 74 % | 92 % | 98 % | 99 % | 99 % |

At 10 cm the in-bin SNR rises from 5 dB to about 24 dB. That clears the 9 dB
the flight-modulation test needs.

Caveat: the harness curve is for 10 s bouts. Field episodes are sub-second
(§1). Proximity raises SNR, but it does not lengthen an episode. The bet is
that a mosquito near a host or a lure stays longer *(unverified; it is the
"Next experiment" below)*.

### User guidance and the station

- **Bedroom.** The sleeper is the lure: carbon dioxide, heat and odour all
  come from the sleeper. Put the phone **within 30 cm of the head**, for
  example on the pillow edge or the headboard, not on the bedside table at 1 m.
  The expected gain is 7.5 dB at 30 cm and 18.9 dB at 10 cm.
- **Host-free station** (empty room, porch, survey point). Place a phone next
  to a yeast–sugar CO₂ source. Fermenting sucrose gives 0.286 L CO₂ per gram
  (stoichiometry, 25 °C).

  | Sugar | Mean CO₂ rate over 24 h | Over 48 h | Share of one resting adult's ≈ 200 mL/min *(assumed)* |
  |---|---|---|---|
  | 50 g | 9.9 mL/min | 5.0 mL/min | 5 % |
  | 100 g | 19.9 mL/min | 9.9 mL/min | 10 % |
  | 200 g | 39.7 mL/min | 19.9 mL/min | 20 % |

  So a cup lure is far weaker than a person. Use it where there is no person.
  Next to a sleeper it competes for the same mosquitoes. The phone should sit
  **at the lure's outlet** (≤ 10 cm), because the gain comes from the last few
  centimetres. Yeast-baited traps are reported to attract mosquitoes
  *(unverified here)*. How many approach within 10 cm is the open number.

### Risks

- A phone near the head is also near the sleeper's breathing and movement.
  Breath noise is broadband, and the tracker's tonal gates should reject it,
  but this needs measuring.
- A user may not accept a phone on the pillow.
- The dipole exponent is assumed.

### Next experiment

Use **O1 Range** of `docs/LAB_PROTOCOL.md`: detection vs distance, 5–160 cm.

1. Fit level vs distance to test dipole vs monopole (the slope between 5 and
   20 cm differs by about 3 dB).
2. Record **dwell time within 10 cm** of a human-odour or yeast lure in a
   flight cage.

## 5. F. Hierarchical survey priors

Use a trap survey's species composition, passed through the detector band, as
a Dirichlet(α₀·ρ_survey) prior on each pool's detected composition.
`mixture-eval.js fusion` ran this for Tel Aviv (14 components), with 60 pools
per cell. Each cell gives the L1 error of the population composition, then
the species top-1 of individual calls.

| N | No survey | Right survey, α₀ = 30 | Right survey, α₀ = 300 | Wrong survey (top two swapped), α₀ = 30 | Wrong survey, α₀ = 300 |
|---|---|---|---|---|---|
| 20 | 0.91 / 35.5 % | **0.12 / 58.5 %** | 0.02 / 58.3 % | 0.42 / 49.8 % | 0.40 / 49.9 % |
| 500 | 0.96 / 25.6 % | 0.17 / 57.8 % | 0.05 / 59.1 % | 0.36 / 53.8 % | 0.38 / 51.9 % |

A correct survey supplies the information that f0 lacks. A wrong one is not
corrected by the data, because the data cannot see the difference. With
α₀ = 30, 500 detections still give L1 0.36.

So the weight must be modest (α₀ ≈ 30 "equivalent detections"), and the
survey must be local and recent.

- **Privacy.** Priors flow *to* the phone. Nothing new leaves it.
- **Risk.** Survey availability, licensing and staleness. Trap surveys catch
  what a lure attracts, not what a phone hears.
- **Next.** Run the fusion on the trap-comparison design (`docs/TRAP_VALIDATION.md`)
  once a survey agreement exists. Choose α₀ by held-out weeks.

## 6. D. A second microphone: near-field level test, and coincidence

### D1: two microphones on one phone (new)

A phone's bottom and top microphones are about 14 cm apart *(assumed)*. For a
source on their axis at distance r, the inter-microphone level difference is
20·log((r + d)/r). The dipole value at 600 Hz is in brackets.

| Source distance | 5 cm | 10 cm | 30 cm | 1 m | 3 m |
|---|---|---|---|---|---|
| Level difference | 11.6 dB (17.0) | **7.6 (9.6)** | 3.3 (3.5) | 1.1 (1.1) | **0.4 (0.4)** |

A mosquito close to the phone gives a large difference. A fan, TV, song or
traffic metres away gives almost none. In the harness's false-alarm runs,
**137 of 192 pooled events (71 %)** came from classes that are normally metres
away (machines, music/TV, environment). Voices and other insects can be near,
and are not rejected.

The noise coherence between the two microphones is sinc(kd) = 0.65 at 600 Hz.
So the second microphone helps little against diffuse noise, but it measures
distance.

- **Risk.** Whether a browser delivers both microphones unprocessed is device-
  and browser-dependent *(unverified)*. Feature-detect it at run time
  (`getUserMedia` with `channelCount: 2` and processing off).
- **Next.** Record a calibrated tone at 5–300 cm with both channels on the
  three most common phones. Measure the level-difference curve and the phone
  body's own shadowing at 400–900 Hz.

### D2: two phones

Suppose each phone has the harness's pooled rate of λ = 17.5 false alarms per
hour (adversarial classes).

- **Chance coincidences** within 2 s occur at 2λ²w = 0.34 /h.
- **Also requiring f0 to agree within ±2 %** (P = 0.032) leaves **0.011 /h**.

Two limits apply:

- A *shared* source (the same fan or TV) is heard by both phones and is not
  removed. That needs D1's level test.
- Proximity works against coincidence. A mosquito 10 cm from phone A is about
  19 dB weaker at phone B 1 m away.

So D2 suits two phones by one bed with a range of about 1 m, not a close-range
station.

## 7. Other channels

### H. Ultrasonic micro-Doppler sonar (new)

The phone's speaker emits a near-ultrasonic carrier at about 20 kHz, and its
microphone receives the echo. Flapping wings phase-modulate the echo. A
1 mm wing-tip excursion gives 4π·Δr/λ ≈ 0.74 rad, so sidebands appear at
±f0 around the carrier, well away from the room's audible noise and from the
static clutter at the carrier.

The two-way budget is RL = SL − 40·log r + TS, with these inputs:

- SL = 70 dB SPL at 1 m;
- TS = −65 … −75 dB;
- noise of 5 dB SPL in the analysis band.

All three are *(unverified)*. They give an echo SNR of **30–40 dB at 10 cm,
11–21 dB at 30 cm and 2–12 dB at 50 cm**. The direct speaker-to-microphone
leakage and room echoes are excluded. They sit at the carrier, and the
wingbeat sidebands are 400–900 Hz away from it.

- **Gain.** A wingbeat measurement that does not depend on the room's audible
  noise, at bedside ranges.
- **Risks.**
  - Phone speakers and microphones roll off near 20 kHz *(unverified)*.
  - Some people, and most pets, hear 18–20 kHz.
  - Ultrasonic output affects battery and speaker health.
  - It still yields only f0 (and a body echo), so it does not lift the
    information limit.
- **Next.** In a lab, with a tethered or caged mosquito at 5–50 cm, measure
  the received sideband level vs range on two phones.

### C. Rolling-shutter optical wingbeat (`tools/innovation/rolling-shutter.js`)

**Physics.** A CMOS sensor exposes row r at t₀ + r·t_line, where t_line is
about 10–40 µs. A shadow that flickers at f0 is therefore written into **one
frame** as horizontal stripes with a period of 1/(f0·t_line) rows. That is 83
rows at 600 Hz and 20 µs, a 50 kHz time series down the frame.

The simulator renders the insect as blurred obscuration blobs: a body, plus
wings that flap, feather and tilt out of the image plane. It includes
photometry, shot and read noise, 10-bit quantisation and motion. The
estimator:

1. uses the **column** direction as a spatial-only reference to set the
   lowest frequency that cannot be shape;
2. fits harmonics with amplitudes that drift along {1, S′/S} across the
   shadow (wing *displacement* flips sign across a shadow edge);
3. applies octave guards.

**The key physics result.** With focus at infinity, the shadow in object space
is the silhouette convolved with the **pupil disk** (D ≈ 2.2 mm), whatever the
distance. The stripe period in object space is z·θ_px/(f0·t_line). The wing
line is smeared by the shadow's own structure, to roughly
period/(2π·D/4) of f0. Only very close insects give clean stripes.

Results, 18 frames per row, each a fresh insect at 0.3 m/s, 1/4000 s,
1000 cd/m²:

| Distance from the lens | 400 Hz | 600 Hz | 900 Hz | 3-frame median within 2 % (600 Hz) |
|---|---|---|---|---|
| 3 mm | 72 % | 72 % | 78 % | 83 % |
| 5 mm | 78 % | **94 %** | 94 % | 100 % |
| 8 mm | 72 % | **94 %** | 94 % | 100 % |
| 15 mm | 22 % | 50 % | 78 % | 67 % |
| 30 mm | 0 % | **0 %** | 22 % | 0 % |
| 30 mm, focus at 15 cm | — | 0 % | — | 0 % |

The other sweeps, all at 5 mm and 600 Hz:

- **Exposure.** Within 2 %: 1/20000–1/4000 s 94 %, 1/1000 s 67 %, and 11 %
  at 1/600 s (= 1/f0, where the fundamental's contrast sinc(f0·T_e) is zero).
- **Light.** 0 % at 10–30 cd/m² (1–3 e⁻ per pixel), 94 % from 100 cd/m²
  upward. A dim bedroom is far below this. The phone's torch or screen would
  have to light the background *(their luminance at a few cm is unverified)*.
- **Line time.** 5 µs: 17 % (the shadow spans too few periods); 10–20 µs:
  94 %; 40 µs: 78 %.
- **Line-time calibration.** The line time is not exposed by any browser API.
  It can be measured from 100 Hz mains-flicker banding: 0.06–0.19 % error from
  8 frames, and 0.3–0.7 % from one. This is also the f0 error it causes.

What a browser can control is set by the W3C Image Capture spec (verified,
editor's draft) and Chromium's Android capture code (verified source):

- **Exposure.** `exposureMode: 'manual'` plus `exposureTime`. The time is in
  units of 100 µs; Chromium reports a 10 µs step and maps it to the Camera2
  `SENSOR_EXPOSURE_TIME`.
- **Torch.** `torch`, mapped to `FLASH_MODE_TORCH`.
- **Focus.** `focusMode` and `focusDistance`.
- **Support.** `ImageCapture` is in Chrome for Android 59+ and Safari iOS
  18.4+, and absent in Firefox for Android (MDN browser-compat-data 8.1.12).
  Whether a given phone honours the constraints is device-dependent: check
  `getCapabilities()`.
- **Not controllable.** Line time, readout direction, and the ISP's
  denoising, sharpening and compression. The ISP is the biggest unmodelled
  risk.

**Verdict.** The method works only when the insect passes within about 1 cm of
the lens, in good light. That rules out a room monitor. It could serve as a
**trap-entrance sensor**: a phone camera looking across a narrow funnel, with
its torch on a white card. It needs no microphone, and it gives an
optical f0 for each entering insect.

**Next.** Film a tethered mosquito at 3–15 mm with `exposureTime` set, on two
Android phones. Measure the stripe period against a reference microphone, and
the ISP's effect on contrast.

### G. Clip-on microphone, horn, resonator

| f0 | λ | Horn mouth radius for ka = 1 | ka of a 2.5 cm mouth |
|---|---|---|---|
| 400 Hz | 86 cm | 13.6 cm | 0.18 |
| 600 Hz | 57 cm | 9.1 cm | 0.27 |
| 900 Hz | 38 cm | 6.1 cm | 0.41 |

A pocket horn is far below cut-off, so it gives little gain. A resonator or
horn raises the room noise in its band by exactly as much as the tone. It
helps only against the microphone's self-noise, which matters only in rooms
quieter than the microphone.

A clip-on or wired microphone helps only by **where it can be placed**: on a
lure outlet or a pillow edge, which is §4 again. **Dropped** as a sensitivity
idea.

### E. Active playback probing: lab protocol

**Physics and biology** *(unverified here; standard in the mosquito-acoustics
literature)*:

- Males fly toward female-like flight tones (phonotaxis).
- Courting pairs shift their wingbeats until harmonics coincide (harmonic
  convergence).

A response to a played tone is information **beyond one f0**: which tone
attracts, and which harmonic ratio the insect converges to. That could
separate species that overlap in f0. It mostly probes **males**, which are not
the biting sex.

**Design.**

- **Setup.** A 30 × 30 × 30 cm flight cage. A phone plays the stimulus at
  10 cm from the cage centre, and a reference measurement microphone sits at
  the centre.
- **Insects.** Colonies of Ae. aegypti, Cx. quinquefasciatus and one
  Anopheles, run separately; 3–5-day-old males and, separately, females.
- **Stimuli.** Pure tones of 350–700 Hz in 25 Hz steps, 3 s on and 7 s off, at
  50–70 dB SPL at 10 cm. Controls: silence, white noise of equal level, and a
  tone of the wrong species.
- **Blinding and order.** Stimuli are randomised and blind-coded. Fewer than
  5 insects per cage are free at a time.
- **Outcomes.**
  - P(approach), meaning the level rises by ≥ 6 dB within 3 s;
  - the f0 trajectory of the responding insect: Δf0 and its time to a stable
    harmonic ratio;
  - the latency.
- **Sample size.** To detect a response probability of 0.3 vs 0.1 with a
  two-sided α of 0.05 and power 0.8 needs n = (1.96·√(2·0.2·0.8) +
  0.84·√(0.21 + 0.09))² / 0.2² = **62 flights per arm**.
- **Analysis.** A mixed logistic model (response ~ stimulus × species, with
  cage as a random effect). Ratio-convergence histograms per species.
- **Success.** At least one species pair that overlaps in f0 (Δ/σ < 0.5)
  separates by response with AUC ≥ 0.8.

**Risks.**

- Audible tones at night disturb sleep, so field use needs a daytime or
  outdoor mode.
- Playback attracts males, not the host-seeking females that matter for
  biting.
- There is no field evidence for this yet.

## 8. Dropped or demoted, and why

- **Joint temperature from detections** (§3.5): not identifiable in
  multi-species pools.
- **Horns and resonators** (§7 G): they amplify noise equally, and a horn is
  below cut-off at phone size.
- **The rolling shutter as a room monitor** (§7 C): 0 % at 3 cm. It survives
  only as a trap-entrance sensor.
- **Per-detection species claims in overlapping groups**: Bayes accuracy is
  51–60 % for the pairs in §3. Report a composition with the merged group
  instead.

## 9. What to build into the app next, and what needs the lab first

**Build next (software only, no new data leaves the phone):**

1. **Proximity guidance.** When a session starts, show "phone within 30 cm of
   your head", with the expected gain (+7.5 dB at 30 cm, +18.9 dB at 10 cm).
   Add a host-free **station mode** (a lure plus a phone at its outlet).
2. **Composition panel** per room-night and per map cell.
   - Report only the identifiable partition at the current N, each group as
     estimate ± (statistical ⊕ 0.05).
   - Never report a per-detection species where the pair's Δ/σ < 0.5.
   - Never report a female share for multi-species pools.
   - Use the room temperature from Part D when it is known.
3. **Survey-prior hook** (Dirichlet, α₀ ≤ 30), enabled only with a local,
   dated survey.
4. **Stereo feature detection** and logging of the inter-microphone level
   difference (no decision yet). This gathers the data for D1.

**Lab first:**

- the component refit on sexed recordings, and the systematic term (A);
- the near-field slope and lure dwell time (B; `docs/LAB_PROTOCOL.md` O1);
- the two-microphone level-difference curves per phone (D1);
- ultrasonic sideband levels (H);
- a tethered-mosquito rolling-shutter test with ISP effects (C);
- the playback protocol (E).

## 10. Sources

**Verified** (read in this work):

- W3C *MediaStream Image Capture*, editor's draft (Bikeshed source,
  github.com/w3c/mediacapture-image): `exposureTime` is "in 100 microsecond
  units" and applies in `manual` `exposureMode`; it also defines `torch`,
  `focusMode` and `focusDistance`. It defines no line-time or readout
  constraint.
- Chromium `media/capture/video/android/java/src/org/chromium/media/VideoCaptureCamera2.java`
  (chromium.googlesource.com): exposure time is converted from 100 µs units to
  `SENSOR_EXPOSURE_TIME` nanoseconds, the step is 10 µs, and torch is mapped to
  `FLASH_MODE_TORCH`.
- MDN browser-compat-data 8.1.12 (npm): `ImageCapture` in Chrome Android 59,
  Safari iOS 18.4; not in Firefox Android.
- Repository data: `docs/REAL_DATA.md` §1 (episode lengths, in-bin ≈ 5 dB),
  `tools/eval/results/final-full-test.json` (detection curves, false alarms),
  `tools/eval/corpus.js` (harness room noise), `js/detector.js` `SpeciesModel`.

**Textbook physics, not separately cited:**

- the dipole near field;
- Sabine critical distance;
- horn cut-off at ka ≈ 1;
- sucrose fermentation stoichiometry;
- thin-lens defocus;
- photometric conversion (683 lm/W at 555 nm).

**Unverified** (stated for scale only):

- the dipole assumption for flight tone;
- a resting adult's CO₂ output (≈ 200 mL/min);
- the attraction of yeast lures;
- phone-speaker output and microphone response near 20 kHz;
- mosquito target strength;
- phone microphone spacing;
- browser stereo capture;
- phonotaxis and harmonic convergence;
- screen and torch luminance.

## 11. Reproduce

```
node tools/innovation/mixture-eval.js two          # §3 two components (≈ 40 s)
node tools/innovation/mixture-eval.js pairs        # §3 catalogue pairs
node tools/innovation/mixture-eval.js catalogue    # §3 identifiability per location
node tools/innovation/mixture-eval.js synthetic    # §3 synthetic pools (≈ 4 min)
node tools/innovation/mixture-eval.js night        # §3.5 shared temperature
node tools/innovation/mixture-eval.js fusion       # §5 survey priors (≈ 40 s)
node tools/innovation/mixture-eval.js clips --clips <file.json>   # any labelled sexed f0 list (kept outside the repo)
node tools/innovation/budgets.js                   # §4, §6, §7 budgets
node tools/innovation/rolling-shutter.js --frames 18   # §7 C sweeps (≈ 4 min)
node --test tests/innovation-mixture.test.js tests/innovation-rolling-shutter.test.js
```

All runs are seeded and deterministic. Wall times are from a shared 4-core
machine.
