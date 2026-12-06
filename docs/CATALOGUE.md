# Wingbeat catalogue refit, male model, detector band and claims policy

Public data only: the labelled recordings of the benchmark (tools/real/SOURCES.md:
HumBugDB recordings CC BY 4.0, Abuzz CC0 1.0, BioDCASE 2026 Task 5 development
set CC BY 4.0) and published literature. No other data were used.

## 1. Rules stated before the measurements they govern

Changing any of these after seeing the numbers they decide would be a new
analysis and is reported as such.

### 1.1 Catalogue refit (`tools/real/catalogue-fit.js`, constants `RULES`)

Fixed in the code before the first run:

- A **unit** is one species at one site (BioDCASE: one domain). Units with
  fewer than 20 clips with an f0 are not fitted (their clips are still scored).
- Per unit, a three-component mixture of ln f0: female N(μ, s²), male
  N(μ + ln r, s² + MALE_RATIO_SD²) with r the genus' published male/female
  ratio (js/species.js; not fitted), and a uniform outlier component over the
  f0 band (250–1100 Hz). MAP-EM, Dirichlet prior (3, 1, 1) on the weights, so a
  one-mode unit defaults to female. Sex-labelled clips keep their sex. The
  **lower** component is the female, because males beat faster than females
  of the same species in every genus measured (§3).
- **Octave rule**: a unit whose female centre lies within ±12 % of an octave
  from the median of its species' other units, and more than 3 robust SD
  (1.4826 × MAD of their ln centres, floored at 0.05) away, is flagged. If more
  than half of its clips show the harmonic signature of an estimator octave
  error (H2 above H1, or a line ≥ 6 dB at f0/2), its centre is corrected by an
  octave; otherwise the discrepancy is not the estimator's and the unit is
  left out of the fit. It is never left out of the scoring.
- **Random effects** per catalogue entry: centre = mean of the unit female
  centres (ln f0); spread² = mean within-unit female variance + between-unit
  variance (method of moments: variance of the centres minus their mean
  sampling variance, floored at 0).
- **Temperature**: the recordings are lab colonies; their room temperature is
  ASSUMED 27 ± 1 °C (lab-to-lab SD 1 °C). The catalogue `freq` is the centre
  at 26 °C: e^centre / (1 + β·(27 − 26)), β = 0.015. The app adds its own
  room-temperature variance (β·σ_T)² at use, so the lab-to-lab part (β·1)² is
  subtracted from the between-unit variance — it is not counted twice.
- Entries without public data keep their literature centre; their spread is
  widened, in quadrature, by the median between-unit SD of the measured entries.
- **Validation**: nested leave-one-site-out. Every clip is scored by a
  catalogue fitted without its site (domain). The two bodies (HumBug + Abuzz;
  BioDCASE) are never pooled for validation, because BioDCASE may contain the
  same recordings; a fold trains on its own body only.

Added after the first fit (its unit table, §2), before any validation number
of that run was read:

- **One-mode sex rule**: an unsexed unit (fewer than half its clips
  sex-labelled) whose minor mixture component holds < 20 % of its clips cannot
  tell its own sex. It is read as females unless that reading lies > 3 robust
  SD above its species' other units while the male reading (centre − ln r)
  lies within 3 SD; then it is read as males.

### 1.2 Claims policy

- A level (species, genus) is presented as an identification only if, on
  held-out sites, the class-balanced precision of its claims is ≥ 80 % at a
  posterior threshold θ whose coverage is ≥ 5 % of reportable clips, in BOTH
  bodies. Class-balanced: every true class carries equal total weight, so an
  over-recorded colony cannot buy precision.
- θ is chosen by nested grouped CV: for each held-out group, θ is the smallest
  value on the grid 0.50, 0.51, …, 0.99, 0.995 that reaches the target on the
  other groups' out-of-fold scores (each scored without its own group and
  without the held-out one). The held-out group is then scored at that θ.
- A level that never meets the target is not presented as identification:
  the app keeps the presence-first card and says plainly that sound cannot
  tell the species (or genus).

### 1.3 Detector band, F_HI (stated before it was measured)

Candidate: raise the f0 search band's upper edge `MN_DSP.F_HI` from 900 Hz to
1100 Hz, everything else equal (the engine after the catalogue refit and the
claims change). Reason to consider it: the refit spreads put the female
populations' +2σ (temperature included) near or above 900 Hz for the highest
species, and males (1.4–1.6 × the female) at 750–1000 Hz.

1100 Hz ships only if ALL of these hold at the default sensitivity (level 3):

1. **ESC-50** (`tools/real/realdata.js`, all 2,000 clips): detection events at
   1100 Hz rise by at most 10 % relative to 900 Hz, or stay inside the exact
   Poisson 95 % interval of the 900 Hz count.
2. **Real backgrounds, leave-one-site-out** (`tools/real/tune.js sweep
   --scheme loso --side test`, level 3): the same test on the false-alarm
   events pooled over the held-out folds.
3. **Labelled Culex** (`tools/real/labelled.js`, level 3): episode recall does
   not fall (point estimate at 1100 ≥ at 900).
4. **`npm run eval:quick`**: `--check` passes, and none of the detection
   metrics gets worse than at 900 Hz: mean SNR50 not higher, pDetectLoud not
   lower, pre-onset false frames not higher, pooled false-alarm events not
   higher.

Otherwise F_HI stays 900 Hz.
