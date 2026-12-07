'use strict';
/*
 * Population-level composition inference for MosquitoNet.
 *
 * Instead of naming the species and sex of every detection (near chance where
 * wingbeat distributions overlap — the information-limit objection), we
 * estimate the COMPOSITION of a pool of detections (a map cell × season, or one
 * room-night): the proportions of each species × sex component, with honest
 * uncertainty, by mixture deconvolution with known component densities.
 *
 *   x_i = ln f0_i  (one value per detection)
 *   p(x) = Σ_k ρ_k g_k(x)        ρ = composition of the DETECTED pool
 *   π_k ∝ ρ_k / w_k              π = composition of the population, w_k = the
 *                                probability that a member of component k is
 *                                detected at all (band truncation × detector
 *                                efficiency); w ≡ 1 if nothing is selected out.
 *
 * Component k is Gaussian in ln f0 (the identifier's own model, SpeciesModel in
 * js/detector.js):  mean  mu0_k + ln(1 + β_k (T − T_REF)),
 *                   SD    sqrt(sd0_k² + (β_k σ_T)²)
 * with sd0 = sqrt(cv² + meas² [+ male-ratio SD² for males]).
 * Temperature handling: 'marginal' (unknown room temperature, T ~ N(T_MEAN,
 * T_SD²): exactly SpeciesModel's widths), 'fixed' (T known ± sdT for the whole
 * pool), per-observation T (obs given as {x, T, sdT}), or 'shared' (one unknown
 * temperature for the whole pool, estimated jointly — a room-night).
 *
 * Inference:
 *   em()            maximum likelihood (or MAP with a Dirichlet prior) of ρ,
 *                   EM with SQUAREM acceleration (Varadhan & Roland 2008).
 *   gibbs()         posterior samples of ρ (and π, and the shared T) by data
 *                   augmentation; credible intervals that stay inside [0, 1].
 *   observedInfo()  Σ_i s_i s_iᵀ, s_ij = (g_j − g_K)(x_i)/p(x_i): exact Hessian of
 *                   −log L for proportions (p is linear in ρ).
 *   expectedInfo()  per-observation Fisher information ∫ (g_j−g_K)(g_l−g_K)/p dx by
 *                   quadrature: the Cramér–Rao bound SE(ρ_k) ≥ sqrt([I⁻¹]_kk / N).
 *                   Singular I ⇔ the components are NOT identifiable.
 *   identifiablePartition()  the finest grouping of components whose group
 *                   proportions have SE ≤ seMax at a given N (greedy merging of
 *                   the most confounded groups). Report THOSE, not species.
 *   individualPosterior()  per-detection posterior with a pool-level prior
 *                   (empirical Bayes) — the bridge back to individual calls.
 *
 * Pure JS, no dependencies beyond tools/lib/dsp (seeded RNG): runs in Node and
 * could run unchanged on a server or in the page.
 */

const { rng } = require('../lib/dsp');

// ── special functions ────────────────────────────────────────────────────────
// erfc with fractional error < 1.2e-7 everywhere (Numerical Recipes "erfcc").
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
const Phi = (z) => 0.5 * erfc(-z / Math.SQRT2);
const SQ2PI = Math.sqrt(2 * Math.PI);
const npdf = (x, mu, sd) => { const z = (x - mu) / sd; return Math.exp(-0.5 * z * z) / (sd * SQ2PI); };

// ── small dense linear algebra (K ≤ ~40) ─────────────────────────────────────
// Symmetric eigen-decomposition by cyclic Jacobi rotations.
function symEig(A0) {
  const n = A0.length, A = A0.map(r => Float64Array.from(r));
  const V = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p][q];
      if (Math.abs(apq) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * apq);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = A[k][p], akq = A[k][q];
        A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = A[p][k], aqk = A[q][k];
        A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const values = A.map((r, i) => r[i]);
  const order = values.map((v, i) => i).sort((a, b) => values[a] - values[b]);
  return { values: order.map(i => values[i]), vectors: order.map(i => V.map(r => r[i])) };   // ascending
}

// Pseudo-inverse of a symmetric PSD matrix; eigenvalues below rcond·λmax are
// treated as zero (their directions get variance Infinity in seFromInfo).
function pinvSym(A, rcond = 1e-12) {
  const { values, vectors } = symEig(A), n = A.length;
  const lmax = Math.max(...values.map(Math.abs), 0);
  const P = Array.from({ length: n }, () => new Float64Array(n));
  const nullDirs = [];
  values.forEach((l, j) => {
    if (l > rcond * lmax && l > 0) {
      const v = vectors[j];
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) P[a][b] += v[a] * v[b] / l;
    } else nullDirs.push(vectors[j]);
  });
  return { P, nullDirs, values };
}

// ── components ───────────────────────────────────────────────────────────────
// A component: { key, id, sex: 'F'|'M', genus, label, mu0, sd0, beta, Tref }
//   mean at temperature T: mu0 + ln(1 + beta (T − Tref)); SD: sqrt(sd0² + (beta σT)²)
function compAt(c, T, sT) {
  const mu = c.mu0 + Math.log(1 + c.beta * (T - c.Tref));
  return { mu, sd: Math.sqrt(c.sd0 * c.sd0 + (c.beta * sT) ** 2) };
}

// Build the components the app's identifier uses (js/species.js +
// SpeciesModel in js/detector.js): female and male per species.
//   eng: require('../lib/load-engine')()   (SPECIES_DB, WINGBEAT_MODEL)
//   o.ids: species ids (default all); o.sexes: ['F','M']; o.meas (0.004);
//   o.maleRatio (default: each species' maleRatio, the genus' published
//   male/female ratio), o.maleRatioSD (WINGBEAT_MODEL.MALE_RATIO_SD) —
//   SpeciesModel's values.
function catalogueComponents(eng, o = {}) {
  const { SPECIES_DB, WINGBEAT_MODEL: W } = eng;
  const ids = o.ids || SPECIES_DB.map(s => s.id);
  const sexes = o.sexes || ['F', 'M'];
  const meas = o.meas ?? 0.004, mrSD = o.maleRatioSD ?? W.MALE_RATIO_SD ?? 0.10;
  const out = [];
  for (const id of ids) {
    const sp = SPECIES_DB.find(s => s.id === id);
    if (!sp) throw new Error('unknown species ' + id);
    const cv = (sp.freqSigma ?? sp.freq * W.CV) / sp.freq, beta = sp.freqTempCoef ?? W.TEMP_COEF;
    const mr = o.maleRatio ?? sp.maleRatio ?? W.MALE_RATIO;
    const sdF = Math.sqrt(cv * cv + meas * meas);
    for (const sex of sexes) {
      const male = sex === 'M';
      out.push({
        key: `${id}:${sex}`, id, sex, genus: sp.genus, label: `${sp.name} ${male ? '♂' : '♀'}`,
        mu0: Math.log(sp.freq) + (male ? Math.log(mr) : 0),
        sd0: male ? Math.sqrt(sdF * sdF + mrSD * mrSD) : sdF, beta, Tref: W.T_REF,
      });
    }
  }
  return out;
}

// A free-standing component (e.g. fitted to a reference collection).
function makeComponent(key, muLn, sdLn, extra = {}) {
  return Object.assign({ key, id: key, sex: '?', genus: '?', label: key, mu0: muLn, sd0: sdLn, beta: 0, Tref: 26 }, extra);
}

// Temperature context → per-component (mu, sd).
//   temp: { mode: 'marginal', T: 26, sdT: 3.5 } | { mode: 'fixed', T, sdT } (same maths)
function compParams(comps, temp) {
  const T = temp?.T ?? 26, sT = temp?.sdT ?? 0;
  return comps.map(c => compAt(c, T, sT));
}

// Probability mass of each component inside a band [fLo, fHi] (Hz) — the
// fraction of that component's population the detector can track at all.
function bandMass(params, band) {
  if (!band) return params.map(() => 1);
  const a = Math.log(band[0]), b = Math.log(band[1]);
  return params.map(p => Math.max(1e-300, Phi((b - p.mu) / p.sd) - Phi((a - p.mu) / p.sd)));
}

// ── likelihood matrix ────────────────────────────────────────────────────────
// obs: array of ln f0 numbers, or of { x, T, sdT } (per-observation temperature).
// Returns { L: Float64Array N×K (row-major) of selection-conditional densities
//           g_k(x_i) = f_k(x_i) / w_k, w: Float64Array K (selection prob.), N, K }
//   o.temp: as compParams (used for observations without their own T)
//   o.band: [fLo, fHi] Hz — observations are only made inside it (truncation)
//   o.eff:  detection efficiency per component (multiplies w), default 1
function likMatrix(obs, comps, o = {}) {
  const N = obs.length, K = comps.length;
  const base = compParams(comps, o.temp);
  const w = Float64Array.from(bandMass(base, o.band), (m, k) => m * (o.eff ? o.eff[k] : 1));
  const L = new Float64Array(N * K);
  let perObs = false;
  for (let i = 0; i < N; i++) {
    const ob = obs[i], x = typeof ob === 'number' ? ob : ob.x;
    const own = typeof ob === 'object' && ob.T !== undefined;
    perObs = perObs || own;
    for (let k = 0; k < K; k++) {
      const p = own ? compAt(comps[k], ob.T, ob.sdT ?? 0) : base[k];
      L[i * K + k] = npdf(x, p.mu, p.sd) / w[k];
    }
  }
  // xs / params / band / eff are kept so gibbs() can move component centres.
  const xs = perObs ? null : Float64Array.from(obs, ob => (typeof ob === 'number' ? ob : ob.x));
  return { L, w, N, K, xs, params: perObs ? null : base, band: o.band || null, eff: o.eff || null };
}

// ── EM (MLE, or MAP under a Dirichlet(alpha) prior with alpha ≥ 1) ───────────
function _emStep(L, N, K, rho, alphaM1, out) {
  out.fill(0);
  let ll = 0;
  for (let i = 0; i < N; i++) {
    let p = 0; const o = i * K;
    for (let k = 0; k < K; k++) p += rho[k] * L[o + k];
    if (!(p > 0)) p = 1e-300;
    ll += Math.log(p);
    const ip = 1 / p;
    for (let k = 0; k < K; k++) out[k] += rho[k] * L[o + k] * ip;
  }
  let s = 0;
  for (let k = 0; k < K; k++) { out[k] = Math.max(0, out[k] + alphaM1[k]); s += out[k]; }
  for (let k = 0; k < K; k++) out[k] /= s;
  return ll;
}
function logLik(L, N, K, rho) {
  let ll = 0;
  for (let i = 0; i < N; i++) { let p = 0; const o = i * K; for (let k = 0; k < K; k++) p += rho[k] * L[o + k]; ll += Math.log(Math.max(p, 1e-300)); }
  return ll;
}
function logPrior(rho, alphaM1) { let s = 0; for (let k = 0; k < rho.length; k++) if (alphaM1[k]) s += alphaM1[k] * Math.log(Math.max(rho[k], 1e-300)); return s; }

//  lik: likMatrix(); o: { alpha (number or array, default 1 = MLE), init, maxIter, tol }
function em(lik, o = {}) {
  const { L, N, K } = lik;
  const alpha = Array.isArray(o.alpha) ? o.alpha : new Array(K).fill(o.alpha ?? 1);
  const aM1 = Float64Array.from(alpha, a => Math.max(0, a - 1));
  let rho = Float64Array.from(o.init || new Array(K).fill(1 / K));
  const r1 = new Float64Array(K), r2 = new Float64Array(K), rn = new Float64Array(K), tmp = new Float64Array(K);
  const obj = (r) => logLik(L, N, K, r) + logPrior(r, aM1);
  let f = obj(rho), it = 0, conv = false;
  const maxIter = o.maxIter ?? 5000, tol = o.tol ?? 1e-10;
  for (; it < maxIter; it++) {
    // SQUAREM (S3): two EM steps, extrapolate, stabilise with one EM step.
    _emStep(L, N, K, rho, aM1, r1);
    _emStep(L, N, K, r1, aM1, r2);
    let sr = 0, sv = 0;
    for (let k = 0; k < K; k++) { const a = r1[k] - rho[k], v = r2[k] - 2 * r1[k] + rho[k]; sr += a * a; sv += v * v; }
    let step = sv > 0 ? -Math.sqrt(sr / sv) : -1;
    let accepted = false;
    if (step < -1) {
      for (let k = 0; k < K; k++) {
        const a = r1[k] - rho[k], v = r2[k] - 2 * r1[k] + rho[k];
        tmp[k] = rho[k] - 2 * step * a + step * step * v;
      }
      let ok = true, s = 0;
      for (let k = 0; k < K; k++) { if (tmp[k] < 0) { if (tmp[k] < -1e-12) ok = false; tmp[k] = 0; } s += tmp[k]; }
      if (ok && s > 0) {
        for (let k = 0; k < K; k++) tmp[k] /= s;
        _emStep(L, N, K, tmp, aM1, rn);
        const fn = obj(rn);
        if (fn >= f - 1e-9 * Math.abs(f)) { accepted = true; rho.set(rn); }
      }
    }
    if (!accepted) rho.set(r2);
    const fNew = obj(rho);
    if (Math.abs(fNew - f) <= tol * (Math.abs(f) + 1)) { f = fNew; conv = true; it++; break; }
    f = fNew;
  }
  return { rho: Array.from(rho), logLik: logLik(L, N, K, rho), objective: f, iterations: it, converged: conv };
}

// Population composition π from detected composition ρ and selection w.
function toPopulation(rho, w) {
  const v = rho.map((r, k) => r / w[k]), s = v.reduce((a, b) => a + b, 0);
  return v.map(x => x / s);
}

// ── information ──────────────────────────────────────────────────────────────
// Observed information for the K−1 free proportions (component K = reference).
function observedInfo(lik, rho) {
  const { L, N, K } = lik, I = Array.from({ length: K - 1 }, () => new Float64Array(K - 1));
  const s = new Float64Array(K - 1);
  for (let i = 0; i < N; i++) {
    const o = i * K; let p = 0;
    for (let k = 0; k < K; k++) p += rho[k] * L[o + k];
    if (!(p > 0)) continue;
    for (let j = 0; j < K - 1; j++) s[j] = (L[o + j] - L[o + K - 1]) / p;
    for (let a = 0; a < K - 1; a++) for (let b = a; b < K - 1; b++) I[a][b] += s[a] * s[b];
  }
  for (let a = 0; a < K - 1; a++) for (let b = 0; b < a; b++) I[a][b] = I[b][a];
  return I.map(r => Array.from(r));
}

// Quadrature grid over ln f0 covering every component (± 7 SD), or the band.
function _grid(params, band, n = 3000) {
  let lo = Math.min(...params.map(p => p.mu - 7 * p.sd)), hi = Math.max(...params.map(p => p.mu + 7 * p.sd));
  if (band) { lo = Math.max(lo, Math.log(band[0])); hi = Math.min(hi, Math.log(band[1])); }
  const dx = (hi - lo) / (n - 1);
  return { xs: Array.from({ length: n }, (_, i) => lo + i * dx), dx };
}

// Selection-conditional component densities on a grid: G[k][g].
function densityGrid(comps, o = {}) {
  const params = compParams(comps, o.temp);
  const w = bandMass(params, o.band).map((m, k) => m * (o.eff ? o.eff[k] : 1));
  const { xs, dx } = _grid(params, o.band, o.n || 3000);
  const G = params.map((p, k) => Float64Array.from(xs, x => npdf(x, p.mu, p.sd) / w[k]));
  return { G, xs, dx, w, params };
}

// Expected per-observation Fisher information for the K−1 free proportions of
// the DETECTED composition rho. dg: densityGrid() (or pass comps + o).
function expectedInfo(dg, rho) {
  const { G, dx } = dg, K = G.length, n = G[0].length;
  const I = Array.from({ length: K - 1 }, () => new Float64Array(K - 1));
  const s = new Float64Array(K - 1);
  for (let g = 0; g < n; g++) {
    let p = 0; for (let k = 0; k < K; k++) p += rho[k] * G[k][g];
    if (!(p > 1e-300)) continue;
    for (let j = 0; j < K - 1; j++) s[j] = G[j][g] - G[K - 1][g];
    const wgt = dx / p;
    for (let a = 0; a < K - 1; a++) { const sa = s[a] * wgt; if (sa === 0) continue; for (let b = a; b < K - 1; b++) I[a][b] += sa * s[b]; }
  }
  for (let a = 0; a < K - 1; a++) for (let b = 0; b < a; b++) I[a][b] = I[b][a];
  return I.map(r => Array.from(r));
}

// Covariance of all K proportions (ρ_K = 1 − Σ others) from the (K−1)
// information matrix I scaled by N. Directions with no information get
// variance Infinity. Returns { cov (K×K), se (K), cond, nullDirs }.
function covFromInfo(I, N = 1, rcond = 1e-10) {
  const K = I.length + 1;
  if (K === 1) return { cov: [[0]], se: [0], cond: 1, nullDirs: [] };
  const { P, nullDirs, values } = pinvSym(I, rcond);
  const lmax = Math.max(...values), lmin = Math.min(...values);
  const cond = lmin > 0 ? lmax / lmin : Infinity;
  const full = (a, b) => {               // J P Jᵀ with J = [I; −1ᵀ]
    const row = (i, j) => (i < K - 1 && j < K - 1) ? P[i][j] : 0;
    if (a < K - 1 && b < K - 1) return row(a, b);
    if (a === K - 1 && b === K - 1) { let s = 0; for (let i = 0; i < K - 1; i++) for (let j = 0; j < K - 1; j++) s += P[i][j]; return s; }
    const i = a < K - 1 ? a : b; let s = 0; for (let j = 0; j < K - 1; j++) s -= P[i][j]; return s;
  };
  const cov = Array.from({ length: K }, (_, a) => Array.from({ length: K }, (_, b) => full(a, b) / N));
  // A null direction v of I (free coordinates) moves the full composition along
  // u = (v, −Σv): any proportion (or group sum, see groupSE) with a non-zero
  // component along u is not identifiable at any N.
  const nullFull = nullDirs.map(v => { const u = v.slice(); u.push(-v.reduce((a, b) => a + b, 0)); return u; });
  const se = cov.map((r, k) => (nullFull.some(u => Math.abs(u[k]) > 1e-6) ? Infinity : Math.sqrt(Math.max(0, r[k]))));
  return { cov, se, cond, nullDirs: nullFull };
}

// SE of a group sum Σ_{k∈G} ρ_k (or any linear combination a·ρ).
function groupSE(cf, members) {
  const a = new Array(cf.cov.length).fill(0); for (const k of members) a[k] = 1;
  for (const u of cf.nullDirs) { let d = 0; for (let k = 0; k < a.length; k++) d += a[k] * u[k]; if (Math.abs(d) > 1e-6) return Infinity; }
  let v = 0; for (let i = 0; i < a.length; i++) if (a[i]) for (let j = 0; j < a.length; j++) if (a[j]) v += cf.cov[i][j];
  return Math.sqrt(Math.max(0, v));
}

// Population-composition covariance (delta method) from the detected one.
function populationCov(rho, w, covRho) {
  const K = rho.length, S = rho.reduce((a, r, k) => a + r / w[k], 0);
  const pi = rho.map((r, k) => r / w[k] / S);
  const Gm = Array.from({ length: K }, (_, k) => Array.from({ length: K }, (_, j) => ((k === j ? 1 : 0) - pi[k]) / (w[j] * S)));
  const C = Array.from({ length: K }, () => new Array(K).fill(0));
  for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) {
    let s = 0; for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) s += Gm[a][i] * covRho[i][j] * Gm[b][j];
    C[a][b] = s;
  }
  return { pi, cov: C, se: C.map((r, k) => Math.sqrt(Math.max(0, r[k]))) };
}

// ── identifiable partition ───────────────────────────────────────────────────
// Bhattacharyya coefficient between two grid densities (overlap, 0..1).
function _bc(a, b, dx) { let s = 0; for (let g = 0; g < a.length; g++) s += Math.sqrt(a[g] * b[g]); return s * dx; }

// Covariance of all K proportions from N·I + ridge·1 (a weak Gaussian prior,
// SD 1/√ridge per free proportion): finite even where I is singular, so its
// correlations expose WHICH proportions are confounded with which.
function ridgeCov(I, N, ridge = 1) {
  const K = I.length + 1;
  const A = I.map((r, i) => r.map((v, j) => N * v + (i === j ? ridge : 0)));
  const { P } = pinvSym(A, 1e-15);
  const full = (a, b) => {
    if (a < K - 1 && b < K - 1) return P[a][b];
    if (a === K - 1 && b === K - 1) { let s = 0; for (let i = 0; i < K - 1; i++) for (let j = 0; j < K - 1; j++) s += P[i][j]; return s; }
    const i = a < K - 1 ? a : b; let s = 0; for (let j = 0; j < K - 1; j++) s -= P[i][j]; return s;
  };
  return Array.from({ length: K }, (_, a) => Array.from({ length: K }, (_, b) => full(a, b)));
}

// Greedy merge: while some group's proportion has SE > seMax at N detections,
// merge the pair of groups whose proportions are most NEGATIVELY correlated
// (the signature of confounding: one can be traded for the other while their
// sum stays well determined), among pairs involving a group that fails the
// SE target; ties broken by density overlap (Bhattacharyya). Within-group
// weights follow the current composition rho. Returns the groups (arrays of
// component indices), their proportions and SEs, and the merge history.
function identifiablePartition(dg, rho, N, seMax = 0.1, o = {}) {
  const K = dg.G.length, n = dg.G[0].length;
  let groups = Array.from({ length: K }, (_, k) => [k]);
  const history = [];
  const gDens = (grp) => {
    const tot = grp.reduce((s, k) => s + rho[k], 0), d = new Float64Array(n);
    for (const k of grp) { const wk = tot > 0 ? rho[k] / tot : 1 / grp.length; for (let g = 0; g < n; g++) d[g] += wk * dg.G[k][g]; }
    return d;
  };
  for (;;) {
    const G = groups.map(gDens), r = groups.map(grp => Math.max(grp.reduce((s, k) => s + rho[k], 0), 1e-9));
    if (groups.length === 1) return { groups, rho: r, se: [0], history };
    const I = expectedInfo({ G, dx: dg.dx }, r);
    const se = covFromInfo(I, N, o.rcond ?? 1e-10).se;
    const bad = se.map(v => v > seMax);
    if (!bad.some(Boolean)) return { groups, rho: r, se, history };
    const C = ridgeCov(I, N, o.ridge ?? 1);
    let best = null;
    for (let a = 0; a < groups.length; a++) for (let b = a + 1; b < groups.length; b++) {
      if (!bad[a] && !bad[b]) continue;
      const corr = C[a][b] / Math.sqrt(C[a][a] * C[b][b]);
      const bc = _bc(G[a], G[b], dg.dx);
      if (!best || corr < best.corr - 1e-9 || (Math.abs(corr - best.corr) <= 1e-9 && bc > best.bc)) best = { a, b, corr, bc };
    }
    history.push({ merged: [groups[best.a].slice(), groups[best.b].slice()], corr: best.corr, overlap: best.bc, seBefore: [se[best.a], se[best.b]] });
    const merged = groups[best.a].concat(groups[best.b]).sort((x, y) => x - y);
    groups = groups.filter((_, i) => i !== best.a && i !== best.b).concat([merged]).sort((x, y) => x[0] - y[0]);
  }
}

// ── Gibbs sampler (data augmentation) ────────────────────────────────────────
function _gamma(R, a) {                  // Marsaglia & Tsang (2000); a > 0
  if (a < 1) return _gamma(R, a + 1) * Math.pow(R.u() || 1e-300, 1 / a);
  const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do { x = R.g(); v = 1 + c * x; } while (v <= 0);
    v = v * v * v; const u = R.u();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}
function dirichlet(R, a) { const g = a.map(x => _gamma(R, x)); const s = g.reduce((p, q) => p + q, 0); return g.map(x => Math.max(x / s, 1e-300)); }

// ln Γ(x), Lanczos (g = 7, n = 9), |error| < 1e-13 for x > 0.
const _LZ = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
function lgamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1; let a = _LZ[0]; const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += _LZ[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
function logDirichlet(x, a) {
  let s = lgamma(a.reduce((p, q) => p + q, 0));
  for (let k = 0; k < a.length; k++) s += (a[k] - 1) * Math.log(Math.max(x[k], 1e-300)) - lgamma(a[k]);
  return s;
}

const quantile = (v, q) => { const s = Float64Array.from(v).sort(), i = (s.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };

// lik: likMatrix(); o: { alpha (0.5), iters (2000), burn (300), thin (1), seed,
//   groups: optional array of index groups whose SUM is also summarised,
//   mh: Metropolis–Hastings moves per sweep (default 2) }
// Each sweep = one data-augmentation update (allocations z, then ρ | z ~
// Dirichlet) followed by `mh` Metropolis–Hastings moves on ρ against the exact
// marginal likelihood with a Dirichlet(c·ρ) proposal. Data augmentation alone
// mixes very slowly when components overlap (z and ρ are then almost
// deterministic functions of each other); the MH moves fix that, at O(N·K)
// each. The proposal concentration c adapts during burn-in (target ≈ 30 %).
//
// o.centreSD = τ > 0 makes the component CENTRES uncertain too: each component's
// ln-f0 centre gets an offset δ_k ~ N(0, τ²), sampled (Metropolis–Hastings,
// given the allocations) along with ρ. This propagates catalogue error (a
// centre known only to ±τ) into the intervals instead of turning it into
// confident bias. Needs likMatrix() output without per-observation T.
// CAUTION (docs/INNOVATION.md §A): on synthetic pools with a mis-specified
// catalogue this did NOT restore coverage and doubled the error — with
// overlapping components the centres and the proportions trade off. Prefer a
// systematic-error term from a calibration study (statistical ⊕ systematic).
// Returns posterior mean / median / 95 % interval for ρ (detected) and π (population).
function gibbs(lik, o = {}) {
  const { N, K } = lik, R = rng(o.seed ?? 1);
  const L = lik.L.slice(), w = Float64Array.from(lik.w);   // local: centre moves rewrite columns
  const alpha = Array.isArray(o.alpha) ? o.alpha : new Array(K).fill(o.alpha ?? 0.5);
  const iters = o.iters ?? 2000, burn = o.burn ?? 300, thin = o.thin ?? 1, nMH = o.mh ?? 2;
  const tau = o.centreSD ?? 0;
  if (tau > 0 && !lik.xs) throw new Error('gibbs: centreSD needs likMatrix() output without per-observation temperature');
  const off = new Float64Array(K), z = new Int32Array(N), stepC = new Float64Array(K).fill(tau / 2);
  const lo = lik.band ? Math.log(lik.band[0]) : -Infinity, hi = lik.band ? Math.log(lik.band[1]) : Infinity;
  const massAt = (k, d) => {
    const p = lik.params[k], e = lik.eff ? lik.eff[k] : 1;
    if (!lik.band) return e;
    return e * Math.max(1e-300, Phi((hi - p.mu - d) / p.sd) - Phi((lo - p.mu - d) / p.sd));
  };
  let rho = o.init ? o.init.slice() : em(lik, { maxIter: 200 }).rho.map(v => 0.98 * v + 0.02 / K);
  const n = new Float64Array(K), pr = new Float64Array(K);
  const aM1 = Float64Array.from(alpha, a => a - 1);
  const target = (r) => logLik(L, N, K, r) + logPrior(r, aM1);
  let cur = target(rho), c = Math.max(50, N), acc = 0, tries = 0;
  const samples = [], wS = [], offS = [];
  for (let it = 0; it < burn + iters; it++) {
    n.fill(0);
    for (let i = 0; i < N; i++) {
      const o2 = i * K; let s = 0;
      for (let k = 0; k < K; k++) { s += rho[k] * L[o2 + k]; pr[k] = s; }
      const u = R.u() * s; let k = 0; while (k < K - 1 && pr[k] < u) k++;
      n[k]++; z[i] = k;
    }
    if (tau > 0) {
      // centre offsets | allocations: random-walk MH per component, then
      // rewrite that component's likelihood column (and its selection mass).
      const sums = new Float64Array(K), sq = new Float64Array(K);
      for (let i = 0; i < N; i++) { const k = z[i], x = lik.xs[i] - lik.params[k].mu; sums[k] += x; sq[k] += x * x; }
      for (let k = 0; k < K; k++) {
        const sd = lik.params[k].sd, nk = n[k];
        // Σ_{i∈k} −(x_i − d)²/2sd² = −(sq − 2 d sum + nk d²)/2sd²
        const ll = (d) => -(sq[k] - 2 * d * sums[k] + nk * d * d) / (2 * sd * sd) - nk * Math.log(massAt(k, d)) - 0.5 * (d / tau) ** 2;
        const step = Math.min(stepC[k], sd / Math.sqrt(Math.max(1, nk)) * 2.4);
        const d1 = off[k] + step * R.g();
        if (Math.log(R.u() || 1e-300) < ll(d1) - ll(off[k])) {
          off[k] = d1; const wk = massAt(k, d1); w[k] = wk;
          const mu = lik.params[k].mu + d1;
          for (let i = 0; i < N; i++) L[i * K + k] = npdf(lik.xs[i], mu, sd) / wk;
        }
      }
    }
    rho = dirichlet(R, alpha.map((a, k) => a + n[k]));
    cur = target(rho);
    for (let m = 0; m < nMH; m++) {
      const aF = rho.map(v => c * v + 0.01), prop = dirichlet(R, aF), aB = prop.map(v => c * v + 0.01);
      const nxt = target(prop);
      const logA = nxt - cur + logDirichlet(rho, aB) - logDirichlet(prop, aF);
      tries++;
      if (Math.log(R.u() || 1e-300) < logA) { rho = prop; cur = nxt; acc++; }
    }
    if (it < burn && tries >= 40) { const rate = acc / tries; c *= rate > 0.3 ? 0.7 : 1.4; c = Math.min(Math.max(c, 2), 1e7); acc = 0; tries = 0; }
    if (it >= burn && (it - burn) % thin === 0) { samples.push(rho); wS.push(tau > 0 ? Array.from(w) : null); if (tau > 0) offS.push(Array.from(off)); }
  }
  const out = summarise(samples, tau > 0 ? wS : lik.w, o.groups);
  if (tau > 0) out.centreOffset = Array.from({ length: K }, (_, k) => mean_(offS.map(s => s[k])));
  if (o.keep) out.samples = samples;
  return out;
}
const mean_ = (a) => a.reduce((s, x) => s + x, 0) / a.length;

// w: one selection vector for all samples, or one per sample.
function summarise(samples, w, groups) {
  const K = samples[0].length;
  const perSample = Array.isArray(w) && Array.isArray(w[0]);
  const pis = samples.map((r, s) => toPopulation(r, perSample ? w[s] : w));
  const stat = (arr) => {
    const m = arr.reduce((a, b) => a + b, 0) / arr.length;
    return { mean: m, median: quantile(arr, 0.5), lo: quantile(arr, 0.025), hi: quantile(arr, 0.975), sd: Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, arr.length - 1)) };
  };
  const out = {
    n: samples.length,
    rho: Array.from({ length: K }, (_, k) => stat(samples.map(s => s[k]))),
    pi: Array.from({ length: K }, (_, k) => stat(pis.map(s => s[k]))),
  };
  if (groups) out.groups = groups.map(g => ({ members: g, rho: stat(samples.map(s => g.reduce((a, k) => a + s[k], 0))), pi: stat(pis.map(s => g.reduce((a, k) => a + s[k], 0))) }));
  return out;
}

// ── a shared, unknown pool temperature (one room-night) ──────────────────────
// Profile likelihood over a temperature grid: for each T, components at
// (T, within-pool spread sdT) and EM for ρ; the prior N(T_MEAN, T_SD²) is added.
//   o: { Tmean 26, Tsd 3.5, sdT (within-pool) 0.5, Tgrid step 0.25, band, eff, alpha }
function emSharedT(obs, comps, o = {}) {
  const Tm = o.Tmean ?? 26, Ts = o.Tsd ?? 3.5, sdT = o.sdT ?? 0.5, step = o.step ?? 0.25;
  const span = o.span ?? 4;
  let best = null, init = null;
  const prof = [];
  for (let T = Tm - span * Ts; T <= Tm + span * Ts + 1e-9; T += step) {
    const lik = likMatrix(obs, comps, { temp: { T, sdT }, band: o.band, eff: o.eff });
    const r = em(lik, { alpha: o.alpha, init, tol: 1e-9 });
    init = r.rho;
    const obj = r.objective - 0.5 * ((T - Tm) / Ts) ** 2;
    prof.push({ T, obj });
    if (!best || obj > best.obj) best = { T, obj, fit: r, w: Array.from(lik.w) };
  }
  // profile-likelihood 95 % interval for T (drop of 1.92)
  const inT = prof.filter(p => p.obj >= best.obj - 1.92).map(p => p.T);
  return { T: best.T, Tci: [Math.min(...inT), Math.max(...inT)], rho: best.fit.rho, pi: toPopulation(best.fit.rho, best.w), w: best.w, profile: prof };
}

// ── individual calls with a pool-level prior (empirical Bayes) ───────────────
// P(component k | x_i) ∝ ρ_k g_k(x_i). With ρ = the app's flat prior this is
// the per-detection identifier; with ρ̂ from the pool it borrows strength.
function individualPosterior(lik, rho, i) {
  const { L, K } = lik, o = i * K; let s = 0; const p = new Array(K);
  for (let k = 0; k < K; k++) { p[k] = rho[k] * L[o + k]; s += p[k]; }
  return p.map(v => v / (s || 1));
}

// Prior over DETECTED components equivalent to a population prior π0 (e.g.
// the app's: 1 per native female, 0.25 per male, before normalisation).
function detectedFromPopulation(pi0, w) { const v = pi0.map((p, k) => p * w[k]); const s = v.reduce((a, b) => a + b, 0); return v.map(x => x / s); }

module.exports = {
  erfc, Phi, npdf, symEig, pinvSym,
  catalogueComponents, makeComponent, compAt, compParams, bandMass,
  likMatrix, em, logLik, toPopulation, observedInfo, densityGrid, expectedInfo, covFromInfo, groupSE, populationCov,
  identifiablePartition, gibbs, dirichlet, lgamma, logDirichlet, summarise, quantile, emSharedT, individualPosterior, detectedFromPopulation,
};
