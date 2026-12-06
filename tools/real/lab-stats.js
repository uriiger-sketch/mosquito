'use strict';
/*
 * Numerical routines for tools/real/lab.js — Node built-ins only, deterministic.
 *
 *   wilson(k, n)                 Wilson score 95 % interval for a proportion
 *   poissonCI(k)                 exact (Garwood) 95 % interval for a Poisson count
 *   gammaP, chi2inv, logGamma    regularised incomplete gamma and its inverse
 *   ols(X, y)                    least squares by Householder QR (+ (X'X)⁻¹, residuals)
 *   cr1(X, resid, XtXinv, keys)  cluster-robust (CR1) covariance
 *   clusterBootstrap(...)        stratified cluster bootstrap with a seeded RNG
 *   firthLogistic(X, y)          Firth-penalised logistic regression (finite under separation)
 *   d50Profile(x, y)             dose-50 of logit p = b0 + b1·x with a profile
 *                                penalised-likelihood 95 % interval
 *   airDensity(T, RH, p)         moist-air density (kg/m³)
 *   quantile, median             type-7 quantiles
 *
 * References for the methods (no numbers are taken from them):
 *   Wilson EB 1927, J Am Stat Assoc 22:209 · Garwood F 1936, Biometrika 28:437 ·
 *   Firth D 1993, Biometrika 80:27 · Heinze G & Schemper M 2002, Stat Med 21:2409 ·
 *   Cameron AC & Miller DL 2015, J Hum Resour 50:317 (cluster-robust inference) ·
 *   Alduchov OA & Eskridge RE 1996, J Appl Meteorol 35:601 (Magnus formula).
 */

const Z975 = 1.959963984540054;          // standard normal 0.975 quantile
const CHI2_1_95 = 3.841458820694124;     // χ²₁ 0.95 quantile

// ── order statistics ──────────────────────────────────────────────────────
function quantile(a, q) {
  const s = Float64Array.from(a.filter(Number.isFinite)).sort();
  if (!s.length) return null;
  const h = (s.length - 1) * q, lo = Math.floor(h), hi = Math.min(s.length - 1, lo + 1);
  return s[lo] + (h - lo) * (s[hi] - s[lo]);
}
const median = (a) => quantile(a, 0.5);
const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : null);

// ── proportions and counts ────────────────────────────────────────────────
function wilson(k, n, z = Z975) {
  if (!n) return { p: null, lo: null, hi: null };
  const p = k / n, z2 = z * z, den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den;
  const h = z * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den;
  return { p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}

// Lanczos approximation (g = 7, 9 terms), |error| < 1e-13 for x > 0.
const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
function logGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// Regularised lower incomplete gamma P(a, x): series for x < a + 1, else a
// Lentz continued fraction for Q = 1 − P.
function gammaP(a, x) {
  if (!(x > 0)) return 0;
  const lead = -x + a * Math.log(x) - logGamma(a);
  if (x < a + 1) {
    let ap = a, del = 1 / a, sum = del;
    for (let n = 0; n < 10000; n++) {
      ap += 1; del *= x / ap; sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-16) break;
    }
    return Math.min(1, sum * Math.exp(lead));
  }
  const TINY = 1e-300;
  let b = x + 1 - a, c = 1 / TINY, d = 1 / b, h = d;
  for (let i = 1; i < 10000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b; if (Math.abs(d) < TINY) d = TINY;
    c = b + an / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-16) break;
  }
  return Math.max(0, 1 - Math.exp(lead) * h);
}

// Quantile of the χ² distribution with nu degrees of freedom (bisection on P).
function chi2inv(p, nu) {
  if (!(p > 0)) return 0;
  const a = nu / 2;
  let lo = 0, hi = Math.max(1, nu);
  while (gammaP(a, hi / 2) < p) hi *= 2;
  for (let i = 0; i < 200 && hi - lo > 1e-14 * hi; i++) {
    const m = 0.5 * (lo + hi);
    if (gammaP(a, m / 2) < p) lo = m; else hi = m;
  }
  return 0.5 * (lo + hi);
}

// Exact two-sided 95 % interval for a Poisson mean given k events (Garwood).
function poissonCI(k) {
  return { lo: k === 0 ? 0 : chi2inv(0.025, 2 * k) / 2, hi: chi2inv(0.975, 2 * k + 2) / 2 };
}

// ── small dense linear algebra ────────────────────────────────────────────
function cholesky(A) {                    // A: array of rows (p×p, SPD) → L or null
  const p = A.length, L = Array.from({ length: p }, () => new Float64Array(p));
  for (let i = 0; i < p; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (!(s > 1e-300)) return null; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
  }
  return L;
}
function cholInverse(L) {
  const p = L.length, inv = Array.from({ length: p }, () => new Float64Array(p));
  // Solve L Lᵀ X = I column by column.
  for (let c = 0; c < p; c++) {
    const z = new Float64Array(p);
    for (let i = 0; i < p; i++) { let s = i === c ? 1 : 0; for (let k = 0; k < i; k++) s -= L[i][k] * z[k]; z[i] = s / L[i][i]; }
    for (let i = p - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < p; k++) s -= L[k][i] * inv[k][c]; inv[i][c] = s / L[i][i]; }
  }
  return inv;
}

// Ordinary least squares by Householder QR. X: array of n rows of length p.
// Returns null when X is rank-deficient (e.g. a bootstrap resample that lost a level).
function ols(X, y) {
  const n = X.length, p = n ? X[0].length : 0;
  if (n <= p) return null;
  const A = X.map(r => Float64Array.from(r)), b = Float64Array.from(y);
  const diag = new Float64Array(p);
  let scale = 0;
  for (const r of A) for (const v of r) scale = Math.max(scale, Math.abs(v));
  for (let j = 0; j < p; j++) {
    let nrm = 0;
    for (let i = j; i < n; i++) nrm += A[i][j] * A[i][j];
    nrm = Math.sqrt(nrm);
    if (nrm <= 1e-10 * Math.max(1, scale)) return null;
    const alpha = A[j][j] > 0 ? -nrm : nrm;
    const v = new Float64Array(n);
    for (let i = j; i < n; i++) v[i] = A[i][j];
    v[j] -= alpha;
    let vv = 0;
    for (let i = j; i < n; i++) vv += v[i] * v[i];
    if (vv > 0) {
      for (let c = j; c < p; c++) {
        let s = 0; for (let i = j; i < n; i++) s += v[i] * A[i][c];
        const f = 2 * s / vv; for (let i = j; i < n; i++) A[i][c] -= f * v[i];
      }
      let s = 0; for (let i = j; i < n; i++) s += v[i] * b[i];
      const f = 2 * s / vv; for (let i = j; i < n; i++) b[i] -= f * v[i];
    }
    diag[j] = A[j][j];
  }
  for (let j = 0; j < p; j++) if (Math.abs(diag[j]) <= 1e-10 * Math.max(1, scale)) return null;
  const beta = new Float64Array(p);
  for (let i = p - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < p; k++) s -= A[i][k] * beta[k]; beta[i] = s / A[i][i]; }
  // R⁻¹ (upper triangular), then (X'X)⁻¹ = R⁻¹ R⁻ᵀ.
  const Ri = Array.from({ length: p }, () => new Float64Array(p));
  for (let c = 0; c < p; c++) {
    for (let i = c; i >= 0; i--) {
      let s = i === c ? 1 : 0;
      for (let k = i + 1; k <= c; k++) s -= A[i][k] * Ri[k][c];
      Ri[i][c] = s / A[i][i];
    }
  }
  const XtXinv = Array.from({ length: p }, () => new Float64Array(p));
  for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) {
    let s = 0; for (let k = Math.max(i, j); k < p; k++) s += Ri[i][k] * Ri[j][k];
    XtXinv[i][j] = s;
  }
  const resid = new Float64Array(n);
  let rss = 0;
  for (let i = 0; i < n; i++) {
    let f = 0; for (let j = 0; j < p; j++) f += X[i][j] * beta[j];
    resid[i] = y[i] - f; rss += resid[i] * resid[i];
  }
  const sigma2 = rss / (n - p);
  return { beta: Array.from(beta), XtXinv, resid, rss, sigma2, df: n - p, n, p,
           se: Array.from({ length: p }, (_, j) => Math.sqrt(sigma2 * XtXinv[j][j])) };
}

// CR1 cluster-robust covariance: c·(X'X)⁻¹ [Σ_g (X_g'e_g)(X_g'e_g)'] (X'X)⁻¹,
// c = G/(G−1)·(n−1)/(n−p). keys[i] is observation i's cluster.
function cr1(X, resid, XtXinv, keys) {
  const n = X.length, p = X[0].length, by = new Map();
  for (let i = 0; i < n; i++) {
    let u = by.get(keys[i]);
    if (!u) { u = new Float64Array(p); by.set(keys[i], u); }
    for (let j = 0; j < p; j++) u[j] += X[i][j] * resid[i];
  }
  const G = by.size;
  if (G < 2) return null;
  const meat = Array.from({ length: p }, () => new Float64Array(p));
  for (const u of by.values()) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) meat[a][b] += u[a] * u[b];
  const c = G / (G - 1) * (n - 1) / (n - p);
  const tmp = Array.from({ length: p }, () => new Float64Array(p)), V = Array.from({ length: p }, () => new Float64Array(p));
  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) { let s = 0; for (let k = 0; k < p; k++) s += XtXinv[a][k] * meat[k][b]; tmp[a][b] = s; }
  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) { let s = 0; for (let k = 0; k < p; k++) s += tmp[a][k] * XtXinv[k][b]; V[a][b] = c * s; }
  return { V, G, se: Array.from({ length: p }, (_, j) => Math.sqrt(V[j][j])) };
}

// ── resampling ────────────────────────────────────────────────────────────
// mulberry32, identical to tools/lib/dsp.js rng().u (kept local: no coupling).
function rngU(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// Stratified cluster bootstrap. units: array; clusterOf(u) → key; stratumOf(u)
// → key (constant within a cluster); stat(sampleUnits) → number | number[] | null.
// Clusters are resampled with replacement within each stratum, so every
// resample keeps the design's strata (e.g. colony × sex).
function clusterBootstrap(units, { clusterOf, stratumOf = () => '', stat, B = 2000, seed = 1 }) {
  const clusters = new Map();
  for (const u of units) {
    const k = clusterOf(u);
    if (!clusters.has(k)) clusters.set(k, { stratum: stratumOf(u), units: [] });
    clusters.get(k).units.push(u);
  }
  const strata = new Map();
  for (const [k, c] of [...clusters.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))) {
    if (!strata.has(c.stratum)) strata.set(c.stratum, []);
    strata.get(c.stratum).push(c.units);
  }
  const groups = [...strata.keys()].sort().map(s => strata.get(s));
  const u = rngU(seed), out = [];
  let failed = 0;
  for (let b = 0; b < B; b++) {
    const sample = [];
    for (const g of groups) for (let i = 0; i < g.length; i++) sample.push(...g[Math.floor(u() * g.length)]);
    const s = stat(sample);
    if (s === null || s === undefined || (Array.isArray(s) ? s.some(v => !Number.isFinite(v)) : !Number.isFinite(s))) failed++;
    else out.push(s);
  }
  return { values: out, failed, clusters: clusters.size, strata: groups.length };
}

// ── logistic regression with Firth's penalty ──────────────────────────────
// Penalised log-likelihood l*(β) = Σ[y·η − log(1+e^η)] + ½·log det(X'WX).
// Firth's estimate is finite even under complete separation (all detected up
// to one distance, none beyond — the expected outcome of a clean range trial).
function softplus(e) { return e > 0 ? e + Math.log1p(Math.exp(-e)) : Math.log1p(Math.exp(e)); }
function fisherInfo(X, beta) {
  const p = beta.length, I = Array.from({ length: p }, () => new Float64Array(p)), pr = [];
  for (const x of X) {
    let e = 0; for (let j = 0; j < p; j++) e += x[j] * beta[j];
    const pi = 1 / (1 + Math.exp(-e)), w = pi * (1 - pi);
    pr.push(pi);
    for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) I[a][b] += w * x[a] * x[b];
  }
  return { I, pr };
}
function penLL(X, y, beta) {
  let ll = 0;
  for (let i = 0; i < X.length; i++) {
    let e = 0; for (let j = 0; j < beta.length; j++) e += X[i][j] * beta[j];
    ll += y[i] * e - softplus(e);
  }
  const L = cholesky(fisherInfo(X, beta).I);
  if (!L) return -Infinity;
  let ld = 0; for (let j = 0; j < L.length; j++) ld += 2 * Math.log(L[j][j]);
  return ll + 0.5 * ld;
}
function firthLogistic(X, y, { maxIter = 200, tol = 1e-9, maxStep = 5 } = {}) {
  const p = X[0].length;
  let beta = new Float64Array(p), converged = false, it = 0;
  for (; it < maxIter; it++) {
    const { I, pr } = fisherInfo(X, beta), L = cholesky(I);
    if (!L) break;
    const Iinv = cholInverse(L), U = new Float64Array(p);
    for (let i = 0; i < X.length; i++) {
      const x = X[i], w = pr[i] * (1 - pr[i]);
      let h = 0;
      for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) h += x[a] * Iinv[a][b] * x[b];
      h *= w;
      const r = y[i] - pr[i] + h * (0.5 - pr[i]);
      for (let a = 0; a < p; a++) U[a] += x[a] * r;
    }
    const step = new Float64Array(p);
    for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) step[a] += Iinv[a][b] * U[b];
    const mx = Math.max(...step.map(Math.abs));
    if (mx > maxStep) for (let a = 0; a < p; a++) step[a] *= maxStep / mx;
    const l0 = penLL(X, y, beta);
    let t = 1, next;
    for (let h = 0; h < 40; h++, t /= 2) {
      next = beta.map((v, a) => v + t * step[a]);
      if (penLL(X, y, next) >= l0 - 1e-12) break;
    }
    beta = next;
    if (Math.max(...step.map(v => Math.abs(v * t))) < tol) { converged = true; break; }
  }
  const L = cholesky(fisherInfo(X, beta).I);
  return { beta: Array.from(beta), cov: L ? cholInverse(L).map(r => Array.from(r)) : null,
           penLL: penLL(X, y, beta), converged, iterations: it };
}

// Golden-section maximum of f on [a, b].
function goldenMax(f, a, b, iters = 80) {
  const r = (Math.sqrt(5) - 1) / 2;
  let c = b - r * (b - a), d = a + r * (b - a), fc = f(c), fd = f(d);
  for (let i = 0; i < iters; i++) {
    if (fc >= fd) { b = d; d = c; fd = fc; c = b - r * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + r * (b - a); fd = f(d); }
  }
  return fc >= fd ? { x: c, f: fc } : { x: d, f: fd };
}

// Max over the slope b1 of l*(b0 = −b1·g, b1): the model constrained to have
// its 50 % point at x = g. Coarse scan (dense near 0) + golden refinement, so a
// non-concave penalty cannot trap the search.
function profileAt(X, y, g) {
  const f = (b1) => penLL(X, y, [-b1 * g, b1]);
  const grid = [];
  for (let v = -5; v <= 5 + 1e-9; v += 0.05) grid.push(Math.sign(v) * (Math.exp(Math.abs(v)) - 1));
  let bi = 0, bf = -Infinity;
  grid.forEach((b1, i) => { const v = f(b1); if (v > bf) { bf = v; bi = i; } });
  const lo = grid[Math.max(0, bi - 1)], hi = grid[Math.min(grid.length - 1, bi + 1)];
  const r = goldenMax(f, lo, hi);
  return r.f > bf ? r.f : bf;
}

// d50 for logit P(detect) = b0 + b1·x, x = ln(distance): x50 = −b0/b1.
// 95 % interval = {g : 2·[l*(β̂) − max_b1 l*(−b1·g, b1)] ≤ χ²₁,0.95} (profile
// penalised likelihood, Heinze & Schemper 2002). Bounds that do not close
// inside x ∈ [min − 3, max + 3] are reported as open (null).
function d50Profile(x, y) {
  const X = x.map(v => [1, v]);
  const fit = firthLogistic(X, y);
  const [b0, b1] = fit.beta;
  const xmin = Math.min(...x), xmax = Math.max(...x);
  const res = { b0, b1, converged: fit.converged, cov: fit.cov, n: x.length, k: y.reduce((s, v) => s + v, 0),
                x50: null, lo: null, hi: null, declines: b1 < 0 };
  if (!(b1 < 0)) return res;                      // detection does not fall with distance
  const g0 = -b0 / b1;
  res.x50 = g0;
  const lmax = fit.penLL;
  const dev = (g) => 2 * (lmax - profileAt(X, y, g));
  const span = [xmin - 3, xmax + 3];
  const bound = (dir) => {
    // Walk out from the estimate until the deviance exceeds the cut-off, then bisect.
    let inside = g0, step = 0.05 * Math.max(0.5, xmax - xmin), g = g0;
    for (;;) {
      g = inside + dir * step;
      if ((dir < 0 && g < span[0]) || (dir > 0 && g > span[1])) return null;
      if (dev(g) > CHI2_1_95) break;
      inside = g; step *= 1.3;
    }
    let a = inside, b = g;
    for (let i = 0; i < 50; i++) { const m = 0.5 * (a + b); if (dev(m) > CHI2_1_95) b = m; else a = m; }
    return 0.5 * (a + b);
  };
  res.lo = bound(-1);
  res.hi = bound(+1);
  return res;
}

// ── physics ───────────────────────────────────────────────────────────────
// Density of moist air (kg/m³) from temperature (°C), relative humidity (%) and
// STATION pressure (hPa): ideal-gas mix of dry air (R_d = 287.058) and water
// vapour (R_v = 461.495 J kg⁻¹ K⁻¹); saturation vapour pressure by the Magnus
// form of Alduchov & Eskridge (1996).
function airDensity(tC, rhPct, pHpa) {
  if (![tC, rhPct, pHpa].every(Number.isFinite)) return null;
  const es = 6.1094 * Math.exp(17.625 * tC / (tC + 243.04));
  const e = Math.max(0, Math.min(100, rhPct)) / 100 * es;
  const T = tC + 273.15;
  return ((pHpa - e) * 100) / (287.058 * T) + (e * 100) / (461.495 * T);
}

module.exports = { Z975, CHI2_1_95, quantile, median, mean, wilson, logGamma, gammaP, chi2inv, poissonCI,
                   ols, cr1, rngU, clusterBootstrap, firthLogistic, penLL, d50Profile, airDensity, cholesky, cholInverse };
