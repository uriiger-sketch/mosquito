'use strict';
/*
 * Multivariate spectro-temporal features of one mosquito clip, for the
 * pre-registered test in docs/MULTIVARIATE_PREREG.md (Part F).
 *
 * Pure: no I/O, no labels, no grouping. Input is one clip (mono samples, its
 * sample rate) and an ANCHOR f0 (the clip's Part C f0 from
 * tools/real/benchmark-f0.js clipF0), around which a dense per-frame f0 track
 * is searched, so octave errors of the track are impossible and the features
 * describe the same tone the f0-only comparator measured. Everything here is
 * plain arithmetic on Float64Arrays plus a radix-2 FFT, so it ports to browser
 * JavaScript unchanged (tools/lib/dsp.js RealFFT is dependency-free).
 *
 * Pipeline (every constant is in MV below and in the pre-registration):
 *  1. Resample to a COMMON 8 kHz (Kaiser-windowed sinc, −6 dB at 3.8 kHz), so
 *     every clip is analysed at the same rate, frame and bin width whatever its
 *     device recorded at (8, 44.1 or 48 kHz). Nothing above 3.6 kHz is used.
 *  2. Frames of 1024 samples (128 ms), hop 256 (32 ms), Hann, zero-padded to
 *     4096 (1.95 Hz bins). Local noise floor NB(k) = median power over ±150 Hz.
 *  3. Per frame: f0 candidate = argmax of a harmonic salience over the bins
 *     within ±12 % of the anchor (Σ_k c_k·log10(1 + P/NB) at the multiples,
 *     c = 1, 0.7, 0.5, 0.35); harmonic peaks H1..H6 (≤ 3.6 kHz) located within
 *     ±max(2 bins, 1 %·k·f) and interpolated (parabola on ln power), in two
 *     passes (around the salience bin, then around a provisional fit).
 *     A frame is VOICED if H1 and at least one of H2..H4 stand ≥ 8 dB above NB. Frame f0 =
 *     SNR-weighted least-squares fit Σ w k f_k / Σ w k² over harmonics ≥ 6 dB.
 *  4. Clip → 2-s segments (a last partial segment ≥ 1 s is kept, a shorter
 *     tail is not a segment; a clip of ≤ 2 s is one segment). Segment features need ≥ 5 voiced
 *     frames; clip feature = median over valid segments (so long and short
 *     clips are summarised on the same time scale). A clip with no valid
 *     segment has no features (not covered).
 *
 * Features (variant R = raw, W = noise-whitened, I = channel-invariant subset):
 *   lf0       ln of the median voiced-frame f0 over the clip (Hz)
 *   f0_iqr    IQR of ln f0 over the clip's voiced frames
 *   f0_cv     within-segment robust CV of f0 (1.4826·MAD of ln f0)
 *   fm_rate   rate (Hz) of the best-fitting sinusoid, 1–12 Hz in 0.25 Hz steps
 *             (only rates with ≥ 1 full period in the track), to the segment's
 *             f0 track in cents, fitted jointly with a linear trend
 *   fm_depth  its amplitude (cents)
 *   h2..h6    harmonic level re H1 (dB), median over voiced frames      [R]
 *   hslope    least-squares slope of (0, h2, …) on log2 k (dB/octave)    [R]
 *   hcent     harmonic-envelope centroid Σk·a_k/Σa_k over H1..H4 (a: amplitude) [R]
 *   w2..w6, wslope, wcent: the same on SNR_k = H_k − NB(k f0), i.e. each
 *             harmonic relative to the local noise floor at its own frequency [W]
 *   inharm    median (f_k / (k f_1) − 1) over H2..H4 ≥ 6 dB, frames with H1
 *             ≥ 8 dB (per mille)
 *   lnq1      ln Q of H1: ln(f_1 / −3 dB bandwidth of the H1 peak), frames
 *             with H1 ≥ 8 dB
 *   am_rate   rate (Hz) of the best sinusoid fitted to the track of the summed
 *             H1..H4 power (dB, linear trend removed)
 *   am_depth  its amplitude (dB)
 */
const { RealFFT } = require('../lib/dsp');

const MV = {
  SR: 8000,                 // common analysis rate (Hz)
  RS_CUTOFF: 3800,          // resampler cutoff (−6 dB, Hz)
  RS_HALF_S: 0.008,         // resampler kernel half-width (s)
  RS_BETA: 8,               // Kaiser β (≈ 80 dB stop band)
  RS_TABLE: 64,             // kernel table points per input sample (linear interpolation)
  BAND_HZ: 3600,            // highest harmonic frequency used
  FRAME: 1024,              // samples at SR (128 ms)
  HOP: 256,                 // samples at SR (32 ms)
  NFFT: 4096,               // zero-padded FFT (1.953 Hz bins)
  NB_HZ: 150,               // noise-floor neighbourhood half-width (Hz)
  SEARCH: 0.12,             // f0 search: anchor/(1+S) … anchor·(1+S)
  SAL: [1, 0.7, 0.5, 0.35], // salience weights of H1..H4
  SAL_TOL: 0.005,           // salience peak tolerance: ±max(1 bin, 0.5 %·k·f)
  W_CLAMP: 1000,            // whitened power clamp (30 dB) of the f0-fit weights
  PEAK_REL: 0.01,           // harmonic peak search ±max(PEAK_BINS, 1 %·k·f)
  PEAK_BINS: 2,
  HARM_DB: 8,               // a harmonic is PRESENT if ≥ 8 dB above the noise floor
  MIN_PRESENT: 2,           // voiced: H1 present and ≥ 2 of H1..H4 present
  FIT_DB: 6,                // harmonics used in the f0 fit and inharmonicity
  NH: 6,                    // harmonics H1..H6
  CENT_K: 4,                // centroid over H1..H4
  INH_K: 4,                 // inharmonicity over H2..H4
  BW_MAX_BINS: 40,          // −3 dB half-power search limit around H1 (±78 Hz)
  SEG_S: 2,                 // analysis segment (s)
  SEG_MIN_S: 1,             // shortest last segment kept (s)
  MIN_VOICED_SEG: 5,        // voiced frames for a segment to count
  MIN_TRACK: 8,             // voiced frames for the FM / AM sinusoid fits
  MOD_LO: 1, MOD_HI: 12, MOD_STEP: 0.25,   // FM / AM rate grid (Hz)
};

const VARIANTS = {
  R: ['lf0', 'f0_iqr', 'f0_cv', 'fm_rate', 'fm_depth', 'h2', 'h3', 'h4', 'h5', 'h6', 'hslope', 'inharm', 'lnq1', 'am_rate', 'am_depth', 'hcent'],
  W: ['lf0', 'f0_iqr', 'f0_cv', 'fm_rate', 'fm_depth', 'w2', 'w3', 'w4', 'w5', 'w6', 'wslope', 'inharm', 'lnq1', 'am_rate', 'am_depth', 'wcent'],
  I: ['lf0', 'f0_iqr', 'f0_cv', 'fm_rate', 'fm_depth', 'inharm', 'lnq1', 'am_rate', 'am_depth'],
  F: ['lf0'],   // ablation only: the multivariate models on f0 alone
};
const ALL_FEATURES = [...new Set([...VARIANTS.R, ...VARIANTS.W])];

// ── small numerics ────────────────────────────────────────────────────────
function median(a) {
  const v = Float64Array.from(a.filter(Number.isFinite)).sort();
  if (!v.length) return NaN;
  const m = v.length >> 1;
  return v.length & 1 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}
function quantile(a, q) {
  const v = Float64Array.from(a.filter(Number.isFinite)).sort();
  if (!v.length) return NaN;
  const p = (v.length - 1) * q, i = Math.floor(p), t = p - i;
  return i + 1 < v.length ? v[i] + t * (v[i + 1] - v[i]) : v[i];
}
const mad = (a) => { const m = median(a); return median(a.map(x => Math.abs(x - m))); };

// Modified Bessel function I0 (series), for the Kaiser window.
function besselI0(x) {
  let s = 1, t = 1;
  for (let k = 1; k < 60; k++) { t *= (x / (2 * k)) * (x / (2 * k)); s += t; if (t < 1e-16 * s) break; }
  return s;
}

// ── 1. resampling to the common rate ─────────────────────────────────────
const _kernels = new Map();
function kernel(srIn, o) {
  const key = `${srIn}|${o.SR}|${o.RS_CUTOFF}|${o.RS_HALF_S}|${o.RS_BETA}|${o.RS_TABLE}`;
  if (_kernels.has(key)) return _kernels.get(key);
  const fc = Math.min(o.RS_CUTOFF, 0.475 * Math.min(srIn, o.SR));
  const half = o.RS_HALF_S * srIn;                        // input samples
  const n = Math.ceil(half * o.RS_TABLE) + 2, tab = new Float64Array(n);
  const i0b = besselI0(o.RS_BETA), c = 2 * fc / srIn;
  for (let j = 0; j < n; j++) {
    const u = j / o.RS_TABLE, r = u / half;
    if (r >= 1) { tab[j] = 0; continue; }
    const x = Math.PI * c * u, sinc = u === 0 ? 1 : Math.sin(x) / x;
    tab[j] = c * sinc * besselI0(o.RS_BETA * Math.sqrt(1 - r * r)) / i0b;
  }
  const k = { half, tab, fc };
  _kernels.set(key, k);
  return k;
}

// x (any rate) → Float64Array at o.SR. Input already at o.SR is copied as is
// (its content above BAND_HZ is never used).
function resample(x, srIn, o = MV) {
  if (srIn === o.SR) return Float64Array.from(x);
  const { half, tab } = kernel(srIn, o), T = o.RS_TABLE;
  const nOut = Math.floor(x.length * o.SR / srIn), y = new Float64Array(nOut), step = srIn / o.SR;
  for (let n = 0; n < nOut; n++) {
    const p = n * step, a = Math.max(0, Math.ceil(p - half)), b = Math.min(x.length - 1, Math.floor(p + half));
    let s = 0;
    for (let i = a; i <= b; i++) {
      const u = Math.abs(i - p) * T, j = Math.floor(u), f = u - j;
      s += x[i] * (tab[j] + f * (tab[j + 1] - tab[j]));
    }
    y[n] = s;
  }
  return y;
}

// ── 2. framing, spectra, noise floor ─────────────────────────────────────
const _fft = new Map(), _hann = new Map();
const fftOf = (N) => { if (!_fft.has(N)) _fft.set(N, new RealFFT(N)); return _fft.get(N); };
const hann = (N) => { if (!_hann.has(N)) _hann.set(N, Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N))); return _hann.get(N); };

function framePower(x, a, o, buf, out) {
  const w = hann(o.FRAME), n = Math.min(o.FRAME, x.length - a);
  let mean = 0; for (let i = 0; i < n; i++) mean += x[a + i]; mean /= Math.max(1, n);
  buf.fill(0);
  for (let i = 0; i < n; i++) buf[i] = (x[a + i] - mean) * w[i];
  return fftOf(o.NFFT).power(buf, out);
}

// Median of P over ±nb bins, on a coarse grid (every nb/4 bins), linearly interpolated.
function noiseFloor(P, kMax, nb) {
  const step = Math.max(1, nb >> 2), gk = [], gv = [], seg = new Float64Array(2 * nb + 1);
  for (let k = 0; k <= kMax + step; k += step) {
    const a = Math.max(1, k - nb), b = Math.min(kMax, k + nb);
    let m = 0; for (let j = a; j <= b; j++) seg[m++] = P[j];
    const s = seg.subarray(0, m).sort(), h = m >> 1;
    gk.push(k); gv.push((m & 1 ? s[h] : 0.5 * (s[h - 1] + s[h])) + 1e-30);
  }
  const out = new Float64Array(kMax + 1);
  for (let k = 0; k <= kMax; k++) {
    const j = Math.min(gk.length - 2, Math.floor(k / step)), t = (k - gk[j]) / step;
    out[k] = gv[j] + t * (gv[j + 1] - gv[j]);
  }
  return out;
}

// Peak of P in [c − d, c + d] (bins), parabola on ln P → { k, f (Hz), pow }.
function peak(P, c, d, kMax, binHz) {
  const a = Math.max(2, Math.floor(c - d)), b = Math.min(kMax - 1, Math.ceil(c + d));
  if (b < a) return null;
  let k = a; for (let j = a + 1; j <= b; j++) if (P[j] > P[k]) k = j;
  const y0 = Math.log(P[k - 1] + 1e-30), y1 = Math.log(P[k] + 1e-30), y2 = Math.log(P[k + 1] + 1e-30), den = y0 - 2 * y1 + y2;
  const dlt = den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (y0 - y2) / den)) : 0;
  return { k, f: (k + dlt) * binHz, pow: Math.exp(y1 - 0.25 * (y0 - y2) * dlt) };
}

// −3 dB width (Hz) of the peak at bin k (linear interpolation of the half-power crossings).
function halfPowerWidth(P, k, o, kMax, binHz) {
  const h = P[k] / 2;
  let l = k; while (l > 1 && P[l - 1] > h && k - l < o.BW_MAX_BINS) l--;
  let r = k; while (r < kMax && P[r + 1] > h && r - k < o.BW_MAX_BINS) r++;
  if (k - l >= o.BW_MAX_BINS || r - k >= o.BW_MAX_BINS || l <= 1 || r >= kMax) return NaN;
  const fl = (l - 1) + (h - P[l - 1]) / (P[l] - P[l - 1]);      // crossing between l−1 and l
  const fr = r + (P[r] - h) / (P[r] - P[r + 1]);                // crossing between r and r+1
  return (fr - fl) * binHz;
}

// Harmonic peaks H1..NH around multiples of f (Hz) → array of { f, pow, noise, snrDb, k } | null.
function harmonics(P, nb, f, o, kMax, binHz) {
  const H = [];
  for (let h = 1; h <= o.NH; h++) {
    if (h * f > o.BAND_HZ) { H.push(null); continue; }
    const p = peak(P, h * f / binHz, Math.max(o.PEAK_BINS, o.PEAK_REL * h * f / binHz), kMax, binHz);
    H.push(p ? { f: p.f, pow: p.pow, noise: nb[p.k], snrDb: 10 * Math.log10(p.pow / nb[p.k]), k: p.k } : null);
  }
  return H;
}
// SNR-weighted least-squares f0 over the harmonics ≥ FIT_DB (NaN if none).
function fitF0(H, o) {
  let num = 0, den = 0;
  H.forEach((q, i) => {
    if (!q || q.snrDb < o.FIT_DB) return;
    const k = i + 1, w = Math.min(o.W_CLAMP, Math.pow(10, q.snrDb / 10));
    num += w * k * q.f; den += w * k * k;
  });
  return den > 0 ? num / den : NaN;
}

// One frame → null (unvoiced) or the frame's measurements.
function analyseFrame(P, anchor, o, kMax, binHz, nbBins) {
  const nb = noiseFloor(P, kMax, nbBins);
  // Salience on log-compressed whitened power (no saturation at high SNR).
  const L = (k) => Math.log10(1 + P[k] / nb[k]);
  const maxL = (c, t) => { let m = 0; for (let j = Math.max(1, c - t); j <= Math.min(kMax, c + t); j++) { const v = L(j); if (v > m) m = v; } return m; };
  const lo = anchor / (1 + o.SEARCH), hi = anchor * (1 + o.SEARCH);
  const kLo = Math.max(2, Math.floor(lo / binHz)), kHi = Math.ceil(hi / binHz);
  let best = -1, bs = -1;
  for (let k = kLo; k <= kHi; k++) {
    let s = 0;
    for (let h = 1; h <= o.SAL.length; h++) {
      if (h * k * binHz > o.BAND_HZ) break;
      s += o.SAL[h - 1] * maxL(h * k, Math.max(1, Math.round(o.SAL_TOL * h * k)));
    }
    if (s > bs) { bs = s; best = k; }
  }
  if (best < 0) return null;
  // Two passes: peaks around multiples of the salience bin, a provisional fit,
  // then peaks around multiples of the provisional f0 and the final fit.
  let H = harmonics(P, nb, best * binHz, o, kMax, binHz);
  const f1 = fitF0(H, o);
  if (Number.isFinite(f1)) H = harmonics(P, nb, f1, o, kMax, binHz);
  // Voiced: H1 present (so the track cannot settle on a 3:2 or 2:1 relation
  // with another tone) and at least one of H2..H4 present.
  let present = 0;
  for (let h = 0; h < Math.min(4, H.length); h++) if (H[h] && H[h].snrDb >= o.HARM_DB) present++;
  if (!(H[0] && H[0].snrDb >= o.HARM_DB) || present < o.MIN_PRESENT) return null;
  const f0 = fitF0(H, o);
  if (!(f0 >= lo && f0 <= hi)) return null;
  const h1 = H[0];
  const h1ok = !!h1 && h1.snrDb >= o.HARM_DB;
  let inh = NaN;
  if (h1ok) {
    const v = [];
    for (let k = 2; k <= o.INH_K; k++) { const q = H[k - 1]; if (q && q.snrDb >= o.FIT_DB) v.push(q.f / (k * h1.f) - 1); }
    if (v.length) inh = v.reduce((a, b) => a + b, 0) / v.length;
  }
  const bw = h1ok ? halfPowerWidth(P, h1.k, o, kMax, binHz) : NaN;
  let sumPow = 0;
  for (let h = 0; h < Math.min(4, H.length); h++) if (H[h]) sumPow += H[h].pow;
  return { f0, H, h1ok, inh, lnq: h1ok && bw > 0 ? Math.log(h1.f / bw) : NaN, ampDb: 10 * Math.log10(sumPow + 1e-30) };
}

// ── 3. modulation: best sinusoid on a grid, trend removed ────────────────
// Least squares y ≈ c0 + c1 t + a cos ωt + b sin ωt for each ω on the grid;
// returns the ω with the largest reduction of residual sum of squares over
// the trend-only fit, and the sinusoid's amplitude √(a² + b²).
function solve(A, b) {           // small dense Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let j = r + 1; j < n; j++) s -= M[r][j] * x[j]; x[r] = s / M[r][r]; }
  return x;
}
function lsFit(cols, y) {
  const p = cols.length, A = [], b = [];
  for (let i = 0; i < p; i++) {
    A.push([]); let s = 0;
    for (let j = 0; j < p; j++) { let v = 0; for (let n = 0; n < y.length; n++) v += cols[i][n] * cols[j][n]; A[i].push(v); }
    for (let n = 0; n < y.length; n++) s += cols[i][n] * y[n];
    b.push(s);
  }
  const c = solve(A, b);
  if (!c) return null;
  let rss = 0;
  for (let n = 0; n < y.length; n++) { let f = 0; for (let i = 0; i < p; i++) f += c[i] * cols[i][n]; rss += (y[n] - f) ** 2; }
  return { c, rss };
}
function modulation(t, y, o = MV) {
  if (t.length < o.MIN_TRACK) return { rate: NaN, depth: NaN };
  const t0 = t[0], tt = t.map(v => v - t0), one = tt.map(() => 1);
  const base = lsFit([one, tt], y);
  if (!base) return { rate: NaN, depth: NaN };
  // Only rates with at least one full period inside the track.
  const span = tt[tt.length - 1], fLo = Math.max(o.MOD_LO, o.MOD_LO + o.MOD_STEP * Math.ceil((1 / Math.max(span, 1e-9) - o.MOD_LO) / o.MOD_STEP - 1e-9));
  let best = null;
  for (let f = fLo; f <= o.MOD_HI + 1e-9; f += o.MOD_STEP) {
    const w = 2 * Math.PI * f, cs = tt.map(v => Math.cos(w * v)), sn = tt.map(v => Math.sin(w * v));
    const r = lsFit([one, tt, cs, sn], y);
    if (!r) continue;
    const gain = base.rss - r.rss;
    if (!best || gain > best.gain) best = { gain, f, amp: Math.hypot(r.c[2], r.c[3]) };
  }
  return best ? { rate: best.f, depth: best.amp } : { rate: NaN, depth: NaN };
}

// Least-squares slope of y on x.
function slope(x, y) {
  const n = x.length; if (n < 2) return NaN;
  const mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  return sxx > 0 ? sxy / sxx : NaN;
}

// ── 4. per segment and per clip ──────────────────────────────────────────
function segmentFeatures(fr, o) {
  const f0s = fr.map(q => q.f0), m = median(f0s), lf = f0s.map(Math.log);
  const out = { f0_cv: 1.4826 * mad(lf), nVoiced: fr.length };
  // FM: cents re the segment median; AM: summed H1..H4 power (dB).
  const t = fr.map(q => q.t);
  const fm = modulation(t, f0s.map(v => 1200 * Math.log2(v / m)), o);
  const am = modulation(t, fr.map(q => q.ampDb), o);
  out.fm_rate = fm.rate; out.fm_depth = fm.depth; out.am_rate = am.rate; out.am_depth = am.depth;
  // Harmonic levels re H1, raw (h) and re the local noise floor (w).
  const hdb = (q, k) => (q.H[k - 1] ? 10 * Math.log10(q.H[k - 1].pow) : NaN);
  const wdb = (q, k) => (q.H[k - 1] ? q.H[k - 1].snrDb : NaN);
  const rel = (fn) => {
    const v = { 1: 0 };
    for (let k = 2; k <= o.NH; k++) {
      if (k * m > o.BAND_HZ) { v[k] = NaN; continue; }
      v[k] = median(fr.map(q => fn(q, k) - fn(q, 1)));
    }
    return v;
  };
  const cent = (fn) => {
    if (o.CENT_K * m > o.BAND_HZ) return NaN;
    return median(fr.map(q => {
      let s = 0, sk = 0;
      for (let k = 1; k <= o.CENT_K; k++) { const v = fn(q, k); if (!Number.isFinite(v)) return NaN; const a = Math.pow(10, v / 20); s += a; sk += k * a; }
      return sk / s;
    }));
  };
  for (const [p, fn] of [['h', hdb], ['w', wdb]]) {
    const v = rel(fn), xs = [], ys = [];
    for (let k = 1; k <= o.NH; k++) {
      if (k > 1) out[p + k] = v[k];
      if (Number.isFinite(v[k])) { xs.push(Math.log2(k)); ys.push(v[k]); }
    }
    out[p + 'slope'] = xs.length >= 3 ? slope(xs, ys) : NaN;
    out[p + 'cent'] = cent(fn);
  }
  out.inharm = 1000 * median(fr.filter(q => q.h1ok).map(q => q.inh));
  out.lnq1 = median(fr.filter(q => q.h1ok).map(q => q.lnq));
  return out;
}

// Clip features. x: samples (any typed array), sr: Hz, anchor: Part C clip f0 (Hz).
// → { ok, reason?, features: { name: number|NaN }, nFrames, nVoiced, nSegments, segments }
function clipFeatures(x, sr, anchor, opts = {}) {
  const o = Object.assign({}, MV, opts);
  const res = { ok: false, features: {}, nFrames: 0, nVoiced: 0, nSegments: 0 };
  if (!(anchor > 0)) { res.reason = 'no anchor f0'; return res; }
  if (!x || !x.length) { res.reason = 'empty'; return res; }
  const y = resample(x, sr, o), binHz = o.SR / o.NFFT;
  const kMax = Math.min(o.NFFT / 2 - 2, Math.ceil((o.BAND_HZ + o.NB_HZ) / binHz) + o.PEAK_BINS + 2);
  const nbBins = Math.round(o.NB_HZ / binHz);
  const starts = [];
  if (y.length <= o.FRAME) starts.push(0); else for (let a = 0; a + o.FRAME <= y.length; a += o.HOP) starts.push(a);
  res.nFrames = starts.length;
  const buf = new Float64Array(o.NFFT), P = new Float64Array(o.NFFT / 2), frames = [];
  for (const a of starts) {
    framePower(y, a, o, buf, P);
    const q = analyseFrame(P, anchor, o, kMax, binHz, nbBins);
    if (q) { q.t = (a + Math.min(o.FRAME, y.length - a) / 2) / o.SR; frames.push(q); }
  }
  res.nVoiced = frames.length;
  // Segments of SEG_S seconds by frame centre; a last partial one ≥ SEG_MIN_S is kept.
  const dur = y.length / o.SR, bounds = [];
  if (dur <= o.SEG_S) bounds.push([0, Infinity]);
  else {
    for (let a = 0; a < dur; a += o.SEG_S) {
      const b = Math.min(dur, a + o.SEG_S);
      if (b - a >= o.SEG_MIN_S) bounds.push([a, b]);              // a shorter tail is not a segment
    }
  }
  const segs = [];
  for (const [a, b] of bounds) {
    const fr = frames.filter(q => q.t >= a && q.t < b);
    if (fr.length >= o.MIN_VOICED_SEG) segs.push(segmentFeatures(fr, o));
  }
  res.nSegments = segs.length;
  if (!segs.length) { res.reason = 'too few voiced frames'; return res; }
  const lf = frames.map(q => Math.log(q.f0));
  const F = { lf0: Math.log(median(frames.map(q => q.f0))), f0_iqr: quantile(lf, 0.75) - quantile(lf, 0.25) };
  for (const k of ALL_FEATURES) if (!(k in F)) F[k] = median(segs.map(s => s[k]));
  res.features = F; res.ok = true;
  return res;
}

module.exports = { MV, VARIANTS, ALL_FEATURES, resample, noiseFloor, peak, halfPowerWidth, modulation, clipFeatures, median, quantile };
