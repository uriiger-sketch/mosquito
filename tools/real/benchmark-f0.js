'use strict';
/*
 * Clip-level wingbeat f0 for the identifier benchmark (tools/real/benchmark.js),
 * measured ONLY on confidently tonal frames. Detector-independent: nothing
 * here calls the app's tracker; the identifier is fed the f0 this returns.
 *
 * Two stages, both reusing project estimators:
 *
 * 1. Tonal-frame screen — the rule of tools/real/tune.js `audibleFrames`
 *    (harmonic sum H1 + 0.7 H2 + 0.5 H3, fundamental ≥ 12 dB above its
 *    ±150 Hz neighbourhood, nothing at f0/2), computed at the clip's own
 *    sample rate on app-length frames (8192 samples at 44.1 kHz = 0.186 s,
 *    half-frame hop, Blackman window, zero-padded ×2). Two changes, because
 *    benchmark clips are labelled mosquito segments in which the insect is
 *    audible for most of the clip:
 *      • audibleFrames' second test ("≥ 12 dB above the bin's own median over
 *        the recording") would whiten the mosquito away. It is replaced by a
 *        harmonic confirmation (H2 or H3 ≥ HARM_DB above its own
 *        neighbourhood) and, when the adapter supplies the whole source
 *        recording, by excluding stationary lines: bins whose MEDIAN over the
 *        recording stands ≥ LINE_DB above their neighbourhood (e.g. the
 *        284.5 Hz line in the CDC culture-room recordings, docs/REAL_DATA.md).
 *        Those lines are also notched out of the waveform (zero-phase biquad,
 *        Q = 30) before stage 2, which sees the raw signal.
 *      • The search band is 250–1100 Hz instead of 380–900 Hz, so female
 *        Culiseta/Toxorhynchites and male Aedes are not cut off.
 * 2. Robust f0 — tools/real/transit-f0.js `estimateF0` (subharmonic summation,
 *    explicit octave guards, weighted least-squares harmonic fit, ≥ 2
 *    consistent harmonics with the lowest ≤ H3) on up to MAX_REFINE tonal
 *    frames spread evenly over the clip. A frame is CONFIDENT only if
 *    estimateF0 succeeds and agrees with the stage-1 candidate within AGREE
 *    (octave disagreements are dropped, not "corrected").
 *
 * Clip f0 = median of the confident frames' f0 (≥ MIN_FRAMES of them, or one
 * when the clip is shorter than three frames). A clip whose confident f0s are
 * steadier than a machine (robust CV < STATIONARY_CV over ≥ 8 frames) is
 * rejected as a stationary line. Thresholds are in TONAL below and are
 * reported with every benchmark run.
 */
const { RealFFT, blackman } = require('../lib/dsp');
const { estimateF0 } = require('./transit-f0');
const S = require('./splits');            // the app's framing, as every real-data tool uses it

const TONAL = {
  FRAME_S: S.N / S.SR,     // the app's analysis frame (8192 samples at 44.1 kHz)
  HOP_FRAC: S.HOP / S.N,   // half hop
  PAD: 2,                  // zero-padding factor of the screening FFT
  F_LO: 250, F_HI: 1100,   // candidate fundamental band (Hz)
  NB_HZ: 150,              // neighbourhood half-width (audibleFrames)
  H1_DB: 12,               // fundamental above neighbourhood median (audibleFrames: 15.85×)
  HARM_DB: 10,             // H2 or H3 above its neighbourhood (harmonic confirmation)
  SUB_RATIO: 0.3,          // power at f0/2 ≤ 0.3 × fundamental (audibleFrames)
  LINE_DB: 10,             // stationary line: recording-median bin ≥ 10 dB above neighbourhood
  AGREE: 0.03,             // estimateF0 within 3 % of the screening candidate
  MAX_REFINE: 16,          // frames per clip refined with estimateF0
  MIN_FRAMES: 2,           // confident frames needed (1 if the clip has < 3 frames)
  MIN_CLIP_S: 0.05,        // shorter clips are skipped
  STATIONARY_CV: 0.0025,   // robust CV of frame f0s below which a clip is a machine line
  STATIONARY_MIN: 8,
  REFINE_MAX_HZ: 4000,     // estimateF0 harmonic ceiling (8 kHz phone audio has nothing above 4 kHz)
};

const _fft = new Map();
const fftOf = (N) => { if (!_fft.has(N)) _fft.set(N, new RealFFT(N)); return _fft.get(N); };
const nextPow2 = (n) => { let N = 1; while (N < n) N <<= 1; return N; };
const median = (a) => { if (!a.length) return NaN; const s = Float64Array.from(a).sort(); const m = s.length >> 1; return s.length & 1 ? s[m] : 0.5 * (s[m - 1] + s[m]); };

// Frame geometry for a sample rate.
function geometry(sr, o = TONAL) {
  const len = Math.max(16, Math.round(o.FRAME_S * sr));
  const hop = Math.max(1, Math.round(len * o.HOP_FRAC));
  const N = nextPow2(len * o.PAD);
  return { len, hop, N, binHz: sr / N, kMax: Math.min(N / 2 - 1, Math.floor(Math.min(sr / 2 * 0.98, 3 * o.F_HI + 2 * o.NB_HZ) / (sr / N))) };
}

// Power spectrum (linear) of x[a .. a+len) (shorter segments are windowed over their own length).
function framePower(x, a, len, g) {
  const n = Math.min(len, x.length - a), buf = new Float64Array(g.N), w = blackman(n);
  let mean = 0; for (let i = 0; i < n; i++) mean += x[a + i]; mean /= n;
  for (let i = 0; i < n; i++) buf[i] = (x[a + i] - mean) * w[i];
  return fftOf(g.N).power(buf, new Float64Array(g.N / 2));
}

// Neighbourhood median of P over ±nb bins, on a coarse grid (every nb/4 bins), interpolated.
function neighbourhood(P, kMax, nb) {
  const step = Math.max(1, nb >> 2), gk = [], gv = [];
  for (let k = 0; k <= kMax + step; k += step) {
    const a = Math.max(1, k - nb), b = Math.min(kMax, k + nb), seg = [];
    for (let j = a; j <= b; j++) seg.push(P[j]);
    gk.push(k); gv.push(median(seg) + 1e-30);
  }
  const out = new Float64Array(kMax + 1);
  for (let k = 0; k <= kMax; k++) {
    const j = Math.min(gk.length - 2, Math.floor(k / step)), t = (k - gk[j]) / step;
    out[k] = gv[j] + t * (gv[j + 1] - gv[j]);
  }
  return out;
}

// Stationary lines of a whole recording: per-bin median power over its frames,
// bins ≥ LINE_DB above their neighbourhood (±2 bins). → Uint8Array mask (kMax+1).
function stationaryLines(x, sr, o = TONAL) {
  const g = geometry(sr, o), nF = Math.max(0, Math.floor((x.length - g.len) / g.hop) + 1);
  const mask = new Uint8Array(g.kMax + 1);
  if (nF < 20) return mask;
  const stride = Math.max(1, Math.floor(nF / 400));      // ≤ 400 frames suffice for a median
  const cols = [];
  for (let i = 0; i < nF; i += stride) cols.push(framePower(x, i * g.hop, g.len, g));
  const med = new Float64Array(g.kMax + 1), col = new Float64Array(cols.length);
  for (let k = 1; k <= g.kMax; k++) { for (let i = 0; i < cols.length; i++) col[i] = cols[i][k]; med[k] = median(col); }
  const nb = neighbourhood(med, g.kMax, Math.round(o.NB_HZ / g.binHz)), thr = Math.pow(10, o.LINE_DB / 10);
  for (let k = 1; k <= g.kMax; k++) if (med[k] >= thr * nb[k]) for (let j = Math.max(0, k - 2); j <= Math.min(g.kMax, k + 2); j++) mask[j] = 1;
  return mask;
}

// Centres (Hz) of the masked runs of a stationary-line mask.
function lineFreqs(mask, sr, o = TONAL) {
  const g = geometry(sr, o), out = [];
  for (let k = 0; k < mask.length; k++) {
    if (!mask[k] || (k > 0 && mask[k - 1])) continue;
    let e = k; while (e + 1 < mask.length && mask[e + 1]) e++;
    out.push(0.5 * (k + e) * g.binHz);
  }
  return out;
}

// Zero-phase notch (RBJ biquad, run forward and backward) at each frequency, so
// estimateF0 — which sees the raw waveform — is not captured by a room line.
function notch(x, sr, freqs, Q = NOTCH_Q) {
  let y = Float64Array.from(x);
  for (const f of freqs) {
    if (!(f > 0 && f < sr / 2)) continue;
    const w0 = 2 * Math.PI * f / sr, al = Math.sin(w0) / (2 * Q), c = Math.cos(w0), a0 = 1 + al;
    const b0 = 1 / a0, b1 = -2 * c / a0, b2 = 1 / a0, a1 = -2 * c / a0, a2 = (1 - al) / a0;
    for (const dir of [1, -1]) {
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      const n = y.length, out = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        const i = dir > 0 ? j : n - 1 - j, v = y[i];
        const r = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = v; y2 = y1; y1 = r; out[i] = r;
      }
      y = out;
    }
  }
  return Float32Array.from(y);
}
const NOTCH_Q = 30;

// Stage 1 on one frame → { cand (Hz), h1Db } | null.
function screenFrame(P, g, o, lineMask) {
  const nbBins = Math.round(o.NB_HZ / g.binHz);
  const nb = neighbourhood(P, g.kMax, nbBins);
  const W = new Float64Array(g.kMax + 2);
  for (let k = 1; k <= g.kMax; k++) W[k] = lineMask && lineMask[k] ? 1 : P[k] / nb[k];
  const tol = (k) => Math.max(1, Math.round(0.005 * k));   // ±0.5 % (≥ 1 bin) around a harmonic
  const mx = (k) => { let m = 0; const t = tol(k); for (let j = Math.max(1, k - t); j <= Math.min(g.kMax, k + t); j++) if (W[j] > m) m = W[j]; return m; };
  const kLo = Math.max(2, Math.round(o.F_LO / g.binHz)), kHi = Math.min(Math.round(o.F_HI / g.binHz), Math.floor(g.kMax / 2));
  let best = -1, bs = 0;
  for (let k = kLo; k <= kHi; k++) {
    const s = W[k] + 0.7 * mx(2 * k) + (3 * k <= g.kMax ? 0.5 * mx(3 * k) : 0);
    if (s > bs) { bs = s; best = k; }
  }
  if (best < 0) return null;
  const h1 = Math.max(W[best - 1], W[best], W[best + 1]);
  if (h1 < Math.pow(10, o.H1_DB / 10)) return null;
  const harm = Math.max(mx(2 * best), 3 * best <= g.kMax ? mx(3 * best) : 0);
  if (harm < Math.pow(10, o.HARM_DB / 10)) return null;
  if (mx(Math.round(best / 2)) > o.SUB_RATIO * h1) return null;
  // parabolic refinement of the candidate on log power
  const y0 = Math.log(P[best - 1] + 1e-30), y1 = Math.log(P[best] + 1e-30), y2 = Math.log(P[best + 1] + 1e-30), den = y0 - 2 * y1 + y2;
  const d = den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (y0 - y2) / den)) : 0;
  return { cand: (best + d) * g.binHz, h1Db: 10 * Math.log10(h1) };
}

// Clip f0. x: Float32Array mono, sr: Hz. opts.lineMask from stationaryLines()
// of the source recording (optional). → { f0, nFrames, nTonal, nConfident, frameF0s, iqr, reason }
function clipF0(x, sr, opts = {}) {
  const o = Object.assign({}, TONAL, opts.tonal || {});
  const res = { f0: null, nFrames: 0, nTonal: 0, nConfident: 0, frameF0s: [], reason: null };
  if (!x || x.length < o.MIN_CLIP_S * sr) { res.reason = 'too short'; return res; }
  const g = geometry(sr, o);
  if (opts.lineMask && opts.lineMask.some(Boolean)) x = notch(x, sr, lineFreqs(opts.lineMask, sr, o));
  const starts = [];
  if (x.length <= g.len) starts.push(0);
  else for (let a = 0; a + g.len <= x.length; a += g.hop) starts.push(a);
  res.nFrames = starts.length;
  const tonal = [];
  for (const a of starts) {
    const s = screenFrame(framePower(x, a, g.len, g), g, o, opts.lineMask || null);
    if (s) tonal.push({ a, ...s });
  }
  res.nTonal = tonal.length;
  if (!tonal.length) { res.reason = 'no tonal frame'; return res; }
  // Refine up to MAX_REFINE tonal frames spread evenly over the clip.
  const pick = tonal.length <= o.MAX_REFINE ? tonal
    : Array.from({ length: o.MAX_REFINE }, (_, i) => tonal[Math.floor((i + 0.5) * tonal.length / o.MAX_REFINE)]);
  for (const t of pick) {
    const seg = x.subarray(t.a, Math.min(x.length, t.a + g.len));
    const e = estimateF0(seg, sr, { F_MAX: Math.min(o.REFINE_MAX_HZ, 0.47 * sr) });
    if (e && Math.abs(e.f0 / t.cand - 1) <= o.AGREE) res.frameF0s.push(e.f0);
  }
  res.nConfident = res.frameF0s.length;
  const need = res.nFrames < 3 ? 1 : o.MIN_FRAMES;
  if (res.nConfident < need) { res.reason = 'too few confident frames'; return res; }
  const f = res.frameF0s, m = median(f);
  const lf = f.map(v => Math.log(v / m)), mad = median(lf.map(Math.abs));
  if (f.length >= o.STATIONARY_MIN && 1.4826 * mad < o.STATIONARY_CV) { res.reason = 'stationary line'; return res; }
  const s = Float64Array.from(f).sort();
  res.iqr = [s[Math.floor(0.25 * (s.length - 1))], s[Math.ceil(0.75 * (s.length - 1))]];
  res.f0 = m;
  return res;
}

module.exports = { TONAL, geometry, framePower, neighbourhood, stationaryLines, lineFreqs, notch, screenFrame, clipF0, median };
