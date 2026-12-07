'use strict';
/*
 * Wingbeat f0 from one short clip: a whole insect transit or burst of
 * ~35-200 ms (optical-sensor or microphone), too short for the app's
 * detector (MIN_TRACK_S). Harmonic-aware, sub-bin, with explicit octave
 * guards, plus the small statistics used to report on such clips (Wilson
 * intervals, Mann-Whitney AUC, cross-validated 1-D threshold).
 *
 * Pure functions, no data: used by private analyses of data that may not be
 * redistributed (their drivers and results are not in this repository) and
 * available to the lab tools. Tested on synthetic transits in
 * tests/transit-f0.test.js.
 */
const fs = require('fs');
const path = require('path');
const { RealFFT, rng } = require('../lib/dsp');

// ═══════════════════════════════════════════════════════════════════════════
//  f0 estimator (pure; tested in tests/transit-f0.test.js)
// ═══════════════════════════════════════════════════════════════════════════
//
// 1. DC removed, Hann window over the whole clip (the clip IS the transit),
//    zero-padded to ≥ 2^16 points (0.67 Hz grid at 44.1 kHz).
// 2. Spectrum in dB above a LOCAL floor (median power within ±250 Hz), clipped
//    at 0: L(f). A harmonic is "present" when L is well above 0.
// 3. Subharmonic summation (Hermes 1988): S(f0) = Σ_h 0.84^(h-1) Lmax(h·f0),
//    h ≤ 15 and h·f0 ≤ F_MAX, Lmax = L max-filtered over ±8 Hz; coarse argmax
//    over the estimator's own range F0.F_LO..F0.F_HI (250–1600 Hz, wider than
//    the detector's band). The decaying weights make f0/2 lose (its extra, odd
//    terms are empty) and keep f0 against 2·f0 unless the odd harmonics are
//    missing altogether.
// 4. Octave guards (explicit, explainable):
//    DOWN  f → f/2 when the odd multiples of f/2 (f/2, 3f/2, …) carry real
//          energy: mean Lmax ≥ max(TAU, 0.5 × mean Lmax at the harmonics of f).
//    UP    f → 2f when the odd harmonics of f (f, 3f, 5f) are all empty
//          (mean Lmax < TAU) while its even harmonics are strong (≥ 2·TAU):
//          then the waveform's true period is 1/(2f).
// 5. Sub-bin refinement: each harmonic's peak is found within ±3 % of h·f
//    (≥ ±10 Hz), refined by a parabola through the dB values, and kept if it
//    is a clear peak (L ≥ MIN_HARM_DB). f0 = weighted least-squares fit of
//    f_h ≈ h·f0 with weights e_h = L_h − MIN_HARM_DB + 1 (dB above the
//    acceptance threshold): f0 = Σ e_h h f_h / Σ e_h h², so precision grows
//    with h. Harmonics whose peak lies > 2.5 % of f0 from h·f0 (a split
//    fundamental, a side-band, a noise peak) are dropped one at a time, refit.
// Returns null unless f0 is supported by ≥ MIN_HARMS clear, mutually consistent
// harmonics of which the lowest is ≤ H3 (two high-order peaks alone, e.g. H6
// and H11, fit some f0 by coincidence and do not anchor the octave).
const F0 = {
  F_LO: 250, F_HI: 1600,       // f0 search range (Hz): wide enough for both sexes of any catalogued species
  F_MAX: 8000,                 // highest harmonic frequency used
  H_MAX: 15,
  SHS_W: 0.84,                 // Hermes' compression per harmonic
  FLOOR_HALF_HZ: 250,          // local-floor median half-width
  MAXF_HALF_HZ: 8,             // Lmax half-width (absorbs grid step × h and slight chirp)
  TAU: 8,                      // dB above floor: "energy present" for the octave guards
  MIN_HARM_DB: 10,             // a harmonic used in the fit must stand ≥ 10 dB above the local floor
  MIN_HARMS: 2,
  MAX_LOWEST_H: 3,
  REFINE_TOL: 0.03, REFINE_MIN_HZ: 10,
  OUTLIER: 0.025,              // a harmonic peak farther than 2.5 % of f0 from h·f0 is dropped
  SUPPORT_TOL: 0.015,          // harmonicSupport(): peak within ±1.5 % of h·f
  MIN_SAMPLES_S: 0.010,
};

const _fft = new Map();
function realFFT(N) { if (!_fft.has(N)) _fft.set(N, new RealFFT(N)); return _fft.get(N); }

// Spectrum of one channel: { binHz, D (dB), L (dB above local floor, ≥ 0), Lmx }.
function spectrum(x, sr, o = F0) {
  const n = x.length;
  let N = 1 << 16; while (N < 4 * n) N <<= 1;
  let mean = 0; for (let i = 0; i < n; i++) mean += x[i]; mean /= n;
  const buf = new Float64Array(N);
  for (let i = 0; i < n; i++) buf[i] = (x[i] - mean) * (0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / n));
  const pow = realFFT(N).power(buf, new Float64Array(N / 2));
  const binHz = sr / N, kMax = Math.min(N / 2 - 2, Math.ceil((o.F_MAX + o.FLOOR_HALF_HZ) / binHz));
  const D = new Float64Array(kMax + 1);
  let pmax = 0; for (let k = 1; k <= kMax; k++) pmax = Math.max(pmax, pow[k]);
  const eps = pmax * 1e-16 + 1e-300;
  for (let k = 0; k <= kMax; k++) D[k] = 10 * Math.log10(pow[k] + eps);
  // Local floor: median dB over ±FLOOR_HALF_HZ on a 25 Hz grid, linearly interpolated.
  const step = Math.max(1, Math.round(25 / binHz)), half = Math.round(o.FLOOR_HALF_HZ / binHz);
  const gk = [], gv = [];
  for (let k = 0; k <= kMax + step; k += step) {
    const a = Math.max(1, k - half), b = Math.min(kMax, k + half);
    const seg = Array.from(D.subarray(a, b + 1)).sort((p, q) => p - q);
    gk.push(k); gv.push(seg[seg.length >> 1]);
  }
  const L = new Float64Array(kMax + 1);
  for (let k = 0; k <= kMax; k++) {
    const j = Math.min(gk.length - 2, Math.floor(k / step)), t = (k - gk[j]) / step;
    L[k] = Math.max(0, D[k] - (gv[j] + t * (gv[j + 1] - gv[j])));
  }
  const w = Math.max(1, Math.round(o.MAXF_HALF_HZ / binHz)), Lmx = new Float64Array(kMax + 1);
  for (let k = 0; k <= kMax; k++) {
    let m = 0; for (let j = Math.max(0, k - w), e = Math.min(kMax, k + w); j <= e; j++) if (L[j] > m) m = L[j];
    Lmx[k] = m;
  }
  return { binHz, D, L, Lmx, kMax };
}

const harmWeight = (h, L, o) => h * h * (L - o.MIN_HARM_DB + 1);

function estimateF0(x, sr, opts = {}) {
  const o = Object.assign({}, F0, opts);
  if (!x || x.length < o.MIN_SAMPLES_S * sr) return null;
  const s = spectrum(x, sr, o), { binHz, D, L, Lmx, kMax } = s;
  const fMax = Math.min(o.F_MAX, kMax * binHz);
  const at = (f) => { const k = Math.round(f / binHz); return k >= 0 && k <= kMax ? Lmx[k] : 0; };
  const shs = (f) => {
    let S = 0, w = 1;
    for (let h = 1; h <= o.H_MAX && h * f <= fMax; h++, w *= o.SHS_W) S += w * at(h * f);
    return S;
  };
  const meanAt = (freqs) => { const v = freqs.filter(f => f <= fMax); return v.length ? v.reduce((a, f) => a + at(f), 0) / v.length : 0; };
  // 3. coarse subharmonic summation
  let best = -1, fBest = NaN;
  for (let f = o.F_LO; f <= o.F_HI; f += 0.5) { const S = shs(f); if (S > best) { best = S; fBest = f; } }
  if (!(best > 0)) return null;
  // 4. octave guards
  const flags = [];
  let f = fBest;
  for (let it = 0; it < 3; it++) {
    const oddHalf = meanAt([1, 3, 5, 7, 9].map(j => j * f / 2)), harm = meanAt([1, 2, 3, 4, 5].map(h => h * f));
    if (f / 2 >= o.F_LO && oddHalf >= Math.max(o.TAU, 0.5 * harm)) { f /= 2; flags.push('down'); continue; }
    const odd = meanAt([1, 3, 5].map(h => h * f)), even = meanAt([2, 4, 6].map(h => h * f));
    if (2 * f <= 2 * o.F_HI && odd < o.TAU && even >= 2 * o.TAU) { f *= 2; flags.push('up'); continue; }
    break;
  }
  // 5. sub-bin refinement: weighted LS over interpolated harmonic peaks
  let harms = [];
  for (let h = 1; h <= o.H_MAX && h * f <= fMax; h++) {
    const fc = h * f, w = Math.max(o.REFINE_MIN_HZ, o.REFINE_TOL * fc);
    const a = Math.max(1, Math.floor((fc - w) / binHz)), b = Math.min(kMax - 1, Math.ceil((fc + w) / binHz));
    let k = a; for (let j = a; j <= b; j++) if (D[j] > D[k]) k = j;
    if (k === a || k === b || L[k] < o.MIN_HARM_DB) continue;       // edge = not a peak of its own
    const y0 = D[k - 1], y1 = D[k], y2 = D[k + 1], den = y0 - 2 * y1 + y2;
    const d = den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (y0 - y2) / den)) : 0;
    // weight: h² (a harmonic's f0 precision grows with h) × dB in excess of the
    // acceptance threshold (a peak that barely clears it may be noise).
    harms.push({ h, f: (k + d) * binHz, L: L[k], w: harmWeight(h, L[k], o) });
  }
  const fit = (hs) => hs.reduce((a, q) => a + q.w * q.f / q.h, 0) / hs.reduce((a, q) => a + q.w, 0);
  let f0 = harms.length ? fit(harms) : NaN;
  // Robust refit: drop the harmonic whose peak lies farthest from h·f0 (in
  // units of f0 — the same absolute tolerance for every h), until all agree.
  for (let it = 0; it < 10 && harms.length > o.MIN_HARMS; it++) {
    let worst = null, wr = 0;
    for (const q of harms) { const r = Math.abs(q.f - q.h * f0) / f0; if (r > wr) { wr = r; worst = q; } }
    if (wr <= o.OUTLIER) break;
    harms = harms.filter(q => q !== worst); f0 = fit(harms);
  }
  if (harms.length < o.MIN_HARMS || !Number.isFinite(f0) || Math.min(...harms.map(q => q.h)) > o.MAX_LOWEST_H) return null;
  const wsum = harms.reduce((a, q) => a + q.w, 0);
  const spread = Math.sqrt(harms.reduce((a, q) => a + q.w * (q.f / q.h - f0) ** 2, 0) / wsum);
  return {
    f0, coarse: fBest, flags, nHarm: harms.length, harmonics: harms.map(q => q.h),
    spreadHz: spread, peakDb: Math.max(...harms.map(q => q.L)), h1Db: (harms.find(q => q.h === 1) || { L: 0 }).L,
  };
}

// Harmonic support of a candidate f (used to arbitrate between two f0
// estimates): which of H1..H8 (≤ F_MAX) have a clear peak (L ≥ MIN_HARM_DB)
// within ±1.5 % of h·f. A true f0 is supported by its low harmonics, including
// odd ones; a value at half the true f0 is not (its odd multiples are empty).
function harmonicSupport(spec, f, opts = {}) {
  const o = Object.assign({}, F0, opts), { binHz, L, kMax } = spec, hs = [];
  for (let h = 1; h <= 8 && h * f <= Math.min(o.F_MAX, kMax * binHz); h++) {
    const a = Math.max(1, Math.floor(h * f * (1 - o.SUPPORT_TOL) / binHz)), b = Math.min(kMax, Math.ceil(h * f * (1 + o.SUPPORT_TOL) / binHz));
    let m = 0; for (let k = a; k <= b; k++) if (L[k] > m) m = L[k];
    if (m >= o.MIN_HARM_DB) hs.push(h);
  }
  return hs;
}

// ═══════════════════════════════════════════════════════════════════════════
//  WAV (per channel)
// ═══════════════════════════════════════════════════════════════════════════
// → { ch: [Float32Array…], sr } | { empty: '0 bytes' | 'no data' | 'header only' }
function readWavChannels(buf) {
  if (!buf.length) return { empty: '0 bytes' };
  if (buf.length < 12 || buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') return { empty: 'not RIFF/WAVE' };
  let off = 12, fmt = null;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4), sz = buf.readUInt32LE(off + 4), body = off + 8;
    if (id === 'fmt ') fmt = { format: buf.readUInt16LE(body), ch: buf.readUInt16LE(body + 2), sr: buf.readUInt32LE(body + 4), bits: buf.readUInt16LE(body + 14) };
    if (id === 'data') {
      if (!fmt || (fmt.format !== 1 && fmt.format !== 0xFFFE) || fmt.bits !== 16) throw new Error('only 16-bit PCM WAV supported');
      const n = Math.floor(Math.min(sz, buf.length - body) / (2 * fmt.ch));
      if (n === 0) return { empty: 'header only' };
      const ch = Array.from({ length: fmt.ch }, () => new Float32Array(n));
      for (let i = 0; i < n; i++) for (let c = 0; c < fmt.ch; c++) ch[c][i] = buf.readInt16LE(body + 2 * (i * fmt.ch + c)) / 32768;
      return { ch, sr: fmt.sr };
    }
    off = body + sz + (sz & 1);
  }
  return { empty: 'no data chunk' };
}

// An f0 estimate against a reference value (another estimator, a second
// channel): 'agree' (≤ 2 %), 'close' (≤ 5 %), octave/twelfth relations
// (×2, ×½, ×3, ×⅓, ×1.5, ×⅔ within 4 %) or 'other'.
function relation(ours, ref) {
  if (!(ours > 0) || !(ref > 0)) return 'missing';
  const r = ours / ref;
  if (Math.abs(r - 1) <= 0.02) return 'agree';
  if (Math.abs(r - 1) <= 0.05) return 'close';
  for (const [name, v] of [['ours≈2×ref', 2], ['ours≈½ref', 0.5], ['ours≈3×ref', 3], ['ours≈⅓ref', 1 / 3], ['ours≈1.5×ref', 1.5], ['ours≈⅔ref', 2 / 3]]) {
    if (Math.abs(r / v - 1) <= 0.04) return name;
  }
  return 'other';
}

// ═══════════════════════════════════════════════════════════════════════════
//  Statistics
// ═══════════════════════════════════════════════════════════════════════════
function quantile(v, q) {
  const s = [...v].sort((a, b) => a - b); if (!s.length) return NaN;
  const p = (s.length - 1) * q, i = Math.floor(p), t = p - i;
  return i + 1 < s.length ? s[i] + t * (s[i + 1] - s[i]) : s[i];
}
// AUC = P(score(pos) > score(neg)) + ½ P(tie)  (Mann–Whitney)
function auc(pos, neg) {
  const all = pos.map(v => [v, 1]).concat(neg.map(v => [v, 0])).sort((a, b) => a[0] - b[0]);
  let r = 0, i = 0, rankPos = 0;
  while (i < all.length) {
    let j = i; while (j < all.length && all[j][0] === all[i][0]) j++;
    const avg = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) if (all[k][1]) rankPos += avg;
    i = j;
  }
  r = (rankPos - pos.length * (pos.length + 1) / 2) / (pos.length * neg.length);
  return r;
}
function wilson(k, n, z = 1.959964) {
  if (!n) return [NaN, NaN];
  const p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [c - h, c + h];
}
function bootAuc(pos, neg, B = 2000, seed = 20231002) {
  const R = rng(seed), out = [];
  for (let b = 0; b < B; b++) {
    const p = pos.map(() => pos[Math.floor(R.u() * pos.length)]), n = neg.map(() => neg[Math.floor(R.u() * neg.length)]);
    out.push(auc(p, n));
  }
  return [quantile(out, 0.025), quantile(out, 0.975)];
}

// Best 1-D threshold on f0 (male if f0 > t) maximising balanced accuracy on the
// training set; midpoint between adjacent sorted values.
function fitThreshold(f, male) {
  const idx = f.map((v, i) => i).sort((a, b) => f[a] - f[b]);
  const nM = male.filter(Boolean).length, nF = male.length - nM;
  let fBelow = 0, mBelow = 0, best = -1, t = -Infinity;
  for (let j = 0; j <= idx.length; j++) {
    if (j === 0 || j === idx.length || f[idx[j]] !== f[idx[j - 1]]) {
      const bacc = 0.5 * (fBelow / nF + (nM - mBelow) / nM);
      if (bacc > best) { best = bacc; t = j === 0 ? f[idx[0]] - 1 : j === idx.length ? f[idx[j - 1]] + 1 : 0.5 * (f[idx[j - 1]] + f[idx[j]]); }
    }
    if (j < idx.length) { if (male[idx[j]]) mBelow++; else fBelow++; }
  }
  return t;
}
// Cross-validated threshold sexing. groups: null → leave-one-out; else
// leave-one-group-out (group = recording folder).
function cvThreshold(f, male, groups = null) {
  const pred = new Array(f.length), keys = groups ? [...new Set(groups)] : f.map((v, i) => i), thr = [];
  for (const g of keys) {
    const test = groups ? f.map((v, i) => i).filter(i => groups[i] === g) : [g];
    const ts = new Set(test), tr = f.map((v, i) => i).filter(i => !ts.has(i));
    const t = fitThreshold(tr.map(i => f[i]), tr.map(i => male[i]));
    thr.push(t);
    for (const i of test) pred[i] = f[i] > t;
  }
  let ok = 0, okM = 0, okF = 0, nM = 0;
  for (let i = 0; i < f.length; i++) {
    if (pred[i] === male[i]) ok++;
    if (male[i]) { nM++; if (pred[i]) okM++; } else if (!pred[i]) okF++;
  }
  const nF = f.length - nM;
  return { n: f.length, correct: ok, acc: ok / f.length, ci: wilson(ok, f.length), bacc: 0.5 * (okM / nM + okF / nF),
    maleRecall: okM / nM, femaleRecall: okF / nF, thrMedian: quantile(thr, 0.5), thrRange: [Math.min(...thr), Math.max(...thr)],
    wrong: f.map((v, i) => i).filter(i => pred[i] !== male[i]) };
}

module.exports = { F0, spectrum, estimateF0, harmonicSupport, readWavChannels, relation, quantile, auc, wilson,
  fitThreshold, cvThreshold, bootAuc };
