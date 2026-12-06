#!/usr/bin/env node
'use strict';
/*
 * FarmSense sexed Anopheles gambiae clips → the app's IDENTIFIER (SpeciesModel).
 *
 * Data: FarmSense / E. Keogh, UC Riverside (shared for testing; not
 * redistributable; further data under NDA). Optical wingbeat sensor, NOT a
 * microphone: each clip is one ~35-180 ms transit through the light curtain,
 * 44.1 kHz stereo 16-bit. Two units, one sex each:
 *   2023-08-15_330019_Gambiae_female/<folder>/*.wav   (+ log.txt)
 *   2023-10-02_330018_Gambie_male/<folder>/*.wav      (+ log.txt)
 * The clips are far shorter than the detector's minimum track (MIN_TRACK_S),
 * so this tests identification from f0 only, never the microphone detector.
 * The audio is never copied into the repository.
 *
 *   node tools/real/farmsense.js [--data <dir>] [--json <out.json>] [--clips <out.csv>]
 *   (default dir: $FARMSENSE_DIR or /home/user/mosquito-real-data/farmsense)
 *
 * Per clip and channel: a harmonic-aware sub-bin f0 (estimateF0 below) with
 * explicit octave guards; channel agreement; comparison with the firmware's own
 * per-clip `wbf` from log.txt. Then the REAL SpeciesModel.posterior(f0, ctx)
 * (js/detector.js, loaded exactly as the page runs it) with An. gambiae-native
 * locations and with no location, tod = null, all species enabled (the app's
 * default). Finally a cross-validated 1-D f0 threshold (within-species sexing
 * upper bound) and the temperature offset the catalogue would need.
 * Results: docs/FARMSENSE.md.
 */
const fs = require('fs');
const path = require('path');
const { RealFFT, rng } = require('../lib/dsp');

// ═══════════════════════════════════════════════════════════════════════════
//  f0 estimator (pure; tested in tests/farmsense-f0.test.js)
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

// Harmonic support of a candidate f (used to arbitrate disagreements with the
// firmware): which of H1..H8 (≤ F_MAX) have a clear peak (L ≥ MIN_HARM_DB)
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
//  WAV (per channel) and FarmSense log parsing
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

// log.txt → { folders: { '001': [event…] }, sht20Failures, tempReadings }
// event = { time, wbf, harms, err, c1, lr, mlp, fan }  (fan: 'none' | 1 | 2 | 3)
function parseLog(text) {
  const folders = {}; let folder = null, cur = null, sht = 0, temps = 0;
  for (const line of text.split(/\r?\n/)) {
    let m;
    if ((m = line.match(/Creating folder (\d+)/))) { folder = m[1]; folders[folder] = []; cur = null; continue; }
    if (/SHT20: .*failures/.test(line)) { sht++; continue; }
    if (/temperature|temp\s*[=:]/i.test(line)) temps++;
    if ((m = line.match(/harmcherry\s+(\d+) msec, trustworthyharms\s+(\d+), wbf\s+([\d.]+), error '(.*)'/))) {
      cur = { time: line.slice(0, 19), wbf: +m[3], harms: +m[2], err: m[4] === '(null)' ? null : m[4] };
      if (folder !== null) folders[folder].push(cur);
      continue;
    }
    if (!cur) continue;
    if ((m = line.match(/classifier1\s+took\s+\d+ msec, class (\d+)/))) cur.c1 = +m[1];
    else if ((m = line.match(/classifier2_LR\s+took\s+\d+ msec, class (\d+)/))) cur.lr = +m[1];
    else if ((m = line.match(/classifier2_MLP\s+took\s+\d+ msec, class (\d+)/))) cur.mlp = +m[1];
    else if ((m = line.match(/fancarts: activating (\d+)/))) cur.fan = +m[1];
    else if (/fancarts: doing nothing/.test(line)) cur.fan = 'none';
  }
  return { folders, sht20Failures: sht, tempReadings: temps };
}

// Firmware wbf vs our f0: 'agree' (≤ 2 %), 'close' (≤ 5 %), octave/twelfth
// relations (×2, ×½, ×3, ×⅓, ×1.5, ×⅔ within 4 %) or 'other'.
function relation(ours, fw) {
  if (!(ours > 0) || !(fw > 0)) return 'missing';
  const r = ours / fw;
  if (Math.abs(r - 1) <= 0.02) return 'agree';
  if (Math.abs(r - 1) <= 0.05) return 'close';
  for (const [name, v] of [['ours≈2×fw', 2], ['ours≈½fw', 0.5], ['ours≈3×fw', 3], ['ours≈⅓fw', 1 / 3], ['ours≈1.5×fw', 1.5], ['ours≈⅔fw', 2 / 3]]) {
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

// ═══════════════════════════════════════════════════════════════════════════
//  The run
// ═══════════════════════════════════════════════════════════════════════════
const LOCATIONS = [
  { key: 'kenya', label: 'Kisumu, western Kenya', lat: -0.10, lng: 34.75 },
  { key: 'burkina', label: 'Bobo-Dioulasso, Burkina Faso', lat: 11.18, lng: -4.30 },
  { key: 'none', label: 'no location', lat: null, lng: null },
];
const CLIP_RE = /^(?:(\d+) )?(\d{3})\.wav$/;

function loadClips(dir) {
  const units = [], clips = [];
  for (const name of fs.readdirSync(dir).sort()) {
    const ud = path.join(dir, name);
    if (!fs.statSync(ud).isDirectory() || !fs.existsSync(path.join(ud, 'log.txt'))) continue;
    const sex = /female/i.test(name) ? 'female' : /male/i.test(name) ? 'male' : null;
    const log = parseLog(fs.readFileSync(path.join(ud, 'log.txt'), 'utf8'));
    const sensor = fs.existsSync(path.join(ud, 'sensorid.txt')) ? fs.readFileSync(path.join(ud, 'sensorid.txt'), 'utf8').trim() : '?';
    const unit = { name, sex, sensor, sht20Failures: log.sht20Failures, tempReadings: log.tempReadings,
      logEvents: Object.values(log.folders).reduce((a, v) => a + v.length, 0) };
    units.push(unit);
    for (const folder of fs.readdirSync(ud).filter(f => /^\d{3}$/.test(f)).sort()) {
      const files = fs.readdirSync(path.join(ud, folder)).filter(f => CLIP_RE.test(f))
        .sort((a, b) => +a.match(CLIP_RE)[2] - +b.match(CLIP_RE)[2]);
      for (const file of files) {
        const m = file.match(CLIP_RE), idx = +m[2], prefix = m[1] === undefined ? null : +m[1];
        const c = { sex, unit: name, folder, file, idx, prefix, path: path.join(ud, folder, file) };
        const w = readWavChannels(fs.readFileSync(path.join(ud, folder, file)));
        if (w.empty) { c.empty = w.empty; clips.push(c); continue; }
        // The n-th non-empty clip of a folder is the n-th firmware event logged after
        // "Creating folder <n>" (verified: counts match and the file-name prefix
        // equals the logged fan action for every clip; see prefixOk).
        const ev = (log.folders[folder] || [])[idx] || null;
        c.ms = 1000 * w.ch[0].length / w.sr;
        if (ev) {
          c.time = ev.time; c.fw = ev.wbf; c.fwErr = ev.err; c.fwHarms = ev.harms; c.fan = ev.fan; c.fwClass = [ev.c1, ev.lr, ev.mlp].join('/');
          c.prefixOk = prefix === (ev.fan === 'none' ? 0 : ev.fan);
        }
        c.est = w.ch.slice(0, 2).map(x => estimateF0(x, w.sr));
        c.f0 = c.est[0] ? c.est[0].f0 : null;
        c.f0ch1 = c.est[1] ? c.est[1].f0 : null;
        clips.push(c);
      }
    }
  }
  return { units, clips };
}

const pct = (k, n) => n ? `${(100 * k / n).toFixed(1)} %` : '—';
const hz = (v) => Number.isFinite(v) ? v.toFixed(0) : '—';
const med3 = (v) => `${hz(quantile(v, 0.5))} [${hz(quantile(v, 0.25))}–${hz(quantile(v, 0.75))}]`;
function counts(arr) { const m = new Map(); for (const a of arr) m.set(a, (m.get(a) || 0) + 1); return [...m.entries()].sort((a, b) => b[1] - a[1]); }
const fmtCounts = (arr, n) => counts(arr).map(([k, v]) => `${k} ${v} (${pct(v, n)})`).join('; ');

function run(dir) {
  const eng = require('../lib/load-engine')();
  const model = new eng.SpeciesModel();
  const cfg = new eng.MosquitoClassifier({ sampleRate: 44100, fftSize: 8192 }).cfg;
  const { F_LO, F_HI, MIN_TRACK_S, SPECIES_P } = cfg;
  const W = eng.WINGBEAT_MODEL;
  const { units, clips } = loadClips(dir);
  const out = { units, engine: { F_LO, F_HI, MIN_TRACK_S, SPECIES_P, ZMAX: 3.5, MALE_RATIO: model.MALE_RATIO,
    MALE_PRIOR: model.MALE_PRIOR, WINGBEAT_MODEL: { ...W } }, bySex: {}, identifier: {}, sexing: {}, catalogue: {} };
  const say = (...a) => console.log(a.join(' '));

  // ── data and f0 ──
  say('## Data and f0\n');
  for (const u of units) say(`unit ${u.name}: sex=${u.sex} sensor=${u.sensor} log events=${u.logEvents} SHT20 failure lines=${u.sht20Failures} temperature readings=${u.tempReadings}`);
  say(`engine: F_LO ${F_LO} Hz, F_HI ${F_HI} Hz, MIN_TRACK_S ${MIN_TRACK_S} s, SPECIES_P ${SPECIES_P}, MALE_RATIO ${model.MALE_RATIO}, MALE_PRIOR ${model.MALE_PRIOR}`);
  say('');
  say('| | female | male |'); say('|---|---|---|');
  const S = { female: clips.filter(c => c.sex === 'female'), male: clips.filter(c => c.sex === 'male') };
  const ne = (s) => S[s].filter(c => !c.empty), ok = (s) => ne(s).filter(c => c.f0 !== null);
  const row = (label, fn) => say(`| ${label} | ${fn('female')} | ${fn('male')} |`);
  row('WAV files', s => S[s].length);
  row('empty (skipped)', s => { const e = S[s].filter(c => c.empty); return `${e.length} (${fmtCounts(e.map(c => c.empty), e.length) || '—'})`; });
  row('non-empty clips', s => ne(s).length);
  row('recording folders (non-empty)', s => new Set(ne(s).map(c => c.folder)).size);
  row('clip length, ms: median [min–max]', s => { const d = ne(s).map(c => c.ms); return `${quantile(d, 0.5).toFixed(1)} [${Math.min(...d).toFixed(1)}–${Math.max(...d).toFixed(1)}]`; });
  row('matched to a log.txt event', s => ne(s).filter(c => c.fw !== undefined).length);
  row('file-name prefix = firmware fan action', s => `${ne(s).filter(c => c.prefixOk).length} / ${ne(s).length}`);
  row('firmware "bad signal" (fan idle)', s => pct(ne(s).filter(c => c.fan === 'none').length, ne(s).length));
  row('… of which f0 found (ch0)', s => { const b = ne(s).filter(c => c.fan === 'none'); return `${b.filter(c => c.f0 !== null).length} / ${b.length}`; });
  row('f0 found, channel 0', s => `${ok(s).length} (${pct(ok(s).length, ne(s).length)})`);
  row('f0 found, channel 1', s => `${ne(s).filter(c => c.f0ch1 !== null).length}`);
  row('f0 ch0, Hz: median [IQR]', s => med3(ok(s).map(c => c.f0)));
  row('f0 ch0, Hz: 5–95 %', s => { const v = ok(s).map(c => c.f0); return `${hz(quantile(v, 0.05))}–${hz(quantile(v, 0.95))}`; });
  row('f0 ch1, Hz: median [IQR]', s => med3(ne(s).filter(c => c.f0ch1 !== null).map(c => c.f0ch1)));
  row('harmonics in fit (ch0): median', s => quantile(ok(s).map(c => c.est[0].nHarm), 0.5));
  row('fundamental (H1) itself in fit', s => pct(ok(s).filter(c => c.est[0].harmonics.includes(1)).length, ok(s).length));
  row('octave guard fired (ch0)', s => { const v = ok(s).filter(c => c.est[0].flags.length); return `${v.length} (${fmtCounts(v.map(c => c.est[0].flags.join('+')), v.length) || '—'})`; });
  row('harmonic spread (ch0), Hz: median', s => quantile(ok(s).map(c => c.est[0].spreadHz), 0.5).toFixed(1));
  say('');

  // channel agreement
  say('### Channel agreement (both channels estimated)\n');
  say('| | female | male |'); say('|---|---|---|');
  const both = (s) => ne(s).filter(c => c.f0 !== null && c.f0ch1 !== null);
  const rel = (c) => Math.abs(c.f0 - c.f0ch1) / (0.5 * (c.f0 + c.f0ch1));
  row('clips with both', s => both(s).length);
  row('within 1 %', s => pct(both(s).filter(c => rel(c) <= 0.01).length, both(s).length));
  row('within 2 %', s => pct(both(s).filter(c => rel(c) <= 0.02).length, both(s).length));
  row('octave (ratio ≈ 2 or ½, ±4 %)', s => both(s).filter(c => /2×|½/.test(relation(c.f0, c.f0ch1))).length);
  row('median |Δ| Hz', s => quantile(both(s).map(c => Math.abs(c.f0 - c.f0ch1)), 0.5).toFixed(1));
  say('');

  // firmware
  say('### Firmware `wbf` (log.txt) vs this estimator (ch0)\n');
  say('| | female | male |'); say('|---|---|---|');
  const fwc = (s) => ok(s).filter(c => c.fw !== undefined);
  row('firmware wbf = 0 / error', s => { const v = ne(s).filter(c => c.fw === 0 || c.fwErr); return `${v.length} (${fmtCounts(v.map(c => c.fwErr || 'wbf 0'), v.length) || '—'})`; });
  row('firmware wbf, Hz: median [IQR] (wbf > 0)', s => med3(ne(s).filter(c => c.fw > 0).map(c => c.fw)));
  for (const r of ['agree', 'close', 'ours≈2×fw', 'ours≈½fw', 'ours≈3×fw', 'ours≈⅓fw', 'ours≈1.5×fw', 'ours≈⅔fw', 'other', 'missing']) {
    row(`${r}${r === 'agree' ? ' (≤ 2 %)' : r === 'close' ? ' (2–5 %)' : r === 'missing' ? ' (firmware wbf 0)' : ''}`, s => {
      const k = fwc(s).filter(c => relation(c.f0, c.fw) === r).length; return `${k} (${pct(k, fwc(s).length)})`;
    });
  }
  row('signed diff ours−fw within 5 %: median [IQR]', s => {
    const v = fwc(s).filter(c => c.fw > 0 && Math.abs(c.f0 / c.fw - 1) <= 0.05).map(c => 100 * (c.f0 / c.fw - 1));
    return `${quantile(v, 0.5).toFixed(2)} % [${quantile(v, 0.25).toFixed(2)} to ${quantile(v, 0.75).toFixed(2)} %]`;
  });
  say('');
  const dis = clips.filter(c => c.f0 !== null && c.fw !== undefined && !['agree', 'close'].includes(relation(c.f0, c.fw)));
  // Arbitration: harmonic support (H1..H8 with a clear peak within ±1.5 %) of
  // each value in the ch0 spectrum, and whether ch1 independently agrees with ours.
  for (const c of dis) {
    const w = readWavChannels(fs.readFileSync(c.path)), sp = spectrum(w.ch[0], w.sr);
    c.supOurs = harmonicSupport(sp, c.f0); c.supFw = c.fw > 0 ? harmonicSupport(sp, c.fw) : [];
  }
  say(`Disagreements beyond 5 % (${dis.length}): harmonic support in ch0 (H1..H8 with a clear peak within ±1.5 %) and ch1 corroboration\n`);
  say('| sex: relation | n | ch1 within 2 % of ours | support of ours: median (H1 present) | support of firmware value: median (H1 present) | firmware value better supported |');
  say('|---|---|---|---|---|---|');
  for (const [r, n] of counts(dis.map(c => `${c.sex}: ${relation(c.f0, c.fw)}`))) {
    const v = dis.filter(c => `${c.sex}: ${relation(c.f0, c.fw)}` === r);
    const corr = v.filter(c => c.f0ch1 !== null && rel(c) <= 0.02).length;
    say(`| ${r} | ${n} | ${corr} | ${quantile(v.map(c => c.supOurs.length), 0.5)} (${v.filter(c => c.supOurs.includes(1)).length}) | ${quantile(v.map(c => c.supFw.length), 0.5)} (${v.filter(c => c.supFw.includes(1)).length}) | ${v.filter(c => c.supFw.length > c.supOurs.length).length} |`);
  }
  say('');
  out.firmwareDisagreements = dis.map(c => ({ sex: c.sex, folder: c.folder, file: c.file, f0: c.f0, f0ch1: c.f0ch1, fw: c.fw,
    relation: relation(c.f0, c.fw), supOurs: c.supOurs, supFw: c.supFw }));

  // per recording folder (session)
  say('### Per recording folder (firmware log clock)\n');
  say('| sex | folder | first – last clip | clips with f0 | f0 ch0 median [IQR] Hz |'); say('|---|---|---|---|---|');
  for (const s of ['female', 'male']) {
    for (const fo of [...new Set(ok(s).map(c => c.folder))].sort()) {
      const v = ok(s).filter(c => c.folder === fo), t = v.map(c => c.time).filter(Boolean).sort();
      say(`| ${s} | ${fo} | ${t[0]} – ${t[t.length - 1]} | ${v.length} | ${med3(v.map(c => c.f0))} |`);
    }
  }
  say('');
  for (const s of ['female', 'male']) {
    const v = ok(s).map(c => c.f0);
    out.bySex[s] = { files: S[s].length, empty: S[s].filter(c => c.empty).length, clips: ne(s).length, f0Found: ok(s).length,
      f0: { median: quantile(v, 0.5), q25: quantile(v, 0.25), q75: quantile(v, 0.75) },
      fwAgree2pct: fwc(s).filter(c => relation(c.f0, c.fw) === 'agree').length, fwCompared: fwc(s).length };
  }

  // ── identifier ──
  say('## Identifier: SpeciesModel.posterior(f0 ch0, { lat, lng, tod: null }), all species enabled\n');
  const name = (id) => (eng.SPECIES_DB.find(sp => sp.id === id) || { name: id }).name;
  for (const c of clips) {
    if (c.empty || c.f0 === null) continue;
    c.id = {};
    for (const L of LOCATIONS) {
      const p = model.posterior(c.f0, { disabled: new Set(), lat: L.lat, lng: L.lng, tod: null });
      const top = p.post[0], gTop = p.genus[0];
      // The app's display rule (MosquitoClassifier._detection): species level when top p ≥ SPECIES_P.
      const level = top.p >= SPECIES_P ? 'species' : 'genus';
      c.id[L.key] = { top: top.id, topP: top.p, genus: gTop.genus, genusP: gTop.p, maleP: p.maleP, zMin: p.zMin,
        shown: level === 'species' ? name(top.id) : `${gTop.genus} sp.`,
        pGambiae: (p.post.find(o => o.id === 'anopheles') || { p: 0 }).p,
        inBand: c.f0 >= F_LO && c.f0 <= F_HI, rangeOk: p.zMin <= 3.5 };
    }
  }
  const idc = (s) => ok(s).filter(c => c.id);
  for (const L of LOCATIONS) {
    say(`### ${L.label}${L.lat === null ? '' : ` (${L.lat}, ${L.lng})`}\n`);
    if (L.lat !== null) say(`native (prior 1; others ${model.NON_NATIVE}): ${[...eng.getNativeSpecies(L.lat, L.lng)].map(name).join(', ')}\n`);
    say('| | female | male |'); say('|---|---|---|');
    const g = (s) => idc(s).map(c => c.id[L.key]);
    row('n', s => g(s).length);
    row('top-1 genus', s => fmtCounts(g(s).map(r => r.genus), g(s).length));
    row('top-1 species', s => fmtCounts(g(s).map(r => name(r.top)), g(s).length));
    row('what the app would show', s => fmtCounts(g(s).map(r => r.shown), g(s).length));
    row('P(An. gambiae): median', s => quantile(g(s).map(r => r.pGambiae), 0.5).toExponential(2));
    row('maleP: median [IQR]', s => { const v = g(s).map(r => r.maleP); return `${quantile(v, 0.5).toFixed(3)} [${quantile(v, 0.25).toFixed(3)}–${quantile(v, 0.75).toFixed(3)}]`; });
    row('sex correct (maleP > 0.5 ⇒ male)', s => { const k = g(s).filter(r => (r.maleP > 0.5) === (s === 'male')).length; return `${k} / ${g(s).length} (${pct(k, g(s).length)})`; });
    row(`f0 outside F_LO..F_HI (${F_LO}–${F_HI} Hz)`, s => pct(g(s).filter(r => !r.inBand).length, g(s).length));
    row('rejected by zMin > 3.5', s => pct(g(s).filter(r => !r.rangeOk).length, g(s).length));
    row('reportable by the app (in band and zMin ≤ 3.5)', s => pct(g(s).filter(r => r.inBand && r.rangeOk).length, g(s).length));
    row('top-1 genus among reportable', s => { const v = g(s).filter(r => r.inBand && r.rangeOk); return fmtCounts(v.map(r => r.genus), v.length) || '—'; });
    const mF = g('female').map(r => r.maleP), mM = g('male').map(r => r.maleP);
    const kF = mF.filter(v => v <= 0.5).length, kM = mM.filter(v => v > 0.5).length;
    const A = auc(mM, mF), ci = bootAuc(mM, mF);
    say(`| sex accuracy, pooled / balanced | ${pct(kF + kM, mF.length + mM.length)} / ${pct(0.5 * (kF / mF.length + kM / mM.length), 1)} | |`);
    say(`| AUC of maleP (male = positive) [95 % bootstrap CI] | ${A.toFixed(3)} [${ci[0].toFixed(3)}–${ci[1].toFixed(3)}] | |`);
    say('');
    out.identifier[L.key] = { label: L.label, lat: L.lat, lng: L.lng, auc: A, aucCI: ci, acc: (kF + kM) / (mF.length + mM.length),
      bacc: 0.5 * (kF / mF.length + kM / mM.length),
      bySex: Object.fromEntries(['female', 'male'].map(s => [s, { n: g(s).length,
        genus: Object.fromEntries(counts(g(s).map(r => r.genus))), species: Object.fromEntries(counts(g(s).map(r => r.top))),
        shown: Object.fromEntries(counts(g(s).map(r => r.shown))),
        maleP: { median: quantile(g(s).map(r => r.maleP), 0.5), q25: quantile(g(s).map(r => r.maleP), 0.25), q75: quantile(g(s).map(r => r.maleP), 0.75) },
        sexCorrect: g(s).filter(r => (r.maleP > 0.5) === (s === 'male')).length,
        outOfBand: g(s).filter(r => !r.inBand).length, zRejected: g(s).filter(r => !r.rangeOk).length,
        reportable: g(s).filter(r => r.inBand && r.rangeOk).length }])) };
  }

  // z-distances of the two medians to each catalogue component (the model's own μ, σ)
  const fMed = quantile(ok('female').map(c => c.f0), 0.5), mMed = quantile(ok('male').map(c => c.f0), 0.5);
  say(`### Distance in model σ (log f0) of the medians: female ${fMed.toFixed(1)} Hz, male ${mMed.toFixed(1)} Hz\n`);
  say('| species | ♀ centre Hz | σ (log) | z(♀ median → ♀) | z(♀ median → ♂) | ♂ centre Hz | σ♂ (log) | z(♂ median → ♂) | z(♂ median → ♀) |');
  say('|---|---|---|---|---|---|---|---|---|');
  out.catalogue.z = {};
  for (const m of model.species) {
    const z = (f, mu, sd) => (Math.log(f) - mu) / sd;
    const r = { zFemaleToF: z(fMed, m.mu, m.sd), zFemaleToM: z(fMed, m.muM, m.sdM), zMaleToM: z(mMed, m.muM, m.sdM), zMaleToF: z(mMed, m.mu, m.sd) };
    out.catalogue.z[m.sp.id] = r;
    say(`| ${m.sp.name} | ${Math.exp(m.mu).toFixed(0)} | ${m.sd.toFixed(4)} | ${r.zFemaleToF.toFixed(2)} | ${r.zFemaleToM.toFixed(2)} | ${Math.exp(m.muM).toFixed(0)} | ${m.sdM.toFixed(4)} | ${r.zMaleToM.toFixed(2)} | ${r.zMaleToF.toFixed(2)} |`);
  }
  say('');

  // ── within-species sexing upper bound ──
  say('## Within-species sexing: cross-validated 1-D f0 threshold (male if f0 > t)\n');
  say('| feature | CV | n | accuracy [95 % Wilson CI] | balanced acc. | ♀ / ♂ recall | threshold Hz (median, range over folds) |');
  say('|---|---|---|---|---|---|---|');
  const feats = [
    ['f0 ch0 (this estimator)', c => c.f0],
    ['f0 ch1 (this estimator)', c => c.f0ch1],
    ['firmware wbf (> 0)', c => (c.fw > 0 ? c.fw : null)],
  ];
  const notes = [];
  for (const [label, get] of feats) {
    const v = clips.filter(c => !c.empty && get(c) !== null && get(c) !== undefined);
    const f = v.map(get), male = v.map(c => c.sex === 'male'), groups = v.map(c => `${c.unit}/${c.folder}`);
    const fm = f.filter((x, i) => male[i]), ff = f.filter((x, i) => !male[i]);
    const A = auc(fm, ff), aci = bootAuc(fm, ff);
    for (const [cvName, gr] of [['leave-one-out', null], ['leave-one-folder-out', groups]]) {
      const r = cvThreshold(f, male, gr);
      say(`| ${label} | ${cvName} | ${r.n} | ${pct(r.correct, r.n)} [${(100 * r.ci[0]).toFixed(1)}–${(100 * r.ci[1]).toFixed(1)} %] | ${pct(r.bacc, 1)} | ${pct(r.femaleRecall, 1)} / ${pct(r.maleRecall, 1)} | ${r.thrMedian.toFixed(1)} (${r.thrRange[0].toFixed(1)}–${r.thrRange[1].toFixed(1)}) |`);
      const wrongFolders = counts(r.wrong.map(i => `${v[i].sex === 'male' ? '♂' : '♀'} ${v[i].folder}`));
      out.sexing[`${label} | ${cvName}`] = { ...r, wrong: undefined, wrongFolders };
      if (cvName === 'leave-one-out') {
        notes.push(`${label}, leave-one-out errors by folder: ${wrongFolders.map(([k, n]) => `${k}: ${n}`).join('; ')}`);
        if (/firmware/.test(label)) {
          const mw = r.wrong.filter(i => male[i]).map(i => v[i]);
          const offWbf = mw.filter(c => c.f0 !== null && Math.abs(c.f0 / c.fw - 1) > 0.05);
          notes.push(`  males the firmware-wbf threshold calls female: ${mw.length}; of these, our f0 differs from the firmware wbf by > 5 %: ${offWbf.length} (${fmtCounts(offWbf.map(c => relation(c.f0, c.fw)), offWbf.length)})`);
        }
      }
    }
    say(`| ${label} | AUC of f0 itself [95 % bootstrap CI] | ${v.length} | ${A.toFixed(3)} [${aci[0].toFixed(3)}–${aci[1].toFixed(3)}] | | | |`);
    out.sexing[`${label} | auc`] = { auc: A, ci: aci };
  }
  say('');
  for (const s of notes) say(s);
  say('');

  // ── catalogue reconciliation ──
  say('## Catalogue reconciliation\n');
  const gam = eng.SPECIES_DB.find(sp => sp.id === 'anopheles');
  const beta = gam.freqTempCoef, Tref = W.T_REF;
  const R = rng(7), ratios = [];
  const fv = ok('female').map(c => c.f0), mv = ok('male').map(c => c.f0);
  for (let b = 0; b < 2000; b++) {
    ratios.push(quantile(mv.map(() => mv[Math.floor(R.u() * mv.length)]), 0.5) / quantile(fv.map(() => fv[Math.floor(R.u() * fv.length)]), 0.5));
  }
  const ratio = mMed / fMed, rci = [quantile(ratios, 0.025), quantile(ratios, 0.975)];
  const need = (obs, cat) => ({ linear: Tref + (obs / cat - 1) / beta, exponential: Tref + Math.log(obs / cat) / beta });
  const nF = need(fMed, gam.freq), nM = need(mMed, gam.freq * model.MALE_RATIO);
  say(`An. gambiae catalogue: female ${gam.freq} Hz at T_REF ${Tref} °C, β ${beta}/°C, room-temperature prior N(${W.T_MEAN}, ${W.T_SD}²) °C; male = ×${model.MALE_RATIO} → ${(gam.freq * model.MALE_RATIO).toFixed(1)} Hz.`);
  say(`Observed medians (ch0): female ${fMed.toFixed(1)} Hz, male ${mMed.toFixed(1)} Hz; male/female ratio of medians ${ratio.toFixed(3)} [95 % bootstrap ${rci[0].toFixed(3)}–${rci[1].toFixed(3)}].`);
  say(`Temperature that would map the catalogue onto the observed female median: ${nF.linear.toFixed(1)} °C (the model's linear form; ΔT = ${(nF.linear - Tref).toFixed(1)} °C = ${((nF.linear - Tref) / W.T_SD).toFixed(1)} prior SD) or ${nF.exponential.toFixed(1)} °C (exponential form).`);
  say(`Same for the observed male median vs ${gam.freq} × ${model.MALE_RATIO}: ${nM.linear.toFixed(1)} °C linear, ${nM.exponential.toFixed(1)} °C exponential.`);
  // Which female centres (at T_REF) are consistent with this median for a room
  // anywhere in T_MEAN ± 2 SD, in the model's linear temperature form?
  const tLo = W.T_MEAN - 2 * W.T_SD, tHi = W.T_MEAN + 2 * W.T_SD;
  const cLo = fMed / (1 + beta * (tHi - Tref)), cHi = fMed / (1 + beta * (tLo - Tref));
  say(`Female centres at T_REF consistent with the observed female median for a room at ${tLo}–${tHi} °C (T_MEAN ± 2 SD): ${cLo.toFixed(0)}–${cHi.toFixed(0)} Hz.`);
  const zRatio = (Math.log(ratio) - Math.log(model.MALE_RATIO)) / model.MALE_RATIO_SD;
  say(`Observed male/female ratio vs the model's MALE_RATIO ${model.MALE_RATIO} (log-SD ${model.MALE_RATIO_SD}): z = ${zRatio.toFixed(2)}.`);
  Object.assign(out.catalogue, { femaleMedian: fMed, maleMedian: mMed, ratio, ratioCI: rci, needFemale: nF, needMale: nM, beta, Tref,
    consistentFemaleCentre: [cLo, cHi], zRatio });
  say('');

  // ── what-if (IN MEMORY ONLY; js/species.js is not touched) ──
  // Move the An. gambiae female centre onto this colony's median (A), and also
  // set every species' male ratio to the observed ratio (B). Fitted and scored
  // on the SAME clips: not a validation — it only shows what remains confused
  // once the centre is right.
  say('## What-if (in memory, in-sample): catalogue centred on this colony\n');
  say('| variant | location | sex | An. gambiae top-1 species | P(An. gambiae) median | top-1 genus | sex correct |'); say('|---|---|---|---|---|---|---|');
  const saved = { freq: gam.freq, freqSigma: gam.freqSigma };
  out.whatIf = {};
  for (const [vk, label, maleRatio] of [['A', `A: An. gambiae ♀ = ${Math.round(fMed)} Hz`, null], ['B', `B: A + male ratio ${ratio.toFixed(3)} (all species)`, ratio]]) {
    gam.freq = Math.round(fMed); gam.freqSigma = Math.round(gam.freq * W.CV * 10) / 10;
    const m2 = new eng.SpeciesModel();
    if (maleRatio) { m2.MALE_RATIO = maleRatio; for (const m of m2.species) m.muM = m.mu + Math.log(maleRatio); }
    for (const L of [LOCATIONS[0], LOCATIONS[2]]) {
      for (const s of ['female', 'male']) {
        const ps = ok(s).map(c => m2.posterior(c.f0, { disabled: new Set(), lat: L.lat, lng: L.lng, tod: null }));
        const r = { n: ps.length, gambiaeTop: ps.filter(p => p.post[0].id === 'anopheles').length,
          pGambiae: quantile(ps.map(p => (p.post.find(o => o.id === 'anopheles') || { p: 0 }).p), 0.5),
          genus: counts(ps.map(p => p.genus[0].genus)), sexOk: ps.filter(p => (p.maleP > 0.5) === (s === 'male')).length };
        say(`| ${label} | ${L.label} | ${s} | ${pct(r.gambiaeTop, r.n)} | ${r.pGambiae.toFixed(3)} | ${r.genus.map(([k, v]) => `${k} ${pct(v, r.n)}`).join('; ')} | ${pct(r.sexOk, r.n)} |`);
        out.whatIf[`${vk}|${L.key}|${s}`] = r;
      }
    }
    Object.assign(gam, saved);
  }
  say('');
  return { out, clips };
}

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  const dir = opt('--data', process.env.FARMSENSE_DIR || '/home/user/mosquito-real-data/farmsense');
  const { out, clips } = run(dir);
  const j = opt('--json', null), csv = opt('--clips', null);
  if (j) fs.writeFileSync(j, JSON.stringify(out, null, 1));
  if (csv) {
    const head = ['sex', 'unit', 'folder', 'file', 'time', 'empty', 'ms', 'f0_ch0', 'f0_ch1', 'nharm_ch0', 'harmonics_ch0', 'flags_ch0', 'fw_wbf', 'fw_harms', 'fw_err', 'fan', 'relation',
      ...LOCATIONS.flatMap(L => [`${L.key}_top`, `${L.key}_genus`, `${L.key}_maleP`, `${L.key}_zMin`])];
    const e0 = (c, k) => (c.est && c.est[0] ? k(c.est[0]) : '');
    const rows = clips.map(c => [c.sex, c.unit, c.folder, c.file, c.time || '', c.empty || '', c.ms ? c.ms.toFixed(1) : '',
      c.f0 ? c.f0.toFixed(2) : '', c.f0ch1 ? c.f0ch1.toFixed(2) : '', e0(c, e => e.nHarm), e0(c, e => e.harmonics.join(' ')), e0(c, e => e.flags.join('+')),
      c.fw ?? '', c.fwHarms ?? '', c.fwErr || '', c.fan ?? '', c.f0 && c.fw !== undefined ? relation(c.f0, c.fw) : '',
      ...LOCATIONS.flatMap(L => (c.id ? [c.id[L.key].top, c.id[L.key].genus, c.id[L.key].maleP.toFixed(4), c.id[L.key].zMin.toFixed(3)] : ['', '', '', '']))]);
    fs.writeFileSync(csv, [head, ...rows].map(r => r.map(v => (/[,"]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(',')).join('\n') + '\n');
  }
}

module.exports = { F0, spectrum, estimateF0, harmonicSupport, readWavChannels, parseLog, relation, quantile, auc, wilson,
  fitThreshold, cvThreshold, bootAuc, run };
if (require.main === module) main();
