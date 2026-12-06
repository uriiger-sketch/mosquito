'use strict';
// tools/multivariate/features.js (docs/MULTIVARIATE_PREREG.md): every
// feature on SYNTHETIC clips whose harmonics, FM, AM, inharmonicity and
// channel are known. No real data here.
const test = require('node:test');
const assert = require('node:assert/strict');
const { rng } = require('../tools/lib/dsp');
const M = require('../tools/multivariate/features');

// A wingbeat tone: harmonic k at k·f(t)·(1 + stretch·(k − 1)) with linear
// amplitude amps[k−1]; f(t) = f0·2^(fmCents·sin(2π fmRate t)/1200); the whole
// tone's amplitude moves by amDb·sin(2π amRate t) dB; white noise added.
function tone({ f0 = 600, sr = 8000, seconds = 4, amps = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125], fmRate = 0, fmCents = 0,
  amRate = 0, amDb = 0, stretch = 0, noise = 0.001, seed = 1 } = {}) {
  const R = rng(seed), n = Math.round(seconds * sr), x = new Float32Array(n), ph = amps.map(() => 2 * Math.PI * R.u());
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr, f = f0 * Math.pow(2, fmCents * Math.sin(2 * Math.PI * fmRate * t) / 1200);
    phase += 2 * Math.PI * f / sr;
    const g = Math.pow(10, amDb * Math.sin(2 * Math.PI * amRate * t) / 20);
    let s = 0;
    for (let h = 1; h <= amps.length; h++) { const m = h * (1 + stretch * (h - 1)); if (m * f < 0.47 * sr) s += amps[h - 1] * Math.sin(m * phase + ph[h - 1]); }
    x[i] = 0.1 * g * s + noise * R.g();
  }
  return x;
}
const feats = (x, sr, anchor) => { const r = M.clipFeatures(x, sr, anchor); assert.ok(r.ok, `no features: ${r.reason}`); return r.features; };
const close = (v, want, tol, msg) => assert.ok((Number.isNaN(v) && Number.isNaN(want)) || Math.abs(v - want) <= tol, `${msg}: ${v} (want ${want} ± ${tol})`);
const db = (a) => 20 * Math.log10(a);

test('resampler: flat to 3.6 kHz, ≥ 80 dB down from 4.1 kHz (44.1 and 48 kHz in)', () => {
  for (const sr of [44100, 48000]) {
    for (const [f, lo, hi] of [[300, -0.05, 0.05], [2000, -0.05, 0.05], [3600, -0.1, 0.05], [4100, -999, -80], [6000, -999, -80], [15000, -999, -80]]) {
      const x = Float32Array.from({ length: sr }, (_, i) => Math.sin(2 * Math.PI * f * i / sr));
      const y = M.resample(x, sr);
      assert.equal(y.length, 8000);
      let s = 0, c = 0; for (let i = 1000; i < y.length - 1000; i++) { s += y[i] * y[i]; c++; }
      const g = 10 * Math.log10(2 * s / c + 1e-30);
      assert.ok(g >= lo && g <= hi, `${sr} Hz in, ${f} Hz: gain ${g.toFixed(2)} dB`);
    }
  }
  const x = Float32Array.from({ length: 800 }, (_, i) => Math.sin(i));
  assert.deepEqual(Array.from(M.resample(x, 8000)), Array.from(x), '8 kHz input is not filtered');
});

test('harmonic levels re H1, decay slope and envelope centroid are recovered', () => {
  const amps = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125];
  for (const sr of [8000, 44100, 48000]) {
    const F = feats(tone({ f0: 520, sr, amps }), sr, 520);
    for (let k = 2; k <= 6; k++) close(F['h' + k], db(amps[k - 1]), 0.5, `${sr} Hz h${k}`);
    // dB = −6.02 (k − 1); slope on log2 k over k = 1..6 by least squares.
    const x = [1, 2, 3, 4, 5, 6].map(Math.log2), y = [0, 1, 2, 3, 4, 5].map(j => db(0.5) * j);
    const mx = x.reduce((a, b) => a + b) / 6, my = y.reduce((a, b) => a + b) / 6;
    const want = x.reduce((a, v, i) => a + (v - mx) * (y[i] - my), 0) / x.reduce((a, v) => a + (v - mx) ** 2, 0);
    close(F.hslope, want, 0.5, `${sr} Hz hslope`);
    const c = amps.slice(0, 4).reduce((a, v, i) => a + (i + 1) * v, 0) / amps.slice(0, 4).reduce((a, v) => a + v, 0);
    close(F.hcent, c, 0.02, `${sr} Hz hcent`);
    close(F.lf0, Math.log(520), 0.002, `${sr} Hz lf0`);
  }
  // A strong second harmonic (as in many female Aedes): h2 = +6 dB.
  close(feats(tone({ amps: [0.5, 1, 0.3, 0.2] }), 8000, 600).h2, 6.02, 0.5, 'h2 above H1');
});

test('harmonics above 3.6 kHz are missing, not guessed', () => {
  const F = feats(tone({ f0: 800 }), 8000, 800);        // H5 = 4 kHz, H6 = 4.8 kHz
  assert.ok(Number.isFinite(F.h4) && Number.isNaN(F.h5) && Number.isNaN(F.h6));
  assert.ok(Number.isFinite(F.hcent));                  // H1..H4 ≤ 3.2 kHz
  const G = feats(tone({ f0: 950, sr: 44100 }), 44100, 950);   // H4 = 3.8 kHz: no centroid
  assert.ok(Number.isNaN(G.hcent) && Number.isNaN(G.h4) && Number.isFinite(G.h3));
});

test('frequency modulation: rate and depth', () => {
  for (const [rate, cents] of [[2, 20], [3, 30], [6, 15]]) {
    const F = feats(tone({ fmRate: rate, fmCents: cents, seconds: 6 }), 8000, 600);
    close(F.fm_rate, rate, 0.25, `FM ${rate} Hz rate`);
    // 128-ms frames smooth the track a little: depth within −20 % / +5 %.
    assert.ok(F.fm_depth >= 0.8 * cents && F.fm_depth <= 1.05 * cents, `FM ${rate} Hz depth ${F.fm_depth} (true ${cents})`);
  }
  const S = feats(tone({ seconds: 6 }), 8000, 600);
  assert.ok(S.fm_depth < 1.5, `steady tone FM depth ${S.fm_depth}`);
  assert.ok(S.f0_cv < 0.002 && S.f0_iqr < 0.003, 'steady tone: no f0 spread');
  const W = feats(tone({ fmRate: 3, fmCents: 40, seconds: 6 }), 8000, 600);
  assert.ok(W.f0_cv > 0.01 && W.f0_iqr > 0.02, `FM spreads f0: cv ${W.f0_cv} iqr ${W.f0_iqr}`);
});

test('amplitude modulation: rate and depth', () => {
  for (const [rate, depth] of [[2, 4], [5, 3]]) {
    const F = feats(tone({ amRate: rate, amDb: depth, seconds: 6 }), 8000, 600);
    close(F.am_rate, rate, 0.25, `AM ${rate} Hz rate`);
    assert.ok(F.am_depth >= 0.7 * depth && F.am_depth <= 1.05 * depth, `AM ${rate} Hz depth ${F.am_depth} (true ${depth})`);
  }
  assert.ok(feats(tone({ seconds: 6 }), 8000, 600).am_depth < 0.3, 'no AM');
});

test('inharmonicity: stretched partials are measured, harmonic ones read zero', () => {
  // f_k = k f0 (1 + s (k − 1)) → mean over k = 2..4 of f_k/(k f1) − 1 = 2 s.
  for (const s of [0, 0.001, 0.003]) close(feats(tone({ stretch: s }), 8000, 600).inharm, 2000 * s, 0.3, `stretch ${s}`);
});

test('H1 Q: a steady tone gives the window limit; within-frame FM broadens H1', () => {
  // Hann, 1024 samples at 8 kHz: −3 dB width 1.44 × 7.8125 Hz = 11.25 Hz.
  const steady = feats(tone({ f0: 500 }), 8000, 500);
  close(steady.lnq1, Math.log(500 / 11.25), 0.08, 'steady lnq1');
  const wob = feats(tone({ f0: 500, fmRate: 10, fmCents: 60 }), 8000, 500);
  assert.ok(wob.lnq1 < steady.lnq1 - 0.2, `FM-broadened H1: ${wob.lnq1} vs ${steady.lnq1}`);
});

test('the same clip at 8, 44.1 and 48 kHz gives the same features', () => {
  const opts = { f0: 470, fmRate: 2.5, fmCents: 20, amRate: 4, amDb: 2, stretch: 0.001, amps: [1, 0.6, 0.3, 0.2, 0.1, 0.07] };
  const ref = feats(tone({ ...opts, sr: 8000 }), 8000, 470);
  for (const sr of [44100, 48000]) {
    const F = feats(tone({ ...opts, sr }), sr, 470);
    for (const k of M.VARIANTS.R) close(F[k], ref[k], Math.max(0.05 * Math.abs(ref[k]), k === 'fm_rate' || k === 'am_rate' ? 0.25 : 0.3), `${sr} Hz ${k}`);
  }
});

test('a channel filter moves raw harmonic levels but not the noise-referenced (W) or invariant (I) features', () => {
  // Acoustic noise and tone pass the same first-order filter y[n] = x[n] − a x[n−1] (a phone's low-cut).
  const R = rng(3), clean = tone({ noise: 0, fmRate: 3, fmCents: 15, amRate: 4, amDb: 2, stretch: 0.001 });
  const rec = Float32Array.from(clean, v => v + 0.004 * R.g());
  const filt = (x, a) => { const y = new Float32Array(x.length); let p = 0; for (let i = 0; i < x.length; i++) { y[i] = x[i] - a * p; p = x[i]; } return y; };
  const flat = feats(rec, 8000, 600), col = feats(filt(rec, 0.9), 8000, 600);
  assert.ok(Math.abs(col.h2 - flat.h2) > 3, `raw h2 should move: ${flat.h2} → ${col.h2}`);
  for (const k of ['w2', 'w3', 'w4']) close(col[k], flat[k], 0.6, `noise-referenced ${k}`);
  close(col.wslope, flat.wslope, 1, 'wslope'); close(col.wcent, flat.wcent, 0.05, 'wcent');
  for (const k of M.VARIANTS.I) close(col[k], flat[k], Math.max(0.05 * Math.abs(flat[k]), k.endsWith('rate') ? 0.25 : 0.1), `invariant ${k}`);
  // Gain alone changes nothing at all in any variant.
  const loud = feats(Float32Array.from(rec, v => 8 * v), 8000, 600);
  for (const k of M.ALL_FEATURES) close(loud[k], flat[k], 1e-6 + 1e-6 * Math.abs(flat[k]), `gain ${k}`);
});

test('the track stays within ±12 % of the anchor; noise is not covered', () => {
  const R = rng(9), noise = Float32Array.from({ length: 16000 }, () => 0.05 * R.g());
  const r = M.clipFeatures(noise, 8000, 600);
  assert.equal(r.ok, false);
  // A tone far from the anchor is not tracked.
  assert.equal(M.clipFeatures(tone({ f0: 400 }), 8000, 600).ok, false);
  // The anchor may be a few per cent off: the track finds the tone.
  close(feats(tone({ f0: 610 }), 8000, 580).lf0, Math.log(610), 0.003, 'anchor 5 % low');
  assert.equal(M.clipFeatures(tone(), 8000, null).ok, false);
});

test('segments: 2 s each, a tail ≥ 1 s kept, short clips are one segment', () => {
  for (const [sec, want] of [[0.63, 1], [1.5, 1], [2, 1], [6.5, 3], [7, 4], [7.9, 4]]) {
    const r = M.clipFeatures(tone({ seconds: sec }), 8000, 600);
    assert.ok(r.ok, `${sec} s`);
    assert.equal(r.nSegments, want, `${sec} s → ${r.nSegments} segments`);
  }
  // FM/AM need ≥ 8 voiced frames and ≥ 1 full period: a 0.2 s clip has neither.
  const s = M.clipFeatures(tone({ seconds: 0.35 }), 8000, 600);
  assert.ok(s.ok && Number.isNaN(s.features.fm_rate) && Number.isFinite(s.features.h2));
});

test('modulation fit: a sinusoid plus a trend is recovered, rates below one period are not tried', () => {
  const t = Array.from({ length: 60 }, (_, i) => i * 0.032), y = t.map(v => 3 + 5 * v + 7 * Math.sin(2 * Math.PI * 4 * v + 1));
  const m = M.modulation(t, y);
  close(m.rate, 4, 1e-9, 'rate'); close(m.depth, 7, 0.05, 'depth');
  const short = Array.from({ length: 12 }, (_, i) => i * 0.032);   // 0.35 s span: nothing below 2.86 Hz
  const r = M.modulation(short, short.map(v => Math.sin(2 * Math.PI * 1 * v)));
  assert.ok(r.rate >= 3, `rate ${r.rate}`);
});
