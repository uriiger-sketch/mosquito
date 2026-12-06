'use strict';
// tools/real/farmsense.js: the wingbeat f0 estimator used on the FarmSense
// optical-sensor clips (docs/FARMSENSE.md), on SYNTHETIC harmonic transits
// with known f0 — no real data here.
const test = require('node:test');
const assert = require('node:assert/strict');
const { rng } = require('../tools/lib/dsp');
const FS = require('../tools/real/farmsense');

const SR = 44100;

// One optical "transit": harmonic series amps[h-1] at h·f0 with random phases,
// a smooth entry/exit envelope, a slow body-shadow component (≈ 110 Hz) and
// white noise. opts.splitH1 flips the fundamental's sign half-way through the
// transit, which splits its spectral peak in two (as in many real clips).
function transit(f0, amps, { ms = 40, noise = 0.003, seed = 1, body = 0.5, splitH1 = false, extra = [] } = {}) {
  const R = rng(seed), n = Math.round(ms / 1000 * SR), x = new Float32Array(n);
  const ph = amps.map(() => 2 * Math.PI * R.u());
  for (let i = 0; i < n; i++) {
    const t = i / SR, u = i / (n - 1);
    const env = Math.sin(Math.PI * u) ** 0.5;
    let s = 0;
    for (let h = 1; h <= amps.length; h++) {
      const a = amps[h - 1] * (splitH1 && h === 1 && u > 0.5 ? -1 : 1);
      s += a * Math.sin(2 * Math.PI * h * f0 * t + ph[h - 1]);
    }
    for (const [f, a] of extra) s += a * Math.sin(2 * Math.PI * f * t);
    x[i] = 0.1 * env * s + body * 0.1 * Math.sin(Math.PI * u) * Math.sin(2 * Math.PI * 110 * t) + noise * R.g();
  }
  return x;
}
const near = (est, f0, tol, msg) => {
  assert.ok(est, `${msg}: no estimate`);
  assert.ok(Math.abs(est.f0 / f0 - 1) <= tol, `${msg}: estimated ${est.f0.toFixed(2)} Hz for true ${f0} Hz (tolerance ${(100 * tol).toFixed(1)} %)`);
};
const DECAY = [1, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08];

test('sub-bin f0 on clean harmonic transits across the mosquito range', () => {
  // A 40 ms clip has 25 Hz FFT bins; the harmonic fit must do far better.
  for (const [i, f0] of [347.3, 452.9, 623.37, 812.4, 987.6, 1183.2].entries()) {
    for (const seed of [1, 2, 3]) {
      const est = FS.estimateF0(transit(f0, DECAY, { seed: 10 * i + seed }), SR);
      near(est, f0, 0.001, `f0 ${f0}, seed ${seed}`);
      assert.deepEqual(est.flags, []);
    }
  }
});

test('short clips (35 ms) and noisier clips stay within 1 %', () => {
  for (const [f0, noise, ms] of [[600.5, 0.01, 35], [980.2, 0.01, 35], [640.8, 0.02, 40]]) {
    near(FS.estimateF0(transit(f0, DECAY, { ms, noise, seed: 7 }), SR), f0, 0.01, `f0 ${f0} noise ${noise}`);
  }
});

test('weak fundamental: H1 34 dB below H2 still gives f0, not 2·f0', () => {
  const amps = [0.02, 1, 0.6, 0.5, 0.3, 0.2, 0.1];
  for (const f0 of [560.4, 640.1, 990.7]) near(FS.estimateF0(transit(f0, amps, { seed: 4 }), SR), f0, 0.005, `weak H1 at ${f0}`);
});

test('missing fundamental: the odd harmonics H3, H5 anchor f0', () => {
  const amps = [0, 1, 0.6, 0.5, 0.4, 0.2];
  for (const f0 of [610.2, 955.5]) near(FS.estimateF0(transit(f0, amps, { seed: 5 }), SR), f0, 0.005, `no H1 at ${f0}`);
});

test('octave trap (up): even harmonics dominate, weak odd ones still present → f0', () => {
  // Naive peak picking, or a harmonic MEAN, reads 2·f0 here.
  const amps = [0.05, 1, 0.08, 0.8, 0.05, 0.5, 0.04, 0.3];
  for (const f0 of [450.3, 615.9]) {
    const est = FS.estimateF0(transit(f0, amps, { seed: 6 }), SR);
    near(est, f0, 0.005, `even-dominant at ${f0}`);
  }
});

test('octave trap (down): a lone line at f0/2 does not halve a clean f0', () => {
  // A strong unrelated tone at exactly f0/2 (e.g. another source) — its odd
  // multiples 3f0/2, 5f0/2 … are empty, so the DOWN guard must not fire.
  const f0 = 902.4, est = FS.estimateF0(transit(f0, DECAY, { seed: 8, extra: [[f0 / 2, 0.06]] }), SR);
  near(est, f0, 0.005, 'line at f0/2');
  assert.deepEqual(est.flags, []);
});

test('octave guards correct a wrong coarse pick in both directions', () => {
  // Force the coarse harmonic summation off by an octave by changing its
  // per-harmonic weight; the explicit guards must bring f0 back.
  const f0 = 452.7;
  const hi = FS.estimateF0(transit(f0, [0.05, 1, 0.5, 0.8, 0.4, 0.5], { seed: 3 }), SR, { SHS_W: 0.5 });
  assert.ok(hi.coarse > 1.9 * f0, `coarse ${hi.coarse} should be the octave above`);
  assert.deepEqual(hi.flags, ['down']);
  near(hi, f0, 0.002, 'DOWN guard');
  const lo = FS.estimateF0(transit(640.1, [0.02, 1, 0.6, 0.5, 0.3, 0.2, 0.1], { seed: 6 }), SR, { SHS_W: 1 });
  assert.ok(lo.coarse < 0.55 * 640.1, `coarse ${lo.coarse} should be the octave below`);
  assert.deepEqual(lo.flags, ['up']);
  near(lo, 640.1, 0.002, 'UP guard');
});

test('a genuinely higher-pitched source (no odd harmonics of f/2) is not halved', () => {
  // Period 1/1240 s: the estimator must not report 620 Hz.
  near(FS.estimateF0(transit(1240.6, DECAY, { seed: 9 }), SR), 1240.6, 0.005, '1240 Hz');
});

test('split fundamental (H1 phase flip mid-transit, as in real clips) → f0 from H2+', () => {
  for (const f0 of [574.5, 629.3, 1003.1]) {
    const est = FS.estimateF0(transit(f0, [1, 0.8, 0.6, 0.45, 0.3, 0.2, 0.1], { seed: 11, splitH1: true }), SR);
    near(est, f0, 0.005, `split H1 at ${f0}`);
  }
});

test('noise only (with the slow body component) gives no f0', () => {
  for (const seed of [1, 2, 3]) {
    assert.equal(FS.estimateF0(transit(600, [0], { seed, noise: 0.01 }), SR), null, `seed ${seed}`);
  }
  assert.equal(FS.estimateF0(new Float32Array(100), SR), null, 'too short');
});

test('harmonic support separates a true f0 from a half-frequency (firmware-style) octave error', () => {
  const f0 = 1004.3, x = transit(f0, DECAY, { seed: 12 });
  const sp = FS.spectrum(x, SR);
  const ours = FS.harmonicSupport(sp, f0), half = FS.harmonicSupport(sp, f0 / 2);
  assert.ok(ours.includes(1) && ours.length >= 5, `true f0 support ${ours}`);
  assert.ok(!half.includes(1) && !half.includes(3), `f0/2 support ${half} must miss its odd multiples`);
});

// ── WAV / log parsing and statistics ─────────────────────────────────────────
function wav(ch, n, sampleAt) {
  const b = Buffer.alloc(44 + 2 * ch * n);
  b.write('RIFF', 0); b.writeUInt32LE(36 + 2 * ch * n, 4); b.write('WAVE', 8);
  b.write('fmt ', 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(ch, 22);
  b.writeUInt32LE(SR, 24); b.writeUInt32LE(SR * 2 * ch, 28); b.writeUInt16LE(2 * ch, 32); b.writeUInt16LE(16, 34);
  b.write('data', 36); b.writeUInt32LE(2 * ch * n, 40);
  for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) b.writeInt16LE(sampleAt(i, c), 44 + 2 * (i * ch + c));
  return b;
}

test('readWavChannels: empty and header-only files are reported, stereo is split', () => {
  assert.deepEqual(FS.readWavChannels(Buffer.alloc(0)), { empty: '0 bytes' });
  assert.deepEqual(FS.readWavChannels(wav(2, 0, () => 0)), { empty: 'header only' });
  const r = FS.readWavChannels(wav(2, 3, (i, c) => (c === 0 ? 1000 * (i + 1) : -16384)));
  assert.equal(r.sr, SR);
  assert.equal(r.ch.length, 2);
  assert.deepEqual(Array.from(r.ch[0]).map(v => Math.round(v * 32768)), [1000, 2000, 3000]);
  assert.deepEqual(Array.from(r.ch[1]), [-0.5, -0.5, -0.5]);
});

test('parseLog: events per folder, firmware wbf, errors and fan action', () => {
  const log = [
    '2023/09/29 13:30:20: SHT20: 10 consecutive failures in a row',
    '2023/09/30 02:52:17: Creating folder 003',
    "2023/09/30 02:52:17: harmcherry  5 msec, trustworthyharms 5, wbf  946.4, error '(null)'",
    '2023/09/30 02:52:18: classifier1     took  0 msec, class 1',
    '2023/09/30 02:52:18: classifier2_LR  took  1 msec, class 0',
    '2023/09/30 02:52:18: classifier2_MLP took  9 msec, class 1',
    '2023/09/30 02:52:18: fancarts: doing nothing (bad signal)',
    "2023/09/30 04:12:11: harmcherry  6 msec, trustworthyharms 0, wbf    0.0, error 'Too few harmonics'",
    '2023/09/30 04:12:11: fancarts: activating 2',
  ].join('\n');
  const p = FS.parseLog(log);
  assert.equal(p.sht20Failures, 1);
  assert.equal(p.folders['003'].length, 2);
  const [a, b] = p.folders['003'];
  assert.equal(a.wbf, 946.4); assert.equal(a.harms, 5); assert.equal(a.err, null);
  assert.equal(a.c1, 1); assert.equal(a.lr, 0); assert.equal(a.mlp, 1); assert.equal(a.fan, 'none');
  assert.equal(b.wbf, 0); assert.equal(b.err, 'Too few harmonics'); assert.equal(b.fan, 2);
});

test('relation, AUC and cross-validated threshold', () => {
  assert.equal(FS.relation(1000, 990), 'agree');
  assert.equal(FS.relation(1000, 960), 'close');
  assert.equal(FS.relation(1004, 502), 'ours≈2×fw');
  assert.equal(FS.relation(1000, 0), 'missing');
  assert.equal(FS.auc([3, 4, 5], [1, 2]), 1);
  assert.equal(FS.auc([1, 2], [3, 4]), 0);
  assert.equal(FS.auc([1, 2], [1, 2]), 0.5);
  const f = [600, 610, 620, 630, 900, 950, 1000, 1010], male = f.map(v => v > 700);
  const r = FS.cvThreshold(f, male);
  assert.equal(r.acc, 1);
  assert.ok(r.thrMedian > 630 && r.thrMedian < 900);
  const [lo, hi] = FS.wilson(8, 8);
  assert.ok(lo > 0.6 && hi === 1);
});
