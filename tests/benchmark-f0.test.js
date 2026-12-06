'use strict';
// tools/real/benchmark-f0.js: clip-level wingbeat f0 from confidently tonal
// frames, on SYNTHETIC recordings with known f0 — no real data here.
const test = require('node:test');
const assert = require('node:assert/strict');
const { rng } = require('../tools/lib/dsp');
const B = require('../tools/real/benchmark-f0');

// A flying mosquito: harmonic series with decaying amplitudes, slow pitch
// wander (±wander, ≈ 1.3 Hz) and amplitude modulation, in white noise.
function mosquito(f0, seconds, sr, { wander = 0.015, noise = 0.01, seed = 1, amps = [1, 0.6, 0.4, 0.25, 0.15, 0.1] } = {}) {
  const R = rng(seed), n = Math.round(seconds * sr), x = new Float32Array(n), ph = amps.map(() => 2 * Math.PI * R.u());
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr, f = f0 * (1 + wander * Math.sin(2 * Math.PI * 1.3 * t));
    phase += 2 * Math.PI * f / sr;
    let s = 0;
    for (let h = 1; h <= amps.length; h++) if (h * f < 0.45 * sr) s += amps[h - 1] * Math.sin(h * phase + ph[h - 1]);
    x[i] = 0.05 * (1 + 0.3 * Math.sin(2 * Math.PI * 3.1 * t)) * s + noise * R.g();
  }
  return x;
}
const near = (r, f0, tol, msg) => {
  assert.ok(r.f0, `${msg}: no f0 (${r.reason})`);
  assert.ok(Math.abs(r.f0 / f0 - 1) <= tol, `${msg}: ${r.f0.toFixed(2)} Hz for ${f0} Hz`);
};

test('recovers f0 at the phone (8 kHz) and app (44.1 kHz) rates across both sexes\' range', () => {
  for (const sr of [8000, 44100]) {
    for (const [i, f0] of [292, 347, 452.9, 617, 731.2, 980.5].entries()) {
      // The clip median over a ±1.5 % wander is within 1 % of the centre.
      near(B.clipF0(mosquito(f0, 0.9, sr, { seed: 10 + i }), sr), f0, 0.01, `${sr} Hz, ${f0} Hz`);
    }
  }
});

test('a weak or missing fundamental does not cause an octave error', () => {
  const sr = 8000;
  near(B.clipF0(mosquito(600, 0.9, sr, { amps: [0.25, 1, 0.6, 0.3, 0.2] }), sr), 600, 0.01, 'weak H1');
  // H1 absent: the screen requires the fundamental bin, so no confident f0 is
  // reported rather than a wrong one at 2·f0.
  const r = B.clipF0(mosquito(500, 0.9, sr, { amps: [0, 1, 0.7, 0.5, 0.3] }), sr);
  assert.ok(r.f0 === null || Math.abs(r.f0 / 500 - 1) < 0.01, `missing H1 gave ${r.f0}`);
});

test('noise, a lone sinusoid and a steady machine tone give no f0', () => {
  const sr = 8000, R = rng(4), n = sr * 2;
  const noise = Float32Array.from({ length: n }, () => 0.05 * R.g());
  assert.equal(B.clipF0(noise, sr).f0, null, 'white noise');
  const sine = Float32Array.from({ length: n }, (_, i) => 0.1 * Math.sin(2 * Math.PI * 500 * i / sr) + 0.005 * R.g());
  assert.equal(B.clipF0(sine, sr).f0, null, 'a single line has no harmonic confirmation');
  const steady = mosquito(550, 3, sr, { wander: 0, seed: 9 });
  const r = B.clipF0(steady, sr);
  assert.equal(r.f0, null); assert.equal(r.reason, 'stationary line');
  // …while the same tone with flight-like wander is accepted.
  near(B.clipF0(mosquito(550, 3, sr, { seed: 9 }), sr), 550, 0.01, 'wandering tone');
});

test('stationary lines of the source recording are excluded (CDC 284.5 Hz case)', () => {
  const sr = 8000, R = rng(2), seconds = 60, n = sr * seconds;
  // A loud room line at 284.5 Hz with harmonics throughout, a mosquito at
  // 690 Hz for 1 s in the middle.
  const rec = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    rec[i] = 0.06 * Math.sin(2 * Math.PI * 284.5 * t) + 0.04 * Math.sin(2 * Math.PI * 569 * t + 1) + 0.025 * Math.sin(2 * Math.PI * 853.5 * t + 2) + 0.005 * R.g();
  }
  const m = mosquito(690, 1, sr, { seed: 5, noise: 0 }), a = 30 * sr;
  for (let i = 0; i < m.length; i++) rec[a + i] += 0.6 * m[i];
  const mask = B.stationaryLines(rec, sr), g = B.geometry(sr);
  assert.ok(mask[Math.round(284.5 / g.binHz)] && mask[Math.round(569 / g.binHz)], 'line and its harmonic are masked');
  assert.ok(!mask[Math.round(690 / g.binHz)], 'the brief mosquito is not a stationary line');
  const seg = rec.subarray(a, a + sr);
  near(B.clipF0(seg, sr, { lineMask: mask }), 690, 0.01, 'mosquito under a masked line');
  // The line alone (no mosquito) yields nothing once masked.
  assert.equal(B.clipF0(rec.subarray(5 * sr, 6 * sr), sr, { lineMask: mask }).f0, null);
});

test('short clips: one confident frame suffices below three frames; tiny clips are skipped', () => {
  const sr = 8000;
  near(B.clipF0(mosquito(640, 0.15, sr, { seed: 3 }), sr), 640, 0.01, '0.15 s clip');
  assert.equal(B.clipF0(mosquito(640, 0.03, sr), sr).reason, 'too short');
});
