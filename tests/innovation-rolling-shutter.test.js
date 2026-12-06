'use strict';
// Rolling-shutter optical wingbeat simulator / estimator
// (tools/innovation/rolling-shutter.js; docs/INNOVATION.md §C).
const test = require('node:test');
const assert = require('node:assert');
const RS = require('../tools/innovation/rolling-shutter');
const { rng } = require('../tools/lib/dsp');

test('photometry: electrons per pixel follow E = πLτ/(4N²) at 4.09e15 photons/s/m²/lux', () => {
  const p = Object.assign({}, RS.DEFAULTS, { luminance: 1000, fNumber: 2, tLens: 1, pixel: 1e-6, qe: 0.5 });
  const lux = Math.PI * 1000 / 16;                                  // 196.35 lux on the sensor
  assert.ok(Math.abs(RS.electronsPerSecond(p) / (lux * 4.09e15 * 1e-12 * 0.5) - 1) < 1e-12);
});

test('spatial cut-off of a Gaussian shadow is where its spectrum is 30 dB down', () => {
  const W = 1024, H = 64, sigma = 50, D = new Float32Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) D[r * W + c] = 0.3 * Math.exp(-0.5 * ((c - W / 2) / sigma) ** 2);
  const nu = RS.spatialCutoff(D, W, H, 1e-6, 30);
  const expect = Math.sqrt(30 * Math.LN10 / 10) / (2 * Math.PI * sigma);   // exp(−4π²σ²ν²) = 10^−3
  assert.ok(Math.abs(nu / expect - 1) < 0.1, `${nu} vs ${expect}`);
});

test('line-time calibration from mains-flicker banding', () => {
  for (const tLine of [12e-6, 20e-6]) {
    const p = Object.assign({}, RS.DEFAULTS, { tLine, flicker: 0.05, cols: 64 });
    const R = rng(9), frames = Array.from({ length: 4 }, () => RS.simulateFrame(p, R, { noInsect: true, colWindow: 64 }));
    const c = RS.calibrateLineTime(frames, 100);
    assert.ok(Math.abs(c.tLine / tLine - 1) < 0.01, `${c.tLine} vs ${tLine}`);
  }
});

test('recovers the wingbeat of an insect a few millimetres from the lens', () => {
  for (const [f0, speed] of [[450, 0], [750, 0]]) {      // hovering (a moving insect: see the CLI sweep)
    const p = Object.assign({}, RS.DEFAULTS, { f0, z: 0.004, focus: 1e9, speed });
    const r = RS.trial(p, 4, 7);
    assert.ok(r.pOk >= 0.75 && r.medErr < 0.01, `f0 ${f0}: ${JSON.stringify({ pOk: r.pOk, pFound: r.pFound, medErr: r.medErr })}`);
  }
});

test('a sharp, distant insect does not give a reliable wingbeat', () => {
  // 3 cm, focused at 15 cm: the shadow is ~100 px, about one stripe period
  const p = Object.assign({}, RS.DEFAULTS, { f0: 600, z: 0.03, focus: 0.15 });
  const r = RS.trial(p, 3, 8);
  assert.ok(r.pOk <= 1 / 3, JSON.stringify(r));
});

test('harmonic fit: explained energy peaks at the true frequency and its subharmonic ties', () => {
  const n = 600, nu = 0.012, y = new Float64Array(n), wt = new Float64Array(n).fill(1);
  for (let i = 0; i < n; i++) y[i] = 0.05 * Math.cos(2 * Math.PI * nu * i) + 0.03 * Math.cos(4 * Math.PI * nu * i + 1);
  const e = (v, H = 3) => RS.harmonicEnergy(y, wt, v, H).energy;
  assert.ok(e(nu) > 5 * e(nu * 1.1) && e(nu) > 5 * e(nu * 0.9));
  // f/2 with 3 harmonics contains f (and nothing at f/2): the octave guard's job
  assert.ok(e(nu / 2, [1, 2, 3]) < e(nu));
});
