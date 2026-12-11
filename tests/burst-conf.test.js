'use strict';
// tools/real/burst-conf.js: the candidate confidence for burst detections that
// was fitted on real recordings and NOT adopted (docs/REAL_DATA.md, "Sixth
// round"). These pin the fit and the scoring it was judged with; no audio.
const test = require('node:test');
const assert = require('node:assert/strict');
const C = require('../tools/real/burst-conf');
const B = require('../tools/real/burst-choose');
const H = require('./helpers');

test('the candidate is monotone in every piece of evidence; without weights it is the engine\'s rule', () => {
  const w = [-2, 0.9, 1.7, 0.9, 3.7], c = (e) => C.MC.burstConfidence(e, w), base = { p: 0.7, n: 2, r: 4, t: 0.85 };
  assert.ok(c({ ...base, p: 0.8 }) > c(base));
  assert.ok(c({ ...base, n: 3, r: 5 }) > c(base));
  assert.ok(c({ ...base, r: 9 }) > c(base));
  assert.ok(c({ ...base, t: 1 }) > c(base));
  assert.ok(c({ p: 0.999, n: 50, r: 500, t: 1.7 }) <= 0.99 && c({ p: 0, n: 1, r: 0, t: 0.1 }) >= 0.01);
  for (const p of [0.005, 0.5, 0.72, 0.8, 1]) assert.equal(C.MC.burstConfidence({ p, n: 2, r: 2, t: 1 }, null), Math.max(0.01, Math.min(0.9, 0.9 * p)));
  assert.equal(B.engineConf({ p: 0.8 }), 0.9 * 0.8);
});

test('fitLogistic: recovers a logistic relation; a weight that would be negative is fixed at 0', () => {
  const R = H.rng(3), X = [], y = [];
  for (let i = 0; i < 4000; i++) {
    const a = R.g(), b = R.g(), c = R.g();
    X.push([a, b, c]);
    y.push(R.u() < 1 / (1 + Math.exp(-(0.5 + 1.5 * a - 1.0 * b))) ? 1 : 0);     // b lowers the odds, c says nothing
  }
  const w = C.fitLogistic(X, y, 0.001);
  assert.ok(Math.abs(w[1] - 1.3) < 0.25, `weight of a: ${w[1]}`);              // a's weight absorbs none of b's (independent)
  assert.equal(w[2], 0, 'more "evidence" may never lower the confidence');
  assert.ok(w[3] >= 0 && w[3] < 0.15);
  assert.ok(w.slice(1).every(v => v >= 0));
});

test('reliability: positives over known per bin, unknown apart, Brier with and without them', () => {
  const r = C.reliability([{ c: 0.9, y: 1 }, { c: 0.9, y: 0 }, { c: 0.75, y: null }, { c: 0.2, y: 0 }, { c: 0.7, y: 1 }]);
  assert.deepEqual(r.bins.map(b => [b.pos, b.neg, b.unk]), [[0, 1, 0], [0, 0, 0], [0, 0, 0], [1, 0, 1], [1, 1, 0]]);
  assert.deepEqual([r.n, r.known], [5, 4]);
  assert.equal(r.brier, +((0.01 + 0.81 + 0.04 + 0.09) / 4).toFixed(4));
  assert.equal(r.brierStrict, +((0.01 + 0.81 + 0.5625 + 0.04 + 0.09) / 5).toFixed(4));
});
