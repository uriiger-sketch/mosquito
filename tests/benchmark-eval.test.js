'use strict';
// tools/real/benchmark-eval.js and the grouping in tools/real/benchmark.js, on
// SYNTHETIC items (no real data): grouped splits never leak a group; metrics
// and chance baselines are what they should be by hand.
const test = require('node:test');
const assert = require('node:assert/strict');
const { rng } = require('../tools/lib/dsp');
const E = require('../tools/real/benchmark-eval');
const { buckets, claimRule } = require('../tools/real/benchmark');

// Synthetic corpus: `nRec` recordings at `nSite` sites; each recording holds one
// class (as a single-insect cup recording does) and 1–12 clips.
function corpus(seed, nRec = 40, nSite = 5, classes = ['A', 'B', 'C']) {
  const R = rng(seed), items = [];
  const centre = { A: 400, B: 600, C: 900 };
  for (let r = 0; r < nRec; r++) {
    const c = classes[R.int(0, classes.length - 1)], site = `site${R.int(0, nSite - 1)}`, n = R.int(1, 12);
    for (let i = 0; i < n; i++) items.push({ id: `${r}:${i}`, recording: `rec${r}`, site, label: c, f0: centre[c] * Math.exp(0.05 * R.g()) });
  }
  return items;
}

test('leave-one-group-out folds never put one group on both sides', () => {
  for (const seed of [1, 2, 3, 4, 5]) {
    const items = corpus(seed);
    for (const key of [(it) => it.recording, (it) => it.site]) {
      const folds = E.groupFolds(items, key);
      assert.equal(folds.length, new Set(items.map(key)).size, 'one fold per group');
      assert.ok(E.foldsRespectGroups(items, key, folds));
      const tested = folds.flatMap(f => f.test).sort((a, b) => a - b);
      assert.deepEqual(tested, items.map((_, i) => i), 'every item is tested exactly once');
      for (const f of folds) {
        const tg = new Set(f.test.map(i => key(items[i])));
        assert.equal(tg.size, 1, 'a test fold is exactly one group');
        assert.equal(f.train.length + f.test.length, items.length);
        for (const i of f.train) assert.ok(!tg.has(key(items[i])), 'training item from the held-out group');
      }
    }
  }
});

test('foldsRespectGroups detects a within-recording (time) split', () => {
  const items = corpus(7);
  // A per-item split (what a within-recording / time split amounts to) leaks.
  const leaky = items.map((_, i) => ({ test: [i], train: items.map((__, j) => j).filter(j => j !== i) }));
  assert.equal(E.foldsRespectGroups(items, it => it.recording, leaky), false);
});

test('the fitted comparator is trained only on other groups', () => {
  const items = corpus(11);
  const seenTraining = [];
  class Spy extends E.GaussianF0 { fit(f0s, labels) { seenTraining.push(f0s.slice()); return super.fit(f0s, labels); } }
  const r = E.logoFitted(items, it => it.label, it => it.recording, () => new Spy());
  r.folds.forEach((f, k) => {
    const trainF0 = new Set(seenTraining[k]);
    for (const i of f.test) assert.ok(!trainF0.has(items[i].f0), 'a held-out clip reached the training set');
  });
  // Well-separated classes: almost everything right when every class is seen.
  const s = E.scoreLabels(items.map(it => it.label), r.pred);
  assert.ok(s.acc > 0.95, `accuracy ${s.acc}`);
});

test('a class absent from the training groups is counted, not silently dropped', () => {
  const items = [
    { recording: 'r1', label: 'A', f0: 400 }, { recording: 'r1', label: 'A', f0: 410 },
    { recording: 'r2', label: 'B', f0: 600 }, { recording: 'r3', label: 'B', f0: 620 },
  ];
  const r = E.logoFitted(items, it => it.label, it => it.recording);
  assert.deepEqual(r.seen, [false, false, true, true]);
  assert.deepEqual(r.pred.slice(0, 2), ['B', 'B'], 'class A cannot be predicted when its only recording is held out');
});

test('accuracy, balanced accuracy and confusion by hand', () => {
  const truth = ['A', 'A', 'A', 'A', 'B', 'B', 'C', 'C', 'C', 'C'];
  const pred = ['A', 'A', 'A', 'B', 'B', 'A', 'C', 'C', 'X', 'X'];
  const s = E.scoreLabels(truth, pred);
  assert.equal(s.n, 10); assert.equal(s.k, 3); assert.equal(s.correct, 6);
  assert.equal(s.acc, 0.6);
  assert.ok(Math.abs(s.bacc - (0.75 + 0.5 + 0.5) / 3) < 1e-12);
  assert.deepEqual(s.confusion.A, { A: 3, B: 1, C: 0, X: 0 });
  assert.deepEqual(s.confusion.C, { A: 0, B: 0, C: 2, X: 2 }, 'a predicted label outside the true classes is a column, and wrong');
});

test('chance baselines: uniform, prior-matched and majority', () => {
  const train = ['A', 'A', 'A', 'B'];            // p_train = .75 / .25
  const testL = ['A', 'B', 'B', 'C'];            // p_test  = .25 / .5 / .25
  const c = E.chance(train, testL);
  assert.equal(c.k, 3);
  assert.ok(Math.abs(c.uniform - 1 / 3) < 1e-12);
  assert.ok(Math.abs(c.prior - (0.25 * 0.75 + 0.5 * 0.25 + 0.25 * 0)) < 1e-12);
  assert.ok(Math.abs(c.priorBalanced - (0.75 + 0.25 + 0) / 3) < 1e-12);
  assert.equal(c.majority, 'A'); assert.equal(c.majorityAcc, 0.25);
  // In-sample (oracle) prior-matched chance is Σ p², majority is max p.
  const ins = E.chance(testL, testL);
  assert.ok(Math.abs(ins.prior - (0.0625 + 0.25 + 0.0625)) < 1e-12);
  assert.equal(ins.majorityAcc, 0.5);
  // Simulated random guessing matches the analytic values.
  const R = rng(3); let hitU = 0, hitP = 0; const T = 200000;
  for (let t = 0; t < T; t++) {
    const y = testL[Math.floor(R.u() * 4)];
    if (['A', 'B', 'C'][Math.floor(R.u() * 3)] === y) hitU++;
    if (train[Math.floor(R.u() * 4)] === y) hitP++;
  }
  assert.ok(Math.abs(hitU / T - c.uniform) < 0.005 && Math.abs(hitP / T - c.prior) < 0.005);
});

test('leave-one-group-out chance uses each fold\'s own training groups', () => {
  const items = [
    { recording: 'r1', label: 'A' }, { recording: 'r1', label: 'A' },
    { recording: 'r2', label: 'B' }, { recording: 'r3', label: 'B' }, { recording: 'r4', label: 'A' },
  ];
  const folds = E.groupFolds(items, it => it.recording);
  const c = E.logoChance(items, it => it.label, folds);
  // r1 held out: train A,B,B → majority B (wrong for 2 items); prior p(A)=1/3.
  // r2 held out: train A,A,B,A → majority A (wrong); prior p(B)=1/4. r3 same as r2.
  // r4 held out: train A,A,B,B → tie, first in sort order 'A' (right); prior 1/2.
  assert.ok(Math.abs(c.majority - (0 + 0 + 0 + 0 + 1) / 5) < 1e-12);
  assert.ok(Math.abs(c.prior - (2 / 3 + 1 / 4 + 1 / 4 + 1 / 2) / 5) < 1e-12);
  assert.equal(c.uniform, 0.5);
});

test('cluster bootstrap resamples whole groups', () => {
  // Two groups: one always right (10 clips), one always wrong (30 clips).
  const items = [...Array(10).fill(0).map(() => ({ g: 'good', ok: 1 })), ...Array(30).fill(0).map(() => ({ g: 'bad', ok: 0 }))];
  const values = new Set();
  const ci = E.clusterBootstrap(items, it => it.g, (idx) => { const v = idx.reduce((a, i) => a + items[i].ok, 0) / idx.length; values.add(v.toFixed(6)); return v; }, { B: 500 });
  // Only three outcomes exist when groups move as wholes: both good (1), both bad (0), one of each (10/40).
  assert.deepEqual([...values].sort(), ['0.000000', '0.250000', '1.000000']);
  assert.equal(ci.lo, 0); assert.equal(ci.hi, 1); assert.equal(ci.groups, 2);
  assert.equal(E.clusterBootstrap(items.slice(0, 10), it => it.g, () => 1), null, 'one group: no CI');
});

test('robust log statistics', () => {
  const R = rng(5), f = Array.from({ length: 20000 }, () => 600 * Math.exp(0.05 * R.g()));
  const s = E.robustLogStats(f);
  assert.equal(s.n, 20000);
  assert.ok(Math.abs(s.median / 600 - 1) < 0.003);
  assert.ok(Math.abs(s.lnRobustSD - 0.05) < 0.002 && Math.abs(s.lnIqrSD - 0.05) < 0.002 && Math.abs(s.lnSD - 0.05) < 0.002);
  assert.ok(s.q25 < s.median && s.median < s.q75);
  // One wild octave error moves the robust SD far less than the plain SD.
  const g = f.slice(0, 200).concat(Array(10).fill(1200));
  const t = E.robustLogStats(g);
  assert.ok(t.lnRobustSD < 0.07 && t.lnSD > 0.12);
  assert.deepEqual(E.robustLogStats([NaN, -1]), { n: 0 });
});

test('f0 work is partitioned by recording', () => {
  const items = corpus(9, 30);
  for (const jobs of [1, 2, 3]) {
    const b = buckets(items, jobs);
    assert.deepEqual(b.flat().sort((p, q) => p - q), items.map((_, i) => i));
    const owner = new Map();
    b.forEach((idx, j) => idx.forEach(i => { const r = items[i].recording; assert.ok(!owner.has(r) || owner.get(r) === j); owner.set(r, j); }));
  }
});

test('the benchmark states a null claims threshold as "no threshold", not "≥ never"', () => {
  assert.equal(claimRule(0.6), 'species posterior ≥ 0.6');
  assert.equal(claimRule(null), 'no threshold, species claims disabled');
  assert.equal(claimRule(undefined), 'no threshold, species claims disabled');
});
