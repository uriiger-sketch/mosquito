'use strict';
// tools/real/mv-benchmark.js (Part F): every outer and inner fold comes from
// splits.js and never puts a group on both sides; the comparator is Part C's
// GaussianF0 on exactly those folds. SYNTHETIC rows only.
const test = require('node:test');
const assert = require('node:assert/strict');
const { rng } = require('../tools/lib/dsp');
const E = require('../tools/real/benchmark-eval');
const B = require('../tools/real/mv-benchmark');

function rows(seed, n = 400) {
  const R = rng(seed), sp = ['a', 'b', 'c', 'd'], out = [];
  for (let i = 0; i < n; i++) {
    const rec = `rec${R.int(0, 59)}`, site = `site${Number(rec.slice(3)) % 9}`;
    const s = sp[Number(rec.slice(3)) % 4];
    out.push({ id: `c${i}`, recording: rec, site, device: `dev${Number(rec.slice(3)) % 7}`, species: s, f0: 400 * (1 + 0.2 * sp.indexOf(s)) * Math.exp(0.05 * R.g()) });
  }
  return out;
}

test('leave-one-group-out outer folds with grouped inner folds over the training rows only', () => {
  for (const seed of [1, 2, 3]) {
    const r = rows(seed), idx = r.map((_, i) => i).filter(i => i % 5 !== 0);
    for (const key of [q => q.site, q => q.device, q => q.recording]) {
      const s = B.logoScheme(r, idx, key);
      const K = s.names.length;
      assert.equal(K, new Set(idx.map(i => key(r[i]))).size);
      assert.deepEqual(s.names, [...s.names].sort(), 'held out in sorted order');
      for (let k = 0; k < K; k++) {
        const test = idx.filter((_, j) => s.outer[j] === k), train = idx.filter((_, j) => s.outer[j] !== k);
        assert.equal(new Set(test.map(i => key(r[i]))).size, 1, 'one group per outer fold');
        const tg = key(r[test[0]]);
        assert.ok(train.every(i => key(r[i]) !== tg), 'held-out group in training');
        const inner = s.inner[k];
        idx.forEach((_, j) => assert.equal(inner[j] === -1, s.outer[j] === k, 'inner fold for exactly the training rows'));
        const nIn = Math.max(...inner) + 1;
        assert.ok(nIn >= 1 && nIn <= B.K_INNER);
        const byGroup = new Map();
        idx.forEach((i, j) => { if (inner[j] < 0) return; const g = key(r[i]); if (!byGroup.has(g)) byGroup.set(g, new Set()); byGroup.get(g).add(inner[j]); });
        for (const [g, f] of byGroup) assert.equal(f.size, 1, `group ${g} straddles inner folds`);
      }
    }
  }
});

test('recording-hashed folds never split a recording; inner folds are the other folds', () => {
  const r = rows(4), idx = r.map((_, i) => i);
  const s = B.hashScheme(r, idx, q => q.recording);
  const fold = new Map();
  idx.forEach((i, j) => { const g = r[i].recording; if (fold.has(g)) assert.equal(fold.get(g), s.outer[j]); else fold.set(g, s.outer[j]); });
  for (let k = 0; k < 5; k++) idx.forEach((_, j) => {
    const v = s.inner[k][j];
    if (s.outer[j] === k) assert.equal(v, -1); else assert.equal(v, s.outer[j] < k ? s.outer[j] : s.outer[j] - 1);
  });
});

test('the comparator is Part C GaussianF0, fitted per outer fold, identical to logoFitted', () => {
  const r = rows(5), idx = r.map((_, i) => i).filter(i => i % 3 !== 0);
  const s = B.logoScheme(r, idx, q => q.site);
  const c = B.comparator(r, idx, s, q => q.species);
  const its = idx.map(i => r[i]);
  const ref = E.logoFitted(its, q => q.species, q => q.site);
  assert.deepEqual(c.pred, ref.pred);
  for (const ll of c.ll) assert.ok(ll && Object.keys(ll).length >= 2);
});
