'use strict';
/*
 * Grouped evaluation for the identifier benchmark (tools/real/benchmark.js).
 * Pure functions, no I/O; tested on synthetic data in tests/benchmark-eval.test.js.
 *
 *   groupFolds(items, key)          leave-one-group-out folds; a group's items are
 *                                   never split between train and test
 *   scoreLabels(truth, pred)        accuracy, balanced accuracy (macro recall over
 *                                   the true classes), confusion matrix
 *   chance(trainLabels, testLabels) uniform (1/K over the classes present in the
 *                                   test set), prior-matched random guess
 *                                   Σ p_train(c)·p_test(c), majority-of-train
 *   clusterBootstrap(...)           CI that resamples whole groups
 *   GaussianF0                      the "fitted f0-only" comparator: one log-normal
 *                                   per class, fitted on training groups only
 */
const { rng } = require('../lib/dsp');
const S = require('./splits');

// ── basic statistics ─────────────────────────────────────────────────────
function quantile(v, q) {
  const s = Float64Array.from(v).sort(); if (!s.length) return NaN;
  const p = (s.length - 1) * q, i = Math.floor(p), t = p - i;
  return i + 1 < s.length ? s[i] + t * (s[i + 1] - s[i]) : s[i];
}
function counts(labels) { const m = new Map(); for (const l of labels) m.set(l, (m.get(l) || 0) + 1); return m; }
function proportions(labels) { const c = counts(labels), n = labels.length, out = new Map(); for (const [k, v] of c) out.set(k, v / n); return out; }

// Robust summary of a sample of f0 values (Hz): n, median, IQR, robust SD of ln f0
// (1.4826 × MAD of ln f0; also IQR/1.349 of ln f0), mean and SD of ln f0.
function robustLogStats(f0s) {
  const v = f0s.filter(x => Number.isFinite(x) && x > 0);
  if (!v.length) return { n: 0 };
  const l = v.map(Math.log), ml = quantile(l, 0.5);
  const mad = quantile(l.map(x => Math.abs(x - ml)), 0.5);
  const mean = l.reduce((a, b) => a + b, 0) / l.length;
  const sd = l.length > 1 ? Math.sqrt(l.reduce((a, b) => a + (b - mean) ** 2, 0) / (l.length - 1)) : NaN;
  return {
    n: v.length, median: quantile(v, 0.5), q25: quantile(v, 0.25), q75: quantile(v, 0.75),
    q05: quantile(v, 0.05), q95: quantile(v, 0.95),
    lnMedian: ml, lnRobustSD: 1.4826 * mad, lnIqrSD: (quantile(l, 0.75) - quantile(l, 0.25)) / 1.349,
    lnMean: mean, lnSD: sd,
  };
}

// ── grouping ─────────────────────────────────────────────────────────────
// keyFn(item) → group id. Returns [{ group, test: [idx], train: [idx] }], one
// fold per group, groups in first-seen order.
// The folds are splits.js's cvFolds (the repository's one definition of a
// leave-one-group-out fold) over the item's group key, whatever the key is
// (recording, site, device or domain); groups are held out in sorted order.
function groupFolds(items, keyFn) {
  const rows = items.map(it => ({ kind: 'real', rec: String(keyFn(it)) }));
  const cv = S.cvFolds(rows, 'recording');
  const test = cv.names.map(() => []);
  rows.forEach((r, i) => test[cv.of(r)].push(i));
  return cv.names.map((g, k) => {
    const ts = new Set(test[k]);
    return { group: g, test: test[k], train: items.map((_, i) => i).filter(i => !ts.has(i)) };
  });
}

// True iff no group has items on both sides of any fold (used by the tests and
// asserted at run time).
function foldsRespectGroups(items, keyFn, folds) {
  for (const f of folds) {
    const tg = new Set(f.test.map(i => keyFn(items[i])));
    for (const i of f.train) if (tg.has(keyFn(items[i]))) return false;
  }
  return true;
}

// ── metrics ──────────────────────────────────────────────────────────────
// truth/pred: arrays of labels (pred may contain labels absent from truth).
function scoreLabels(truth, pred) {
  if (truth.length !== pred.length) throw new Error('length mismatch');
  const classes = [...new Set(truth)].sort();
  const predClasses = [...new Set([...classes, ...pred])].sort();
  const cm = {}; for (const c of classes) { cm[c] = {}; for (const p of predClasses) cm[c][p] = 0; }
  let ok = 0;
  truth.forEach((t, i) => { cm[t][pred[i]]++; if (t === pred[i]) ok++; });
  const recall = {};
  for (const c of classes) { const n = Object.values(cm[c]).reduce((a, b) => a + b, 0); recall[c] = n ? cm[c][c] / n : NaN; }
  const rv = classes.map(c => recall[c]).filter(Number.isFinite);
  return {
    n: truth.length, k: classes.length, correct: ok, acc: truth.length ? ok / truth.length : NaN,
    bacc: rv.length ? rv.reduce((a, b) => a + b, 0) / rv.length : NaN,
    recall, classes, predClasses, confusion: cm,
  };
}

// Chance baselines for a test set given the labels a baseline may learn from
// (trainLabels; pass the test labels themselves for the in-sample variant).
//   uniform:  guess uniformly among the K classes present in the test set →
//             expected accuracy = expected balanced accuracy = 1/K
//   prior:    guess at random with the training class frequencies →
//             expected accuracy Σ_c p_train(c) p_test(c); expected balanced
//             accuracy = mean over test classes of p_train(c)
//   majority: always the most frequent training class (ties: first in sort order) →
//             accuracy p_test(majority); balanced accuracy 1/K if that class is
//             present in the test set, else 0
function chance(trainLabels, testLabels) {
  const classes = [...new Set(testLabels)].sort(), K = classes.length;
  const pTr = proportions(trainLabels), pTe = proportions(testLabels);
  let prior = 0; for (const [c, p] of pTe) prior += p * (pTr.get(c) || 0);
  const priorB = K ? classes.reduce((a, c) => a + (pTr.get(c) || 0), 0) / K : NaN;
  const cTr = counts(trainLabels);
  const maj = [...cTr.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))[0];
  const majority = maj ? maj[0] : null;
  return {
    k: K, uniform: K ? 1 / K : NaN, prior, priorBalanced: priorB,
    majority, majorityAcc: majority !== null ? (pTe.get(majority) || 0) : NaN,
    majorityBalanced: majority !== null && pTe.has(majority) ? 1 / K : 0,
  };
}

// Cluster bootstrap: resample groups with replacement; stat(indices) → number.
// Returns { lo, hi, B, groups } (percentile 95 % CI) or null with < 2 groups.
function clusterBootstrap(items, keyFn, stat, { B = 2000, seed = 20261206 } = {}) {
  const by = new Map();
  items.forEach((it, i) => { const g = keyFn(it); if (!by.has(g)) by.set(g, []); by.get(g).push(i); });
  const groups = [...by.values()];
  if (groups.length < 2) return null;
  const R = rng(seed), out = [];
  for (let b = 0; b < B; b++) {
    const idx = [];
    for (let j = 0; j < groups.length; j++) idx.push(...groups[Math.floor(R.u() * groups.length)]);
    const v = stat(idx);
    if (Number.isFinite(v)) out.push(v);
  }
  return { lo: quantile(out, 0.025), hi: quantile(out, 0.975), B: out.length, groups: groups.length };
}

// ── the fitted f0-only comparator ───────────────────────────────────────
// One log-normal per class (mean and SD of ln f0 over the training items, SD
// floored at minSD), equal class priors (so it targets balanced accuracy) or
// the training frequencies. Predicts the class with the highest likelihood.
class GaussianF0 {
  constructor({ priors = 'equal', minSD = 0.02 } = {}) { this.priors = priors; this.minSD = minSD; this.cls = []; }
  fit(f0s, labels) {
    const by = new Map();
    f0s.forEach((f, i) => { if (!(f > 0)) return; if (!by.has(labels[i])) by.set(labels[i], []); by.get(labels[i]).push(Math.log(f)); });
    const n = [...by.values()].reduce((a, v) => a + v.length, 0);
    this.cls = [...by.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([c, l]) => {
      const m = l.reduce((a, b) => a + b, 0) / l.length;
      const sd = l.length > 1 ? Math.sqrt(l.reduce((a, b) => a + (b - m) ** 2, 0) / (l.length - 1)) : this.minSD;
      return { c, m, sd: Math.max(this.minSD, sd), lp: this.priors === 'equal' ? 0 : Math.log(l.length / n) };
    });
    return this;
  }
  logLik(f0) {
    const x = Math.log(f0);
    return this.cls.map(k => ({ c: k.c, ll: k.lp - Math.log(k.sd) - 0.5 * ((x - k.m) / k.sd) ** 2 }));
  }
  predict(f0) {
    let best = null;
    for (const r of this.logLik(f0)) if (!best || r.ll > best.ll) best = r;
    return best ? best.c : null;
  }
}

// Leave-one-group-out evaluation of a fitted f0 classifier. Test items whose
// class never occurs in the training groups cannot be predicted correctly by
// any fitted model; they are kept (and counted wrong) in `all`, and excluded in
// `seen`. Returns per-item predictions and both scores.
function logoFitted(items, labelFn, keyFn, makeModel = () => new GaussianF0()) {
  const folds = groupFolds(items, keyFn);
  if (!foldsRespectGroups(items, keyFn, folds)) throw new Error('fold leaks a group');
  const pred = new Array(items.length).fill(null), seen = new Array(items.length).fill(false);
  for (const f of folds) {
    const trL = f.train.map(i => labelFn(items[i]));
    if (!trL.length) continue;
    const m = makeModel().fit(f.train.map(i => items[i].f0), trL);
    const trSet = new Set(trL);
    for (const i of f.test) { pred[i] = m.predict(items[i].f0); seen[i] = trSet.has(labelFn(items[i])); }
  }
  return { folds, pred, seen };
}

// Fold-wise chance baselines pooled over a LOGO run: for each test item, the
// expected accuracy of the baseline trained on its fold's training groups.
function logoChance(items, labelFn, folds) {
  let prior = 0, majority = 0, n = 0;
  const K = new Set(items.map(labelFn)).size;
  for (const f of folds) {
    const trL = f.train.map(i => labelFn(items[i])), teL = f.test.map(i => labelFn(items[i]));
    if (!trL.length || !teL.length) continue;
    const c = chance(trL, teL);
    prior += c.prior * teL.length; majority += c.majorityAcc * teL.length; n += teL.length;
  }
  return { k: K, uniform: 1 / K, prior: prior / n, majority: majority / n, n };
}

module.exports = { quantile, counts, proportions, robustLogStats, groupFolds, foldsRespectGroups, scoreLabels, chance,
  clusterBootstrap, GaussianF0, logoFitted, logoChance };
