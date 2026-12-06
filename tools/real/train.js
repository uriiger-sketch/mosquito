#!/usr/bin/env node
'use strict';
/*
 * Fit the learned flight-plausibility model on rows from tools/real/collect.js.
 *
 *   node tools/real/train.js <rows.jsonl> [--scheme loso|dev-test] [--cv site|recording|track]
 *        [--lambda L] [--out model.json] [--folds-out folds.json] [--boot 2000]
 *
 * L2-regularised logistic regression on MosquitoClassifier.plausVector(feat)
 * (the exact transform the app uses), standardised. Only rows that pass the
 * hard physics vetoes are used — the model decides only what the vetoes leave.
 * Weights: every track counts once (row weight 1/frames); the positive class,
 * the real-background negatives and the synthetic-adversary negatives are
 * rebalanced to 1/2, 1/4, 1/4 of the total mass, within every training set.
 *
 * Which rows (tools/real/splits.js):
 *   --scheme loso      every recording; the CV below is the evaluation.
 *   --scheme dev-test  only the dev side's recordings are fitted and
 *                      cross-validated; the test side (whole sites) is scored
 *                      once at the end, for this model and for the shipped one.
 * λ is chosen (from 10 … 0.001; --lambda fixes it) by leave-one-group-out
 * cross-validation, scoring the weighted log-loss of the pooled out-of-fold
 * predictions:
 *   --cv site       (default) leave one SITE out — no room, phone or insect in
 *                   both the fitted and the scored rows;
 *   --cv recording  leave one recording out (the CDC species then straddle
 *                   folds: same room, phone and day);
 *   --cv track      the old 5-fold split by track hash, which puts other tracks
 *                   of the same recording in the training folds — kept only
 *                   to show how optimistic it was.
 * Synthetic adversary classes are dealt over the same folds (splits.cvFolds).
 *
 * Reports the out-of-fold track AUC (pooled, per held-out group, and a 95 %
 * stratified cluster bootstrap that resamples whole groups — with three
 * mosquito sites it shows the between-site spread, coarsely).
 */
const fs = require('fs');
const H = require('../../tests/helpers');
const S = require('./splits');

const eng = H.loadEngine();
const vec = eng.MosquitoClassifier.plausVector;

const grp = (r) => (r.y ? 'pos' : r.kind === 'synthetic' ? 'syn' : 'bg');

function load(file) {
  // Positives: tracks in real mosquito recordings whose instantaneous f0 matched
  // the independently detected tone on ≥ 30 % of their frames.
  return fs.readFileSync(file, 'utf8').trim().split('\n').map(l => JSON.parse(l))
    .filter(r => !r.veto && (!r.y || r.trackMatch === undefined || r.trackMatch >= 0.3))
    .map(r => ({ x: vec(r.x), y: r.y, w0: r.w, key: r.key, kind: r.kind, src: r.src, rec: r.rec, site: r.site }));
}

// Class-balanced weights (pos 1/2, real background 1/4, synthetic 1/4) over a
// row set; returns new row objects so a fold's balance never leaks into another.
function balance(rows) {
  const mass = { pos: 0, bg: 0, syn: 0 }, target = { pos: 0.5, bg: 0.25, syn: 0.25 };
  for (const r of rows) mass[grp(r)] += r.w0;
  return rows.map(r => ({ ...r, w: r.w0 * target[grp(r)] / (mass[grp(r)] || 1) * rows.length }));
}

function standardise(rows) {
  const d = rows[0].x.length, mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  let W = 0;
  for (const r of rows) { W += r.w; for (let j = 0; j < d; j++) mu[j] += r.w * r.x[j]; }
  for (let j = 0; j < d; j++) mu[j] /= W;
  for (const r of rows) for (let j = 0; j < d; j++) sd[j] += r.w * (r.x[j] - mu[j]) ** 2;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j] / W) || 1;
  return { mu, sd };
}

const sig = (z) => 1 / (1 + Math.exp(-z));

// Newton–Raphson (IRLS) with an L2 penalty on the non-bias weights.
function fit(rows, mu, sd, lambda) {
  const d = mu.length + 1;
  const X = rows.map(r => [1, ...r.x.map((v, j) => (v - mu[j]) / sd[j])]);
  let w = new Array(d).fill(0);
  const Wsum = rows.reduce((s, r) => s + r.w, 0);
  for (let it = 0; it < 50; it++) {
    const g = new Array(d).fill(0), Hm = Array.from({ length: d }, () => new Array(d).fill(0));
    for (let i = 0; i < rows.length; i++) {
      const xi = X[i], p = sig(xi.reduce((s, v, j) => s + v * w[j], 0)), wi = rows[i].w / Wsum;
      for (let a = 0; a < d; a++) {
        g[a] += wi * (p - rows[i].y) * xi[a];
        for (let b = 0; b <= a; b++) Hm[a][b] += wi * p * (1 - p) * xi[a] * xi[b];
      }
    }
    for (let a = 1; a < d; a++) { g[a] += lambda * w[a]; Hm[a][a] += lambda; }
    for (let a = 0; a < d; a++) for (let b = a + 1; b < d; b++) Hm[a][b] = Hm[b][a];
    const step = solve(Hm, g);
    let mx = 0;
    w = w.map((v, j) => { mx = Math.max(mx, Math.abs(step[j])); return v - step[j]; });
    if (mx < 1e-8) break;
  }
  return w;
}

function solve(A, b) {                       // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const v = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / v; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-12); }
  return x;
}

const predict = (m, x) => sig(m.w[0] + x.reduce((s, v, j) => s + m.w[j + 1] * (v - m.mu[j]) / m.sd[j], 0));

function fitModel(rows, lambda) {
  const b = balance(rows), { mu, sd } = standardise(b);
  return { mu, sd, w: fit(b, mu, sd, lambda), lambda };
}

// Track-level scores: mean score over each track's frames.
function trackScores(rows, score) {
  const tr = new Map();
  for (const r of rows) {
    const t = tr.get(r.key) || { y: r.y, kind: r.kind, group: r.group, s: 0, n: 0 };
    t.s += score(r); t.n++; tr.set(r.key, t);
  }
  return [...tr.values()].map(t => ({ ...t, s: t.s / t.n }));
}

// Mann–Whitney AUC by ranks (ties count ½), O(n log n).
function aucOf(pos, neg) {
  if (!pos.length || !neg.length) return null;
  const all = pos.map(s => [s, 1]).concat(neg.map(s => [s, 0])).sort((a, b) => a[0] - b[0]);
  let rankSum = 0;
  for (let i = 0; i < all.length;) {
    let j = i; while (j < all.length && all[j][0] === all[i][0]) j++;
    const r = (i + j + 1) / 2;
    for (let k = i; k < j; k++) if (all[k][1]) rankSum += r;
    i = j;
  }
  return (rankSum - pos.length * (pos.length + 1) / 2) / (pos.length * neg.length);
}

function aucs(tracks) {
  const pos = tracks.filter(t => t.y).map(t => t.s);
  const neg = (k) => tracks.filter(t => !t.y && (!k || t.kind === k)).map(t => t.s);
  const r3 = (v) => (v == null ? null : +v.toFixed(3));
  return { all: r3(aucOf(pos, neg())), realBackground: r3(aucOf(pos, neg('background'))), synthetic: r3(aucOf(pos, neg('synthetic'))),
           tracks: { pos: pos.length, realBackground: neg('background').length, synthetic: neg('synthetic').length } };
}

// Per held-out group: its tracks against all out-of-fold tracks of the other
// class (a mosquito site's tracks vs every negative; a background's vs every
// positive), each scored by the model that never saw that group.
// (Recordings and sites are single-class: mosquito or not.)
function perGroup(tracks) {
  const pos = tracks.filter(t => t.y).map(t => t.s), neg = tracks.filter(t => !t.y).map(t => t.s), out = {};
  for (const g of [...new Set(tracks.map(t => t.group))].sort()) {
    const mine = tracks.filter(t => t.group === g), isPos = mine[0].y === 1;
    const v = isPos ? aucOf(mine.map(t => t.s), neg) : aucOf(pos, mine.map(t => t.s));
    out[g] = { auc: v == null ? null : +v.toFixed(3), tracks: mine.length, class: isPos ? 'mosquito' : 'negative' };
  }
  return out;
}

// Stratified cluster bootstrap of the pooled AUC: mosquito groups, real
// background groups and synthetic classes are each resampled with replacement
// as whole groups. Seeded, so the reported interval is reproducible.
function bootstrap(tracks, B) {
  let s = 0x2545F491;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const by = new Map();
  for (const t of tracks) { if (!by.has(t.group)) by.set(t.group, []); by.get(t.group).push(t); }
  const strata = { pos: [], bg: [], syn: [] };
  for (const [g, ts] of by) strata[ts.some(t => t.y) ? 'pos' : ts[0].kind === 'synthetic' ? 'syn' : 'bg'].push(g);
  const vals = [];
  for (let b = 0; b < B; b++) {
    const pos = [], neg = [];
    for (const gs of Object.values(strata)) for (let i = 0; i < gs.length; i++) {
      for (const t of by.get(gs[Math.floor(u() * gs.length)])) (t.y ? pos : neg).push(t.s);
    }
    const v = aucOf(pos, neg); if (v != null) vals.push(v);
  }
  vals.sort((a, b) => a - b);
  const q = (p) => +vals[Math.min(vals.length - 1, Math.floor(p * vals.length))].toFixed(3);
  return { ci95: [q(0.025), q(0.975)], groups: { mosquito: strata.pos.length, realBackground: strata.bg.length, synthetic: strata.syn.length }, B };
}

function logloss(m, rows) {
  let L = 0, W = 0;
  for (const r of rows) { const p = Math.min(1 - 1e-9, Math.max(1e-9, predict(m, r.x))); L -= r.w * (r.y ? Math.log(p) : Math.log(1 - p)); W += r.w; }
  return L / W;
}

// Out-of-fold predictions at one λ: every row scored by the model fitted
// without its group. Returns { L: pooled weighted log-loss, oof: scores, models }.
function crossValidate(rows, cv, lambda) {
  const scored = balance(rows), oof = new Float64Array(rows.length), models = {};
  for (let k = 0; k < cv.K; k++) {
    const tr = rows.filter(r => cv.of(r) !== k);
    const m = fitModel(tr, lambda);
    models[cv.names[k]] = m;
    rows.forEach((r, i) => { if (cv.of(r) === k) oof[i] = predict(m, r.x); });
  }
  let L = 0, W = 0;
  scored.forEach((r, i) => { const p = Math.min(1 - 1e-9, Math.max(1e-9, oof[i])); L -= r.w * (r.y ? Math.log(p) : Math.log(1 - p)); W += r.w; });
  return { L: L / W, oof, models };
}

const round = (m) => ({ mu: m.mu.map(v => +v.toFixed(6)), sd: m.sd.map(v => +v.toFixed(6)), w: m.w.map(v => +v.toFixed(6)) });
const NAMES = ['pres', 'log pitch rate', 'subFrac', 'combFrac', 'log dom', 'spread', 'log hRatio', 'hasMod', 'z pitch-mod', 'z level-mod', 'log ubf', 'ubl', 'slope'];

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  const scheme = opt('--scheme', 'loso'), by = opt('--cv', 'site'), B = +opt('--boot', 2000);
  if (!S.SCHEMES[scheme]) throw new Error(`--scheme must be one of ${Object.keys(S.SCHEMES).join(', ')}`);
  const all = load(a[0]);
  if (all.some(r => r.kind !== 'synthetic' && (!r.rec || !r.site))) throw new Error('rows lack rec/site: re-run collect.js (rows of whole recordings)');
  const f = scheme === 'dev-test' ? S.fold('dev-test') : null;
  const dev = f ? new Set(f.dev) : null, test = f ? new Set(f.test) : null;
  const rows = all.filter(r => r.kind === 'synthetic' || !dev || dev.has(r.rec));
  for (const r of rows) r.group = S.groupKey(r, by === 'track' ? 'recording' : by);
  const cv = S.cvFolds(rows, by);
  console.error(`${scheme}${f ? ` (fitted on ${f.devSites.join(', ')})` : ''}: ${rows.length} rows (vetoed rows excluded), ${new Set(rows.map(r => r.key)).size} tracks; CV by ${by}, ${cv.K} folds`);

  // --lambda fixes λ instead of searching: the burst threshold θ (MN_LEVELS)
  // is a probability on the shipped model's scale (λ = 0.01), so fold models
  // meant to be run at the shipped operating points are fitted at that λ.
  let best = null;
  const grid = opt('--lambda', null) ? [+opt('--lambda')] : [10, 3, 1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001];
  for (const lambda of grid) {
    const r = crossValidate(rows, cv, lambda);
    console.error(`λ=${lambda}: CV log-loss ${r.L.toFixed(4)}`);
    if (!best || r.L < best.L) best = { lambda, ...r };
  }
  const m = fitModel(rows, best.lambda);
  const tracks = trackScores(rows.map((r, i) => ({ ...r, oofP: best.oof[i] })), r => r.oofP);
  const report = { scheme, cv: by, folds: cv.K, lambda: best.lambda, cvLogLoss: +best.L.toFixed(4),
                   oofTrackAUC: { ...aucs(tracks), bootstrap: by === 'track' ? null : bootstrap(tracks, B), perGroup: by === 'track' ? null : perGroup(tracks) },
                   inSampleTrackAUC: aucs(trackScores(rows, r => predict(m, r.x))),
                   coefficients: Object.fromEntries(NAMES.map((n, j) => [n, +(m.w[j + 1] / m.sd[j]).toFixed(4)])) };
  if (f) {
    // The test side, scored once: this model, and the shipped one for
    // comparison (which saw the first half of these recordings when it was fitted).
    const te = all.filter(r => r.kind !== 'synthetic' && test.has(r.rec)).map(r => ({ ...r, group: r.site }));
    const shipped = new eng.MosquitoClassifier({ sampleRate: 44100, fftSize: 8192, binHz: 44100 / 8192 }).cfg.PLAUS_MODEL;
    report.heldOut = { sites: f.testSites, thisModel: aucs(trackScores(te, r => predict(m, r.x))),
                       shippedModel: aucs(trackScores(te, r => predict(shipped, r.x))) };
  }
  console.error(JSON.stringify(report, null, 1));
  const out = opt('--out', null);
  if (out) fs.writeFileSync(out, JSON.stringify({ model: round(m), report }, null, 1));
  else console.log(JSON.stringify(round(m)));
  const fo = opt('--folds-out', null);
  if (fo) {
    // Fold models named like splits.js folds (LOSO by site: the site held out),
    // for tune.js --plaus: each held-out site is scored by its own fold model.
    const folds = f ? { [f.name]: round(m) } : Object.fromEntries(Object.entries(best.models).map(([k, v]) => [k, round(v)]));
    fs.writeFileSync(fo, JSON.stringify({ scheme, cv: by, lambda: best.lambda, folds }, null, 1));
  }
}

if (require.main === module) main();
module.exports = { load, fit, fitModel, standardise, predict, balance, aucOf, crossValidate };
