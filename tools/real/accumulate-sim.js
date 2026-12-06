#!/usr/bin/env node
'use strict';
/*
 * Offline simulation of burst accumulation on collected rows (collect.js),
 * with the operating point CHOSEN on dev recordings and REPORTED on held-out
 * ones (tools/real/splits.js).
 *
 * A track is a BURST once its plausibility-model score reaches θ on any frame
 * (instantaneous f0 recorded then). A DETECTION fires when ≥ K bursts within
 * W seconds agree in f0 within ±tol (relative). Detections of one f0 cluster
 * within 60 s are one event (the app's event rule).
 *
 *   node tools/real/accumulate-sim.js <rows.jsonl> <folds.json|model.json> --scheme loso|dev-test
 *        [--budgets 5,10,20] [--synth-test rows-synth-test.jsonl]
 *
 * Per fold: every grid point is scored on the fold's DEV recordings; for each
 * false-alarm budget the point with the highest dev audible-window recall
 * (CDC and field pooled) whose dev real-background false alarms/h stay within
 * the budget is chosen; only that point is then scored on the TEST recordings.
 * Bursts are scored with the fold's own plausibility model (train.js
 * --folds-out), fitted without the test sites. Synthetic false alarms are
 * reported from --synth-test rows (test seeds), never used for the choice.
 */
const fs = require('fs');
const T = require('./tune');
const S = require('./splits');
const H = require('../../tests/helpers');
const Tr = require('./train');
const ST = require('../eval/stats');

const HOP = H.HOP, SR = 44100;
const eng = H.loadEngine();
const vec = eng.MosquitoClassifier.plausVector;

function bursts(rows, model, theta) {
  const seen = new Set(), out = {};
  for (const r of rows) {
    if (r.veto || seen.has(r.key)) continue;
    if (Tr.predict(model, vec(r.x)) < theta) continue;
    seen.add(r.key);
    (out[r.src] = out[r.src] || []).push({ t: r.t, f: r.fNow });
  }
  for (const k of Object.keys(out)) out[k].sort((a, b) => a.t - b.t);
  return out;
}

function detections(bs, K, W, tol) {
  const evs = [];
  for (let i = 0; i < bs.length; i++) {
    const b = bs[i];
    let n = 0;
    for (let j = i; j >= 0 && b.t - bs[j].t <= W; j--) if (Math.abs(bs[j].f - b.f) <= tol * b.f) n++;
    if (n < K) continue;
    const ev = evs.find(e => b.t - e.last < 60 && Math.abs(e.f - b.f) <= 0.1 * b.f);
    if (ev) { ev.last = b.t; continue; }
    evs.push({ t: b.t, last: b.t, f: b.f });
  }
  return evs;
}

const GRID = [];
for (const theta of [0.5, 0.6, 0.7, 0.8]) for (const K of [1, 2, 3, 4]) for (const W of [15, 30]) for (const tol of [0.03, 0.06]) {
  if (K === 1 && (W !== 15 || tol !== 0.03)) continue;
  GRID.push({ theta, K, W, tol });
}

// Counts of one grid point over a set of recordings (bursts keyed by recording).
function score(bs, g, recs, wins, hours) {
  const c = { cdcHit: 0, cdcPos: 0, fieldHit: 0, fieldPos: 0, bgEv: 0, bgH: 0 };
  for (const rec of recs) {
    const ev = detections(bs[rec.id] || [], g.K, g.W, g.tol);
    if (rec.kind === 'background') { c.bgEv += ev.length; c.bgH += hours[rec.id]; continue; }
    const w = wins[rec.id], det = new Array(w.length).fill(false);
    // a window is detected if a detection fired (or stayed live) inside it
    for (const e of ev) for (let t = e.t; t <= e.last + 1e-9; t += 10) { const k = Math.floor(t / 10); if (k < det.length) det[k] = true; }
    const p = w.filter(Boolean).length, h = w.filter((x, k) => x && det[k]).length;
    if (rec.kind === 'mosquito') { c.cdcPos += p; c.cdcHit += h; } else { c.fieldPos += p; c.fieldHit += h; }
  }
  return c;
}

function summary(c) {
  const p = (k, n) => (n ? +(k / n).toFixed(3) : null);
  return { recallCDC: p(c.cdcHit, c.cdcPos), recallField: p(c.fieldHit, c.fieldPos),
           recall: p(c.cdcHit + c.fieldHit, c.cdcPos + c.fieldPos), bgFAh: c.bgH ? +(c.bgEv / c.bgH).toFixed(1) : null, counts: c };
}

function synthFA(rows, model, g) {
  if (!rows) return null;
  const bs = bursts(rows, model, g.theta), srcs = [...new Set(rows.map(r => r.src))];
  const hours = srcs.length * 3 / 60;                 // collect.js: 3 min per synthetic class
  const ev = srcs.reduce((s, k) => s + detections(bs[k] || [], g.K, g.W, g.tol).length, 0);
  return +(ev / hours).toFixed(1);
}

function main() {
  const [rowsFile, modelFile, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  const scheme = opt('--scheme', null);
  if (!scheme || rest.includes('--split')) { console.error('usage: accumulate-sim.js <rows> <folds|model> --scheme loso|dev-test [--budgets 5,10,20] [--synth-test rows]'); process.exit(2); }
  const budgets = opt('--budgets', '5,10,20').split(',').map(Number);
  const models = JSON.parse(fs.readFileSync(modelFile, 'utf8'));
  const rows = fs.readFileSync(rowsFile, 'utf8').trim().split('\n').map(l => JSON.parse(l)).filter(r => r.kind !== 'synthetic');
  const synth = opt('--synth-test') ? fs.readFileSync(opt('--synth-test'), 'utf8').trim().split('\n').map(l => JSON.parse(l)) : null;
  // audible-window denominators (independent estimator) and hours per recording
  const labels = T.labelsFor(), wins = {}, hours = {};
  for (const rec of S.RECORDINGS) {
    const { from, to } = T.span(rec);
    hours[rec.id] = (to - from) * HOP / SR / 3600;
    if (rec.kind !== 'background') wins[rec.id] = T.audibleWindows(labels[rec.id]);
  }
  const pooled = Object.fromEntries(budgets.map(b => [b, { cdcHit: 0, cdcPos: 0, fieldHit: 0, fieldPos: 0, bgEv: 0, bgH: 0 }]));
  for (const f of S.folds(scheme)) {
    const model = models.folds ? (models.folds[f.name] || null) : (models.model || models);
    if (!model) throw new Error(`no model for fold ${f.name}`);
    const dev = S.recordingsFor(f, 'dev'), test = S.recordingsFor(f, 'test');
    const byTheta = new Map();
    const grid = GRID.map(g => {
      if (!byTheta.has(g.theta)) byTheta.set(g.theta, bursts(rows, model, g.theta));
      return { g, dev: summary(score(byTheta.get(g.theta), g, dev, wins, hours)) };
    });
    for (const b of budgets) {
      const ok = grid.filter(x => x.dev.bgFAh == null || x.dev.bgFAh <= b);
      ok.sort((p, q) => (q.dev.recall ?? 0) - (p.dev.recall ?? 0) || (p.dev.bgFAh ?? 0) - (q.dev.bgFAh ?? 0));
      const pick = ok[0];
      if (!pick) { console.log(JSON.stringify({ fold: f.name, budget: b, chosen: null })); continue; }
      const tc = score(byTheta.get(pick.g.theta), pick.g, test, wins, hours);
      for (const k of Object.keys(tc)) pooled[b][k] += tc[k];
      console.log(JSON.stringify({ scheme, fold: f.name, testSites: f.testSites, budget: b, chosen: pick.g,
                                   dev: { ...pick.dev, counts: undefined }, test: summary(tc), synthFAhTest: synthFA(synth, model, pick.g) }));
    }
  }
  for (const b of budgets) {
    const c = pooled[b], s = summary(c);
    console.log(JSON.stringify({ scheme, pooledOverFolds: true, budget: b, ...s,
                                 cdcCI95: c.cdcPos ? ST.wilson(c.cdcHit, c.cdcPos).map(v => +v.toFixed(3)) : null,
                                 fieldCI95: c.fieldPos ? ST.wilson(c.fieldHit, c.fieldPos).map(v => +v.toFixed(3)) : null,
                                 bgCI95: c.bgH ? ST.poissonRateCI(c.bgEv, c.bgH).map(v => +v.toFixed(1)) : null }));
  }
}

if (require.main === module) main();
