#!/usr/bin/env node
'use strict';
/*
 * Confidence of a burst detection on REAL recordings, and what reaches the
 * app's user (docs/REAL_DATA.md, "Sixth round: what reaches the user"; the
 * rule was written before any number of the candidate).
 *
 *   node tools/real/burst-choose.js record <traces> --levels 0,1,2,3,4,5      # once (~5 min)
 *   node tools/real/burst-conf.js <traces> --loso folds-loso.json [--out prefix]
 *
 * Nothing here runs the engine: the shipped levels are replayed from the
 * traces (burst-choose.js; `validate` there and tune.js show replay = engine).
 *
 * A FIRING is a frame on which a burst arrives and at least BURST_K bursts
 * agree in pitch: the moment the engine computes a burst confidence from the
 * evidence e = { p, n, r, t } (burst-choose.js replayDets; the engine reports
 * n, r and p as Detection.evidence). Labels:
 *   positive  on a mosquito or field recording, with an audible frame of the
 *             detector-independent estimator (tune.js) within [−10 s, +1 s]
 *             whose tone is within ±6 % of the firing's f0;
 *   negative  on a background recording;
 *   unknown   any other firing on a mosquito recording (a faint insect below
 *             the estimator's 12 dB, or a false alarm): left out of the fit,
 *             shown apart, and counted as negative in the "strict" columns.
 * The candidate is a logistic model on burstConfFeatures(e), weights after the
 * bias ≥ 0, fitted on the firings of levels 0 … 4 pooled. RESULT: it does not
 * hold on held-out sites and was not adopted; the engine keeps 0.9 × p. This
 * tool reproduces that measurement.
 *
 * PRIOR. The fit sees cups that hold insects throughout against street,
 * construction and speech recordings that hold none, in the proportion in
 * which they produce firings. That is not the prior of a bedroom.
 *
 * Views
 *   held out   site s: plausibility model of fold s (never saw s), calibrator
 *              fitted on the other five sites replayed under that model
 *   own        fold models, calibrator fitted on all nine recordings under
 *              the SHIPPED plausibility model (the calibrator has seen the site)
 *   shipped    shipped model and that calibrator (descriptive: both have seen
 *              every recording)
 * and for each, "today": 0.9 × the mean score (BURST_CONF null) with the
 * app's rule until the sixth round (tune.js appScore tiers old / oldConfident).
 */
const fs = require('fs');
const S = require('./splits');
const T = require('./tune');
const B = require('./burst-choose');

// The candidate: a logistic model on the evidence of a firing, w = [bias,
// w_score, w_bursts, w_recurrence, w_threshold], every weight after the bias
// ≥ 0, so more evidence never lowers it. Sound and sensitivity only: no
// absolute level, no SNR (the labels select for SNR).
const MC = {
  burstConfFeatures(e) {
    const p = Math.max(0.01, Math.min(0.99, e.p));
    return [
      Math.log(p / (1 - p)),                                       // mean model score, as log-odds
      Math.log(Math.max(1, e.n)),                                  // agreeing bursts in the window
      Math.log1p(Math.max(0, (e.r || 0) - e.n)),                   // earlier bursts at the pitch, last BURST_REC_S
      Math.log(Math.max(0.1, e.t || 1)),                           // track threshold of the sensitivity (level 3 = 0)
    ];
  },
  burstConfidence(e, w) {
    if (!w) return B.engineConf(e);                                // the engine's rule
    const x = MC.burstConfFeatures(e);
    let z = w[0];
    for (let i = 0; i < x.length; i++) z += w[i + 1] * x[i];
    return Math.max(0.01, Math.min(0.99, 1 / (1 + Math.exp(-z))));
  },
};
const LEVELS = [0, 1, 2, 3, 4, 5], FIT_LEVELS = [0, 1, 2, 3, 4];
const BINS = [0, 0.3, 0.5, 0.7, 0.85, 1.0001];
const LAMBDA = 0.01;
const oldConf = (e) => MC.burstConfidence(e, null);

// ── logistic fit, weights after the bias ≥ 0 ──────────────────────────────
// Standardised features, Newton steps with an L2 penalty; a weight that comes
// out negative is fixed at 0 and the rest refitted (active set), so more
// evidence never lowers the confidence. Returns raw weights [bias, w1, …].
function fitLogistic(X, y, lambda = LAMBDA) {
  const n = X.length, d = X[0].length, mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  for (const x of X) for (let j = 0; j < d; j++) mu[j] += x[j] / n;
  for (const x of X) for (let j = 0; j < d; j++) sd[j] += (x[j] - mu[j]) ** 2 / n;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) || 1;
  const Z = X.map(x => x.map((v, j) => (v - mu[j]) / sd[j]));
  let active = Array.from({ length: d }, (_, j) => j), w;
  for (;;) {
    const m = active.length + 1; w = new Array(m).fill(0);
    for (let it = 0; it < 50; it++) {
      const g = new Array(m).fill(0), Hm = Array.from({ length: m }, () => new Array(m).fill(0));
      for (let i = 0; i < n; i++) {
        const xi = [1, ...active.map(j => Z[i][j])];
        let z = 0; for (let a = 0; a < m; a++) z += w[a] * xi[a];
        const p = 1 / (1 + Math.exp(-z)), q = p * (1 - p);
        for (let a = 0; a < m; a++) { g[a] += (p - y[i]) * xi[a] / n; for (let b = 0; b < m; b++) Hm[a][b] += q * xi[a] * xi[b] / n; }
      }
      for (let a = 1; a < m; a++) { g[a] += lambda * w[a]; Hm[a][a] += lambda; }
      Hm[0][0] += 1e-9;
      const step = solve(Hm, g);
      let mx = 0; for (let a = 0; a < m; a++) { w[a] -= step[a]; mx = Math.max(mx, Math.abs(step[a])); }
      if (mx < 1e-9) break;
    }
    let worst = -1, wv = 0;
    for (let a = 1; a < m; a++) if (w[a] < wv) { wv = w[a]; worst = a; }
    if (worst < 0) break;
    active = active.filter((_, a) => a !== worst - 1);
  }
  const raw = new Array(d + 1).fill(0); raw[0] = w[0];
  active.forEach((j, a) => { raw[j + 1] = w[a + 1] / sd[j]; raw[0] -= w[a + 1] * mu[j] / sd[j]; });
  return raw.map(v => +v.toFixed(4));
}
function solve(A, b) {                                           // Gaussian elimination, partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}

// ── replay context ────────────────────────────────────────────────────────
function context(dir, models) {
  const labels = T.labelsFor(), tones = T.tonesFor(), traces = {}, idf = {}, sc = new Map();
  for (const rec of S.RECORDINGS) { idf[rec.id] = B.identifier(rec); for (const L of LEVELS) traces[`${L}|${rec.id}`] = B.loadTrace(dir, L, rec.id); }
  const scores = (L, rec, mName) => {
    const k = `${L}|${rec.id}|${mName}`;
    if (!sc.has(k)) sc.set(k, B.scores(traces[k.split('|').slice(0, 2).join('|')], models[mName]));
    return sc.get(k);
  };
  // Detections of one recording at a shipped level under a model and a confidence rule; firings into `fire`.
  const dets = (L, rec, mName, conf, fire = null) => {
    const g = B.shippedPoint(L), tr = traces[`${L}|${rec.id}`];
    return B.replayDets(tr, g.K ? scores(L, rec, mName) : null, g, idf[rec.id], conf,
      fire ? (i, f0, e) => fire.push({ level: L, rec: rec.id, kind: rec.kind, site: rec.site, i, f0, e, y: firingLabel(rec, i, f0, labels, tones) }) : null);
  };
  return { labels, tones, dets };
}
// 1 positive, 0 negative, null unknown (header).
function firingLabel(rec, i, f0, labels, tones) {
  if (rec.kind === 'background') return 0;
  const lab = labels[rec.id], tn = tones[rec.id], a = Math.max(0, i - T.W10), z = Math.min(lab.length - 1, i + Math.round(T.W10 / 10));
  for (let q = a; q <= z; q++) if (lab[q] && T.f0Relation(f0, tn[q]) === 1) return 1;
  return null;
}
const firingsOf = (ctx, recs, mName, levels = FIT_LEVELS) => {
  const out = [];
  for (const L of levels) for (const rec of recs) ctx.dets(L, rec, mName, oldConf, out);
  return out;
};
// mask: which features may carry weight (default all); the others stay 0.
const fitOn = (firings, mask = null) => {
  const known = firings.filter(f => f.y !== null), keep = (x) => mask ? x.filter((_, j) => mask[j]) : x;
  const w = fitLogistic(known.map(f => keep(Array.from(MC.burstConfFeatures(f.e)))), known.map(f => f.y));
  if (!mask) return w;
  const full = [w[0]]; let a = 1;
  for (const m of mask) full.push(m ? w[a++] : 0);
  return full;
};

// ── reliability ───────────────────────────────────────────────────────────
// items: [{ c, y (1 | 0 | null) }] → per bin { n, pos, neg, unk }, Brier over the known ones.
function reliability(items) {
  const bins = BINS.slice(0, -1).map((lo, b) => ({ lo, hi: BINS[b + 1], n: 0, pos: 0, neg: 0, unk: 0, sum: 0 }));
  let br = 0, brStrict = 0, nk = 0;
  for (const it of items) {
    const b = bins.find(q => it.c >= q.lo && it.c < q.hi);
    b.n++; b.sum += it.c; if (it.y === 1) b.pos++; else if (it.y === 0) b.neg++; else b.unk++;
    if (it.y !== null) { br += (it.c - it.y) ** 2; nk++; }
    brStrict += (it.c - (it.y === 1 ? 1 : 0)) ** 2;
  }
  return { bins, n: items.length, known: nk, brier: nk ? +(br / nk).toFixed(4) : null, brierStrict: items.length ? +(brStrict / items.length).toFixed(4) : null };
}
const relLine = (r) => r.bins.map(b => b.n ? `${b.pos}/${b.pos + b.neg}${b.unk ? ` (+${b.unk} unk)` : ''}` : '-').join(' | ');

// Events of one recording as the app forms them (every detection an event),
// each with its peak, whether a detection of it is at the tone's pitch, and
// whether all its detections are lock-path ones.
function eventsOf(rec, dets, ctx) {
  const { evs, tag } = T.appEvents(dets, { confMin: 0 });
  T.windowCounts(rec, dets, ctx.labels[rec.id] || null, ctx.tones[rec.id] || null, (i, j) => !!tag[i][j], tag);
  for (const e of evs) e.lockOnly = true;
  dets.forEach((ds, i) => ds.forEach((d, j) => { if (tag[i][j] && d.mode === 'burst') tag[i][j].ev.lockOnly = false; }));
  return evs.map(e => ({ c: e.peak, y: rec.kind === 'background' ? 0 : e.matched ? 1 : null, lockOnly: e.lockOnly, rec: rec.id }));
}

// ── main ──────────────────────────────────────────────────────────────────
function main() {
  const [dir, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  if (!dir || !opt('--loso')) { console.error('usage: burst-conf.js <traces> --loso folds-loso.json [--out prefix]'); process.exit(2); }
  const folds = S.folds('loso'), models = { ...B.readModels(opt('--loso')), shipped: B.SHIPPED };
  for (const k of Object.keys(models)) models[k] = models[k].model || models[k];
  const ctx = context(dir, models), out = { lambda: LAMBDA, features: ['logit mean score', 'ln n', 'ln(1 + r − n)', 'ln(τ/τ3)'] };
  const L = [];

  // 1. Calibrators: one per fold (dev sites under the fold's model), one on everything under the shipped model.
  const cal = {}, fitStats = {};
  for (const f of folds) {
    const fr = firingsOf(ctx, f.dev.map(id => S.recording(id)), f.name);
    cal[f.name] = fitOn(fr);
    fitStats[f.name] = { firings: fr.length, pos: fr.filter(q => q.y === 1).length, neg: fr.filter(q => q.y === 0).length, unk: fr.filter(q => q.y === null).length };
  }
  const allShipped = firingsOf(ctx, S.RECORDINGS, 'shipped');
  cal.shipped = fitOn(allShipped);
  fitStats.shipped = { firings: allShipped.length, pos: allShipped.filter(q => q.y === 1).length, neg: allShipped.filter(q => q.y === 0).length, unk: allShipped.filter(q => q.y === null).length };
  out.calibrators = cal; out.fitStats = fitStats;
  L.push('## Calibrators [bias, logit mean score, ln n, ln(1 + r − n), ln(τ/τ3)]\n');
  for (const [k, w] of Object.entries(cal)) L.push(`- ${k === 'shipped' ? 'all nine recordings, shipped model' : `without ${k}`}: [${w.join(', ')}]  (firings ${fitStats[k].firings}: ${fitStats[k].pos} positive, ${fitStats[k].neg} negative, ${fitStats[k].unk} unknown left out)`);

  // 2. Held-out reliability of the firings (levels 0-4 pooled, and per level).
  const ho = [];
  for (const f of folds) for (const q of firingsOf(ctx, f.test.map(id => S.recording(id)), f.name)) {
    const dev = fitStats[f.name];
    ho.push({ ...q, cNew: MC.burstConfidence(q.e, cal[f.name]), cOld: oldConf(q.e), base: dev.pos / (dev.pos + dev.neg) });
  }
  const rel = (items, key) => reliability(items.map(q => ({ c: q[key], y: q.y })));
  out.firings = { n: ho.length, new: rel(ho, 'cNew'), today: rel(ho, 'cOld'), base: rel(ho, 'base'), perLevel: {} };
  const head = '| | n (known) | Brier (known) | Brier (unknown = negative) | ' + BINS.slice(0, -1).map((lo, b) => `[${lo}, ${Math.min(1, BINS[b + 1])})`).join(' | ') + ' |\n|---|---|---|---|' + BINS.slice(0, -1).map(() => '---').join('|') + '|';
  const row = (name, r) => `| ${name} | ${r.n} (${r.known}) | ${r.brier} | ${r.brierStrict} | ${relLine(r)} |`;
  L.push('\n## Held-out reliability of firings (positives / known per confidence bin; unknown apart)\n', head);
  L.push(row('candidate, levels 0-4', out.firings.new), row('today (0.9 × mean score)', out.firings.today), row('base rate of the fit sites', out.firings.base));
  for (const lv of FIT_LEVELS) {
    const it = ho.filter(q => q.level === lv);
    out.firings.perLevel[lv] = { new: rel(it, 'cNew'), today: rel(it, 'cOld') };
    L.push(row(`candidate, level ${lv}`, out.firings.perLevel[lv].new), row(`today, level ${lv}`, out.firings.perLevel[lv].today));
  }
  for (const kind of ['mosquito', 'field', 'background']) L.push(row(`candidate, ${kind} recordings`, rel(ho.filter(q => q.kind === kind), 'cNew')));

  // 2b. Descriptive only, after the decision (not candidates): the same held-out
  // protocol with fewer features, to see which evidence fails to transfer.
  if (rest.includes('--ablate')) {
    L.push('\n## Feature subsets, held out (descriptive, after the decision)\n', '| Features | Brier (known) | Positive firings ≥ 0.70 | Background firings ≥ 0.70 |', '|---|---|---|---|');
    const sets = { 'score': [1, 0, 0, 0], 'score, n': [1, 1, 0, 0], 'score, n, τ': [1, 1, 0, 1], 'score, n, r': [1, 1, 1, 0], 'score, n, r, τ (the candidate)': [1, 1, 1, 1] };
    out.ablation = {};
    for (const [name, mask] of Object.entries(sets)) {
      const items = [];
      for (const f of folds) {
        const w = fitOn(firingsOf(ctx, f.dev.map(id => S.recording(id)), f.name), mask);
        for (const q of firingsOf(ctx, f.test.map(id => S.recording(id)), f.name)) items.push({ c: MC.burstConfidence(q.e, w), y: q.y });
      }
      const r = reliability(items), pos = items.filter(q => q.y === 1), neg = items.filter(q => q.y === 0);
      out.ablation[name] = { brier: r.brier, pos70: pos.filter(q => q.c >= 0.7).length, pos: pos.length, neg70: neg.filter(q => q.c >= 0.7).length, neg: neg.length };
      L.push(`| ${name} | ${r.brier} | ${out.ablation[name].pos70}/${pos.length} | ${out.ablation[name].neg70}/${neg.length} |`);
    }
    const pos = ho.filter(q => q.y === 1), neg = ho.filter(q => q.y === 0);
    L.push(`| today: 0.9 × mean score | ${out.firings.today.brier} | ${pos.filter(q => q.cOld >= 0.7).length}/${pos.length} | ${neg.filter(q => q.cOld >= 0.7).length}/${neg.length} |`);
    // The evidence itself, held-out firings: medians by class and kind.
    const med = (v) => v.length ? v.slice().sort((a, b) => a - b)[v.length >> 1] : NaN;
    L.push('\nEvidence of the held-out firings (median score / n / r):');
    for (const kind of ['mosquito', 'field', 'background']) {
      const it = ho.filter(q => q.kind === kind && q.y !== null);
      L.push(`- ${kind}: ${it.length} firings, score ${med(it.map(q => q.e.p)).toFixed(2)}, n ${med(it.map(q => q.e.n))}, r ${med(it.map(q => q.e.r))}`);
    }
  }

  // 3. What reaches the user, per level and view.
  const views = {
    'held out': (rec) => [rec.site, cal[rec.site]],
    'own': (rec) => [rec.site, cal.shipped],
    'shipped': () => ['shipped', cal.shipped],
  };
  out.views = {}; out.events = {};
  const pc = (p) => `${p.k}/${p.n}`;
  L.push('\n## What reaches the user (pitch-matched windows of 304: CDC + field; background events (app rule) and windows of 394; events at the tone\'s pitch / all events)\n');
  L.push('| View | Level | Engine, every detection | Today: counted (≥ 0.50 to start) | Today: confident (≥ 0.70) | Candidate: confident (≥ 0.70) |', '|---|---|---|---|---|---|');
  const cell = (x) => `${pc(x.recallF0)} (${x.cdcRecallF0.k} + ${x.fieldRecallF0.k}); bg ${x.bgEvents} ev, ${x.bgChance.k} w; ${x.eventsMatched}/${x.events}`;
  for (const [vName, pick] of Object.entries(views)) {
    out.views[vName] = {}; out.events[vName] = {};
    for (const lv of LEVELS) {
      const today = {}, cand = {}, evNew = [], evOld = [];
      for (const rec of S.RECORDINGS) {
        const [mName, w] = pick(rec), bg = rec.kind === 'background';
        const dOld = ctx.dets(lv, rec, mName, oldConf), dNew = ctx.dets(lv, rec, mName, (e) => MC.burstConfidence(e, w));
        today[rec.id] = T.scoreRecording(rec, dOld, bg ? null : ctx.labels[rec.id], bg ? null : ctx.tones[rec.id]);
        cand[rec.id] = T.scoreRecording(rec, dNew, bg ? null : ctx.labels[rec.id], bg ? null : ctx.tones[rec.id]);
        evNew.push(...eventsOf(rec, dNew, ctx)); evOld.push(...eventsOf(rec, dOld, ctx));
      }
      const a = T.aggregate(today).tiers, c = T.aggregate(cand).tiers;
      out.views[vName][lv] = { engine: a.all, todayCounted: a.old, todayConfident: a.oldConfident, candidateConfident: c.confident, candidateAll: c.all };
      out.events[vName][lv] = { candidate: reliability(evNew), today: reliability(evOld),
                                candidateBurst: reliability(evNew.filter(e => !e.lockOnly)), todayBurst: reliability(evOld.filter(e => !e.lockOnly)), lockOnly: reliability(evNew.filter(e => e.lockOnly)) };
      L.push(`| ${vName} | ${lv} | ${cell(a.all)} | ${cell(a.old)} | ${cell(a.oldConfident)} | ${cell(c.confident)} |`);
    }
  }
  L.push('\n## Reliability of app events by peak confidence (every detection an event; at the tone\'s pitch / known; unknown = on a mosquito recording at another pitch)\n', head);
  for (const vName of ['held out', 'shipped']) for (const lv of LEVELS) {
    const e = out.events[vName][lv];
    L.push(row(`${vName}, level ${lv}, candidate`, e.candidate), row(`${vName}, level ${lv}, today`, e.today), row(`${vName}, level ${lv}, lock-path events only`, e.lockOnly));
  }
  const prefix = opt('--out', null);
  if (prefix) { fs.writeFileSync(prefix + '.json', JSON.stringify(out, null, 1)); fs.writeFileSync(prefix + '.md', L.join('\n') + '\n'); }
  console.log(L.join('\n'));
}

if (require.main === module) main();
module.exports = { fitLogistic, reliability, firingLabel, BINS, MC };
