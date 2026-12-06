#!/usr/bin/env node
'use strict';
/*
 * Part F driver (docs/MULTIVARIATE_PREREG.md): per-clip Part C f0 and
 * multivariate features, every evaluation fold, and the Part C f0-only
 * comparator, written to ONE table outside the repository for the evaluator
 * (tools/real/mv_eval.py). No score is computed here except the comparator's
 * held-out predictions, which the evaluator scores.
 *
 *   node tools/real/mv-benchmark.js [--out <table.json>] [--cache <dir>] [--jobs 4]
 *        [--biodcase-cap 1000] [--coverage-only]
 *
 * Where every group comes from (the rule of tests/real-splits.test.js):
 *   • items and their recording / site / device / domain keys come from
 *     tools/real/benchmark-data.js, which takes the MozzBNN recordings' ids and
 *     sites from tools/real/splits.js;
 *   • every outer fold is a leave-one-group-out fold built by splits.js
 *     `cvFolds` (through benchmark-eval.js `groupFolds`), held out in sorted
 *     group order;
 *   • every inner fold is splits.js `cvFolds` over the outer fold's TRAINING
 *     rows only (same group key), its groups dealt round-robin in sorted order
 *     into at most K_INNER folds, so no group ever straddles an inner fold;
 *   • the recording-grouped 5-fold schemes (sex, shortcut checks) are splits.js
 *     `cvFolds(rows, 'track')` with the row key set to the recording, i.e. the
 *     recording is hashed to a fold and never split.
 * The evaluator never builds a fold of its own; it reads these.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const { spawn } = require('child_process');
const D = require('./benchmark-data');
const F = require('./benchmark-f0');
const E = require('./benchmark-eval');
const T = require('./transit-f0');
const S = require('./splits');
const { buckets } = require('./benchmark');
const MVF = require('../multivariate/features');

const K_INNER = 5;
const SETS = ['humbugdb', 'humbugdb-github', 'humbug-platform', 'abuzz', 'biodcase'];
const VERSION = crypto.createHash('sha1').update(JSON.stringify([F.TONAL, T.F0, MVF.MV, MVF.VARIANTS, 'mv-1'])).digest('hex').slice(0, 10);
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const SCRATCH = process.env.MV_SCRATCH || path.join(os.tmpdir(), 'mn-multivariate');

// ── items ────────────────────────────────────────────────────────────────
// Every source of the nine species. Where a HumBugDB clip exists both as a
// Zenodo file and as a segment of a MozzBNN copy (the three CDC culture
// recordings and Oxford R4), the MozzBNN segment is used: it is read with its
// whole recording's stationary-line mask (Part C's handling of the CDC
// 284.5 Hz room line) and carries splits.js's recording id.
function items(cap = 1000) {
  const notes = [], all = [];
  for (const n of SETS) for (const it of D.ADAPTERS[n](notes)) all.push(it);
  const gh = new Set(all.filter(it => it.dataset === 'humbugdb-github').map(it => it.humbugId));
  let out = all.filter(it => !(it.dataset === 'humbugdb' && gh.has(it.humbugId)));
  out = out.filter(it => D.albert9(it.label) && it.sensor !== 'optical');
  // BioDCASE: seeded subset of ≤ cap clips per species × domain (benchmark.js's sampler).
  const R = require('../lib/dsp').rng(20261206), by = new Map();
  for (const it of out) { const k = it.dataset === 'biodcase' ? `${it.dataset}|${it.label}|${it.sex}|${it.site}` : `all:${it.id}`; if (!by.has(k)) by.set(k, []); by.get(k).push(it); }
  const keep = new Set();
  for (const v of by.values()) {
    const a = v.slice();
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(R.u() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    a.slice(0, cap).forEach(it => keep.add(it));
  }
  const before = out.length;
  out = out.filter(it => keep.has(it));
  notes.push(`nine species: ${before} clips; BioDCASE capped at ${cap} per species × domain → ${out.length}`);
  return { items: out, notes };
}

// ── measurement ──────────────────────────────────────────────────────────
function measure(it) {
  const t = it.load();
  if (!t.x || !t.x.length) return { f0: null, reason: 'empty' };
  const r = F.clipF0(t.x, t.sr, { lineMask: t.lineMask });
  const out = { f0: r.f0, nConfident: r.nConfident, reason: r.reason, sr: t.sr, durationS: t.x.length / t.sr };
  if (!r.f0) return out;
  // The waveform the features see: Part C's notch of the recording's stationary lines.
  const x = t.lineMask && t.lineMask.some(Boolean) ? F.notch(t.x, t.sr, F.lineFreqs(t.lineMask, t.sr)) : t.x;
  const m = MVF.clipFeatures(x, t.sr, r.f0);
  out.mvOk = m.ok; out.mvReason = m.reason || null; out.nVoiced = m.nVoiced; out.nSegments = m.nSegments;
  if (m.ok) out.feats = MVF.ALL_FEATURES.map(k => (Number.isFinite(m.features[k]) ? +m.features[k].toPrecision(6) : null));
  return out;
}

function worker(listFile, cap) {
  const want = new Set(JSON.parse(fs.readFileSync(listFile, 'utf8')));
  for (const it of items(cap).items) {
    if (!want.has(it.id)) continue;
    let r;
    try { r = measure(it); } catch (e) { r = { f0: null, reason: 'error: ' + e.message }; }
    process.stdout.write(JSON.stringify({ id: it.id, ...r }) + '\n');
  }
}

async function measureAll(list, cap, jobs) {
  const dir = opt('--cache', path.join(SCRATCH, 'cache'));
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `mv-${VERSION}.jsonl`), cache = new Map();
  if (fs.existsSync(file)) for (const l of fs.readFileSync(file, 'utf8').split('\n')) if (l.trim()) { const r = JSON.parse(l); cache.set(r.id, r); }
  const todo = list.map((_, i) => i).filter(i => !cache.has(list[i].id));
  if (todo.length) {
    process.stderr.write(`measuring ${todo.length} of ${list.length} clips with ${jobs} worker(s); cache ${file}\n`);
    const parts = buckets(todo.map(i => list[i]), jobs).map(b => b.map(j => todo[j]));
    await Promise.all(parts.map((part, p) => new Promise((res, rej) => {
      if (!part.length) return res();
      const lf = path.join(dir, `todo-${process.pid}-${p}.json`);
      fs.writeFileSync(lf, JSON.stringify(part.map(i => list[i].id)));
      const c = spawn(process.execPath, [__filename, '--worker', lf, '--biodcase-cap', String(cap)], { stdio: ['ignore', 'pipe', 'inherit'] });
      let buf = '', n = 0;
      c.stdout.on('data', d => {
        buf += d; let k;
        while ((k = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, k); buf = buf.slice(k + 1);
          if (!line.trim()) continue;
          fs.appendFileSync(file, line + '\n'); const r = JSON.parse(line); cache.set(r.id, r);
          if (++n % 500 === 0) process.stderr.write(`  worker ${p}: ${n}/${part.length}\n`);
        }
      });
      c.on('close', code => { fs.rmSync(lf, { force: true }); code ? rej(new Error(`worker ${p} exited ${code}`)) : res(); });
    })));
  }
  return list.map(it => cache.get(it.id) || { f0: null, reason: 'not measured' });
}

// ── folds ────────────────────────────────────────────────────────────────
// Outer leave-one-group-out folds over `idx` (row indices) by key, with inner
// folds over each fold's training rows. → { groups, names, outer[], inner[][] }
// outer[j]: fold index of row idx[j]; inner[k][j]: inner fold of row idx[j]
// when fold k is held out (−1 for the held-out rows themselves).
function logoScheme(rows, idx, key) {
  const its = idx.map(i => rows[i]);
  const folds = E.groupFolds(its, key);
  if (!E.foldsRespectGroups(its, key, folds)) throw new Error('outer fold leaks a group');
  const outer = new Array(its.length).fill(-1);
  folds.forEach((f, k) => f.test.forEach(j => { outer[j] = k; }));
  const inner = folds.map(f => {
    const v = new Array(its.length).fill(-1);
    const cv = S.cvFolds(f.train.map(j => ({ kind: 'real', rec: String(key(its[j])) })), 'recording');
    const K = Math.min(K_INNER, cv.K);
    f.train.forEach(j => { v[j] = cv.of({ kind: 'real', rec: String(key(its[j])) }) % K; });
    return v;
  });
  return { names: folds.map(f => f.group), outer, inner, groups: its.map(it => String(key(it))) };
}

// Recording-grouped K-fold (splits.js cvFolds 'track' keyed by recording):
// outer = the hash fold; inner for fold k = the other hash folds.
function hashScheme(rows, idx, key) {
  const its = idx.map(i => rows[i]);
  const cv = S.cvFolds(its.map(it => ({ key: String(key(it)) })), 'track');
  const outer = its.map(it => cv.of({ key: String(key(it)) }));
  const names = cv.names.filter((_, k) => outer.includes(k));
  const inner = cv.names.map((_, k) => outer.map(o => (o === k ? -1 : (o < k ? o : o - 1))));
  return { names: cv.names, outer, inner, groups: its.map(it => String(key(it))), present: names };
}

// The Part C comparator on one scheme and task: GaussianF0 fitted on the
// fold's training rows, predicted on its test rows.
function comparator(rows, idx, scheme, label) {
  const pred = new Array(idx.length).fill(null), ll = new Array(idx.length).fill(null);
  const K = Math.max(...scheme.outer) + 1;
  for (let k = 0; k < K; k++) {
    const tr = [], te = [];
    scheme.outer.forEach((o, j) => (o === k ? te : tr).push(j));
    if (!te.length || !tr.length) continue;
    const m = new E.GaussianF0().fit(tr.map(j => rows[idx[j]].f0), tr.map(j => label(rows[idx[j]])));
    for (const j of te) {
      pred[j] = m.predict(rows[idx[j]].f0);
      ll[j] = Object.fromEntries(m.logLik(rows[idx[j]].f0).map(r => [r.c, +r.ll.toFixed(6)]));
    }
  }
  return { pred, ll };
}

async function main() {
  if (args[0] === '--worker') return worker(args[1], +opt('--biodcase-cap', 1000));
  const cap = +opt('--biodcase-cap', 1000), jobs = Math.max(1, +opt('--jobs', 4));
  const { items: list, notes } = items(cap);
  const meas = await measureAll(list, cap, jobs);
  const rows = list.map((it, i) => {
    const m = meas[i], sp = D.albert9(it.label);
    return { id: it.id, set: it.dataset === 'biodcase' ? 'B' : 'A', dataset: it.dataset, species: sp, genus: it.genus,
      sex: it.sex || null, site: it.site, device: it.device || 'unknown', recording: `${it.dataset}|${it.recording}`,
      sr: m.sr || null, durationS: m.durationS || null, f0: m.f0 || null, f0Reason: m.reason || null,
      mvOk: !!m.mvOk, mvReason: m.mvReason || null, nVoiced: m.nVoiced || 0, feats: m.feats || null };
  });
  // Coverage (no scores).
  const cov = {};
  for (const set of ['A', 'B']) {
    const r = rows.filter(q => q.set === set);
    cov[set] = { clips: r.length, withF0: r.filter(q => q.f0).length, withBoth: r.filter(q => q.f0 && q.mvOk).length,
      recordings: new Set(r.map(q => q.recording)).size, sites: [...new Set(r.map(q => q.site))].sort(),
      f0Reasons: E.counts(r.filter(q => !q.f0).map(q => q.f0Reason || '?')), mvReasons: E.counts(r.filter(q => q.f0 && !q.mvOk).map(q => q.mvReason || '?')) };
    cov[set].f0Reasons = Object.fromEntries(cov[set].f0Reasons); cov[set].mvReasons = Object.fromEntries(cov[set].mvReasons);
  }
  for (const n of notes) console.log(`- ${n}`);
  console.log(JSON.stringify(cov, null, 1));
  if (args.includes('--coverage-only')) return;

  // Evaluable rows: both the Part C f0 and the features exist.
  const ok = rows.map((q, i) => (q.f0 && q.mvOk ? i : -1)).filter(i => i >= 0);
  const A = ok.filter(i => rows[i].set === 'A'), B = ok.filter(i => rows[i].set === 'B');
  const labelled = (d) => d && !/^(unknown|)$/i.test(String(d).trim());
  const multi = (idx, key) => {
    const sp = new Map();
    for (const i of idx) { const g = key(rows[i]); if (!sp.has(g)) sp.set(g, new Set()); sp.get(g).add(rows[i].species); }
    return idx.filter(i => sp.get(key(rows[i])).size >= 2);
  };
  const Adev = A.filter(i => labelled(rows[i].device));
  const sexA = A.filter(i => rows[i].sex);
  const plan = {
    'a-site': [A, r => r.site, logoScheme], 'b-domain': [B, r => r.site, logoScheme], 'c-device': [Adev, r => r.device, logoScheme],
    'a2-site-multi': [multi(A, r => r.site), r => r.site, logoScheme], 'c2-device-multi': [multi(Adev, r => r.device), r => r.device, logoScheme],
    'sex-ifakara': [sexA.filter(i => rows[i].site === 'Ifakara' && rows[i].device === 'tascam'), r => r.recording, hashScheme],
    'sex-all': [sexA, r => r.recording, hashScheme],
    'shortcut-a': [A, r => r.recording, hashScheme], 'shortcut-b': [B, r => r.id, hashScheme],
  };
  const schemes = {}, comp = {};
  for (const [name, [idx, key, build]] of Object.entries(plan)) {
    if (!idx.length) continue;
    const s = build(rows, idx, key);
    schemes[name] = { rows: idx, ...s };
    const tasks = name.startsWith('sex') ? { sex: r => r.sex } : name.startsWith('shortcut') ? {} : { species: r => r.species, genus: r => r.genus };
    comp[name] = {};
    for (const [t, lab] of Object.entries(tasks)) comp[name][t] = comparator(rows, idx, s, lab);
  }
  const table = { version: VERSION, generated: new Date().toISOString(), featureNames: MVF.ALL_FEATURES, variants: MVF.VARIANTS,
    mv: MVF.MV, tonal: F.TONAL, kInner: K_INNER, biodcaseCap: cap, notes, coverage: cov, rows, schemes, comparator: comp };
  const out = opt('--out', path.join(SCRATCH, `table-${VERSION}.json`));
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(table));
  console.log(`table: ${out} (${rows.length} rows; schemes ${Object.keys(schemes).map(k => `${k} ${schemes[k].rows.length}`).join(', ')})`);
}

if (require.main === module) main().catch(e => { console.error(e); process.exit(1); });
module.exports = { items, measure, logoScheme, hashScheme, comparator, K_INNER, VERSION };
