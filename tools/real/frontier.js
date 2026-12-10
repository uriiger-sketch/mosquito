#!/usr/bin/env node
'use strict';
/*
 * Recall / false-alarm FRONTIER of an engine structure on real recordings,
 * with the operating point chosen without the held-out site
 * (docs/REAL_DATA.md, "Fourth round"; the rule was written before any number).
 *
 *   node tools/real/frontier.js record <dir> --struct NAME [--cfg '{"MAX_TRACKS":8}'] [--sens 0,1,2,3] [--jobs 4]
 *   node tools/real/frontier.js validate <dir> --family SPEC --n 6 [--models bus-stop,drc]   # fold models, taken in turn
 *   node tools/real/frontier.js score <dir> --family SPEC [--jobs 4]
 *   node tools/real/frontier.js choose <dir> --families NAME,NAME,… [--budgets 10,30,60] [--json out.json]
 *        (NAME may be A+B: the union of two families' points, the structure then chosen on the dev sites too)
 *   node tools/real/frontier.js configs <dir> --families NAME,… --out <dir2>     # chosen points as tune.js sweeps
 *
 * A STRUCTURE is a set of constants that changes which tracks exist (tracker
 * constants: MAX_TRACKS, TRACK_BLANK_S, BLANK_KEEP_W, …). It needs its own
 * engine passes: `record` runs the engine once per (sensitivity, recording)
 * with the burst path held open (burst-choose.js traceRun) and stores what the
 * burst path saw. A FAMILY is a structure plus how the burst path uses those
 * tracks: SPEC = name:struct:ep:Ms:folds.json[:cfgJSON], e.g.
 *   B0:base:0:1:$O/folds-loso.json            today's engine
 *   E:base:1:1,3:$O/folds-loso.json           BURST_EPISODE 1, BURST_MIN_FR in {1, 3}
 *   ET:T:1:1,3:$O/B/T/folds-loso.json:{"MAX_TRACKS":8,"TRACK_BLANK_S":1.5}
 * (cfgJSON = the structure's constants, for validate and configs; `score`
 * writes the SPEC beside its results, so `choose` needs only the name).
 *
 * Operating points (the same for every family): sensitivity label 0 (label 1
 * with TAU_BASE 24: τ = 16.8), 1, 2, 3 (the lock path and τ that levels 1, 2
 * and 3 had in the fourth round; SENS) × θ ∈ {0.5 … 0.9} × K ∈ {1 … 4} × W ∈
 * {15, 30} s × tol ∈ {0.03, 0.06} × gap ∈ {0.1, 0.3} s (K = 1 only with W 15,
 * tol 0.03), plus "burst path off"; a family multiplies them by its Ms.
 *
 * Budget Bx (x events/h) of a point on a set of recordings: background events
 * ≤ x × background hours AND background 10-s windows with a detection ≤ 2.5 ×
 * that. The second clause is there because the event counter (tune.js
 * countEvents) merges detections of one genus less than 60 s apart, so a
 * detector that fires all the time shows few events; 2.5 windows per event
 * is what sensitivity 1 shows today (75 windows, 31 events).
 *
 * Nested choice: per leave-one-site-out fold, with the fold's plausibility
 * model, the within-budget point with the most pitch-matched windows (CDC +
 * field) on the fold's five dev sites; ties → fewer dev background events,
 * fewer dev background windows, the more conservative point (no point within
 * budget → the one with the fewest background windows). That point is
 * scored on the held-out site; pooled over the six folds this is the family's
 * held-out frontier value at the budget. `choose` also prints the in-sample
 * frontier (chosen on all nine recordings, each scored by the model that
 * never saw it): an upper bound, for picking operating points, not a result.
 *
 * The replay is burst-choose.js's (validated against the engine there and
 * here: `validate` compares it with tune.js running the engine).
 */
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const H = require('../../tests/helpers');
const S = require('./splits');
const T = require('./tune');
const B = require('./burst-choose');

// Sensitivity labels of the grid → engine configuration.
// Written out as constants (lock-path quorum and CUSUM threshold τ = TAU_BASE at
// level 3's scale of 1): labels 1 and 2 are what levels 1 and 2 were when the
// traces were recorded; since the ladder of the fifth round levels 0-3 all use
// label 3's lock path, so `level` alone no longer says it.
const SENS = {
  0: { level: 3, VOTE_S: 1.2, VOTE_ON: 0.55, Z_MOD: 1.5, TAU_BASE: 24 * 0.70 },
  1: { level: 3, VOTE_S: 1.2, VOTE_ON: 0.55, Z_MOD: 1.5, TAU_BASE: 30 * 0.70 },
  2: { level: 3, VOTE_S: 1.5, VOTE_ON: 0.6, Z_MOD: 2.0, TAU_BASE: 30 * 0.85 },
  3: { level: 3, VOTE_S: 2.0, VOTE_ON: 0.7, Z_MOD: 2.0, TAU_BASE: 30 },
};
const THETAS = [0.5, 0.6, 0.7, 0.8, 0.9], KS = [1, 2, 3, 4], WS = [15, 30];
const BUDGETS = [10, 30, 60], WIN_PER_EVENT = 2.5;

function burstGrid(Ms) {
  const out = [{ K: 0 }];
  for (const M of Ms) for (const gap of B.GAPS) for (const theta of THETAS) for (const K of KS) for (const W of WS) for (const tol of B.TOLS) {
    if (K === 1 && (W !== 15 || tol !== 0.03)) continue;
    out.push({ theta, K, W, tol, gap, M });
  }
  return out;
}
// Every point of a family: { s, g } with g a burst-choose point (ep and M set).
function points(fam) {
  const out = [];
  for (const s of Object.keys(SENS).map(Number)) for (const g of burstGrid(fam.Ms)) out.push({ s, g: g.K ? { ...g, ep: fam.ep } : g });
  return out;
}
const keyOf = (pt) => `S${pt.s} ${B.keyOf(pt.g)}`;
// The tune.js configuration of a point (structure constants included).
const cfgOf = (fam, pt) => ({ ...SENS[pt.s], ...(fam.cfg || {}), ...B.toCfg(pt.g) });

function parseFamily(spec) {
  const m = /^([^:]+):([^:]+):([01]):([\d,]+):([^:]+)(?::(.*))?$/.exec(spec);
  if (!m) throw new Error(`family spec name:struct:ep:Ms:folds.json[:cfgJSON] (got ${spec})`);
  return { name: m[1], struct: m[2], ep: +m[3], Ms: m[4].split(',').map(Number), plaus: m[5], cfg: m[6] ? JSON.parse(m[6]) : {} };
}

// ── record ────────────────────────────────────────────────────────────────
const base = (dir, struct, s, recId) => path.join(dir, struct, `S${s}-${recId}`);
function recordOne(dir, struct, s, rec, cfg) {
  const { level, ...extra } = SENS[s];
  const tr = B.traceRun(level, { ...extra, ...cfg }, B.recordingSource(rec));
  const b = base(dir, struct, s, rec.id);
  fs.writeFileSync(b + '.x64', Buffer.from(tr.x.buffer, tr.x.byteOffset, tr.x.byteLength));
  const { x, callMask, exclMask, lockAt, ...m } = tr;
  fs.writeFileSync(b + '.json', JSON.stringify({ ...m, rec: rec.id, sens: s }));
  return `${struct} S${s} ${rec.id}: ${tr.n} frames, ${tr.rows.length} scored track-frames`;
}
function loadTrace(dir, struct, s, recId) {
  const b = base(dir, struct, s, recId);
  const m = JSON.parse(fs.readFileSync(b + '.json', 'utf8')), buf = fs.readFileSync(b + '.x64');
  return B.prepTrace(m, new Float64Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)));
}

// ── score: every point of a family on every recording under every fold model ──
// Compact result of one recording at one point (tune.js scoreRecording fields).
const FIELDS = ['events', 'windowsDetected', 'detectedWindows', 'f0MatchedWindows', 'octaveOnlyWindows', 'octaveHalfWindows'];
function scoreModel(dir, fam, foldName) {
  const model = B.readModels(fam.plaus)[foldName], pts = points(fam), labels = T.labelsFor();
  const out = { fold: foldName, recs: {}, res: [] };
  const per = S.RECORDINGS.map(rec => {
    const idf = B.identifier(rec), traces = {}, sc = {}, bm = new Map();
    for (const s of Object.keys(SENS)) { traces[s] = loadTrace(dir, fam.struct, s, rec.id); sc[s] = B.scores(traces[s], model); }
    return { rec, idf, traces, sc, bm };
  });
  pts.forEach((pt, pi) => {
    const row = [];
    for (const q of per) {
      const tr = q.traces[pt.s], g = pt.g;
      const r = B.scoreRecording(q.rec, B.replayDets(tr, g.K ? q.sc[pt.s] : null, g, q.idf), labels);
      if (pi === 0) out.recs[q.rec.id] = { kind: q.rec.kind, site: q.rec.site, hours: r.hours, windows: r.windows, audibleWindows: r.audibleWindows || 0 };
      row.push(FIELDS.map(k => r[k] || 0));
    }
    out.res.push(row);
  });
  return out;
}

// ── choose ────────────────────────────────────────────────────────────────
// Sum the compact results of a point over a set of recordings (by index).
function agg(fam, sc, pi, recIdx) {
  const a = { cdc: 0, field: 0, cdcN: 0, fieldN: 0, cdcAny: 0, fieldAny: 0, cdcOct: 0, fieldOct: 0, fieldHalf: 0, bgEv: 0, bgWin: 0, bgWinN: 0, bgH: 0, fieldEv: 0, cdcEv: 0, per: {} };
  for (const [ri, foldName] of recIdx) {
    const rec = S.RECORDINGS[ri], meta = sc[foldName].recs[rec.id], v = sc[foldName].res[pi][ri];
    if (rec.kind === 'background') { a.bgEv += v[0]; a.bgWin += v[1]; a.bgWinN += meta.windows; a.bgH += meta.hours; a.per[rec.id] = `${v[0]} ev, ${v[1]}/${meta.windows} w`; }
    else {
      const c = rec.kind === 'mosquito' ? 'cdc' : 'field';
      a[c] += v[3]; a[c + 'N'] += meta.audibleWindows; a[c + 'Any'] += v[2]; a[c + 'Oct'] += v[4]; a[c + 'Ev'] += v[0];
      if (c === 'field') a.fieldHalf += v[5];
      a.per[rec.id] = `${v[3]}/${meta.audibleWindows} (any ${v[2]}, oct ${v[4]})`;
    }
  }
  a.k = a.cdc + a.field; a.n = a.cdcN + a.fieldN;
  return a;
}
const within = (a, x) => a.bgEv <= x * a.bgH + 1e-9 && a.bgWin <= WIN_PER_EVENT * x * a.bgH + 1e-9;
// Larger = more conservative.
function cons(pt) {
  const g = pt.g;
  return g.K === 0 ? [pt.s, 1, 0, 0, 0, 0, 0, 0] : [pt.s, 0, g.theta, g.K, g.M || 1, -g.W, -g.tol, g.gap];
}
function cmpCons(p, q) { const x = cons(p), y = cons(q); for (let j = 0; j < x.length; j++) if (x[j] !== y[j]) return y[j] - x[j]; return 0; }
// Best within-budget point on recIdx; rows = [{ pi, a }].
function best(pts, rows, x) {
  const ok = rows.filter(r => within(r.a, x));
  const ord = (p, q) => (q.a.k - p.a.k) || (p.a.bgEv - q.a.bgEv) || (p.a.bgWin - q.a.bgWin) || cmpCons(pts[p.pi], pts[q.pi]);
  if (ok.length) return { ...ok.sort(ord)[0], met: true };
  // Nothing within budget: the point with the fewest background WINDOWS with a
  // detection, then events (the event count alone would pick a point that fires
  // all the time: countEvents merges its detections into a handful of events).
  return { ...rows.slice().sort((p, q) => (p.a.bgWin - q.a.bgWin) || (p.a.bgEv - q.a.bgEv) || (q.a.k - p.a.k) || cmpCons(pts[p.pi], pts[q.pi]))[0], met: false };
}

function loadScores(dir, name) {
  const d = path.join(dir, 'scores', name), fam = JSON.parse(fs.readFileSync(path.join(d, 'family.json'), 'utf8')), sc = {};
  for (const f of S.folds('loso')) sc[f.name] = JSON.parse(fs.readFileSync(path.join(d, `${f.name}.json`), 'utf8'));
  return { fam, sc, pts: points(fam) };
}

// name: a family, or "A+B+…": the union of their points (the structure is then
// one more thing the dev-side choice picks).
function chooseFamily(dir, name, budgets = BUDGETS) {
  const members = name.split('+').map(n => loadScores(dir, n)), folds = S.folds('loso');
  // Every point of the (union) family: its member, its index there.
  const all = members.flatMap(m => m.pts.map((pt, pi) => ({ m, pi, pt, key: (members.length > 1 ? m.fam.name + ' ' : '') + keyOf(pt), cfg: cfgOf(m.fam, pt) })));
  const idx = (ids) => ids.map(id => S.RECORDINGS.findIndex(r => r.id === id));
  const rowsOn = (recIdx) => all.map((p, pi) => ({ pi, a: agg(p.m.fam, p.m.sc, p.pi, recIdx) }));
  const pts = all.map(p => p.pt);
  const out = { family: members.length > 1 ? { name, members: members.map(m => m.fam) } : members[0].fam, points: all.length, budgets: {} };
  // Every recording scored by the model of the fold that held its site out.
  const own = S.RECORDINGS.map((r, ri) => [ri, r.site]), ownRows = rowsOn(own);
  const devRows = folds.map(f => rowsOn(idx(f.dev).map(ri => [ri, f.name])));
  for (const x of budgets) {
    const perFold = [];
    folds.forEach((f, fi) => {
      const tst = idx(f.test).map(ri => [ri, f.name]), b = best(pts, devRows[fi], x), p = all[b.pi];
      perFold.push({ fold: f.name, key: p.key, family: p.m.fam.name, point: p.pt, cfg: p.cfg, met: b.met,
                     dev: { k: b.a.k, n: b.a.n, bgEv: b.a.bgEv, bgWin: b.a.bgWin, bgH: +b.a.bgH.toFixed(3) }, test: agg(p.m.fam, p.m.sc, p.pi, tst) });
    });
    // Pool the held-out sides.
    const h = { cdc: 0, field: 0, cdcN: 0, fieldN: 0, cdcAny: 0, fieldAny: 0, cdcOct: 0, fieldOct: 0, fieldHalf: 0, bgEv: 0, bgWin: 0, bgWinN: 0, bgH: 0, fieldEv: 0, cdcEv: 0, per: {} };
    for (const p of perFold) for (const k of Object.keys(h)) { if (k === 'per') Object.assign(h.per, p.test.per); else h[k] += p.test[k]; }
    h.k = h.cdc + h.field; h.n = h.cdcN + h.fieldN;
    const ins = best(pts, ownRows, x), ip = all[ins.pi];
    out.budgets[x] = { heldOut: h, perFold, inSample: { key: ip.key, family: ip.m.fam.name, point: ip.pt, cfg: ip.cfg, met: ins.met, ...ins.a } };
  }
  // The in-sample frontier as a curve: for every background-event count, the
  // best pitch-matched count at or below it (windows clause at 2.5 × the count).
  const curve = [];
  for (const ev of [2, 5, 8, 11, 16, 22, 27, 33, 44, 55, 66]) {
    const c = ownRows.filter(r => r.a.bgEv <= ev && r.a.bgWin <= WIN_PER_EVENT * ev).sort((p, q) => (q.a.k - p.a.k) || (p.a.bgEv - q.a.bgEv) || (p.a.bgWin - q.a.bgWin) || cmpCons(pts[p.pi], pts[q.pi]))[0];
    if (c) curve.push({ maxEvents: ev, key: all[c.pi].key, cfg: all[c.pi].cfg, k: c.a.k, cdc: c.a.cdc, field: c.a.field, bgEv: c.a.bgEv, bgWin: c.a.bgWin });
  }
  out.inSampleCurve = curve;
  return out;
}

const pc = (k, n) => (n ? (100 * k / n).toFixed(1) : 'n/a') + ' %';
function markdown(results, budgets = BUDGETS) {
  const L = [];
  for (const x of budgets) {
    L.push(`\n### B${x}: held out (point chosen per fold on the five other sites)\n`);
    L.push('| Family | CDC + field pitch-matched | CDC | Field | Any pitch (CDC / field) | Octave-only (CDC / field, of which ½×) | Background events (/h) | Chance (background windows) | Budget met on dev (folds) |');
    L.push('|---|---|---|---|---|---|---|---|---|');
    for (const r of results) {
      const h = r.budgets[x].heldOut;
      L.push(`| ${r.family.name} | ${h.k}/${h.n} = ${pc(h.k, h.n)} | ${h.cdc}/${h.cdcN} | ${h.field}/${h.fieldN} | ${h.cdcAny} / ${h.fieldAny} | ${h.cdcOct} / ${h.fieldOct} (${h.fieldHalf}) | ${h.bgEv} (${(h.bgEv / h.bgH).toFixed(1)}) | ${h.bgWin}/${h.bgWinN} = ${pc(h.bgWin, h.bgWinN)} | ${r.budgets[x].perFold.filter(p => p.met).length}/6 |`);
    }
    L.push(`\nChosen points, B${x}:\n`);
    for (const r of results) for (const p of r.budgets[x].perFold)
      L.push(`- ${r.family.name}, ${p.fold} held out: ${p.key} (dev ${p.dev.k}/${p.dev.n}, ${p.dev.bgEv} events and ${p.dev.bgWin} windows in ${p.dev.bgH} h${p.met ? '' : ', BUDGET NOT MET'}) → ${Object.entries(p.test.per).map(([k, v]) => `${k} ${v}`).join('; ')}`);
    L.push(`\nIn sample (chosen on all nine recordings; an upper bound), B${x}:\n`);
    for (const r of results) { const i = r.budgets[x].inSample; L.push(`- ${r.family.name}: ${i.key} → ${i.k}/${i.n} (CDC ${i.cdc}, field ${i.field}), ${i.bgEv} events, ${i.bgWin}/${i.bgWinN} windows${i.met ? '' : ' (budget not met)'}`); }
  }
  L.push('\n### In-sample frontier (best pitch-matched windows of 304 at or below a number of background events, with no more than 2.5 background windows per event allowed)\n');
  L.push('| Background events ≤ | ' + results.map(r => r.family.name).join(' | ') + ' |');
  L.push('|---|' + results.map(() => '---').join('|') + '|');
  for (const ev of results[0].inSampleCurve.map(c => c.maxEvents))
    L.push(`| ${ev} | ` + results.map(r => { const c = r.inSampleCurve.find(q => q.maxEvents === ev); return c ? `${c.k} (${c.cdc} + ${c.field}; ${c.bgEv} ev, ${c.bgWin} w) ${c.key}` : '—'; }).join(' | ') + ' |');
  return L.join('\n');
}

// ── validate: replay vs the engine ────────────────────────────────────────
function validate(dir, fam, n, modelNames) {
  const models = B.readModels(fam.plaus), pts = points(fam).filter(p => p.g.K), labels = T.labelsFor();
  // A deterministic spread over the grid (a fixed pseudo-random sequence).
  const pick = [];
  for (let j = 0, z = 12345; j < n; j++) { z = (z * 1103515245 + 12345) % 2147483648; pick.push(pts[Math.floor(z / 2147483648 * pts.length)]); }
  let bad = 0, tot = 0;
  const memo = new Map(), trace = (s, id) => { const k = `${s}|${id}`; if (!memo.has(k)) memo.set(k, loadTrace(dir, fam.struct, s, id)); return memo.get(k); };
  // Point j is checked under model j mod (number of models), on every recording.
  for (const [j, pt] of pick.entries()) for (const rec of S.RECORDINGS) {
    const mName = modelNames[j % modelNames.length], tr = trace(pt.s, rec.id), model = models[mName];
    const got = B.scoreRecording(rec, B.replayDets(tr, B.scores(tr, model), pt.g, B.identifier(rec)), labels);
    const want = T.evaluateRecording(rec, { ...cfgOf(fam, pt), PLAUS_MODEL: model }, labels);
    const same = JSON.stringify(got) === JSON.stringify(want);
    tot++; if (!same) bad++;
    console.log(`${same ? 'same' : 'DIFF'}  ${fam.name}  model ${mName}  ${keyOf(pt)}  ${rec.id}: events ${got.events}/${want.events}` +
                (rec.kind !== 'background' ? `  f0-matched ${got.f0MatchedWindows}/${want.f0MatchedWindows} of ${want.audibleWindows}` : `  windows ${got.windowsDetected}/${want.windowsDetected}`));
  }
  console.log(`\n${tot - bad} of ${tot} recording × point × model comparisons identical (replay / engine)`);
  return bad === 0;
}

// ── CLI ───────────────────────────────────────────────────────────────────
function pool(work, jobs, argsOf) {
  let next = 0;
  const run = () => new Promise((res, rej) => {
    const go = () => {
      if (next >= work.length) return res();
      const w = work[next++];
      const c = spawn(process.execPath, [__filename, ...argsOf(w)], { stdio: ['ignore', 'pipe', 'inherit'] });
      let o = ''; c.stdout.on('data', d => { o += d; });
      c.on('close', code => { if (code) return rej(new Error(`${argsOf(w).join(' ')} exited ${code}`)); process.stderr.write(o); go(); });
    };
    go();
  });
  return Promise.all(Array.from({ length: jobs }, run));
}

function main() {
  const [cmd, dir, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  if (!cmd || !dir) { console.error('usage: frontier.js record|validate|score|choose|configs <dir> … (see header)'); process.exit(2); }
  const jobs = +opt('--jobs', 4);
  if (cmd === 'record-one') {
    console.log(recordOne(dir, opt('--struct'), +opt('--s'), S.recording(opt('--rec')), JSON.parse(opt('--cfg', '{}'))));
    return;
  }
  if (cmd === 'record') {
    const struct = opt('--struct'), cfg = opt('--cfg', '{}'), sens = opt('--sens', Object.keys(SENS).join(',')).split(',').map(Number);
    fs.mkdirSync(path.join(dir, struct), { recursive: true });
    fs.writeFileSync(path.join(dir, struct, 'struct.json'), JSON.stringify({ struct, cfg: JSON.parse(cfg), sens: SENS }));
    // Longest recordings first, so the jobs end together.
    const work = sens.flatMap(s => S.RECORDINGS.map(r => [s, r.id]));
    pool(work, jobs, ([s, id]) => ['record-one', dir, '--struct', struct, '--s', String(s), '--rec', id, '--cfg', cfg])
      .then(() => console.error('recorded'), e => { console.error(e); process.exit(1); });
    return;
  }
  if (cmd === 'validate') {
    const fam = parseFamily(opt('--family'));
    process.exit(validate(dir, fam, +opt('--n', 6), opt('--models', 'bus-stop,drc').split(',')) ? 0 : 1);
  }
  if (cmd === 'score-one') {
    const fam = parseFamily(opt('--family')), fold = opt('--fold');
    fs.writeFileSync(path.join(dir, 'scores', fam.name, `${fold}.json`), JSON.stringify(scoreModel(dir, fam, fold)));
    console.log(`${fam.name} ${fold}: ${points(fam).length} points`);
    return;
  }
  if (cmd === 'score') {
    const spec = opt('--family'), fam = parseFamily(spec);
    fs.mkdirSync(path.join(dir, 'scores', fam.name), { recursive: true });
    fs.writeFileSync(path.join(dir, 'scores', fam.name, 'family.json'), JSON.stringify(fam));
    pool(S.folds('loso').map(f => f.name), jobs, (fold) => ['score-one', dir, '--family', spec, '--fold', fold])
      .then(() => console.error('scored'), e => { console.error(e); process.exit(1); });
    return;
  }
  if (cmd === 'choose' || cmd === 'configs') {
    const budgets = opt('--budgets', null) ? opt('--budgets').split(',').map(Number) : BUDGETS;
    const results = opt('--families').split(',').map(n => chooseFamily(dir, n, budgets));
    if (cmd === 'configs') {
      // One tune.js sweep per family and fold: the fold's chosen points, in the
      // order of the budgets (a union family is not written: its members' models differ).
      const out = opt('--out'); fs.mkdirSync(out, { recursive: true });
      for (const r of results) for (const f of S.folds('loso')) {
        if (r.family.members) continue;
        const cfgs = budgets.map(x => r.budgets[x].perFold.find(p => p.fold === f.name).cfg);
        fs.writeFileSync(path.join(out, `${r.family.name}-${f.name}.json`), JSON.stringify(cfgs));
      }
      return;
    }
    if (opt('--json', null)) fs.writeFileSync(opt('--json'), JSON.stringify(results, null, 1));
    console.log(markdown(results, budgets));
    return;
  }
  console.error(`unknown command ${cmd}`); process.exit(2);
}

if (require.main === module) main();
module.exports = { SENS, BUDGETS, WIN_PER_EVENT, burstGrid, points, keyOf, cfgOf, parseFamily, agg, within, best, cmpCons, loadScores };
