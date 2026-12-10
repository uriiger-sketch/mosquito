#!/usr/bin/env node
'use strict';
/*
 * Choose the burst operating points of each sensitivity level (MN_LEVELS:
 * BURST_THETA, BURST_K, BURST_W_S, BURST_TOL, BURST_GAP_S) WITHOUT the
 * held-out site — the protocol stated in docs/REAL_DATA.md ("Burst operating
 * points chosen without the held-out site"), before any of its numbers.
 * That was the second round. Since the fifth (tools/real/ladder.js on the
 * points of tools/real/frontier.js, which replays with this file's functions)
 * levels 0, 1 and 3 carry episode points outside this file's grid, and
 * `--levels` means the levels as they are now; the second round's numbers
 * reproduce from the checkout named in docs/REAL_DATA.md, "Reproduce".
 *
 *   node tools/real/burst-choose.js record <dir> [--levels 1,2,3,4] [--cfg '{"F_LO":225}'] [--jobs 4]
 *   node tools/real/burst-choose.js validate <dir> --plaus <folds.json|model.json> [--fold NAME]
 *        [--levels 1,2,3,4] [--points shipped|grid-sample] [--cfg JSON]
 *   node tools/real/burst-choose.js choose <dir> --loso folds-loso.json [--devtest folds.json]
 *        [--synth] [--cfg JSON] [--json out.json]
 *
 * Why a replay. Scoring 105 points × 4 levels × 8 plausibility models with
 * the engine would take days. Nothing in the engine but the burst path reads
 * the BURST_* constants or the plausibility model (MosquitoClassifier: the lock
 * path, the tracker and the tone log do not), so `record` runs the engine ONCE
 * per level and recording with the burst path held open — every eligible
 * track scored on every frame (θ above 1), the intermittency rule off (gap 0),
 * nothing accumulated — and stores what the burst path would have seen:
 *   • the lock path's detections of every frame (track, f0, genus, …);
 *   • each eligible track's model features (plausVector) and instantaneous f0
 *     on every frame it is scored, in the engine's order;
 *   • for every track, the intermittency decision for each gap and tol of the
 *     grid, computed from the engine's own tone log at the frame the engine
 *     makes it;
 *   • the frames on which the engine calls _burstDetection.
 * `replay` then reproduces MosquitoClassifier's burst path for any point and
 * model (same arithmetic, same order) and tune.js's scoring (countEvents,
 * audible windows, aggregate). `validate` compares it with tune.js running
 * the engine itself; the protocol uses the replay only if they agree exactly.
 *
 * Choice (docs/REAL_DATA.md): per level, the grid point with the highest
 * pooled dev audible-window recall (CDC + field windows) whose dev
 * real-background false alarms/h ≤ BUDGET[level]; ties → lower dev false
 * alarms, then the shipped point, then the more conservative point. Level 3
 * also needs its pooled false-alarm events on the synthetic DEV seeds
 * (tools/eval --quick --split dev --only fa) ≤ the shipped level-3 point's
 * (--synth; checked down the ranking). Nested LOSO: each fold chooses on its
 * five dev sites with its own plausibility model and is scored on its held-out
 * site; `final` chooses on all six sites with the shipped weights.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, execFileSync } = require('child_process');
const H = require('../../tests/helpers');
const S = require('./splits');
const T = require('./tune');

const SR = 44100, HOP = H.HOP, N = H.N, BIN = SR / N, BINS = T.BINS, HOP_S = HOP / SR;
const OV = Math.max(1, Math.round(N / (2 * HOP)));        // frames per half window (js/detector.js _configure): BURST_MIN_FR counts half windows
const ROOT = path.join(__dirname, '..', '..');
const BUDGET = { 1: 40, 2: 20, 3: 10, 4: 5 };            // false alarms/h on dev real backgrounds
const GAPS = [0.1, 0.3], TOLS = [0.03, 0.06];
const eng = H.loadEngine();

// ── the grid (docs/REAL_DATA.md) ──────────────────────────────────────────
const GRID = [{ K: 0 }];
for (const gap of GAPS) for (const theta of [0.5, 0.6, 0.7, 0.8]) for (const K of [1, 2, 3, 4])
  for (const W of [15, 30]) for (const tol of TOLS) {
    if (K === 1 && (W !== 15 || tol !== 0.03)) continue;
    GRID.push({ theta, K, W, tol, gap });
  }
// g.ep (BURST_EPISODE) and g.M (BURST_MIN_FR) are the engine's defaults when absent (0, 1).
const keyOf = (g) => g.K === 0 ? 'off' : `θ${g.theta} K${g.K} W${g.W} tol${g.tol} gap${g.gap}` + (g.ep ? ' ep' : '') + (g.M > 1 ? ` M${g.M}` : '');
// The shipped points, read from the engine (level → point).
function shippedPoint(level) {
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
  clf.setSensitivity(level);
  const c = clf.cfg;
  return c.BURST_K > 0 ? { theta: c.BURST_THETA, K: c.BURST_K, W: c.BURST_W_S, tol: c.BURST_TOL, gap: c.BURST_GAP_S,
                           ...(c.BURST_EPISODE ? { ep: 1 } : {}), ...(c.BURST_MIN_FR > 1 ? { M: c.BURST_MIN_FR } : {}) } : { K: 0 };
}
// BURST_EPISODE and BURST_MIN_FR are always written: a level may set them
// (MN_LEVELS), and a point without them means 0 and 1, not the level's values.
const toCfg = (g) => g.K === 0 ? { BURST_K: 0 }
  : { BURST_THETA: g.theta, BURST_K: g.K, BURST_W_S: g.W, BURST_TOL: g.tol, BURST_GAP_S: g.gap,
      BURST_EPISODE: g.ep ? 1 : 0, BURST_MIN_FR: g.M > 1 ? g.M : 1 };

// ── record ────────────────────────────────────────────────────────────────
// One engine run at `level` with the burst path held open. `src` is a stream of
// analyser spectra: { n, frame(i) → Float32Array(N/2), excl(i) → bool, loc }.
// Returns the trace (in memory; `record` writes it to disk).
function traceRun(level, extra, src) {
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
  clf.setSensitivity(level);
  clf._tune({ ...extra, BURST_K: 1, BURST_THETA: 2, BURST_GAP_S: 0, BURST_EPISODE: 0, BURST_MIN_FR: 1 });   // burst path held open
  clf.setTimeOfDay('none');
  if (src.loc) clf.setLocation(src.loc[0], src.loc[1]);
  const rows = [], xs = [], bc = {}, calls = [], lock = [], trk = [], seen = new Set();
  let cur = null, i = -1;
  const plaus = clf._plausibility.bind(clf), plausP = clf._plausP.bind(clf), burstDet = clf._burstDetection.bind(clf);
  clf._plausibility = (t, o = {}) => {
    if (o.dry) {
      cur = t;
      if (t.burstCont === undefined && bc[t.id] === undefined) {
        // The engine's intermittency decision for every gap × tol of the grid,
        // from the same tone log at the same frame (js/detector.js).
        const h = t.hist[t.hist.length - 1], fNow = h ? h.f : clf._trackF0(t), birth = clf.ff.frames - t.age, out = [];
        for (const g of GAPS) for (const tol of TOLS) {
          const gap = Math.round(g / clf.hopSec);
          out.push(gap > 0 && clf._toneLog.some(e => e.fr >= birth - gap && e.fr <= birth &&
            e.items.some(q => q.id !== t.id && Math.abs(q.f - fNow) <= tol * fNow)) ? 1 : 0);
        }
        bc[t.id] = out;
      }
    }
    return plaus(t, o);
  };
  clf._plausP = (feat) => {
    const t = cur, h = t.hist[t.hist.length - 1];
    rows.push([i, t.id, h ? h.f : clf._trackF0(t)]);
    xs.push(eng.MosquitoClassifier.plausVector(feat || {}));
    return plausP(feat);
  };
  clf._burstDetection = (ctx, out) => { calls.push(i); return burstDet(ctx, out); };
  clf.beginCalibration();
  const calib = Math.round(2 * SR / HOP), excl = [];
  for (i = 0; i < src.n; i++) {
    if (i === calib) clf.endCalibration();
    const d = clf.analyze(src.frame(i), null);
    if (d.some(q => q.mode === 'burst')) throw new Error('burst detection while recording');
    if (src.excl(i)) excl.push(i);
    // What the episode rule (BURST_EPISODE, MosquitoClassifier._episodes) reads:
    // every track on every frame until it has been strong (T ≥ τ/2) once, and
    // on every strong frame after that, in the engine's order, with the pitch
    // of that frame: [i, id, f, flags, id, f, flags, …]; flags: 1 = strong,
    // + 2 = the line stands out in this frame (whitened level ≥ 4).
    let e = null;
    for (const t of clf.ff.tracks) {
      const strong = t.T >= 0.5 * clf.ff.TAU;
      if (!strong && seen.has(t.id)) continue;
      if (strong) seen.add(t.id);
      const h = t.hist[t.hist.length - 1];
      (e || (e = [i])).push(t.id, h ? h.f : t.k * clf.binHz, (strong ? 1 : 0) + (h && h.w1 >= 4 ? 2 : 0));
    }
    if (e) trk.push(e);
    // Array.from: plain arrays of this realm, not the engine's vm realm.
    if (d.length) lock.push([i, Array.from(d, q => ({ track: q.trackId, f0: q.f0, genus: q.genus, sp: q.species.id, level: q.taxonLevel, conf: q.confidence }))]);
  }
  const nx = xs.length ? xs[0].length : 13, x = new Float64Array(xs.length * nx);   // 13 features per row
  xs.forEach((v, r) => x.set(v, r * nx));
  return prepTrace({ level, n: src.n, calib, excl, nx, rows, bc, calls: ranges(calls), lock, trk, extra }, x);
}
function ranges(a) {
  const out = [];
  for (const v of a) { const r = out[out.length - 1]; if (r && v === r[1] + 1) r[1] = v; else out.push([v, v]); }
  return out;
}
function prepTrace(m, x) {
  m.x = x;
  m.callMask = new Uint8Array(m.n);
  for (const [a, z] of m.calls) for (let k = a; k <= z; k++) m.callMask[k] = 1;
  m.exclMask = new Uint8Array(m.n);
  for (const k of m.excl) m.exclMask[k] = 1;
  m.lockAt = new Map(m.lock);
  return m;
}
// A real recording as a spectrum stream, fed exactly as tune.js runRecording feeds it.
function recordingSource(rec) {
  const { data, from, to } = T.span(rec), full = new Float32Array(N / 2);
  return {
    n: to - from, loc: rec.loc,
    frame: (i) => { full.fill(-160); full.set(data.spec.subarray((from + i) * BINS, (from + i) * BINS + BINS)); return full; },
    excl: (i) => !!data.excl[from + i],
  };
}
function recordOne(level, rec, extra, dir) {
  const tr = traceRun(level, extra, recordingSource(rec));
  const base = path.join(dir, `L${level}-${rec.id}`);
  fs.writeFileSync(base + '.x64', Buffer.from(tr.x.buffer, tr.x.byteOffset, tr.x.byteLength));
  const { x, callMask, exclMask, lockAt, ...m } = tr;
  fs.writeFileSync(base + '.json', JSON.stringify({ ...m, rec: rec.id }));
  return { level, rec: rec.id, frames: tr.n, scored: tr.rows.length, tracks: Object.keys(tr.bc).length };
}
function loadTrace(dir, level, recId) {
  const base = path.join(dir, `L${level}-${recId}`);
  const m = JSON.parse(fs.readFileSync(base + '.json', 'utf8'));
  const b = fs.readFileSync(base + '.x64');
  return prepTrace(m, new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
}

// ── replay ────────────────────────────────────────────────────────────────
// _plausP, with the engine's arithmetic (same order of operations).
function scores(tr, model) {
  const { nx, x } = tr, n = tr.rows.length, p = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    let z = model.w[0];
    for (let j = 0; j < nx; j++) z += model.w[j + 1] * (x[r * nx + j] - model.mu[j]) / model.sd[j];
    p[r] = 1 / (1 + Math.exp(-z));
  }
  return p;
}

// Bursts of one point: each track bursts at the first scored frame with p ≥ θ
// (the g.M-th such frame with BURST_MIN_FR), unless the intermittency rule
// (gap, tol) marked it a continuation. With g.ep (BURST_EPISODE) the unit is
// the episode: see burstsEp.
function bursts(tr, p, g) {
  if (g.ep) return burstsEp(tr, p, g);
  const bcIdx = GAPS.indexOf(g.gap) * TOLS.length + TOLS.indexOf(g.tol), done = new Set(), out = [];
  const M = (g.M || 1) * OV, cnt = M > 1 ? new Map() : null;
  for (let r = 0; r < tr.rows.length; r++) {
    const [i, id, f] = tr.rows[r];
    if (done.has(id)) continue;
    if (tr.bc[id] && tr.bc[id][bcIdx]) { done.add(id); continue; }
    if (p[r] >= g.theta) {
      if (cnt) { const n = (cnt.get(id) || 0) + 1; cnt.set(id, n); if (n < M) continue; }
      done.add(id); out.push({ fr: i, f, p: p[r] });
    }
  }
  return out;
}

// The same with BURST_EPISODE: MosquitoClassifier._episodes replayed from the
// recorded tracks (tr.trk), then the engine's scoring per episode. The engine
// prunes episodes that can no longer be joined; here `hot` holds the joinable
// ones and the earliest created wins, which is the engine's first match.
function burstsEp(tr, p, g) {
  const gap = Math.round(g.gap / HOP_S), tol = g.tol, M = (g.M || 1) * OV, out = [];
  const epOf = new Map(), done = new Set();
  let hot = [], seq = 0, ti = 0, r = 0;
  const trk = tr.trk, rows = tr.rows;
  while (ti < trk.length || r < rows.length) {
    const i = Math.min(ti < trk.length ? trk[ti][0] : Infinity, r < rows.length ? rows[r][0] : Infinity), now = i + 1;
    if (ti < trk.length && trk[ti][0] === i) {
      const e = trk[ti++];
      for (let j = 1; j < e.length; j += 3) {
        const id = e[j], f = e[j + 1];
        const strong = e[j + 2] & 1, line = e[j + 2] & 2;
        let ep = epOf.get(id);
        if (!ep) {
          if (gap > 0) {
            hot = hot.filter(q => now - q.last <= gap);
            for (const q of hot) if (Math.abs(q.f - f) <= tol * f && (!ep || q.idx < ep.idx)) ep = q;
          }
          if (!ep && strong) ep = { idx: seq++, f, last: -Infinity, burst: false, n: 0, fr: -1 };
          if (ep) epOf.set(id, ep);
        }
        if (ep && strong) {
          if (line) ep.f = f;
          if (ep.last !== now) { ep.last = now; if (!hot.includes(ep)) hot.push(ep); }
        }
      }
    }
    for (; r < rows.length && rows[r][0] === i; r++) {
      const id = rows[r][1];
      if (done.has(id)) continue;
      const ep = epOf.get(id);
      if (ep.burst) { done.add(id); continue; }
      if (p[r] >= g.theta) {
        if (ep.fr !== now) { ep.fr = now; ep.n++; }
        if (ep.n >= M) { ep.burst = true; done.add(id); out.push({ fr: i, f: rows[r][2], p: p[r] }); }
      }
    }
  }
  return out;
}

// Per-frame detections of one point (lock path + replayed burst path), as
// tune.js runRecording returns them.
// The track threshold of a trace's run over level 3's (the engine's e.t).
const tauMemo = new Map();
function tauRel(tr) {
  const k = `${tr.level}|${(tr.extra || {}).TAU_BASE || ''}`;
  if (!tauMemo.has(k)) {
    const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
    clf.setSensitivity(tr.level); if (tr.extra && Object.keys(tr.extra).length) clf._tune(tr.extra);
    clf.analyze(new Float32Array(N / 2).fill(-160), null);
    tauMemo.set(k, clf.ff.TAU / 30);
  }
  return tauMemo.get(k);
}
// conf: the burst confidence of one firing's evidence e = { p, n, r, t } (mean
// score of the agreeing bursts, their number, bursts within ±BURST_REC_TOL of
// the pitch in the last BURST_REC_S, track threshold over level 3's); a
// detection carries the highest of its firings. Default: the engine's
// 0.9 × p, at most 0.9. onFire(i, f0, e): called at every firing
// (tools/real/burst-conf.js fits and scores other confidences with the two).
const engineConf = (e) => Math.max(0.01, Math.min(0.9, 0.9 * e.p));
function replayDets(tr, p, g, idf, conf = engineConf, onFire = null) {
  const dets = new Array(tr.n);
  const lockOf = (i) => tr.lockAt.get(i) || [];
  if (g.K === 0) {
    for (let i = 0; i < tr.n; i++) dets[i] = i < tr.calib || tr.exclMask[i] ? [] : lockOf(i);
    return dets;
  }
  const bs = bursts(tr, p, g), W = Math.round(g.W / HOP_S), HOLD = Math.round(HOLD_S / HOP_S);
  const L = [], REC = Math.round(SHIPPED_CFG.BURST_REC_S / HOP_S), REC_TOL = SHIPPED_CFG.BURST_REC_TOL;
  let bl = null, seq = 0, bi = 0, g0 = 0;                      // bs[g0 … bi): the engine's _burstLog
  for (let i = 0; i < tr.n; i++) {
    while (bi < bs.length && bs[bi].fr === i) L.push(bs[bi++]);
    let bd = null;
    if (tr.callMask[i]) {
      const now = i;
      while (L.length && now - L[0].fr > W) L.shift();
      if (L.length > 64) L.splice(0, L.length - 64);
      while (g0 < bi && now - bs[g0].fr > REC) g0++;
      if (bi - g0 > 512) g0 = bi - 512;
      const last = L[L.length - 1];
      if (last && last.fr === now) {
        const agree = L.filter(b => Math.abs(b.f - last.f) <= g.tol * last.f);
        if (agree.length >= g.K) {
          const fs = agree.map(b => b.f).sort((a, b) => a - b), f0 = fs[fs.length >> 1];
          const pMean = agree.reduce((s, b) => s + b.p, 0) / agree.length;
          let r = 0;
          for (let q = g0; q < bi; q++) if (Math.abs(bs[q].f - f0) <= REC_TOL * f0) r++;
          const e = { p: pMean, n: agree.length, r, t: tauRel(tr) }, c = conf(e);
          if (bl && Math.abs(bl.f - f0) <= 0.1 * f0 && now <= bl.until + W) Object.assign(bl, { f: f0, p: Math.max(bl.p, pMean), n: e.n, r: e.r, c: Math.max(bl.c, c) });
          else bl = { id: `b${++seq}`, f: f0, p: pMean, n: e.n, r: e.r, c, first: now };
          bl.until = now + HOLD;
          if (onFire) onFire(i, f0, e, bl.id);
        }
      }
      if (bl && now <= bl.until && !lockOf(i).some(d => Math.abs(d.f0 - bl.f) <= 0.1 * bl.f)) {
        const id = idf(bl.f);
        if (id) bd = { track: bl.id, f0: bl.f, mode: 'burst', genus: id.genus, sp: id.species.id, level: id.taxonLevel, conf: bl.c };
      }
    } else if (bi < bs.length && bs[bi].fr < i) throw new Error('burst on a frame without a burst-path call');
    if (i < tr.calib || tr.exclMask[i]) { dets[i] = []; continue; }
    const ds = lockOf(i).slice();
    if (bd) { ds.push(bd); ds.sort((a, b) => b.conf - a.conf); }
    dets[i] = ds;
  }
  return dets;
}

// The identification a burst detection carries (null when the engine emits none).
function identifier(rec) {
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
  clf.setTimeOfDay('none');
  if (rec.loc) clf.setLocation(rec.loc[0], rec.loc[1]);
  const memo = new Map();
  return (f) => {
    if (memo.has(f)) return memo.get(f);
    const post = clf.model.posterior(f, clf.context());
    const v = !post || !post.post.length || post.zMin > 3.5 ? null : clf._identification(post);
    memo.set(f, v);
    return v;
  };
}

// tune.js evaluateRecording on replayed detections (the same counting code, so
// the f0-matched and chance-rate fields are replayed too: lock detections
// carry the f0 the trace recorded, burst detections the cluster's).
function scoreRecording(rec, dets, labels) {
  const bg = rec.kind === 'background';
  return T.scoreRecording(rec, dets, bg ? null : labels[rec.id], bg ? null : T.tonesFor([rec])[rec.id]);
}

// A replay context: traces, per-model scores, identifiers, labels (memoised).
function context(dir, levels) {
  const traces = {}, idfs = {}, labels = T.labelsFor(), pMemo = new Map(), res = new Map();
  for (const L of levels) for (const rec of S.RECORDINGS) traces[`${L}|${rec.id}`] = loadTrace(dir, L, rec.id);
  for (const rec of S.RECORDINGS) idfs[rec.id] = identifier(rec);
  const scoresOf = (L, recId, mName, model) => {
    const k = `${L}|${recId}|${mName}`;
    if (!pMemo.has(k)) pMemo.set(k, scores(traces[`${L}|${recId}`], model));
    return pMemo.get(k);
  };
  // Result of one recording at (level, model, point).
  const result = (L, rec, mName, model, g) => {
    const k = `${L}|${rec.id}|${mName}|${keyOf(g)}`;
    if (!res.has(k)) {
      const tr = traces[`${L}|${rec.id}`];
      res.set(k, scoreRecording(rec, replayDets(tr, g.K ? scoresOf(L, rec.id, mName, model) : null, g, idfs[rec.id]), labels));
    }
    return res.get(k);
  };
  return { traces, labels, result };
}

// ── models ────────────────────────────────────────────────────────────────
function readModels(file) {
  const j = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (j.folds) return j.folds;
  return { all: j.model || j };
}
const SHIPPED_CFG = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP }).cfg;
const SHIPPED = SHIPPED_CFG.PLAUS_MODEL, HOLD_S = SHIPPED_CFG.BURST_HOLD_S;

// ── validate: replay vs the engine (tune.js) ──────────────────────────────
function validate(dir, opts) {
  const levels = opts.levels, models = opts.plaus ? readModels(opts.plaus) : { shipped: SHIPPED };
  const names = opts.fold ? [opts.fold] : Object.keys(models);
  const ctx = context(dir, levels);
  const extra = opts.cfg || {};
  let n = 0, bad = 0;
  for (const mName of names) {
    const model = mName === 'shipped' ? SHIPPED : models[mName];
    for (const L of levels) {
      const pts = opts.points === 'grid-sample' ? [shippedPoint(L), ...sample(GRID, 6, L)] : [shippedPoint(L)];
      for (const g of pts) for (const rec of S.RECORDINGS) {
        const want = T.evaluateRecording(rec, { level: L, ...extra, ...toCfg(g), PLAUS_MODEL: model }, ctx.labels);
        const got = ctx.result(L, rec, mName, model, g);
        const same = JSON.stringify(want) === JSON.stringify(got);
        n++; if (!same) bad++;
        console.log(`${same ? 'same' : 'DIFF'}  model ${mName}  level ${L}  ${keyOf(g)}  ${rec.id}: events ${got.events}/${want.events}` +
                    (rec.kind !== 'background' ? `  windows ${got.detectedWindows}/${want.detectedWindows} of ${want.audibleWindows}` : ''));
      }
    }
  }
  console.log(`\n${n - bad} of ${n} recording × point × model comparisons identical (replay / engine)`);
  return bad === 0;
}
function sample(arr, k, seed) {                                 // deterministic spread of grid points
  const out = [];
  for (let j = 0; j < k; j++) out.push(arr[(seed * 37 + j * 17 + 1) % arr.length]);
  return out;
}

// ── choose ────────────────────────────────────────────────────────────────
const pooledRecall = (a) => {
  const k = (a.cdcRecall ? a.cdcRecall.k : 0) + (a.fieldRecall ? a.fieldRecall.k : 0);
  const n = (a.cdcRecall ? a.cdcRecall.n : 0) + (a.fieldRecall ? a.fieldRecall.n : 0);
  return n ? k / n : 0;
};
// False alarms/h on the background recordings of a set, from the per-file
// counts (aggregate() rounds its hours for display).
const faRate = (files) => {
  const bg = Object.values(files).filter(r => r.kind === 'background');
  const h = bg.reduce((s, r) => s + r.hours, 0);
  return h ? bg.reduce((s, r) => s + r.events, 0) / h : 0;
};
function conservativeKey(g) {     // larger = more conservative; "off" the most
  return g.K === 0 ? [Infinity] : [g.theta, g.K, -g.W, -g.tol, g.gap];
}
function cmpCons(a, b) {
  const x = conservativeKey(a), y = conservativeKey(b);
  for (let j = 0; j < Math.max(x.length, y.length); j++) { const d = (y[j] ?? -Infinity) - (x[j] ?? -Infinity); if (d) return d > 0 ? 1 : -1; }
  return 0;
}
// Rank every grid point on a set of recordings; returns the ranked list.
function rank(ctx, L, recs, mName, model) {
  const ship = keyOf(shippedPoint(L));
  const rows = GRID.map(g => {
    const files = {};
    for (const rec of recs) files[rec.id] = ctx.result(L, rec, mName, model, g);
    const a = T.aggregate(files);
    return { g, key: keyOf(g), recall: pooledRecall(a), fa: faRate(files), agg: a };
  });
  const within = rows.filter(r => r.fa <= BUDGET[L] + 1e-12);
  const order = (p, q) => (q.recall - p.recall) || (p.fa - q.fa) || ((q.key === ship) - (p.key === ship)) || cmpCons(p.g, q.g);
  if (within.length) return { budgetMet: true, ranked: within.sort(order) };
  return { budgetMet: false, ranked: rows.sort((p, q) => (p.fa - q.fa) || (q.recall - p.recall) || ((q.key === ship) - (p.key === ship)) || cmpCons(p.g, q.g)) };
}

// Synthetic dev-seed false alarms of a level-3 point (tools/eval, --split dev).
const synthMemo = new Map();
function synthFA(g, extra) {
  const k = keyOf(g) + JSON.stringify(extra || {});
  if (synthMemo.has(k)) return synthMemo.get(k);
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-burst-'));
  fs.mkdirSync(path.join(tmp, 'js'));
  fs.copyFileSync(path.join(ROOT, 'js', 'species.js'), path.join(tmp, 'js', 'species.js'));
  let src = fs.readFileSync(path.join(ROOT, 'js', 'detector.js'), 'utf8');
  const lines = src.split('\n'), li = lines.findIndex(l => /^\s*\{ VOTE_S: 2\.0, VOTE_ON: 0\.7,/.test(l));
  if (li < 0) throw new Error('level-3 line of MN_LEVELS not found');
  const base = lines[li].replace(/\s*\},?\s*(\/\/.*)?$/, '').replace(/,\s*BURST_[A-Z_]+:\s*[\d.]+/g, '');
  const c = toCfg(g);
  lines[li] = base + Object.entries(c).map(([kk, v]) => `, ${kk}: ${v}`).join('') + ' },';
  src = lines.join('\n');
  for (const [kk, v] of Object.entries(extra || {})) src = src.replace(new RegExp(`^(\\s*${kk}:\\s*)[\\d.]+`, 'm'), `$1${v}`);
  fs.writeFileSync(path.join(tmp, 'js', 'detector.js'), src);
  const out = path.join(tmp, 'fa.json');
  execFileSync(process.execPath, [path.join(ROOT, 'tools', 'eval', 'eval.js'), '--quick', '--split', 'dev', '--only', 'fa', '--root', tmp, '--out', out, '--quiet'], { stdio: ['ignore', 'ignore', 'ignore'] });
  const ev = JSON.parse(fs.readFileSync(out, 'utf8')).falseAlarms.pooled.events;
  fs.rmSync(tmp, { recursive: true, force: true });
  synthMemo.set(k, ev);
  return ev;
}

function chooseOn(ctx, L, recs, mName, model, opts, log) {
  const r = rank(ctx, L, recs, mName, model);
  let pick = r.ranked[0], synth = null;
  if (L === 3 && opts.synth) {
    const ref = synthFA(shippedPoint(3), opts.cfg);
    synth = { reference: ref, checked: [] };
    pick = null;
    for (const c of r.ranked) {
      const ev = synthFA(c.g, opts.cfg);
      synth.checked.push({ point: c.key, events: ev });
      if (ev <= ref) { pick = c; break; }
    }
    if (!pick) throw new Error('no level-3 point passes the synthetic constraint');
  }
  log(`    level ${L}: ${pick.key}  (dev recall ${(100 * pick.recall).toFixed(1)} %, dev FA ${pick.fa.toFixed(1)}/h, budget ${BUDGET[L]}${r.budgetMet ? '' : ' NOT met'})` +
      (synth ? `  synthetic dev FA events ${synth.checked.map(c => `${c.point}: ${c.events}`).join('; ')} (reference ${synth.reference})` : ''));
  return { point: pick.g, key: pick.key, budgetMet: r.budgetMet, dev: { recall: pick.recall, fa: pick.fa, n: r.ranked.length }, synth,
           runnersUp: r.ranked.slice(1, 4).map(x => ({ key: x.key, recall: x.recall, fa: x.fa })) };
}

function choose(dir, opts) {
  const levels = opts.levels, ctx = context(dir, levels), out = { budgets: BUDGET, grid: GRID.length, levels: {} };
  const log = (s) => console.error(s);
  const loso = readModels(opts.loso), devtest = opts.devtest ? readModels(opts.devtest) : null;
  for (const L of levels) {
    const ship = shippedPoint(L), lv = { shipped: keyOf(ship), loso: [], devtest: null, final: null };
    // Nested leave-one-site-out.
    for (const f of S.folds('loso')) {
      log(`fold ${f.name} (held out) — choosing on ${f.devSites.join(', ')}`);
      const model = loso[f.name];
      const c = chooseOn(ctx, L, S.recordingsFor(f, 'dev'), `loso:${f.name}`, model, opts, log);
      const test = {}, testShipped = {};
      for (const rec of S.recordingsFor(f, 'test')) {
        test[rec.id] = ctx.result(L, rec, `loso:${f.name}`, model, c.point);
        testShipped[rec.id] = ctx.result(L, rec, `loso:${f.name}`, model, ship);
      }
      lv.loso.push({ fold: f.name, ...c, test, testShipped });
    }
    const pool = (k) => Object.assign({}, ...lv.loso.map(x => x[k]));
    lv.losoPooled = { chosen: T.aggregate(pool('test')), shipped: T.aggregate(pool('testShipped')) };
    // Fixed dev/test split (secondary).
    if (devtest) {
      const f = S.fold('dev-test'), model = devtest[f.name] || devtest.all;
      log(`dev-test — choosing on ${f.devSites.join(', ')}`);
      const c = chooseOn(ctx, L, S.recordingsFor(f, 'dev'), 'devtest', model, opts, log);
      const test = {}, testShipped = {};
      for (const rec of S.recordingsFor(f, 'test')) {
        test[rec.id] = ctx.result(L, rec, 'devtest', model, c.point);
        testShipped[rec.id] = ctx.result(L, rec, 'devtest', model, ship);
      }
      lv.devtest = { ...c, test, testShipped, chosenAgg: T.aggregate(test), shippedAgg: T.aggregate(testShipped) };
    }
    // Final: all six sites, shipped weights.
    log('final — choosing on all six sites with the shipped plausibility weights');
    lv.final = chooseOn(ctx, L, S.RECORDINGS, 'shipped', SHIPPED, opts, log);
    out.levels[L] = lv;
  }
  return out;
}

// ── CLI ───────────────────────────────────────────────────────────────────
function main() {
  const [cmd, dir, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  const levels = opt('--levels', '1,2,3,4').split(',').map(Number);
  const cfg = opt('--cfg', null) ? JSON.parse(opt('--cfg')) : {};
  if (!cmd || !dir) { console.error('usage: burst-choose.js record|validate|choose <dir> … (see header)'); process.exit(2); }
  if (cmd === 'record-one') {            // internal: one (level, recording)
    const r = recordOne(+opt('--level'), S.recording(opt('--rec')), cfg, dir);
    console.log(JSON.stringify(r));
    return;
  }
  if (cmd === 'record') {
    fs.mkdirSync(dir, { recursive: true });
    const work = levels.flatMap(L => S.RECORDINGS.map(r => [L, r.id]));
    const jobs = +opt('--jobs', 4);
    let next = 0;
    const run = () => new Promise((res, rej) => {
      const go = () => {
        if (next >= work.length) return res();
        const [L, id] = work[next++];
        const c = spawn(process.execPath, [__filename, 'record-one', dir, '--level', String(L), '--rec', id, '--cfg', JSON.stringify(cfg)], { stdio: ['ignore', 'pipe', 'inherit'] });
        let o = ''; c.stdout.on('data', d => { o += d; });
        c.on('close', code => { if (code) return rej(new Error(`record ${L} ${id} exited ${code}`)); process.stderr.write(o); go(); });
      };
      go();
    });
    Promise.all(Array.from({ length: jobs }, run)).then(() => console.error('recorded'), e => { console.error(e); process.exit(1); });
    return;
  }
  if (cmd === 'validate') {
    const ok = validate(dir, { levels, plaus: opt('--plaus', null), fold: opt('--fold', null), points: opt('--points', 'shipped'), cfg });
    process.exit(ok ? 0 : 1);
  }
  if (cmd === 'choose') {
    const r = choose(dir, { levels, loso: opt('--loso'), devtest: opt('--devtest', null), synth: rest.includes('--synth'), cfg });
    const j = opt('--json', null);
    if (j) fs.writeFileSync(j, JSON.stringify(r, null, 1));
    else console.log(JSON.stringify(r, null, 1));
    return;
  }
  console.error(`unknown command ${cmd}`); process.exit(2);
}

if (require.main === module) main();
module.exports = { GRID, BUDGET, GAPS, TOLS, keyOf, shippedPoint, toCfg, traceRun, prepTrace, replayDets, bursts, scores, identifier, rank, recordOne, loadTrace,
                   recordingSource, scoreRecording, readModels, SHIPPED, tauRel, engineConf };
