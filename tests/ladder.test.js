'use strict';
// The sensitivity ladder: six positions, 0 ("Max") … 5 (strictest); the engine's
// default is 3, the app preselects 1
// (js/detector.js MN_LEVELS; docs/REAL_DATA.md, "Fifth round").
//  • which constants each level carries (levels 2, 4 and 5 are the points they
//    were before the ladder was re-chosen), and what setSensitivity accepts;
//  • the order on synthetic sounds. What the ladder guarantees is an order of
//    POOLED counts (eval:quick `levelOrder` on seven tonal classes; background
//    events, windows and pitch-matched recall on real recordings,
//    tools/real/ladder.js). The burst rules of neighbouring levels are not
//    nested (level 3 wants two passes scoring ≥ 0.8 within 15 s, level 2
//    three scoring ≥ 0.6; level 0 two scoring ≥ 0.6, level 1 three scoring
//    ≥ 0.5), so single sounds exist that one level reports and its more
//    sensitive neighbour does not. Asserted here is what does hold sound by
//    sound: the lock path's order, the order of false alarms on unrelated
//    short tones, and levels 0 and 1 above the rest on repeated passes;
//  • changing the level while tracks and episodes exist;
//  • the page: a saved 0 is a level, not "unset".
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const H = require('./helpers');

const eng = H.loadEngine();
const mk = () => { const c = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ }); c.setTimeOfDay('none'); return c; };
const LEVELS = [0, 1, 2, 3, 4, 5];

test('six levels: the constants of each, and the CUSUM threshold', () => {
  const clf = mk();
  const row = (l) => {
    clf.setSensitivity(l);
    const c = clf.cfg;
    return [c.VOTE_S, c.VOTE_ON, c.Z_MOD, clf.ff.TAU, c.BURST_K, c.BURST_THETA, c.BURST_W_S, c.BURST_TOL, c.BURST_GAP_S, c.BURST_EPISODE, c.BURST_MIN_FR];
  };
  assert.deepEqual(LEVELS.map(row), [
    // VOTE_S VOTE_ON Z_MOD  τ    K  θ    W   tol   gap  episode MIN_FR
    [1.2, 0.55, 1.5, 21,   2, 0.6, 30, 0.03, 0.1, 1, 1],     // 0 "Max": level 1's lock path
    [1.2, 0.55, 1.5, 21,   3, 0.5, 30, 0.03, 0.1, 1, 3],     // 1
    [1.5, 0.6,  2.0, 25.5, 3, 0.6, 15, 0.03, 0.1, 0, 1],     // 2: as before the ladder was re-chosen
    [2.0, 0.7,  2.0, 30,   2, 0.8, 15, 0.03, 0.3, 1, 3],     // 3, the default
    [2.5, 0.75, 3.0, 39,   4, 0.8, 30, 0.06, 0.3, 0, 1],     // 4: as before
    [3.0, 0.8,  4.0, 51,   0, 0.8, 30, 0.03, 0.1, 0, 1],     // 5: as before (burst path off; the rest are defaults)
  ]);
  // No level changes which tracks exist or which model scores them.
  for (const l of LEVELS) {
    clf.setSensitivity(l);
    assert.deepEqual([clf.cfg.MAX_TRACKS, clf.cfg.TRACK_BLANK_S, clf.cfg.BLANK_KEEP_W], [4, 0, 0], `level ${l}`);
    assert.equal(clf.cfg.PLAUS_MODEL, mk().cfg.PLAUS_MODEL, `level ${l}: one plausibility model`);
  }
});

test('setSensitivity: 0 … 5, a number or a numeric string; anything else is the default 3', () => {
  const clf = mk();
  assert.equal(clf.level, 3, 'a new engine');
  const at = (v) => { clf.setSensitivity(1); clf.setSensitivity(v); return clf.level; };
  assert.deepEqual(LEVELS.map(at), LEVELS);
  assert.deepEqual(['0', '2', ' 5 '].map(at), [0, 2, 5]);
  for (const v of [undefined, null, '', '  ', 'max', NaN, Infinity, {}, [], true, false]) assert.equal(at(v), 3, String(v));
  assert.deepEqual([-1, 0.4, 2.5, 5.6, 9].map(at), [0, 0, 3, 5, 5], 'rounded, then held to 0 … 5');
  // Round trip: nothing of a level stays when another is set.
  const snap = (l) => { clf.setSensitivity(l); return JSON.stringify([clf.cfg, clf.ff.TAU, clf.VOTE_FRAMES]); };
  const zero = snap(0), three = snap(3);
  for (const l of [5, 1, 4, 2]) snap(l);
  assert.equal(snap(0), zero);
  assert.equal(snap(3), three);
});

// ── Synthetic sounds ──────────────────────────────────────────────────────
const spectra = (x) => { const out = []; for (let end = H.N; end <= x.length; end += H.HOP) out.push(H.analyserDb(x.subarray(end - H.N, end))); return out; };
// Short mosquito-like tones on quiet noise, one every `every` s; pitch(j) of the j-th.
function tones(seconds, pitch, { dur = 0.7, every = 3, amp = 0.02, seed = 5 } = {}) {
  const R = H.rng(seed), len = Math.round(seconds * H.SR), x = new Float32Array(len);
  for (let j = 0, t0 = 3; t0 + dur < seconds; j++, t0 += every) {
    const seg = H.mosquitoTone(Math.round(dur * H.SR), pitch(j, R), amp, R), s0 = Math.round(t0 * H.SR);
    for (let i = 0; i < seg.length; i++) x[s0 + i] += seg[i] * Math.sin(Math.PI * i / seg.length);
  }
  return H.mix(H.whiteNoise(len, 0.003, H.rng(seed + 1)), x);
}
// A steady flight tone from 4 s on, in louder noise.
function steady(seconds, f0, amp, seed) {
  const len = seconds * H.SR, x = new Float32Array(len);
  x.set(H.mosquitoTone(len - 4 * H.SR, f0, amp, H.rng(seed)), 4 * H.SR);
  return H.mix(H.whiteNoise(len, 0.01, H.rng(seed + 1)), x);
}
// Frames with a detection at a level: { lock, burst }. onFrame(clf, i) may change the level.
function count(spec, level, onFrame = null) {
  const clf = mk();
  clf.setSensitivity(level);
  clf.beginCalibration();
  const calib = Math.round(2 * H.SR / H.HOP), out = { lock: 0, burst: 0, at: [] };
  spec.forEach((fr, i) => {
    if (i === calib) clf.endCalibration();
    if (onFrame) onFrame(clf, i);
    const d = clf.analyze(fr, null);
    if (d.some(q => q.mode === 'burst')) { out.burst++; out.at.push(i); }
    if (d.some(q => q.mode !== 'burst')) out.lock++;
    for (const q of d) assert.ok(q.species && q.f0 > 0 && q.confidence > 0 && q.confidence < 1, 'a well-formed detection');
  });
  return out;
}

test('ladder order, lock path: a steady tone locked at a level is locked at every more sensitive level', () => {
  const seen = new Set();
  for (const amp of [0.0012, 0.00066, 0.00062, 0.00035]) {
    const spec = spectra(steady(30, 600, amp, 3));
    const locked = LEVELS.map(l => count(spec, l).lock > 0);
    const n = locked.filter(Boolean).length;
    assert.deepEqual(locked, LEVELS.map(l => l < n), `amplitude ${amp}: locked at ${JSON.stringify(locked)}`);
    seen.add(n);
  }
  assert.ok(seen.has(6) && seen.has(0) && [...seen].some(n => n > 0 && n < 6), `the amplitudes span the ladder: ${[...seen]}`);
});

test('ladder order, false alarms: unrelated short tones raise no more at a stricter level, none from level 2 on', () => {
  for (const seed of [31, 41]) {
    const spec = spectra(tones(40, (j, R) => 350 + 450 * R.u(), { seed }));     // the signal of detector-robustness.test.js
    const n = LEVELS.map(l => { const c = count(spec, l); return c.burst + c.lock; });
    for (let l = 1; l < 6; l++) assert.ok(n[l] <= n[l - 1], `seed ${seed}: level ${l} ${n[l]} > level ${l - 1} ${n[l - 1]}`);
    assert.deepEqual(n.slice(2), [0, 0, 0, 0], `seed ${seed}: ${n}`);
    assert.ok(n[0] > 0, 'level 0 ("Max") does join them: its hint says so');
  }
});

test('ladder order, repeated passes at one pitch: levels 0 and 1 report most; 0 – 3 report, 5 does not', () => {
  const spec = spectra(tones(40, (j, R) => 600 * (1 + 0.01 * (2 * R.u() - 1))));
  const n = LEVELS.map(l => count(spec, l).burst);
  assert.ok(n[0] >= n[1] && n[1] >= Math.max(n[2], n[3]), `${n}`);
  assert.ok(n[2] > 0 && n[3] > 0, `${n}`);
  assert.ok(n[4] <= Math.min(n[2], n[3]) && n[5] === 0, `${n}`);
});

test('changing the level mid-session, in any direction, keeps the engine consistent', () => {
  const spec = spectra(tones(60, (j, R) => 600 * (1 + 0.01 * (2 * R.u() - 1)), { seed: 7 }));
  const sec = (s) => Math.round(s * H.SR / H.HOP);
  // Through every level while tracks, episodes and a burst cluster exist; 5 s at the strictest in the middle.
  const plan = new Map([[12, 0], [18, 3], [24, 1], [30, 5], [35, 2], [41, 4], [46, 0]].map(([s, l]) => [sec(s), l]));
  let clfSeen = null;
  const r = count(spec, 3, (clf, i) => { clfSeen = clf; if (plan.has(i)) clf.setSensitivity(plan.get(i)); });
  const frames = (a, b) => r.at.filter(i => i >= sec(a) && i < sec(b)).length;
  assert.ok(frames(12, 18) > 0, 'level 0 reports the passes');
  // At level 5 the burst path is off at once: no burst detection is held over from the level before.
  assert.equal(frames(30, 35), 0);
  assert.ok(frames(49, 60) > 0, 'back at level 0 the passes are reported again');
  // Nothing of an earlier level's bookkeeping is left behind for good: the
  // episode table holds live tracks only, and the burst list is bounded.
  assert.ok(clfSeen._epOf.size <= clfSeen.ff.tracks.length && clfSeen._eps.length <= 8);
  assert.ok(clfSeen._burstList.length <= 64);
  // The same passes at a fixed level 0 are reported as well after the tour as without it.
  const fixed = count(spec, 0);
  assert.ok(fixed.at.filter(i => i >= sec(49)).length > 0);
});

// ── The page ──────────────────────────────────────────────────────────────
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');

test('page: six positions, "Max" first, 1 checked (the app\'s default); a hint for each', () => {
  const seg = html.match(/<div class="seg seg-6" id="sens-seg">([\s\S]*?)<\/div>/);
  assert.ok(seg, 'the sensitivity control');
  const radios = [...seg[1].matchAll(/<input type="radio" name="sens" id="sens-(\d)" value="(\d)"( checked)?><label for="sens-\d">([^<]+)<\/label>/g)];
  assert.deepEqual(radios.map(m => [m[1], m[2], m[4], !!m[3]]),
    [['0', '0', 'Max', false], ['1', '1', '1', true], ['2', '2', '2', false], ['3', '3', '3', false], ['4', '4', '4', false], ['5', '5', '5', false]]);
  assert.match(html, /\.seg\.seg-6 \{ grid-template-columns: repeat\(6, 1fr\); \}/);
  const hints = html.match(/^const SENS_HINTS\s*=\s*\{([\s\S]*?)\n\};/m);
  assert.ok(hints);
  const H2 = new Function(`return {${hints[1]}};`)();
  assert.deepEqual(Object.keys(H2), ['0', '1', '2', '3', '4', '5']);
  assert.match(H2[0], /^Max\b/);
  assert.match(H2[0], /false alarms/, 'the Max hint says what it costs');
  // The hint shown before any script runs is that of the app's default level, 1.
  assert.ok(html.includes(`<p class="setting-help" id="sens-hint">${H2[1]}</p>`));
  assert.match(H2[1], /^Recommended\b/);
  assert.match(H2[1], /false alarms/, 'the default\'s hint says what it costs');
});

test('page: a saved level 0 is kept, and reaches the engine as 0', () => {
  const m = html.match(/^  static settingsFrom\(saved\) \{([\s\S]*?)\n  \}\n/m);
  assert.ok(m, 'App.settingsFrom');
  const settingsFrom = new Function('validRoomTemp', 'roundRoomTemp', `return function (saved) {${m[1]}\n};`)(() => false, (x) => x);
  assert.deepEqual(LEVELS.map(l => settingsFrom({ sens: l }).sens), LEVELS);
  // JSON round trip, as localStorage keeps it.
  assert.equal(settingsFrom(JSON.parse(JSON.stringify({ sens: 0 }))).sens, 0);
  for (const bad of [undefined, null, '0', '3', 6, -1, 2.5, NaN, true]) assert.equal(settingsFrom({ sens: bad }).sens, 1, String(bad));
  assert.equal(settingsFrom(null).sens, 1);
  // No "0 means missing" left on the way to the engine, nor in the summary text.
  assert.ok(!/_sensLevel \|\| /.test(html) && !/settings\.sens \|\| /.test(html) && !/\bsens \|\| /.test(html));
  assert.match(html, /this\.classifier\.setSensitivity\(this\._sensLevel \?\? 1\)/);
  assert.match(html, /if \(r\.checked\) this\.setSensitivity\(parseInt\(r\.value, 10\)\)/);
  const clf = mk();
  clf.setSensitivity(parseInt('0', 10) ?? 3);
  assert.equal(clf.level, 0);
});

// ── tools/real/ladder.js: the budgets the ladder was chosen within ────────
test('ladder.js: a level\'s budget is what the level raised before, in events and (× 1.1) in windows; level 0 has B60', () => {
  const L = require('../tools/real/ladder');
  const fl = (b) => [Math.floor(b.ev + 1e-9), Math.floor(b.win + 1e-9)];
  assert.deepEqual([1, 2, 3].map(l => fl(L.budgetOf(l))), [[31, 82], [20, 38], [10, 15]]);
  assert.deepEqual(fl(L.budgetOf(0)), [66, 165]);
  const a = (bgEv, bgWin, bgH = 1.1019) => ({ bgEv, bgWin, bgH });
  assert.ok(L.within(a(31, 82), L.budgetOf(1)) && !L.within(a(32, 60), L.budgetOf(1)) && !L.within(a(20, 83), L.budgetOf(1)));
  assert.ok(L.within(a(10, 15), L.budgetOf(3)) && !L.within(a(10, 16), L.budgetOf(3)));
  // On part of the backgrounds both clauses scale with its hours; × 0.8 and × 1.2 scale them too.
  assert.ok(L.within(a(5, 7, 0.6015), L.budgetOf(3)) && !L.within(a(6, 7, 0.6015), L.budgetOf(3)));
  assert.ok(L.within(a(8, 12), L.budgetOf(3), 0.8) && !L.within(a(9, 12), L.budgetOf(3), 0.8));
  assert.ok(L.within(a(12, 18), L.budgetOf(3), 1.2) && !L.within(a(13, 18), L.budgetOf(3), 1.2));
  // The levels it replaced or kept: figures of docs/REAL_DATA.md, "Fifth round".
  assert.deepEqual([1, 2, 3, 4, 5].map(l => [L.TODAY[l].k, L.TODAY[l].bgEv, L.TODAY[l].bgWin]), [[45, 31, 75], [37, 20, 35], [17, 10, 14], [6, 6, 7], [3, 2, 2]]);
});
