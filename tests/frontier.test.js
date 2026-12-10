'use strict';
// tools/real/frontier.js: the grid of operating points, the budget test and
// the choice among points (docs/REAL_DATA.md, "Fourth round"). The replay it
// scores with is burst-choose.js's (tests/burst-choose.test.js).
const test = require('node:test');
const assert = require('node:assert/strict');
const F = require('../tools/real/frontier');

test('the grid: 4 sensitivities × (130 burst points per MIN_FR + off), each once', () => {
  const b0 = F.points({ ep: 0, Ms: [1] }), e = F.points({ ep: 1, Ms: [1, 3] });
  assert.equal(b0.length, 4 * 131);
  assert.equal(e.length, 4 * 261);
  assert.equal(new Set(b0.map(F.keyOf)).size, b0.length);
  assert.equal(new Set(e.map(F.keyOf)).size, e.length);
  assert.ok(b0.every(p => !p.g.ep) && e.filter(p => p.g.K).every(p => p.g.ep === 1));
  // Sensitivity 0 is level 1 with a lower threshold; a family's constants ride along.
  const pt = e.find(p => p.s === 0 && p.g.K === 2 && p.g.M === 3);
  const cfg = F.cfgOf({ cfg: { MAX_TRACKS: 8 } }, pt);
  assert.equal(cfg.level, 1); assert.equal(cfg.TAU_BASE, 24); assert.equal(cfg.MAX_TRACKS, 8);
  assert.equal(cfg.BURST_EPISODE, 1); assert.equal(cfg.BURST_MIN_FR, 3); assert.equal(cfg.BURST_K, 2);
  assert.deepEqual(F.cfgOf({}, b0.find(p => p.s === 3 && p.g.K === 0)), { level: 3, BURST_K: 0 });
});

test('a family spec names structure, rule, MIN_FR values, fold models and constants', () => {
  const f = F.parseFamily('ET:T:1:1,3:/x/folds.json:{"MAX_TRACKS":8,"TRACK_BLANK_S":1.5}');
  assert.deepEqual(f, { name: 'ET', struct: 'T', ep: 1, Ms: [1, 3], plaus: '/x/folds.json', cfg: { MAX_TRACKS: 8, TRACK_BLANK_S: 1.5 } });
  assert.deepEqual(F.parseFamily('B0:base:0:1:/x/f.json').cfg, {});
  assert.throws(() => F.parseFamily('B0:base'));
});

test('the budget counts events and, at 2.5 per event, windows with a detection', () => {
  const a = (bgEv, bgWin) => ({ bgEv, bgWin, bgH: 1.1 });
  assert.ok(F.within(a(33, 82), 30));
  assert.ok(!F.within(a(34, 60), 30), '34 events in 1.1 h is over 30/h');
  assert.ok(!F.within(a(5, 83), 30), 'few events, yet a detection in too many windows');
  assert.ok(F.within(a(66, 165), 60) && !F.within(a(66, 166), 60));
});

test('the choice: most pitch-matched windows within budget; ties to fewer events, windows, then the stricter point', () => {
  const pts = F.points({ ep: 0, Ms: [1] });
  const pi = (s, theta, K) => pts.findIndex(p => p.s === s && p.g.theta === theta && p.g.K === K && p.g.W === (K === 1 ? 15 : 30) && p.g.tol === 0.03 && p.g.gap === 0.1);
  const row = (i, k, bgEv, bgWin) => ({ pi: i, a: { k, bgEv, bgWin, bgH: 1 } });
  const rows = [row(pi(1, 0.5, 1), 90, 40, 60), row(pi(1, 0.6, 2), 50, 20, 30), row(pi(2, 0.6, 2), 50, 20, 30), row(pi(2, 0.7, 2), 50, 20, 28), row(pi(3, 0.6, 3), 50, 25, 10)];
  let b = F.best(pts, rows, 30);
  assert.ok(b.met);
  assert.equal(b.pi, pi(2, 0.7, 2), 'over budget excluded; equal recall and events → fewer background windows');
  b = F.best(pts, rows.filter(r => r.pi !== pi(2, 0.7, 2)), 30);
  assert.equal(b.pi, pi(2, 0.6, 2), 'all equal → the stricter sensitivity');
  b = F.best(pts, rows, 60);
  assert.equal(b.pi, pi(1, 0.5, 1));
  b = F.best(pts, rows, 10);
  assert.ok(!b.met); assert.equal(b.pi, pi(3, 0.6, 3), 'nothing within budget → the fewest background windows, not events');
  assert.ok(F.cmpCons(pts[pi(2, 0.6, 2)], pts[pi(1, 0.6, 2)]) < 0 && F.cmpCons(pts.find(p => p.s === 3 && p.g.K === 0), pts[pi(3, 0.6, 3)]) < 0);
});
