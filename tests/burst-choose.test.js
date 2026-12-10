'use strict';
// tools/real/burst-choose.js chooses the burst operating points from a REPLAY
// of the engine's burst path. These tests hold the replay to the engine: on a
// signal with intermittent passes it must give the engine's detections frame
// for frame, at points that differ in every burst constant.
const test = require('node:test');
const assert = require('node:assert');
const H = require('./helpers');
const B = require('../tools/real/burst-choose');

test('the burst grid holds the shipped points chosen on it, once; the others are frontier.js points', () => {
  const keys = B.GRID.map(B.keyOf);
  assert.equal(B.GRID.length, 105);
  assert.equal(new Set(keys).size, keys.length);
  // Levels 2 and 4 keep points of this grid (5: burst path off). Levels 0, 1 and 3
  // are episode points (BURST_EPISODE 1) of tools/real/frontier.js's family E,
  // chosen by tools/real/ladder.js (docs/REAL_DATA.md, "Fifth round").
  for (const L of [2, 4, 5]) assert.ok(keys.includes(B.keyOf(B.shippedPoint(L))), `level ${L}: ${B.keyOf(B.shippedPoint(L))}`);
  assert.equal(B.keyOf(B.shippedPoint(5)), 'off');
  const F = require('../tools/real/frontier');
  const e = new Set(F.points({ ep: 1, Ms: [1, 3] }).map(p => B.keyOf(p.g)));
  assert.deepEqual([0, 1, 3].map(L => B.keyOf(B.shippedPoint(L))),
    ['θ0.6 K2 W30 tol0.03 gap0.1 ep', 'θ0.5 K3 W30 tol0.03 gap0.1 ep M3', 'θ0.8 K2 W15 tol0.03 gap0.3 ep M3']);
  for (const L of [0, 1, 3]) assert.ok(e.has(B.keyOf(B.shippedPoint(L))), `level ${L}`);
});

test('the burst replay gives the engine\'s detections frame for frame', () => {
  // 60 s of noise with 1.2–1.8 s passes every 5.5 s near 480 Hz: too short for
  // the lock path, enough for the burst path at the looser points.
  const SR = H.SR, len = 60 * SR, x = H.whiteNoise(len, 0.01, H.rng(7));
  for (let j = 0, t0 = 4; t0 + 2 < 60; j++, t0 += 5.5) {
    const n = Math.round((1.2 + 0.3 * (j % 3)) * SR), tone = H.mosquitoTone(n, 470 + 6 * ((j * 7) % 5), 0.004, H.rng(100 + j));
    const s0 = Math.round(t0 * SR);
    for (let i = 0; i < n; i++) x[s0 + i] += Math.min(1, i / 2000, (n - i) / 2000) * tone[i];
  }
  const spec = [];
  for (let end = H.N; end <= len; end += H.HOP) spec.push(H.analyserDb(x.subarray(end - H.N, end)));
  const level = 1, tr = B.traceRun(level, {}, { n: spec.length, loc: null, frame: i => spec[i], excl: () => false });
  const eng = H.loadEngine();
  const mk = () => new eng.MosquitoClassifier({ sampleRate: SR, fftSize: H.N, binHz: SR / H.N });
  const p = B.scores(tr, mk().cfg.PLAUS_MODEL), idf = B.identifier({ loc: null });
  // ep: BURST_EPISODE (the episode rule), M: BURST_MIN_FR; replayed from the same trace.
  const pts = [B.shippedPoint(level), { theta: 0.5, K: 2, W: 30, tol: 0.06, gap: 0.1 },
    { theta: 0.5, K: 1, W: 15, tol: 0.03, gap: 0.1 }, { theta: 0.6, K: 3, W: 15, tol: 0.03, gap: 0.3 }, { K: 0 },
    { theta: 0.5, K: 2, W: 30, tol: 0.06, gap: 0.1, ep: 1 }, { theta: 0.6, K: 3, W: 15, tol: 0.03, gap: 0.3, ep: 1 },
    { theta: 0.5, K: 1, W: 15, tol: 0.03, gap: 0.3, ep: 1, M: 3 }, { theta: 0.5, K: 2, W: 30, tol: 0.06, gap: 0.1, M: 3 }];
  assert.equal(new Set(pts.map(B.keyOf)).size, pts.length);
  assert.deepStrictEqual(B.toCfg(pts[7]), { BURST_THETA: 0.5, BURST_K: 1, BURST_W_S: 15, BURST_TOL: 0.03, BURST_GAP_S: 0.3, BURST_EPISODE: 1, BURST_MIN_FR: 3 });
  let differ = 0;
  let bursts = 0;
  for (const g of pts) {
    const clf = mk();
    clf.setSensitivity(level); clf._tune(B.toCfg(g)); clf.setTimeOfDay('none');
    clf.beginCalibration();
    const calib = Math.round(2 * SR / H.HOP), want = [];
    for (let i = 0; i < spec.length; i++) {
      if (i === calib) clf.endCalibration();
      const d = clf.analyze(spec[i], null);
      // Array.from: the engine runs in its own vm realm (tools/lib/load-engine).
      want.push(i < calib ? [] : Array.from(d, q => ({ track: q.trackId, genus: q.genus, sp: q.species.id, level: q.taxonLevel, conf: q.confidence })));
    }
    const got = B.replayDets(tr, g.K ? p : null, g, idf).map(ds => ds.map(d => ({ track: d.track, genus: d.genus, sp: d.sp, level: d.level, conf: d.conf })));
    assert.deepStrictEqual(got, want, B.keyOf(g));
    if (g.ep && JSON.stringify(B.bursts(tr, p, g)) !== JSON.stringify(B.bursts(tr, p, { ...g, ep: 0 }))) differ++;
    bursts += want.flat().filter(d => String(d.track).startsWith('b')).length;
  }
  assert.ok(bursts > 0, 'the signal must exercise the burst path');
  assert.ok(differ > 0, 'the signal must tell the episode rule from the track rule');
});
