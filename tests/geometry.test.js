'use strict';
// Analysis geometry (docs/REAL_DATA.md, "Seventh round: analysis window and hop").
// The engine takes its window and hop from the audio engine ({ fftSize,
// hopSamples }). What it counts per frame was written for frames half a window
// apart; OV = frames per half window rescales those four places at a denser
// hop and is 1, and inert, at the app's 8192 / 4096. The tools take their
// geometry from MN_FFT / MN_HOP (tests/helpers.js) and keep G0's truth.
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const H = require('./helpers');
const { Analyser } = require('../tools/lib/dsp');

const eng = H.loadEngine(), SR = 44100;

// A classifier at window n / hop over `signal`; per frame after the 2 s
// calibration onFrame(clf, dets, tSec).
function drive(signal, n, hop, { level = 3, cfg, onFrame, engine } = {}) {
  const clf = new eng.MosquitoClassifier(engine || { sampleRate: SR, fftSize: n, binHz: SR / n, hopSamples: hop });
  clf.setTimeOfDay('none');
  clf.setSensitivity(level);
  if (cfg) clf._tune(cfg);
  clf.beginCalibration();
  const an = new Analyser(n), calib = Math.round(2 * SR / hop);
  let i = 0;
  for (let end = n; end <= signal.length; end += hop, i++) {
    if (i === calib) clf.endCalibration();
    const d = clf.analyze(an.db(signal.subarray(end - n, end)), null);
    if (i >= calib && onFrame) onFrame(clf, d, end / SR);
  }
  return clf;
}
const toneTrack = (clf, f) => clf.ff.tracks.filter(t => Math.abs(t.k * clf.binHz - f) < 25).sort((a, b) => b.T - a.T)[0];

// 24 s of room noise; a 620 Hz flight tone (amplitude-modulated, harmonics) from
// 4 s to 14 s and three 0.6 s passes at 17, 19 and 21 s.
function scene() {
  const len = 24 * SR, x = H.whiteNoise(len, 0.003, H.rng(11));
  const tone = H.mosquitoTone(len, 620, 0.004, H.rng(12), 4 * SR);
  for (let i = 0; i < len; i++) { const s = i / SR; if ((s >= 4 && s < 14) || (s >= 17 && s < 17.6) || (s >= 19 && s < 19.6) || (s >= 21 && s < 21.6)) x[i] += tone[i]; }
  return x;
}

test('OV (frames per half window) follows the engine\'s fftSize and hopSamples; 1 in the app', () => {
  const mk = (e) => new eng.MosquitoClassifier(e);
  const a = mk({ sampleRate: SR, fftSize: 8192, binHz: SR / 8192 });
  assert.equal(a.OV, 1); assert.equal(a.hopSec, 4096 / SR); assert.equal(a.ff.ov, 1);
  assert.equal(mk({ sampleRate: SR, fftSize: 8192, hopSamples: 4096 }).OV, 1);
  assert.equal(mk({ sampleRate: 48000, fftSize: 8192, hopSamples: 4096 }).OV, 1);
  const b = mk({ sampleRate: SR, fftSize: 8192, hopSamples: 2048 });
  assert.equal(b.OV, 2); assert.equal(b.hopSec, 2048 / SR); assert.equal(b.ff.ov, 2);
  const c = mk({ sampleRate: SR, fftSize: 4096, hopSamples: 2048 });
  assert.equal(c.OV, 1); assert.equal(c.binHz, SR / 4096);
  assert.equal(mk({ sampleRate: SR, fftSize: 4096, hopSamples: 1024 }).OV, 2);
  a.setHop(2048); assert.equal(a.OV, 2); assert.equal(a.ff.ov, 2);
  a.setHop(null); assert.equal(a.OV, 1);
  a.setHop(6000); assert.equal(a.OV, 1, 'a hop sparser than half a window is not rescaled');
  // Time constants stay in seconds at every geometry.
  for (const q of [a, b, c]) assert.ok(Math.abs(q.ff.histLen * q.hopSec - 4) < q.hopSec && Math.abs(q.BURST_MIN_AGE * q.hopSec - 0.35) <= q.hopSec / 2);
});

// The engine at 8192 / 4096 is, number for number, the engine before OV existed.
// The digest was made from the commit before this round with the code below
// (every detection and every track's features of the scene, at levels 1 and
// 3, to 9 significant digits). It pins G0's arithmetic: if an engine change is
// MEANT to move G0, regenerate it (print `got`) and say so in the commit.
test('8192 / 4096 is unchanged by the overlap scaling (digest of a scene, levels 1 and 3)', () => {
  const x = scene(), h = crypto.createHash('sha256');
  const r9 = (k, v) => (typeof v === 'number' && Number.isFinite(v) ? +v.toPrecision(9) : v);
  let n = 0;
  for (const level of [1, 3]) drive(x, 8192, 4096, { level, engine: { sampleRate: SR, fftSize: 8192, binHz: SR / 8192 }, onFrame: (clf, d) => {
    n += d.length;
    h.update(JSON.stringify([d.map(q => [q.f0, q.confidence, q.mode || 'lock', q.trackId]), clf.ff.tracks.map(t => [t.id, t.k, t.T, t.age, t.feat, t.reason])], r9));
  } });
  const got = h.digest('hex');
  assert.ok(n > 0, 'the scene is detected');
  assert.equal(got, 'eef3cd059ad5fa1cb3956171685903b4e1d1343313dbc8f4032936aba115eb40');
});

test('a steady tone settles at the same track statistic at 8192 / 2048 as at 8192 / 4096', () => {
  const len = 12 * SR, x = H.whiteNoise(len, 0.003, H.rng(3)), tone = H.mosquitoTone(len, 600, 0.002, H.rng(4), 3 * SR, SR, { am: false });
  for (let i = 0; i < len; i++) x[i] += tone[i];
  const T = (hop) => { const v = []; drive(x, 8192, hop, { onFrame: (clf, d, t) => { const q = toneTrack(clf, 600); if (t > 9 && q) v.push(q.T); } }); return v.reduce((s, y) => s + y, 0) / v.length; };
  const t1 = T(4096), t2 = T(2048);
  assert.ok(t1 > 100, `a strong track at G0 (T = ${t1.toFixed(0)})`);
  assert.ok(Math.abs(t2 / t1 - 1) < 0.15, `T ${t2.toFixed(0)} at hop 2048 against ${t1.toFixed(0)} at 4096 (unscaled it would be about twice)`);
});

test('pitch rate and modulation test are taken per half window at a denser hop', () => {
  // A tone gliding at 30 Hz/s: dfRate reads the glide at both hops (per frame
  // at 75 % overlap it would read estimator noise over 46 ms).
  const len = 10 * SR, x = H.whiteNoise(len, 0.002, H.rng(8));
  let ph = 0;
  for (let i = 3 * SR; i < len; i++) { const f = 560 + 30 * (i / SR - 3); ph += 2 * Math.PI * f / SR; x[i] += 0.004 * Math.sin(ph) + 0.002 * Math.sin(2 * ph); }
  const feat = (hop) => { let f = null, hist = 0; const clf = drive(x, 8192, hop, { onFrame: (c, d, t) => { const q = toneTrack(c, 560 + 30 * (t - 3)); if (t > 8 && q && q.feat && q.feat.dfRate !== undefined) { f = q.feat; hist = q.hist.length; } } }); return { f, hist, clf }; };
  const a = feat(4096), b = feat(2048);
  assert.ok(a.f && b.f, 'the glide is tracked at both hops');
  assert.ok(Math.abs(a.f.dfRate - 30) < 12 && Math.abs(b.f.dfRate - 30) < 12, `dfRate ${a.f.dfRate.toFixed(1)} / ${b.f.dfRate.toFixed(1)} Hz/s for a 30 Hz/s glide`);
  // The modulation test sees every second frame of a history twice as long.
  assert.ok(b.hist > 1.8 * a.hist && b.f.n <= Math.ceil(b.hist / 2) && b.f.n >= 0.7 * a.f.n, `frames in the test: ${a.f.n} of ${a.hist} at G0, ${b.f.n} of ${b.hist} at hop 2048`);
});

test('the tools run at another geometry and keep G0\'s truth (MN_FFT / MN_HOP)', () => {
  const run = (env, code) => execFileSync(process.execPath, ['-e', code], { cwd: path.join(__dirname, '..'), env: { ...process.env, MN_FFT: '', MN_HOP: '', ...env }, encoding: 'utf8' });
  const probe = 'const T = require("./tools/real/tune"), H = require("./tests/helpers"); console.log(JSON.stringify([H.N, H.HOP, T.BINS, T.W10, T.M, T.G0, T.audibleWindows(new Uint8Array(T.W10).fill(1, 0, 3 * T.M)), T.audibleWindows(new Uint8Array(T.W10).fill(1, 0, 3 * T.M - 1))]))';
  assert.deepEqual(JSON.parse(run({}, probe)), [8192, 4096, 1120, 108, 1, true, [true], [false]]);
  assert.deepEqual(JSON.parse(run({ MN_FFT: '4096' }, probe)), [4096, 2048, 560, 216, 2, false, [true], [false]]);
  assert.deepEqual(JSON.parse(run({ MN_FFT: '4096', MN_HOP: '1024' }, probe)), [4096, 1024, 560, 432, 4, false, [true], [false]]);
  assert.throws(() => run({ MN_FFT: '8192', MN_HOP: '3000' }, probe), /hop must divide 4096/);
  assert.throws(() => run({ MN_FFT: '5000' }, probe), /power of two/);
  // MN_JITTER: spectrum i starts at the first multiple of the display interval at or after i × hop.
  const starts = 'const T = require("./tools/real/tune"); console.log(JSON.stringify([0, 1, 2, 3, 4].map(T.startOf)))';
  assert.deepEqual(JSON.parse(run({ MN_HOP: '2048', MN_JITTER: '735' }, starts)), [0, 2205, 4410, 6615, 8820]);
  assert.deepEqual(JSON.parse(run({ MN_HOP: '2048' }, starts)), [0, 2048, 4096, 6144, 8192]);
});

// MN_GEOMETRY is the switch a future geometry would use: empty in the build, so
// every geometry runs MN_LEVELS; tools can enter a ladder (MN_GEOMETRY_JSON).
test('the geometry table is empty in the build; an entered ladder applies at its window / hop only', () => {
  const at = (e, hop, level) => { const c = new e.MosquitoClassifier({ sampleRate: SR, fftSize: 8192, hopSamples: hop }); c.setTimeOfDay('none'); c.setSensitivity(level); return c; };
  const pt = (c) => [c.ff.TAU, c.cfg.VOTE_S, c.cfg.BURST_THETA, c.cfg.BURST_K, c.cfg.BURST_W_S, c.cfg.BURST_TOL, c.cfg.BURST_GAP_S, c.cfg.BURST_EPISODE, c.cfg.BURST_MIN_FR];
  for (const level of [0, 1, 2, 3, 4, 5]) assert.deepEqual(pt(at(eng, 2048, level)), pt(at(eng, 4096, level)), `build: level ${level} is the same ladder at 8192 / 2048`);
  const file = path.join(__dirname, '..', 'tools', 'real', 'geometry-8192-2048.json'), g = JSON.parse(require('node:fs').readFileSync(file, 'utf8'))['8192/2048'];
  process.env.MN_GEOMETRY_JSON = file;
  let eng2; try { eng2 = H.loadEngine(); } finally { delete process.env.MN_GEOMETRY_JSON; }
  for (const level of [0, 1, 2, 3, 4, 5]) {
    assert.deepEqual(pt(at(eng2, 4096, level)), pt(at(eng, 4096, level)), `level ${level} at 8192 / 4096 is untouched by an entry for 8192 / 2048`);
    assert.equal(at(eng2, 4096, level).cfg.PLAUS_MODEL.w[0], at(eng, 4096, level).cfg.PLAUS_MODEL.w[0]);
    const c = at(eng2, 2048, level), L = g.LEVELS[level];
    assert.equal(c.ff.TAU, 30 * g.TAU_SCALE[level]);
    for (const k of Object.keys(L)) assert.equal(c.cfg[k], L[k], `level ${level} ${k}`);
    if (L.BURST_K !== 0) assert.deepEqual(Array.from(c.cfg.PLAUS_MODEL.w), g.PLAUS_MODEL.w);
  }
  // A classifier moved between geometries takes each one's ladder, and a level change follows it.
  const c = at(eng2, 4096, 1), g0 = pt(c);
  c.setHop(2048); assert.equal(c.cfg.BURST_K, g.LEVELS[1].BURST_K); assert.equal(c.cfg.BURST_THETA, g.LEVELS[1].BURST_THETA);
  c.setSensitivity(3); assert.equal(c.cfg.BURST_W_S, g.LEVELS[3].BURST_W_S);
  c.setHop(null); c.setSensitivity(1); assert.deepEqual(pt(c), g0);
  // Tools that override constants (_tune) keep their overrides when the geometry is found.
  const t = new eng2.MosquitoClassifier({ sampleRate: SR, fftSize: 8192, hopSamples: 2048 });
  t.setSensitivity(3); t._tune({ BURST_THETA: 0.55, TAU_BASE: 24 });
  assert.equal(t.cfg.BURST_THETA, 0.55); assert.equal(t.ff.TAU, 24 * g.TAU_SCALE[3]);
});
