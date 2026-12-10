'use strict';
// Track management in FarFieldTracker (docs/REAL_DATA.md, "Fourth round").
// TRACK_BLANK_S: a frame discarded for its broadband level (process() §2)
// says nothing about a tone. By default (0) it counts as a miss, so a blank run
// longer than TRACK_MISS_S (0.4 s) ends every track; on real recordings blank
// runs last 0.09–0.65 s (median) and 19–59 % of the frames with an audible
// mosquito are blanked. With TRACK_BLANK_S > 0 a track waits that long through
// blanked frames, and its continuity is taken over the frames that were not
// blanked. MAX_TRACKS: how many lines can be followed at once.
const test = require('node:test');
const assert = require('node:assert/strict');
const H = require('./helpers');

const eng = H.loadEngine();

// 30 s of quiet noise with a 600 Hz flight tone from 4 s on; broadband bursts
// (+14 dB) of `burst` s at 10 s and 18 s.
function scene(burst) {
  const len = 30 * H.SR, x = H.whiteNoise(len, 0.003, H.rng(5)), loud = H.whiteNoise(len, 0.015, H.rng(6));
  const tone = H.mosquitoTone(len, 600, 0.003, H.rng(7), 4 * H.SR);
  for (let i = 0; i < len; i++) { const s = i / H.SR; x[i] += tone[i] + ((s >= 10 && s < 10 + burst) || (s >= 18 && s < 18 + burst) ? loud[i] : 0); }
  return x;
}

// Per frame after calibration: time, blanked?, and the strongest track on the tone.
function drive(signal, cfg) {
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  clf.setTimeOfDay('none');
  clf.setSensitivity(3);
  if (cfg) clf._tune(cfg);
  clf.beginCalibration();
  const calib = Math.round(2 * H.SR / H.HOP), out = [];
  let i = 0;
  for (let end = H.N; end <= signal.length; end += H.HOP, i++) {
    if (i === calib) clf.endCalibration();
    clf.analyze(H.analyserDb(signal.subarray(end - H.N, end)), null);
    if (i < calib) continue;
    const t = clf.ff.tracks.filter(q => Math.abs(q.k * H.BIN_HZ - 600) < 12).sort((a, b) => b.T - a.T)[0];
    out.push({ t: end / H.SR, blanked: clf.ff.blanked, id: t ? t.id : 0, miss: t ? t.miss : -1, blank: t ? t.blank : -1,
               last: t ? t.hist[t.hist.length - 1] : undefined, pres: t && t.feat ? t.feat.pres : NaN, tracks: clf.ff.tracks.length });
  }
  return out;
}
const at = (fr, s) => fr.find(f => f.t >= s);

test('the default: a blanked frame is a miss, and 0.7 s of them ends the track', () => {
  const cfg = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ }).cfg;
  assert.equal(cfg.TRACK_BLANK_S, 0);
  assert.equal(cfg.MAX_TRACKS, 4);
  const fr = drive(scene(0.7));
  const run = fr.filter(f => f.t > 10.2 && f.t < 10.7);
  assert.ok(run.length >= 4 && run.every(f => f.blanked), 'the burst frames must be blanked');
  const before = at(fr, 9.5), after = at(fr, 12.5);
  assert.ok(before.id > 0 && after.id > 0, 'the tone is tracked before and after the burst');
  assert.notEqual(after.id, before.id, 'the track must have ended in the blank run');
  assert.ok(fr.every(f => f.last !== false), 'no history entry is marked blanked');
});

test('TRACK_BLANK_S: the track waits through the blank run and resumes', () => {
  const fr = drive(scene(0.7), { TRACK_BLANK_S: 1.5 });
  const before = at(fr, 9.5), after = at(fr, 12.5), inRun = at(fr, 10.45);
  assert.ok(inRun.blanked);
  assert.equal(inRun.id, before.id);
  assert.equal(inRun.miss, 0, 'a blanked frame does not count toward TRACK_MISS_S');
  assert.ok(inRun.blank >= 2, 'it counts toward TRACK_BLANK_S');
  assert.equal(inRun.last, false, 'and enters the history as "blanked"');
  assert.equal(after.id, before.id, 'the same track after the burst');
  assert.equal(after.blank, 0);
  // Continuity over the frames that were not blanked: the tone was there in all of them.
  const just = at(fr, 11.2);
  assert.equal(just.id, before.id);
  assert.ok(just.pres >= 0.9, `continuity ${just.pres} just after the run`);
});

test('TRACK_BLANK_S: a blank run longer than it still ends the track', () => {
  const fr = drive(scene(2.5), { TRACK_BLANK_S: 1.5 });
  const before = at(fr, 9.5), after = at(fr, 14.5);
  assert.ok(before.id > 0 && after.id > 0);
  assert.notEqual(after.id, before.id);
  assert.equal(at(fr, 12.2).id, 0, 'no track on the tone 2.2 s into the run');
});

test('MAX_TRACKS: a sixth line is followed only when there is a slot for it', () => {
  // Six flight tones at unrelated pitches, the weakest last.
  const len = 12 * H.SR, f = [311, 367, 433, 521, 617, 743];
  const x = H.mix(H.whiteNoise(len, 0.003, H.rng(1)), ...f.map((hz, j) => H.mosquitoTone(len, hz, 0.004 - 0.0004 * j, H.rng(20 + j), 3 * H.SR)));
  const count = (cfg) => {
    const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
    clf.setTimeOfDay('none'); clf.setSensitivity(3); if (cfg) clf._tune(cfg);
    clf.beginCalibration();
    const calib = Math.round(2 * H.SR / H.HOP);
    let i = 0, most = 0, onTones = 0;
    for (let end = H.N; end <= len; end += H.HOP, i++) {
      if (i === calib) clf.endCalibration();
      clf.analyze(H.analyserDb(x.subarray(end - H.N, end)), null);
      most = Math.max(most, clf.ff.tracks.length);
      if (end / H.SR > 8) onTones = Math.max(onTones, f.filter(hz => clf.ff.tracks.some(q => q.T >= clf.ff.TAU && Math.abs(q.k * H.BIN_HZ - hz) < 12)).length);
    }
    return { most, onTones };
  };
  const four = count(), eight = count({ MAX_TRACKS: 8 });
  assert.equal(four.most, 4);
  assert.ok(four.onTones <= 4);
  assert.ok(eight.most > 4 && eight.most <= 8);
  assert.equal(eight.onTones, 6, 'every tone has a strong track');
});

test('a level that names the structure constants sets them, and the next level does not inherit them', () => {
  // No shipped level names them; a level that will is simulated in a private copy of the engine.
  const vm = require('vm'), fs = require('fs'), path = require('path');
  const ctx = vm.createContext({ console: { log() {}, info() {}, debug() {}, warn() {}, error() {} } });
  for (const f of ['js/species.js', 'js/detector.js']) vm.runInContext(fs.readFileSync(path.join(__dirname, '..', f), 'utf8'), ctx);
  // MN_LEVELS[level]. The burst-rule constants are named by levels 0, 1 and 3 (expected below).
  vm.runInContext('Object.assign(MN_LEVELS[1], { MAX_TRACKS: 8, TRACK_BLANK_S: 1.5, BURST_EPISODE: 1, BURST_MIN_FR: 3 })', ctx);
  const clf = new (vm.runInContext('MosquitoClassifier', ctx))({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  const pick = () => [clf.cfg.MAX_TRACKS, clf.cfg.TRACK_BLANK_S, clf.cfg.BURST_EPISODE, clf.cfg.BURST_MIN_FR, clf.ff.maxBlank > 0];
  assert.deepEqual(pick(), [4, 0, 1, 3, false], 'level 3, the default');
  clf.setSensitivity(1);
  assert.deepEqual(pick(), [8, 1.5, 1, 3, true]);
  // A track that was waiting through a blank run when the level changes is not ended by its counter.
  clf.ff.tracks = [{ id: 1, k: 100, T: 50, miss: 0, blank: 3, age: 9, hist: [], votes: [] }];
  for (const [level, ep, minFr] of [[2, 0, 1], [3, 1, 3], [4, 0, 1], [5, 0, 1], [0, 1, 1]]) {
    clf.setSensitivity(level);
    assert.deepEqual(pick(), [4, 0, ep, minFr, false], `level ${level}`);
  }
  clf.ff._prune();
  assert.equal(clf.ff.tracks.length, 1);
  clf.setSensitivity(1);
  assert.deepEqual(pick(), [8, 1.5, 1, 3, true], 'and back');
});
