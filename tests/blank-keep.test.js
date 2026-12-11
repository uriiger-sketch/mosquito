'use strict';
// Frame blanking (FarFieldTracker.process §2). A frame whose mean local
// normaliser exceeds BLANK_NORM is discarded whole — unless BLANK_KEEP_W > 0,
// when the bins that stand out of the LOCAL level by that factor keep their
// evidence (docs/REAL_DATA.md, "Third round": on real recordings 19–59 % of
// the frames with an audible mosquito are such frames). These tests pin both
// behaviours on a tone that sounds only while the room is loud.
const test = require('node:test');
const assert = require('node:assert/strict');
const H = require('./helpers');

const eng = H.loadEngine();

// 30 s of quiet noise; from 8 s on, 1.5-s broadband bursts (+14 dB) every 4 s.
// With `tone`, a 600 Hz flight tone sounds during the bursts only, ≈ 17 dB
// above the burst's level in its bin (3-bin signal over per-bin noise).
function scene({ tone }) {
  const R = H.rng(5), len = 30 * H.SR, x = H.whiteNoise(len, 0.003, R);
  const loud = H.whiteNoise(len, 0.015, H.rng(6)), t = tone ? H.mosquitoTone(len, 600, 0.012, H.rng(7)) : null;
  const inBurst = (i) => { const s = i / H.SR; return s >= 8 && (s - 8) % 4 < 1.5; };
  for (let i = 0; i < len; i++) if (inBurst(i)) x[i] += loud[i] + (t ? t[i] : 0);
  return x;
}

// Drive the engine; per frame after calibration: was it blanked, was it a loud
// frame kept, the strongest track near 600 Hz relative to τ, and whether a
// track there was updated by this frame (a blanked frame updates none).
function drive(signal, cfg) {
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  clf.setTimeOfDay('none');
  clf.setSensitivity(3);
  if (cfg) clf._tune(cfg);
  let last = null;
  const proc = clf.ff.process.bind(clf.ff);
  clf.ff.process = (db) => (last = proc(db));
  clf.beginCalibration();
  const calib = Math.round(2 * H.SR / H.HOP), out = [];
  let i = 0;
  for (let end = H.N; end <= signal.length; end += H.HOP, i++) {
    if (i === calib) clf.endCalibration();
    clf.analyze(H.analyserDb(signal.subarray(end - H.N, end)), null);
    if (i < calib) continue;
    const near = clf.ff.tracks.filter(t => Math.abs(t.k * H.BIN_HZ - 600) < 25);
    out.push({ t: end / H.SR, blanked: clf.ff.blanked, loud: !!(last && last.loud), T: Math.max(0, ...near.map(t => t.T)) / clf.ff.TAU,
               fresh: near.some(t => t.miss === 0 && t.T >= clf.ff.TAU),
               strong: clf.ff.tracks.filter(t => t.T >= clf.ff.TAU).length });
  }
  return out;
}
const during = (frames) => frames.filter(f => f.t >= 8.4 && (f.t - 8) % 4 > 0.4 && (f.t - 8) % 4 < 1.4);   // frames wholly inside a burst

test('the default discards a broadband-loud frame whole (BLANK_KEEP_W = 0)', () => {
  const cfg = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ }).cfg;
  assert.equal(cfg.BLANK_KEEP_W, 0);
  assert.equal(cfg.BLANK_NORM, 2);
  const fr = drive(scene({ tone: true })), d = during(fr);
  assert.ok(d.length >= 50, `${d.length} burst frames`);
  assert.ok(d.filter(f => f.blanked).length >= 0.9 * d.length, 'the burst frames must be blanked');
  assert.equal(fr.filter(f => f.loud).length, 0);
  assert.ok(d.filter(f => f.fresh).length <= 0.1 * d.length, 'a blanked frame must not feed the track of the tone');
});

test('BLANK_KEEP_W keeps a line that stands out of a loud frame', () => {
  const fr = drive(scene({ tone: true }), { BLANK_KEEP_W: 8 }), d = during(fr);
  assert.equal(fr.filter(f => f.blanked).length, 0, 'no frame is discarded whole');
  assert.ok(d.filter(f => f.loud).length >= 0.9 * d.length, 'the burst frames are loud frames');
  assert.ok(d.filter(f => f.fresh).length >= 0.8 * d.length, 'the tone is tracked above τ through the bursts');
});

test('BLANK_KEEP_W: a loud frame without a line moves no track', () => {
  const fr = drive(scene({ tone: false }), { BLANK_KEEP_W: 8 }), d = during(fr);
  assert.ok(d.filter(f => f.loud).length >= 0.9 * d.length);
  assert.equal(d.filter(f => f.strong > 0).length, 0, 'broadband noise alone must not raise a track to τ');
});
