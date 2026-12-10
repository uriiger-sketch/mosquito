'use strict';
// The burst path's unit of evidence (MosquitoClassifier.analyze, "Intermittency";
// _episodes). BURST_EPISODE = 0, the default: a track counts as a burst only if
// no strong track held its pitch just before it was born, and a track that
// continues another never counts. BURST_EPISODE = 1: the tracks that follow one
// another at one pitch are one EPISODE, and whichever of them first qualifies
// earns its one burst (docs/REAL_DATA.md, "Fourth round": on real recordings
// the rule of 0 marks most mosquito tracks at sensitivity 1 as continuations).
// Under both, a continuous tone that the tracker cuts into pieces is one burst
// at most. The learned score is replaced by a stub here, so the tests pin the
// counting rule and not the model.
const test = require('node:test');
const assert = require('node:assert/strict');
const H = require('./helpers');

const eng = H.loadEngine();
const T0 = 4, F0 = 600;

// Quiet noise with a 600 Hz flight tone sounding during [from, to) of each span.
function scene(seconds, spans) {
  const len = seconds * H.SR, x = H.whiteNoise(len, 0.003, H.rng(11)), tone = H.mosquitoTone(len, F0, 0.0015, H.rng(12));
  for (const [a, b] of spans) for (let i = Math.round(a * H.SR); i < Math.round(b * H.SR); i++) x[i] += tone[i] * Math.min(1, (i - a * H.SR) / 2000, (b * H.SR - i) / 2000);
  return x;
}

// Drive the engine. cut: times (s) at which every track near the tone is taken
// from the tracker, as a tracker that loses the line would (the next frame
// re-acquires it under a new id). score(track, n): the stub's model score for
// the n-th track on the tone, on the frames in which the tone's line stands
// out (whitened level ≥ 8); 0 for every other track and frame, so a track
// coasting on the memory of the tone never qualifies. Returns the bursts
// (time, pitch), the ids of the strong tracks seen on the tone, and the number
// of frames with a burst detection.
function drive(signal, cfg, { cut = [], score = () => 0.9 } = {}) {
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  clf.setTimeOfDay('none');
  clf.setSensitivity(2);
  clf._tune({ BURST_THETA: 0.6, BURST_K: 2, BURST_W_S: 30, BURST_TOL: 0.03, BURST_GAP_S: 0.1, ...cfg });
  const near = (t) => Math.abs(t.k * H.BIN_HZ - F0) < 20, order = [];
  const onTone = (t) => { const h = t.hist[t.hist.length - 1]; return near(t) && !!h && h.w1 >= 8; };
  let cur = null;
  const plaus = clf._plausibility.bind(clf);
  clf._plausibility = (t, o) => { if (o && o.dry) cur = t; return plaus(t, o); };
  const nth = (t) => { if (!order.includes(t.id)) order.push(t.id); return order.indexOf(t.id); };
  clf._plausP = () => (onTone(cur) ? score(cur, nth(cur)) : 0);
  clf.beginCalibration();
  const calib = Math.round(2 * H.SR / H.HOP), bursts = [], cuts = cut.slice();
  let i = 0, detFrames = 0, seen = 0;
  for (let end = H.N; end <= signal.length; end += H.HOP, i++) {
    if (i === calib) clf.endCalibration();
    const t = end / H.SR;
    if (cuts.length && t >= cuts[0]) { cuts.shift(); clf.ff.tracks = clf.ff.tracks.filter(q => !near(q)); }
    const d = clf.analyze(H.analyserDb(signal.subarray(end - H.N, end)), null);
    for (const q of clf.ff.tracks) if (onTone(q) && q.T >= clf.ff.TAU) nth(q);
    for (; seen < clf._burstList.length; seen++) bursts.push({ t, f: clf._burstList[seen].f });
    if (seen > clf._burstList.length) seen = clf._burstList.length;      // the list drops bursts older than BURST_W_S
    if (d.some(q => q.mode === 'burst')) detFrames++;
  }
  return { bursts, tracks: order, detFrames };
}

test('BURST_EPISODE and BURST_MIN_FR: off (0, 1) unless a level names them; levels 0, 1 and 3 do', () => {
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  const at = (level) => { clf.setSensitivity(level); return [clf.cfg.BURST_EPISODE, clf.cfg.BURST_MIN_FR]; };
  assert.deepEqual([clf.cfg.BURST_EPISODE, clf.cfg.BURST_MIN_FR], [1, 3], 'the default level, 3');
  assert.deepEqual([0, 1, 2, 3, 4, 5].map(at), [[1, 1], [1, 3], [0, 1], [1, 3], [0, 1], [0, 1]]);
});

// Today's rule, the episode rule, and the episode rule with the track
// management it was measured with ("ET": eight slots, tracks wait through
// blank runs; "ETK": loud frames also keep their lines).
const RULES = [['BURST_EPISODE 0', { BURST_EPISODE: 0 }], ['BURST_EPISODE 1', { BURST_EPISODE: 1 }],
  ['BURST_EPISODE 1, MAX_TRACKS 8, TRACK_BLANK_S 1.5', { BURST_EPISODE: 1, MAX_TRACKS: 8, TRACK_BLANK_S: 1.5 }],
  ['the same with BLANK_KEEP_W 8', { BURST_EPISODE: 1, MAX_TRACKS: 8, TRACK_BLANK_S: 1.5, BLANK_KEEP_W: 8 }]];
for (const [name, rule] of RULES) {
  test(`a continuous tone cut into pieces by the tracker is one burst (${name})`, () => {
    // 14 s of tone, the track taken away every 2 s: seven tracks, every one of
    // which the stub scores above θ.
    const r = drive(scene(22, [[T0, T0 + 14]]), rule, { cut: [6, 8, 10, 12, 14, 16] });
    assert.ok(r.tracks.length >= 6, `the tone must be re-acquired after each cut (${r.tracks.length} tracks)`);
    assert.equal(r.bursts.length, 1, JSON.stringify(r.bursts));
    assert.ok(Math.abs(r.bursts[0].f - F0) < 15);
    assert.equal(r.detFrames, 0, 'one burst is not K = 2');
  });

  test(`passes separated by silence are separate bursts (${name})`, () => {
    // Three 1.5-s passes 8 s apart: the track statistic has decayed in between.
    const r = drive(scene(30, [[4, 5.5], [12, 13.5], [20, 21.5]]), rule);
    assert.equal(r.bursts.length, 3, JSON.stringify(r.bursts));
    assert.ok(r.detFrames > 0, 'K = 2 agreeing passes are a detection');
  });
}

test('a re-acquired track earns its episode\'s burst only with BURST_EPISODE', () => {
  // One 6-s pass, the track taken away after 2 s. The stub scores the first
  // track below θ and its continuation above.
  const sig = scene(14, [[T0, T0 + 6]]), o = { cut: [6], score: (t, n) => (n === 0 ? 0.2 : 0.9) };
  const today = drive(sig, { BURST_EPISODE: 0 }, o), epi = drive(sig, { BURST_EPISODE: 1 }, o);
  assert.ok(today.tracks.length >= 2 && epi.tracks.length >= 2);
  assert.equal(today.bursts.length, 0, 'today a continuation never counts');
  assert.equal(epi.bursts.length, 1, JSON.stringify(epi.bursts));
  assert.ok(epi.bursts[0].t > 6 && Math.abs(epi.bursts[0].f - F0) < 15);
});

test('with BURST_EPISODE two such passes are a detection, without it none', () => {
  const sig = scene(26, [[4, 8], [14, 18]]), o = { cut: [5.5, 15.5], score: (t, n) => (n % 2 === 0 ? 0.2 : 0.9) };
  assert.equal(drive(sig, { BURST_EPISODE: 0 }, o).detFrames, 0);
  const epi = drive(sig, { BURST_EPISODE: 1 }, o);
  assert.equal(epi.bursts.length, 2, JSON.stringify(epi.bursts));
  assert.ok(epi.detFrames > 0);
});

test('BURST_MIN_FR counts the frames above θ, over the tracks of an episode', () => {
  const sig = scene(14, [[T0, T0 + 6]]);
  const one = drive(sig, { BURST_EPISODE: 1 }), six = drive(sig, { BURST_EPISODE: 1, BURST_MIN_FR: 6 });
  assert.equal(one.bursts.length, 1);
  assert.equal(six.bursts.length, 1);
  assert.ok(Math.abs((six.bursts[0].t - one.bursts[0].t) - 5 * H.HOP / H.SR) < 1e-9, 'the sixth scored frame, five frames after the first');
  // Each track is taken away after three frames above θ: no single track
  // reaches six, the episode does; without episodes the count is per track.
  const cut = []; for (let t = one.bursts[0].t + 2.5 * H.HOP / H.SR; t < T0 + 6; t += 0.7) cut.push(t);
  const frag = drive(sig, { BURST_EPISODE: 1, BURST_MIN_FR: 6 }, { cut });
  assert.equal(frag.bursts.length, 1, JSON.stringify(frag.bursts));
  assert.ok(frag.tracks.length >= 2 && frag.bursts[0].t > cut[0]);
  const perTrack = drive(sig, { BURST_EPISODE: 0, BURST_MIN_FR: 6 }, { cut });
  assert.equal(perTrack.bursts.length, 0, 'the first track never reaches six frames and its continuations do not count');
});

test('an episode follows the line, not a track coasting on a tone that has stopped', () => {
  // _episodes on hand-made tracks: a strong track whose line is gone (w1 < 4)
  // keeps its episode alive but must not move its pitch.
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  clf._tune({ BURST_EPISODE: 1, BURST_TOL: 0.03, BURST_GAP_S: 0.1 });
  const tau = clf.ff.TAU, tr = (id, T, w1) => ({ id, T, hist: [{ w1 }] });
  const a = tr(1, 3 * tau, 20);
  clf.ff.frames = 100; clf._episodes([a], [600]);
  const ep = clf._epOf.get(1);
  assert.equal(ep.f, 600);
  a.hist = [{ w1: 1.5 }];
  clf.ff.frames = 101; clf._episodes([a], [640]);          // coasting: reads noise
  assert.equal(ep.f, 600); assert.equal(ep.last, 101);
  const b = tr(2, 0.1 * tau, 9);                            // a new weak track on the tone joins …
  clf.ff.frames = 102; clf._episodes([a, b], [650, 603]);
  assert.equal(clf._epOf.get(2), ep);
  const c = tr(3, 2 * tau, 9);                              // … one at another pitch does not
  clf.ff.frames = 103; clf._episodes([a, b, c], [650, 603, 700]);
  assert.notEqual(clf._epOf.get(3), ep);
  // After BURST_GAP_S without a strong track the episode cannot be joined.
  clf.ff.frames = 104; clf._episodes([], []);
  clf.ff.frames = 106; clf._episodes([tr(4, 2 * tau, 9)], [601]);
  assert.notEqual(clf._epOf.get(4), ep);
});
