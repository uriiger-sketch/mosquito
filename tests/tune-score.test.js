'use strict';
// tools/real/tune.js scores a recording from its per-frame detections and the
// detector-independent "audible mosquito" labels. Its any-pitch recall counts
// a false alarm inside a mosquito recording as a hit, so it also reports an
// f0-matched recall, octave-only agreements and the chance rate on background
// audio (tune.js header). These tests pin that counting on synthetic
// detections and labels: no audio and no engine run.
const test = require('node:test');
const assert = require('node:assert');
const T = require('../tools/real/tune');

const W = T.W10;                                   // frames per 10-s window
const det = (f0, extra = {}) => ({ track: 1, genus: 'Aedes', sp: 'aedes_aegypti', level: 'presence', conf: 0.5, f0, mode: 'burst', ...extra });
// n windows (+ a partial one that must be ignored); tones[k] = [[frame, f0], …], dets[k] likewise.
function recording(n, tones, dets) {
  const len = n * W + 7, lab = new Uint8Array(len), f0s = new Float32Array(len), ds = Array.from({ length: len }, () => []);
  for (const [k, list] of Object.entries(tones)) for (const [i, f] of list) { lab[k * W + i] = 1; f0s[k * W + i] = f; }
  for (const [k, list] of Object.entries(dets)) for (const [i, d] of list) ds[k * W + i].push(d);
  return { lab, f0s, ds };
}
const three = (f) => [[10, f], [11, f], [12, f]];   // an audible window needs ≥ 3 tonal frames

test('f0Relation: same pitch within ±6 %, octave above, octave below, or none', () => {
  assert.equal(T.F0_TOL, 0.06);
  assert.equal(T.f0Relation(600, 600), 1);
  assert.equal(T.f0Relation(635.9, 600), 1);
  assert.equal(T.f0Relation(564.1, 600), 1);
  assert.equal(T.f0Relation(637, 600), 0);
  assert.equal(T.f0Relation(563, 600), 0);
  assert.equal(T.f0Relation(1200, 600), 2);
  assert.equal(T.f0Relation(1130, 600), 2);        // 2× within 6 % of 1200
  assert.equal(T.f0Relation(300, 600), 3);
  assert.equal(T.f0Relation(317, 600), 3);         // ½× within 6 % of 300
  assert.equal(T.f0Relation(319, 600), 0);
  assert.equal(T.f0Relation(450, 600), 0);
  assert.equal(T.f0Relation(NaN, 600), 0);
  assert.equal(T.f0Relation(600, 0), 0);           // no tone in that frame
});

test('a mosquito recording: any-pitch, f0-matched and octave-only windows are counted apart', () => {
  const { lab, f0s, ds } = recording(7, {
    0: three(600),                                  // matched: detection at 610
    1: three(600),                                  // any pitch only: detection at 450
    2: three(600),                                  // octave below only: detection at 300
    3: three(400),                                  // octave above only: detection at 800
    4: [[5, 400], [6, 400], [50, 700]],             // two tones; the detection matches the second
    5: three(600),                                  // audible, nothing detected
    6: [[3, 600], [4, 600]],                        // 2 tonal frames: NOT audible; a detection here is "inaudible"
  }, {
    0: [[40, det(610)]],
    1: [[40, det(450)]],
    2: [[40, det(300)], [41, det(450)]],
    3: [[2, det(800)]],
    4: [[100, det(450)], [101, det(690)]],
    6: [[20, det(600)]],
  });
  const r = T.scoreRecording({ site: 's', kind: 'mosquito', genus: 'Aedes', sp: 'aedes_aegypti' }, ds, lab, f0s);
  assert.equal(r.windows, 7);                       // the 7 trailing frames are not a window
  assert.equal(r.audibleWindows, 6);
  assert.equal(r.detectedWindows, 5);               // windows 0–4
  assert.equal(r.f0MatchedWindows, 2);              // windows 0 and 4
  assert.equal(r.octaveOnlyWindows, 2);             // windows 2 and 3
  assert.equal(r.octaveHalfWindows, 1);             // window 2
  assert.equal(r.windowsDetected, 6);               // + the inaudible window 6
  // The earlier fields come first and in their earlier order (the published
  // tables and tools/real/burst-choose.js compare them as JSON).
  assert.deepEqual(Object.keys(r).slice(0, 9), ['site', 'kind', 'events', 'hours', 'audibleWindows', 'detectedWindows', 'genusOk', 'speciesN', 'speciesOk']);
});

test('a window that matches at the pitch is a match even if another detection is an octave off', () => {
  const { lab, f0s, ds } = recording(1, { 0: three(600) }, { 0: [[1, det(300)], [90, det(595)]] });
  const r = T.scoreRecording({ site: 's', kind: 'field' }, ds, lab, f0s);
  assert.deepEqual([r.detectedWindows, r.f0MatchedWindows, r.octaveOnlyWindows, r.octaveHalfWindows], [1, 1, 0, 0]);
  assert.equal(r.genusOk, undefined);               // field recordings carry no species label
});

test('a detection is compared with the tones of its own window only', () => {
  const { lab, f0s, ds } = recording(2, { 0: three(600), 1: three(450) }, { 0: [[W - 1, det(450)]], 1: [[0, det(600)]] });
  const r = T.scoreRecording({ site: 's', kind: 'field' }, ds, lab, f0s);
  assert.deepEqual([r.audibleWindows, r.detectedWindows, r.f0MatchedWindows, r.octaveOnlyWindows], [2, 2, 0, 0]);
});

test('a background recording: windows and windows with a detection (the chance rate)', () => {
  const { ds } = recording(5, {}, { 1: [[0, det(500)], [1, det(500)]], 3: [[W - 1, det(700, { track: 2 })]] });
  ds[5 * W + 2].push(det(500, { track: 3 }));       // in the trailing partial window: an event, not a window
  const r = T.scoreRecording({ site: 'b', kind: 'background' }, ds);
  assert.equal(r.windows, 5);
  assert.equal(r.windowsDetected, 2);
  assert.equal(r.audibleWindows, undefined);
  assert.equal(r.f0MatchedWindows, undefined);
  assert.equal(r.events, 1);                        // same genus within 60 s: one event, as the app counts
});

test('aggregate keeps the earlier fields and adds the controls with Wilson intervals', () => {
  const files = {
    a: { site: 'cdc', kind: 'mosquito', events: 3, hours: 0.2, audibleWindows: 50, detectedWindows: 10, genusOk: 2, speciesN: 0, speciesOk: 0,
         windows: 70, windowsDetected: 13, f0MatchedWindows: 6, octaveOnlyWindows: 2, octaveHalfWindows: 1 },
    b: { site: 'drc', kind: 'field', events: 4, hours: 0.1, audibleWindows: 40, detectedWindows: 8,
         windows: 45, windowsDetected: 9, f0MatchedWindows: 7, octaveOnlyWindows: 0, octaveHalfWindows: 0 },
    c: { site: 'bus-stop', kind: 'background', events: 5, hours: 0.5, windows: 180, windowsDetected: 9 },
    d: { site: 'speech-background', kind: 'background', events: 1, hours: 0.1, windows: 36, windowsDetected: 3 },
  };
  const a = T.aggregate(files);
  assert.deepEqual(Object.keys(a).slice(0, 7), ['cdcRecall', 'fieldRecall', 'fieldEventsPerHour', 'bgFAperHour', 'genusAcc', 'speciesAcc', 'speciesN']);
  assert.deepEqual([a.cdcRecall.k, a.cdcRecall.n, a.fieldRecall.k, a.fieldRecall.n], [10, 50, 8, 40]);
  assert.deepEqual([a.cdcRecallF0.k, a.cdcRecallF0.n], [6, 50]);
  assert.deepEqual([a.fieldRecallF0.k, a.fieldRecallF0.n], [7, 40]);
  assert.deepEqual([a.cdcOctaveOnly.k, a.fieldOctaveOnly.k], [2, 0]);
  assert.deepEqual([a.bgChance.k, a.bgChance.n, a.bgChance.value], [12, 216, 0.056]);
  assert.deepEqual(a.bgChance.ci95, [0.032, 0.095]);          // Wilson 95 % of 12/216
  assert.deepEqual([a.cdcInaudible.k, a.cdcInaudible.n], [3, 20]);
  assert.deepEqual([a.fieldInaudible.k, a.fieldInaudible.n], [1, 5]);
  assert.equal(a.bgFAperHour.k, 6);
  // No background recording in the set: no chance rate, as for the other rates.
  assert.equal(T.aggregate({ a: files.a }).bgChance, null);
});
