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

// ── What reaches the app's user (docs/REAL_DATA.md, "Sixth round") ──────────
// appEvents mirrors index.html App.handleDetections (tests/possible-tier.test.js
// compares the two on the real handler); these pin its rule and the tiers.
const cd = (f0, conf, track) => det(f0, { conf, track });

test('appEvents: one event per track; a new track within ±10 % and 60 s joins; the peak makes it confident', () => {
  assert.deepEqual([T.APP.CONF_UPLOAD, T.APP.LOCAL_CD_S, T.APP.REACQUIRE_TOL, T.APP.source], [0.7, 60, 0.1, 'index.html']);
  assert.equal(T.OLD_CONF_MIN, 0.5);
  const fps = 44100 / 4096, at = (sec) => Math.round(sec * fps);
  const ds = Array.from({ length: at(200) }, () => []);
  ds[at(1)].push(cd(500, 0.40, 1));            // event A, possible
  ds[at(2)].push(cd(500, 0.45, 1));
  ds[at(10)].push(cd(540, 0.80, 2));           // new track, +8 %, 8 s later: joins A and makes it confident
  ds[at(30)].push(cd(700, 0.60, 3));           // event B (another pitch)
  ds[at(71)].push(cd(505, 0.30, 4));           // 61 s after A was last heard: event C
  ds[at(72)].push(cd(505, 0.20, 1));           // track 1 again: still event A (keyed by track), whatever the time
  const { evs, tag } = T.appEvents(ds);        // every detection is an event
  assert.deepEqual(evs.map(e => [+e.peak.toFixed(2), e.n, e.tConf !== null]), [[0.8, 4, true], [0.6, 1, false], [0.3, 1, false]]);
  assert.deepEqual([tag[at(1)][0].conf, tag[at(2)][0].conf, tag[at(10)][0].conf, tag[at(72)][0].conf], [false, false, true, true],
                   'a detection is confident from the frame its event reaches 0.70');
  assert.equal(tag[at(1)][0].ev, tag[at(10)][0].ev);
  // The app until the sixth round: a new event needs 0.50; a weaker detection that joins none is dropped.
  const old = T.appEvents(ds, { confMin: T.OLD_CONF_MIN });
  assert.deepEqual(old.evs.map(e => [+e.peak.toFixed(2), e.n]), [[0.8, 1], [0.6, 1]]);
  assert.deepEqual([old.tag[at(1)][0], old.tag[at(2)][0], old.tag[at(71)][0], old.tag[at(72)][0]], [null, null, null, null]);
  assert.equal(old.tag[at(10)][0].conf, true);
});

test('appEvents: of two recent events at the pitch the latest heard wins; the strongest detection of a frame comes first', () => {
  const ds = Array.from({ length: 40 }, () => []);
  ds[1].push(cd(500, 0.6, 1)); ds[5].push(cd(530, 0.6, 2).track === 2 ? { ...cd(560, 0.6, 2) } : null);   // 500 and 560: 12 % apart, two events
  ds[20].push(cd(530, 0.9, 3));                 // within 10 % of both: joins the one heard last (560)
  const { evs } = T.appEvents(ds);
  assert.deepEqual(evs.map(e => [e.n, +e.peak.toFixed(1)]), [[1, 0.6], [2, 0.9]]);
});

test('scoreRecording.app: windows and events per tier; a possible detection is visible, a dropped one was not', () => {
  const lowBurst = (f0, track) => det(f0, { conf: 0.45, track }), sure = (f0, track) => det(f0, { conf: 0.75, track });
  const { lab, f0s, ds } = recording(4, { 0: three(600), 1: three(600), 2: three(600), 3: three(600) }, {
    0: [[40, lowBurst(605, 'b1')]],             // possible, at the pitch: visible now, dropped before
    1: [[40, sure(450, 'b2')]],                 // confident, wrong pitch
    2: [[40, sure(598, 'b3')]],                 // confident, at the pitch
  });
  const r = T.scoreRecording({ site: 's', kind: 'field' }, ds, lab, f0s);
  assert.deepEqual(r.app.all, { events: 2, eventsMatched: 1, windowsDetected: 3, detectedWindows: 3, f0MatchedWindows: 2 },
                   '605 and 598 Hz are one insect to the app (±10 %, < 60 s): one event, at the pitch');
  assert.deepEqual(r.app.old, { events: 2, eventsMatched: 1, windowsDetected: 2, detectedWindows: 2, f0MatchedWindows: 1 });
  assert.deepEqual(r.app.confident, { events: 2, eventsMatched: 1, windowsDetected: 2, detectedWindows: 2, f0MatchedWindows: 1 });
  assert.deepEqual(r.app.oldConfident, r.app.confident);
  assert.equal(r.f0MatchedWindows, r.app.all.f0MatchedWindows, 'every detection an event: the engine\'s own windows');
  const bg = T.scoreRecording({ site: 'b', kind: 'background' }, ds);
  assert.deepEqual([bg.app.all.events, bg.app.all.eventsMatched, bg.app.all.windowsDetected, bg.app.confident.windowsDetected], [2, 0, 3, 2]);
  const a = T.aggregate({ m: r, b: bg });
  assert.deepEqual(Object.keys(a.tiers), ['all', 'confident', 'old', 'oldConfident']);
  assert.deepEqual([a.tiers.all.recallF0.k, a.tiers.all.recallF0.n, a.tiers.old.recallF0.k, a.tiers.confident.recallF0.k], [2, 4, 1, 1]);
  assert.deepEqual([a.tiers.all.bgEvents, a.tiers.all.bgChance.k, a.tiers.confident.bgEvents, a.tiers.confident.bgChance.k], [2, 3, 2, 2]);
  assert.deepEqual([a.tiers.confident.eventsMatched, a.tiers.confident.events, a.tiers.confident.matchedShare.value], [1, 4, 0.25],
                   'background events and events at another pitch count against the share');
});
