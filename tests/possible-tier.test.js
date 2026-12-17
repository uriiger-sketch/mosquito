'use strict';
// What the app does with a detection AFTER the engine reports it (index.html
// App.handleDetections; docs/REAL_DATA.md, "Sixth round: what reaches the user").
//  • The sensitivity level is the operating point: every detection the engine
//    reports starts or joins an event. There is no second confidence cut.
//  • Below CONF_UPLOAD an event is "possible": on the dial, in History, counted
//    as possible. It is never uploaded and never a training step, whoever
//    calls the client. From CONF_UPLOAD it is a detection: counted, shared once.
//  • Alerts and the local map marker come once per event, at CONF_ALERT.
//  • tools/real/realdata.js appEvents (the measurements) forms the same events.
//  • The engine reports what a burst detection rests on (Detection.evidence);
//    its confidence stays 0.9 × the mean score.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const H = require('./helpers');
const R = require('../tools/real/realdata');

const eng = H.loadEngine();
const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const grab = (re, what) => { const m = html.match(re); assert.ok(m, `index.html defines ${what}`); return m[0]; };
const FLC = grab(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m, 'FederatedLearningClient');
const APP = grab(/^class App \{[\s\S]*?\n\}\n/m, 'App');
const HIST = grab(/^class HistoryStore \{[\s\S]*?\n\}\n/m, 'HistoryStore');
const CONSTS = ['CONF_ALERT', 'CONF_UPLOAD', 'LOCAL_CD', 'SERVER_CD', 'REACQUIRE_TOL', 'TEMP_SOURCES', 'ID_METHOD', 'genusOf', 'tempSourceOf',
                'presenceLabel', 'presenceColor', 'countsText', 'fmtTime', 'STATION_GAP_MS']
  .map(n => grab(new RegExp(`^const ${n}\\s*=.*$`, 'm'), n)).join('\n');
const FNS = ['stationSummary', 'stationSummaryText', 'fmtDuration', 'conditionLine', 'batteryLine']
  .map(n => grab(new RegExp(`^function ${n}\\([\\s\\S]*?\\n\\}\\n`, 'm'), n)).join('\n');

function page() {
  const store = new Map();
  const ctx = {
    fetches: [], xhrs: [], said: [], markers: [],
    localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => { store.set(k, String(v)); }, removeItem: k => { store.delete(k); } },
    store: { getJSON: (k, d) => d, setJSON() {}, del() {} },
    crypto: globalThis.crypto, Math, JSON, Date, Number, Array, Object, Set, Map, Uint8Array, Uint32Array, parseFloat, String, Error, Promise,
    console: { log() {}, warn() {} }, setTimeout() {}, clearTimeout() {},
    fetchWithTimeout: (url) => { ctx.fetches.push(url); return Promise.reject(new Error('offline')); },
    XMLHttpRequest: function () { this.open = (m, u) => ctx.xhrs.push(u); this.setRequestHeader = () => {}; this.send = () => {}; },
    window: { _app: null, SERVER_URL: '' }, APP_VERSION: '0.0.0',
    $: () => ({ value: '', checked: false, setAttribute() {}, style: { setProperty() {} }, classList: { add() {}, remove() {} } }), setHidden() {}, setText() {},
    WINGBEAT_MODEL: eng.WINGBEAT_MODEL, SPECIES_DB: eng.SPECIES_DB, getNativeSpecies: eng.getNativeSpecies, getLocalTaxon: eng.getLocalTaxon,
    SPECIES_BY_ID: Object.fromEntries(eng.SPECIES_DB.map(s => [s.id, s])), candsOf: () => [],
  };
  vm.createContext(ctx);
  vm.runInContext(`${CONSTS}\n${FNS}\n${FLC}\n${HIST}\n${APP}\nObject.assign(this, { FederatedLearningClient, HistoryStore, App, CONF_ALERT, CONF_UPLOAD, LOCAL_CD, REACQUIRE_TOL, presenceLabel, countsText, stationSummary, stationSummaryText });`, ctx);
  return ctx;
}
const P = page();
const T0 = Date.UTC(2026, 11, 10, 22), HOP_MS = 1000 * H.HOP / H.SR;
const CULEX = eng.SPECIES_DB.find(s => s.id === 'culex');
// A detection as the engine reports it; label: what this build never gives (a claimed genus), to reach the training step.
const det = (f0, conf, trackId, extra = {}) => ({ species: CULEX, genus: 'Culex', taxonLevel: 'presence', posterior: [{ id: 'culex', p: 0.4 }],
  f0, frequency: f0, confidence: conf, snr: 14, range: 'far', voteFraction: 1, trackId, tempC: 26, tempSD: 3.5, tempSource: 'default', ...extra });

// An App on the real prototype with stubbed UI: its real handleDetections, a
// real upload client with a shared location (so a confident event CAN be sent).
function app({ station = false } = {}) {
  const P = page();                                            // its own storage: nothing queued by another test
  P.localStorage.setItem('mosquitonet_loc_offset', JSON.stringify({ dLat: 0.004, dLng: -0.006 }));
  const records = [], alerts = [], quiet = [], markers = [];
  const a = Object.assign(Object.create(P.App.prototype), {
    deviceLat: 13.75, deviceLng: 100.5, fedClient: new P.FederatedLearningClient(),
    mapCtrl: { addLocalDetection: (lat, lng, sp, info) => markers.push(info) },
    history: { add: (r) => (records.push(r), r), markDirty() {}, events: () => records },
    onNewEvent: (d, conf) => alerts.push(conf), onQuietEvent: () => quiet.push(1),
    sessionCounts: {}, session: { start: T0, detections: 0, possible: 0 }, _serverCooldown: {},
    station: station ? { start: T0, times: [], possible: [] } : null,
  });
  P.window._app = a;
  const queue = () => JSON.parse(JSON.stringify(a.fedClient._loadQueue()));
  return { P, a, records, alerts, quiet, markers, queue };
}

test('thresholds: no CONF_MIN any more; alerts from 0.50, confident from 0.70; the client holds the same number', () => {
  assert.ok(!/\bCONF_MIN\b/.test(html), 'index.html has no CONF_MIN');
  assert.deepEqual([P.CONF_ALERT, P.CONF_UPLOAD, P.FederatedLearningClient.SHARE_MIN], [0.5, 0.7, 0.7]);
  assert.equal(P.presenceLabel(0.69), 'Possible mosquito');
  assert.equal(P.presenceLabel(0.01), 'Possible mosquito');
  assert.equal(P.presenceLabel(0.70), 'Mosquito detected');
});

test('every detection the engine reports is an event: shown, in History, counted as possible — even at 1 %', () => {
  const { a, records, alerts, quiet, markers, queue } = app();
  a.handleDetections([det(455, 0.01, 1)], T0);
  assert.equal(records.length, 1, 'in History');
  assert.equal(records[0].conf, 0.01);
  assert.deepEqual([a.session.detections, a.session.possible], [0, 1]);
  assert.ok(a._lastLock && a._lastLock.conf === 0.01, 'on the dial');
  assert.deepEqual([alerts.length, markers.length, quiet.length], [0, 0, 1], 'no alert and no map marker below CONF_ALERT; the counts are redrawn');
  assert.deepEqual([queue().length, a.fedClient.localSteps], [0, 0], 'not shared, not trained on');
  a.handleDetections([det(455, 0.49, 1)], T0 + 1000);
  assert.deepEqual([records.length, records[0].conf, alerts.length], [1, 0.49, 0]);
});

test('an event alerts once, when its peak first reaches CONF_ALERT; it becomes a detection once, at CONF_UPLOAD', () => {
  const { a, records, alerts, markers, queue } = app({ station: true });
  a.handleDetections([det(455, 0.30, 1)], T0);
  assert.deepEqual([a.station.times.length, a.station.possible.length], [0, 1]);
  a.handleDetections([det(455, 0.55, 1)], T0 + 1000);
  assert.deepEqual([alerts, markers.length], [[0.55], 1], 'one alert, one local marker');
  a.handleDetections([det(455, 0.65, 1)], T0 + 2000);
  assert.deepEqual([alerts.length, a.session.detections, a.session.possible, queue().length], [1, 0, 1, 0], 'still possible: nothing sent');
  a.handleDetections([det(455, 0.72, 1, { taxonLevel: 'genus' })], T0 + 3000);
  assert.deepEqual([a.session.detections, a.session.possible], [1, 0], 'moved from possible to detections');
  assert.deepEqual([a.station.times, a.station.possible], [[T0 + 3000], []].map(x => x), 'and in the station count, at the time it became confident');
  assert.equal(queue().length, 1, 'shared once it is confident');
  assert.ok(queue()[0].confidence >= 0.7);
  a.handleDetections([det(455, 0.95, 1)], T0 + 4000);
  a.handleDetections([det(455, 0.20, 1)], T0 + 5000);
  assert.deepEqual([alerts.length, markers.length, a.session.detections, a.session.possible, queue().length, records.length], [1, 1, 1, 0, 1, 1]);
  assert.equal(records[0].conf, 0.95, 'History keeps the peak');
});

test('a possible event is never uploaded and never trains, whatever its label, for as long as it stays below 0.70', () => {
  const { P, a, queue } = app();
  let steps = 0;
  a.fedClient.trainingLabel = () => 2;                       // as if the build claimed a genus (it claims none)
  const update = a.fedClient.update.bind(a.fedClient);
  a.fedClient.update = (d, l) => { steps++; return update(d, l); };
  for (let i = 0; i < 400; i++) a.handleDetections([det(455 + (i % 7), 0.69 * ((i % 10) + 1) / 10, 1 + (i % 5), { taxonLevel: 'genus' })], T0 + i * 700);
  assert.ok(a.session.possible >= 1);
  assert.deepEqual([a.session.detections, queue().length, steps, a.fedClient.localSteps, P.xhrs.length], [0, 0, 0, 0, 0]);
  // … and the client itself refuses, whoever calls it.
  assert.equal(a.fedClient.reportDetection(det(455, 0.699, 9)), false);
  assert.equal(queue().length, 0);
  update(det(455, 0.699, 9), 2);
  assert.equal(a.fedClient.localSteps, 0, 'no training step below SHARE_MIN');
  update(det(455, 0.70, 9), 2);
  assert.equal(a.fedClient.localSteps, 1, 'a confident detection with a claimed label does train');
  assert.equal(a.fedClient.reportDetection(det(455, 0.70, 9)), true);
});

test('the measurements form the same events as the app (tools/real/realdata.js appEvents)', () => {
  assert.deepEqual([R.APP.CONF_UPLOAD, R.APP.LOCAL_CD_S * 1000, R.APP.REACQUIRE_TOL, R.APP.source], [P.CONF_UPLOAD, P.LOCAL_CD, P.REACQUIRE_TOL, 'index.html']);
  const rnd = H.rng(5).u;
  for (let trial = 0; trial < 20; trial++) {
    const { a, records } = app();
    const frames = [];
    let track = 1;
    for (let i = 0; i < 3000; i++) {                           // 4.6 min at the engine's hop
      const ds = [];
      if (rnd() < 0.04) track++;
      if (rnd() < 0.25) ds.push({ f0: 400 + 40 * (track % 9) + 3 * rnd(), conf: +(rnd() * 0.95).toFixed(3), track });
      if (rnd() < 0.05) ds.push({ f0: 700 + 100 * rnd(), conf: +(rnd() * 0.95).toFixed(3), track: 'b' + (track >> 2) });
      ds.sort((p, q) => q.conf - p.conf);                      // the engine reports the most confident first
      frames.push({ t: i * HOP_MS / 1000, dets: ds });
      a.handleDetections(ds.map(d => det(d.f0, d.conf, d.track)), T0 + i * HOP_MS);
    }
    const { evs } = R.appEvents(frames);
    assert.equal(records.length, evs.length, `trial ${trial}: events`);
    assert.deepEqual(records.map(r => r.conf), evs.map(e => +e.peak.toFixed(3)), `trial ${trial}: peaks`);
    assert.deepEqual([a.session.detections, a.session.possible],
                     [evs.filter(e => e.tConf !== null).length, evs.filter(e => e.tConf === null).length], `trial ${trial}: tiers`);
  }
});

test('History: when full, the oldest possible record goes first, never a confident one while a possible one is left', () => {
  const h = new P.HistoryStore();
  h.MAX = 5;
  const add = (t, conf) => h.add({ t, conf, genus: 'Culex' });
  add(1, 0.9); add(2, 0.3); add(3, 0.8); add(4, 0.6); add(5, 0.75);
  add(6, 0.2);
  assert.deepEqual(JSON.parse(JSON.stringify(h.events().map(e => e.t))), [1, 3, 4, 5, 6], 'the possible record of t = 2 went');
  add(7, 0.9); add(8, 0.9);
  assert.deepEqual(JSON.parse(JSON.stringify(h.events().map(e => e.t))), [1, 3, 5, 7, 8], 'then 4 and 6');
  add(9, 0.1);
  assert.deepEqual(JSON.parse(JSON.stringify(h.events().map(e => e.t))), [3, 5, 7, 8, 9], 'only confident ones left: the oldest goes, not the record just added');
});

test('counts are given apart: "3 detections · 12 possible", and in the station summary', () => {
  assert.equal(P.countsText(3, 12), '3 detections · 12 possible');
  assert.equal(P.countsText(1, 0), '1 detection');
  assert.equal(P.countsText(0, 1), '0 detections · 1 possible');
  assert.equal(P.countsText(2, undefined), '2 detections', 'a session stored before the tier existed');
  const start = T0, end = T0 + 2 * 3600e3;
  const sum = P.stationSummary([T0 + 60e3, T0 + 4000e3], start, end, 0, [T0 + 30e3, T0 + 90e3, T0 + 5000e3, end + 1]);
  assert.deepEqual([sum.total, sum.possible, sum.perHour], [2, 3, 1]);
  assert.equal(sum.hours.reduce((s, x) => s + x.n, 0), 2, 'the hours hold the confident detections only');
  assert.equal(P.stationSummary([T0 + 60e3], start, end).possible, 0, 'the earlier call shape still works');
  const text = P.stationSummaryText(sum, { version: '9.9.9', sens: 0 });
  assert.match(text, /^Detections: 2 \(1\.0 per hour listened\)$/m);
  assert.match(text, /^Possible \(below 70% confidence, not counted above, never shared\): 3$/m);
  assert.ok(!/Possible/.test(P.stationSummaryText(P.stationSummary([T0 + 60e3], start, end), { version: '9.9.9' })), 'no line when there are none');
});

test('the texts say what happens: everything is shown, only 70 % or more is shared', () => {
  assert.match(html, /Everything the detector reports at your sensitivity is shown: below 70% confidence as a <strong>possible mosquito<\/strong> \(kept in History and counted apart, never shared, and below 50% without an alert\)/);
  assert.match(html, /<strong>Shared:<\/strong> confident detections \(70% or more\), at most one per minute, with a location — or, if location is off, only with the country of your phone’s time zone/);
  assert.ok(!/From 50% confidence a tone is shown/.test(html));
});

// ── The engine: what a burst detection rests on ─────────────────────────────
test('a burst detection reports its evidence; its confidence is 0.9 × the mean score, at most 0.9', () => {
  const len = 40 * H.SR, x = H.whiteNoise(len, 0.003, H.rng(11)), tone = H.mosquitoTone(len, 600, 0.0015, H.rng(12));
  for (const a of [4, 8]) for (let i = a * H.SR; i < (a + 1.2) * H.SR; i++) x[i] += tone[i] * Math.min(1, (i - a * H.SR) / 2000, ((a + 1.2) * H.SR - i) / 2000);
  const clf = new eng.MosquitoClassifier({ sampleRate: H.SR, fftSize: H.N, binHz: H.BIN_HZ });
  clf.setTimeOfDay('none'); clf.setSensitivity(2);
  clf._tune({ BURST_THETA: 0.6, BURST_K: 2, BURST_W_S: 6, BURST_TOL: 0.03, BURST_GAP_S: 0.1, BURST_EPISODE: 1, VOTE_ON: 2 });   // lock path off
  let cur = null;
  const plaus = clf._plausibility.bind(clf);
  clf._plausibility = (t, o) => { if (o && o.dry) cur = t; return plaus(t, o); };
  clf._plausP = () => { const h = cur.hist[cur.hist.length - 1]; return Math.abs(cur.k * H.BIN_HZ - 600) < 20 && h && h.w1 >= 8 ? 0.7 : 0; };
  assert.deepEqual([clf.cfg.BURST_REC_S, clf.cfg.BURST_REC_TOL], [300, 0.06]);
  clf.beginCalibration();
  const calib = Math.round(2 * H.SR / H.HOP), seen = [];
  let i = 0;
  for (let end = H.N; end <= len; end += H.HOP, i++) {
    if (i === calib) {
      clf.endCalibration();
      // Earlier passes, as the engine logs them: two within ±6 % of 600 Hz, one outside, one too old.
      const now = clf.ff.frames, ago = (sec) => now - Math.round(sec / clf.hopSec);
      clf._burstLog.push({ fr: ago(400), f: 600 }, { fr: ago(200), f: 570 }, { fr: ago(100), f: 630 }, { fr: ago(50), f: 650 });
    }
    for (const d of clf.analyze(H.analyserDb(x.subarray(end - H.N, end)), null)) {
      assert.equal(d.mode, 'burst');
      assert.deepEqual(Object.keys(d.evidence), ['bursts', 'recurrences', 'score']);
      assert.ok(Math.abs(d.confidence - Math.min(0.9, 0.9 * d.evidence.score)) < 1e-12);
      assert.ok(d.evidence.bursts >= 2 && d.evidence.recurrences >= d.evidence.bursts);
      seen.push(`${d.evidence.bursts}/${d.evidence.recurrences}`);
    }
  }
  assert.ok(seen.length > 0, 'the passes made a burst detection');
  assert.deepEqual([...new Set(seen)], ['2/4'], 'two passes agree in the 6-s window; four within ±6 % in the last 5 min');
});
