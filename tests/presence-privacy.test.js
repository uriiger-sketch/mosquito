'use strict';
// Presence rows (docs/CATALOGUE.md §6). This build names no species and no
// genus, so every confident detection is published as a PRESENCE row — "a
// mosquito was heard here" — with no taxon at all. What such a row may depend
// on, and what it may never depend on:
//
//  (a) whether a row is sent, and every public field it carries, depend only on
//      shared data — the shared point, the wingbeat f0, the confidence and the
//      user's own settings — never on the precise fix, the native-species list
//      at the fix, or a manual room temperature;
//  (b) the acoustic fields it publishes (confidence, snr, range, f0) depend on
//      the sound, the sensitivity and the enabled species only: never on the
//      species posterior, the location / time-of-day priors or the room
//      temperature (js/detector.js: the species-range gate is temperature-free);
//  (c) so the gate — confidence ≥ CONF_UPLOAD — is the same for a manual, a
//      climate and the default room temperature;
//  (d) the install's grid cell moves only when a row is actually queued;
//  (e) one event, one row; the per-event and per-device cooldowns apply;
//  (f) no new field links one device's rows across days.
// The private room temperature (tempC, tempSource: the operator's admin view
// only, never public; tests/temperature-privacy.test.js) is the one field that
// does carry a manual reading, exactly as before.
// Runs the REAL engine, and the REAL FederatedLearningClient and App methods
// from index.html in a vm.
const test = require('node:test');
const assert = require('node:assert/strict');
const H = require('./helpers');

const eng = H.loadEngine();
const CLAIMS = { SPECIES_P: 0.6, GENUS_P: 0 };     // the earlier claims rule (tests only)
const only = (ids) => new Set(eng.SPECIES_DB.map(s => s.id).filter(id => !ids.includes(id)));
const R1 = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : String(v));

// ── (b) The engine: the acoustic fields ──────────────────────────────────────
// Every field of a Detection that is not its identification, per frame, as a
// string: two runs with the same string reported the same insects, at the same
// moments, with the same acoustic evidence.
const acoustic = (frames) => JSON.stringify(frames.map(fs => fs.map(d =>
  [d.trackId, R1(d.f0, 4), R1(d.frequency, 4), R1(d.confidence, 6), R1(d.snr, 4), d.range, R1(d.voteFraction, 4), d.mode || ''].join('/'))));
const tone = (f0, seed, start = 3, seconds = 12) => {
  const R = H.rng(seed), len = seconds * H.SR;
  return { R, len, sig: H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, f0, 0.05, R, start * H.SR)) };
};
const TEMPS = [undefined, [16, 1, 'manual'], [26, 1, 'manual'], [34, 1, 'manual'], [27.3, 2.5, 'climate']];

test('(b, c) whether there is a detection, and its confidence, snr, range and f0, do not depend on the room temperature, the priors or the claims rule', () => {
  // 800 Hz with only Culiseta annulata enabled: inside its range at the
  // default temperature (as a male), outside it in a 16 °C room. The species-
  // range gate used to take the temperature, so a manual 16 °C reading made
  // this mosquito vanish (a row withheld because of a reading).
  const culiseta = only(['culiseta_annulata']);
  const clf0 = new eng.MosquitoClassifier({});
  const z = (T) => clf0.model.posterior(800, { disabled: culiseta, lat: null, lng: null, tod: null,
                                               ...(T ? { tempC: T, tempSD: 1 } : {}) }).zMin;
  assert.ok(z(null) <= 3.5 && z(16) > 3.5, `zMin ${z(null)} / ${z(16)}: else this test proves less`);

  let n = 0;
  for (const [f0, disabled] of [[800, culiseta], [455, undefined], [628, undefined]]) {
    const { sig } = tone(f0, f0);
    const runs = [];
    for (const temp of TEMPS) runs.push(H.runClassifier(sig, { temp, disabled }));
    // The location and time-of-day priors, and the claims rule, change the
    // identification only.
    for (const [lat, lng] of [[13.75, 100.5], [41.9, 12.5]]) {
      runs.push(H.runClassifier(sig, { lat, lng, disabled, onFrame: (i, t, d, c) => { if (i === 0) c.setTimeOfDay('night'); } }));
    }
    runs.push(H.runClassifier(sig, { disabled, cfg: CLAIMS, temp: [16, 1, 'manual'] }));
    const ref = acoustic(runs[0].frames);
    const dets = runs[0].frames.flat();
    assert.ok(dets.length > 20, `${f0} Hz: detected in ${dets.length} frames`);
    n += dets.length;
    runs.forEach((r, i) => assert.equal(acoustic(r.frames), ref, `${f0} Hz, run ${i}`));
    // …while the identification does change with them (else this proves less).
    const ids = new Set(runs.map(r => JSON.stringify(r.frames.flat().map(d => [d.species.id, d.taxonLevel, d.posterior[0].p.toFixed(3)]))));
    assert.ok(ids.size > 1, `${f0} Hz: every run identified alike`);
  }
  assert.ok(n > 100);
});

test('(b) confidence does not depend on the room temperature through "acoustic busyness"', () => {
  // A mosquito at 300 Hz (Toxorhynchites) while a second insect-like tone at
  // 800 Hz plays; only Toxorhynchites and Culiseta are enabled. Confidence
  // counts strong tones that could not be a mosquito in the last 30 s. In a
  // 16 °C room the 800 Hz tone is outside every enabled species' range, so it
  // used to count — and the reading lowered the mosquito's confidence (peak
  // 0.961 → 0.939).
  const disabled = only(['toxorhynchites', 'culiseta_annulata']);
  const clf0 = new eng.MosquitoClassifier({});
  const ctx = { disabled, lat: null, lng: null, tod: null };
  assert.ok(clf0.model.posterior(800, ctx).zMin <= 3.5 && clf0.model.posterior(800, { ...ctx, tempC: 16, tempSD: 1 }).zMin > 3.5,
            'else this test proves nothing');
  const R = H.rng(7), len = 16 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, 800, 0.05, R, 2 * H.SR), H.mosquitoTone(len, 300, 0.05, R, 8 * H.SR));
  const mosquito = (frames) => frames.flat().filter(d => Math.abs(d.f0 - 300) < 30);
  const runs = TEMPS.map(temp => H.runClassifier(sig, { temp, disabled }).frames);
  assert.ok(mosquito(runs[0]).length > 20);
  for (const fr of runs) assert.equal(acoustic(fr), acoustic(runs[0]));
  // Both tones are reported in every room.
  for (const fr of runs) assert.ok(fr.flat().some(d => Math.abs(d.f0 - 800) < 80));
});

// ── The client: what is sent (FederatedLearningClient + App.handleDetections) ──
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const C = require('../js/climate.js');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const FLC = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m)[0];
const APP = html.match(/^class App \{[\s\S]*?\n\}\n/m)[0];
// The App's thresholds and the helpers handleDetections uses, as the page defines them.
const CONSTS = ['CONF_ALERT', 'CONF_UPLOAD', 'LOCAL_CD', 'SERVER_CD', 'REACQUIRE_TOL', 'TEMP_SOURCES', 'ID_METHOD', 'genusOf', 'tempSourceOf']
  .map(n => { const m = html.match(new RegExp(`^const ${n}\\s*=.*$`, 'm')); assert.ok(m, `index.html defines ${n}`); return m[0]; }).join('\n');
const climate = C.ClimateNormals.fromJSON(JSON.parse(fs.readFileSync(path.join(ROOT, 'assets', 'climate-normals.json'), 'utf8')));
const BKK = [13.75, 100.5];
const SECRET = { dLat: 0.004, dLng: -0.006 };
const TAXON = ['species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior'];
// The private statistics context (FederatedLearningClient.statsContext;
// tests/stats-context.test.js): never published, the operator's only.
const STATS_CONTEXT = ['country', 'os', 'formFactor', 'browser', 'installed', 'sens', 'sampleRate', 'utcOffset'];
const PRESENCE_KEYS = ['appVersion', 'confidence', 'deviceId', 'eventId', 'f0', 'frequency', 'lat', 'level', 'lng', 'range', 'snr',
                       'tempC', 'tempSource', 'ts'];
// A row without what differs between two reports of the same find anyway —
// the event id and the time (published to the hour) — and what the server
// never publishes: the install's id (a keyed per-row pseudonym instead) and
// the private room temperature. The point is part of it: no per-report jitter
// since 3.3.x, so two installs at one shared point send the same coordinates.
const publicPart = (p) => JSON.stringify(Object.fromEntries(Object.entries(p)
  .filter(([k]) => !['eventId', 'ts', 'deviceId', 'tempC', 'tempSource', ...STATS_CONTEXT].includes(k)).sort()));

// A page-like vm: wipeable localStorage (optionally throwing), stub DOM, a
// recording fetch (the federated upload) and XMLHttpRequest (the row upload).
function page() {
  const store = new Map();
  const el = () => ({ value: '', checked: false, placeholder: '', setAttribute() {} });
  const ctx = {
    storageBlocked: false, fetches: [], xhrs: [],
    localStorage: {
      getItem(k) { if (ctx.storageBlocked) throw new Error('blocked'); return store.has(k) ? store.get(k) : null; },
      setItem(k, v) { if (ctx.storageBlocked) throw new Error('blocked'); store.set(k, String(v)); },
      removeItem(k) { store.delete(k); },
    },
    crypto: globalThis.crypto, Math, JSON, Date, Number, Array, Object, Set, Map, Uint8Array, Uint32Array, parseFloat, String, Error, Promise,
    console: { log() {}, warn() {} }, setTimeout() {}, clearTimeout() {},
    fetchWithTimeout: (url) => { ctx.fetches.push(url); return Promise.reject(new Error('offline')); },
    XMLHttpRequest: function () { this.open = (m, u) => ctx.xhrs.push(u); this.setRequestHeader = () => {}; this.send = () => {}; },
    window: { _app: null, SERVER_URL: '' }, APP_VERSION: '3.3.0',
    $: () => el(), setHidden() {}, setText() {},
    WINGBEAT_MODEL: eng.WINGBEAT_MODEL, SPECIES_DB: eng.SPECIES_DB, getNativeSpecies: eng.getNativeSpecies, getLocalTaxon: eng.getLocalTaxon,
    SPECIES_BY_ID: Object.fromEntries(eng.SPECIES_DB.map(s => [s.id, s])), candsOf: () => [],
    pickRoomTemperature: C.pickRoomTemperature, validRoomTemp: C.validRoomTemp, roundRoomTemp: C.roundRoomTemp, ClimateNormals: C.ClimateNormals,
  };
  vm.createContext(ctx);
  vm.runInContext(`${CONSTS}\n${FLC}\n${APP}\nObject.assign(this, { FederatedLearningClient, App, CONF_UPLOAD, SERVER_CD, LOCAL_CD });`, ctx);
  return ctx;
}

// An App on the real prototype with a real classifier and stubbed UI, given a
// location fix the way the app gets one (App.onPosition: the identifier's
// priors and the native species at the shared point, or at the fix when
// nothing can be shared). offset: the install's stored secret offset (and
// grid cell); settings: the room temperature setting; noClimate: no climate data.
function app({ at = BKK, offset = SECRET, blocked = false, settings, noClimate = false, toggles = {} } = {}) {
  const P = page();
  if (offset) P.localStorage.setItem('mosquitonet_loc_offset', JSON.stringify(offset));
  P.storageBlocked = blocked;
  const clf = new eng.MosquitoClassifier({ binHz: H.BIN_HZ, sampleRate: H.SR, fftSize: H.N,
                                           freqToBin: hz => Math.min(Math.round(hz / H.BIN_HZ), H.N / 2 - 1) });
  clf.setTimeOfDay('none');                          // tests must not depend on the clock
  for (const [id, on] of Object.entries(toggles)) if (on === false) clf._disabled.add(id);
  const records = [];
  const a = Object.assign(Object.create(P.App.prototype), {
    settings: settings || { tempMode: 'auto', tempC: null }, deviceLat: null, deviceLng: null, gpsAccuracy: null,
    fedClient: new P.FederatedLearningClient(), _climate: noClimate ? null : climate, classifier: clf,
    _disabledSpecies: clf._disabled, _userToggles: toggles, _nativeInitialized: false,
    mapCtrl: { setUserLocation() {}, addLocalDetection() {} }, setGeo() {}, buildSpeciesPanel() {}, buildSpecBands() {},
    updateTimeOfDay() {}, loadClimate() {}, saveSettings() {},
    history: { add: (r) => (records.push(r), r), markDirty() {} }, onNewEvent() {},
    sessionCounts: {}, session: null, _serverCooldown: {},
  });
  P.window._app = a;
  if (at) a.onPosition({ coords: { latitude: at[0], longitude: at[1], accuracy: 10 } });
  a.applyTemperature();
  return { P, a, clf, records };
}
const T0 = Date.UTC(2026, 11, 6, 22);
// Listen to a signal as the app does (2 s calibration, one analysis per hop),
// every hop `msPerHop` of app time later. Returns the device's own
// identifications, frame by frame.
function listen(a, sig, msPerHop = 1000 * H.HOP / H.SR) {
  const clf = a.classifier, calib = Math.round(2 * H.SR / H.HOP), ids = [];
  clf.beginCalibration();
  let i = 0;
  for (let end = H.N; end <= sig.length; end += H.HOP, i++) {
    if (i === calib) clf.endCalibration();
    const fr = sig.subarray(end - H.N, end);
    const dets = clf.analyze(H.analyserDb(fr), Float32Array.from(fr));
    ids.push(...dets.map(d => `${d.species.id}:${d.posterior[0].p.toFixed(3)}`));
    a.handleDetections(dets, T0 + i * msPerHop);
  }
  return ids;
}
// The queue as it goes on the wire (and in this realm: the vm's arrays and
// objects have their own prototypes).
const rows = (a) => JSON.parse(JSON.stringify(a.fedClient._loadQueue()));
const stored = (P) => { try { return JSON.parse(P.localStorage.getItem('mosquitonet_loc_offset')).cell || null; } catch (e) { return null; } };

// Two mosquitoes, one after the other: 455 Hz from 3 s to 20 s, 640 Hz from
// 26 s to 40 s. Every hop counts as 0.5 s of app time, so the session spans
// the cooldowns (SERVER_CD, LOCAL_CD).
function twoMosquitoes() {
  const R = H.rng(11), len = 42 * H.SR;
  const a = H.mosquitoTone(len, 455, 0.05, R, 3 * H.SR), b = H.mosquitoTone(len, 640, 0.05, R, 26 * H.SR);
  for (let i = 20 * H.SR; i < len; i++) a[i] = 0;
  return H.mix(H.whiteNoise(len, 0.003, R), a, b);
}

test('(a, c) a listening session sends the same rows — whether, how many, every public field — for a manual, a climate and the default room temperature', () => {
  const sig = twoMosquitoes();
  const settings = [
    [{ tempMode: 'auto', tempC: null }, false, 'climate'],
    [{ tempMode: 'auto', tempC: null }, true, 'default'],
    [{ tempMode: 'manual', tempC: 16 }, false, 'manual'],
    [{ tempMode: 'manual', tempC: 22.5 }, false, 'manual'],
    [{ tempMode: 'manual', tempC: 34 }, false, 'manual'],
  ];
  const sessions = settings.map(([s, noClimate, source]) => {
    const { a } = app({ settings: s, noClimate });
    const ids = listen(a, sig, 500);
    const r = rows(a);
    for (const p of r) {
      assert.equal(p.level, 'presence');
      for (const k of TAXON) assert.ok(!(k in p), `a presence row carries no "${k}"`);
      assert.deepEqual(Object.keys(p).filter(k => !STATS_CONTEXT.includes(k)).sort(), PRESENCE_KEYS);
      assert.ok(p.confidence >= 0.7, `confident only: ${p.confidence}`);
      assert.equal(p.tempSource, source);
    }
    return { ids: JSON.stringify(ids), rows: r.map(publicPart) };
  });
  assert.equal(sessions[0].rows.length, 2, 'one row per mosquito');
  for (const s of sessions) assert.deepEqual(s.rows, sessions[0].rows);
  // The device's own identifications differ between these rooms (else this proves less).
  assert.ok(new Set(sessions.map(s => s.ids)).size >= 3);
});

test('(a) neither the precise fix nor the native species at the fix decide whether a row is sent or what it says', () => {
  // Mansonia uniformis is native south of 15°N at 31.25°E, not north of it.
  // Two installs with the same secret offset and stored grid cell, fixed 170 m
  // either side of that line: the hysteresis keeps both in the stored cell, so
  // they share the same point, and the native species there.
  const S = [14.9985, 31.25], N = [15.0015, 31.25];
  assert.ok(eng.getNativeSpecies(...S).has('mansonia_uniformis') && !eng.getNativeSpecies(...N).has('mansonia_uniformis'));
  const offset = { ...SECRET, cell: { lat: 14.99, lng: 31.25 } };
  const sig = twoMosquitoes();
  const out = [S, N].map(at => {
    const { P, a, clf, records } = app({ at, offset });
    listen(a, sig, 500);
    return { P, a, clf, records, rows: rows(a) };
  });
  const shared = out.map(o => ({ ...o.a.fedClient.sharedPoint(o.a.deviceLat, o.a.deviceLng) }));
  assert.deepEqual(shared[0], shared[1], 'one shared point');
  assert.ok(out[0].rows.length >= 1);
  assert.deepEqual(out[0].rows.map(publicPart), out[1].rows.map(publicPart));
  for (const o of out) for (const p of o.rows) {
    assert.deepEqual([p.lat, p.lng], [+shared[0].lat.toFixed(4), +shared[0].lng.toFixed(4)]);
  }

  // Nothing can be shared (storage blocked): the device's native list then
  // comes from its fix, and differs either side of the line. A presence row
  // would say only "heard somewhere", so none is sent: no row from either side.
  const blocked = [S, N].map(at => {
    const { a, clf, records } = app({ at, offset: null, blocked: true });
    listen(a, sig, 500);
    return { a, clf, records, rows: rows(a) };
  });
  assert.ok(blocked[0].clf._disabled.has('mansonia_uniformis') !== blocked[1].clf._disabled.has('mansonia_uniformis'),
            'the native lists at the two fixes differ (else this proves nothing)');
  for (const b of blocked) {
    assert.equal(b.a.fedClient.sharedPoint(b.a.deviceLat, b.a.deviceLng), null);
    assert.ok(b.records.length >= 1, 'the device itself heard the mosquitoes');
    assert.deepEqual(b.rows, []);
  }
});

// A detection as the engine reports it, with a device identification that
// may be anything (it must not matter).
function det(f0, conf, trackId, devId = {}) {
  const sp = eng.SPECIES_DB.find(s => s.id === (devId.sp || 'culex'));
  return { species: sp, genus: sp.genus, taxonLevel: devId.level || 'presence', posterior: [{ id: sp.id, p: devId.p || 0.4 }],
           f0, frequency: f0, confidence: conf, snr: 14.26, range: 'near', voteFraction: 0.9, trackId,
           tempC: devId.tempC || 26, tempSD: 3.5, tempSource: devId.tempSource || 'default' };
}
const S1 = 1000;

test('(d) the grid cell moves only when a row is actually queued', () => {
  const home = [32.0755, 34.7955], away = [32.1155, 34.7955];     // two cells apart
  const { P, a } = app({ at: home, offset: SECRET });
  assert.equal(stored(P), null);
  a.handleDetections([det(455, 0.6, 1)], T0);                      // counted, not confident
  assert.deepEqual([rows(a).length, stored(P)], [0, null], 'below CONF_UPLOAD: no row, no cell');
  a.handleDetections([det(455, 0.8, 1)], T0 + S1);                 // confident: a row
  assert.equal(rows(a).length, 1);
  const cellHome = stored(P);
  assert.ok(cellHome, 'a queued row stores its cell');
  a.onPosition({ coords: { latitude: away[0], longitude: away[1], accuracy: 10 } });
  a.handleDetections([det(640, 0.9, 2)], T0 + 20 * S1);            // a second insect, within the cooldown
  assert.deepEqual([rows(a).length, stored(P)], [1, cellHome], 'withheld by the cooldown: the cell stays');
  a.handleDetections([det(640, 0.9, 2)], T0 + 62 * S1);            // the same insect, after it
  assert.equal(rows(a).length, 2);
  assert.notDeepEqual(stored(P), cellHome, 'the row from the new place moved the cell');
});

test('(e, a) one event, one row: re-acquired tracks, the per-event decision and the per-device presence cooldown', () => {
  // The same sound under three different device identifications (a manual
  // reading, another best match, even a species-level device result in a
  // build that claims species): the same rows.
  const variants = [{}, { sp: 'aedes_aegypti', p: 0.7, tempC: 16, tempSource: 'manual' },
                    { sp: 'anopheles', level: 'species', p: 0.95, tempC: 34, tempSource: 'manual' }];
  const out = variants.map(v => {
    const { a, records } = app();
    const feed = (f0, conf, tid, t) => a.handleDetections([det(f0, conf, tid, v)], T0 + t * S1);
    feed(455, 0.8, 1, 0);          // insect 1: confident → row 1
    feed(455, 0.95, 1, 5);         // more of it: no second row
    feed(470, 0.9, 2, 10);         // track lost and re-acquired 3 % away: the same insect
    feed(640, 0.9, 3, 20);         // insect 2: a new event, but within the device's presence cooldown
    feed(640, 0.85, 3, 40);
    feed(640, 0.85, 3, 61);        // still heard after the cooldown: its one row (its peak, 0.9)
    feed(640, 0.95, 3, 70);
    feed(455, 0.75, 4, 200);       // insect 3, minutes later: a new event and row
    feed(458, 0.8, 5, 230);        // re-acquired within LOCAL_CD: same insect, no row
    return { records, rows: rows(a) };
  });
  const r = out[0].rows;
  assert.deepEqual(r.map(p => [p.f0, p.confidence]), [[455, 0.8], [640, 0.9], [455, 0.75]]);
  assert.equal(out[0].records.length, 3, 'three insects in History');
  for (const o of out) assert.deepEqual(o.rows.map(publicPart), r.map(publicPart));
  for (const o of out) for (const p of o.rows) assert.equal(p.level, 'presence');
});

test('(f) no field links rows across days: two installs that hear the same sound at the same shared point send the same public row', () => {
  // Every public field of a presence row is a function of the sound (f0,
  // confidence, snr, range), the shared point (exactly: no per-report jitter)
  // and the app version (published as major.minor). The device id is replaced
  // by the server's per-row pseudonym, the time by its UTC hour, the event id
  // is random per row, and `level` is the same for every row of this build. The wingbeat
  // belongs to the insect (species, sex, size, temperature), not to the phone:
  // one phone hears different insects, different phones hear the same one.
  const a1 = app().a, a2 = app().a;
  assert.notEqual(a1.fedClient.getAnonymousId(), a2.fedClient.getAnonymousId());
  for (const [f0, conf] of [[455.04, 0.81], [612.3, 0.93]]) {
    a1._serverCooldown = {}; a2._serverCooldown = {};
    a1.handleDetections([det(f0, conf, f0)], T0);
    a2.handleDetections([det(f0, conf, f0, { sp: 'anopheles', tempC: 18, tempSource: 'manual' })], T0);
  }
  const [r1, r2] = [rows(a1), rows(a2)];
  assert.equal(r1.length, 2);
  assert.deepEqual(r1.map(publicPart), r2.map(publicPart));
  assert.ok(r1.every(p => Number.isFinite(p.lat) && p.lat === r2[0].lat && p.lng === r2[0].lng), 'one point, exactly');
  assert.notEqual(r1[0].deviceId, r2[0].deviceId);
  assert.notEqual(r1[0].eventId, r1[1].eventId);
  assert.deepEqual(new Set([...r1, ...r2].map(p => p.level)), new Set(['presence']));
});

// Every row from one shared point carries the SAME coordinates, so the
// server's grid can never split an install across two public points (a
// two-point signature that linked its days). (3.3.x privacy review.)
test('reports from one shared point carry identical coordinates (no per-report jitter)', () => {
  const { a } = app({ at: [32.0755, 34.7955] });
  const sp = a.fedClient.sharedPoint(a.deviceLat, a.deviceLng);
  const pts = new Set();
  for (let i = 0; i < 50; i++) {
    a.fedClient._saveQueue([]);
    a.fedClient.reportDetection({ f0: 455, frequency: 455, confidence: 0.9, snr: 14, range: 'near', tempSource: 'default', tempC: 26 });
    const p = JSON.parse(JSON.stringify(a.fedClient._loadQueue()[0]));
    assert.equal(p.level, 'presence');
    pts.add(`${p.lat},${p.lng}`);
    assert.deepEqual([p.lat, p.lng], [+sp.lat.toFixed(4), +sp.lng.toFixed(4)]);
  }
  assert.equal(pts.size, 1, `${pts.size} distinct points from one shared point`);
});

test('federated learning: no model update without a claimed genus; a confident presence detection trains nothing and sends nothing', () => {
  for (const [level, steps] of [['presence', 0], [undefined, 0], ['genus', 1], ['species', 1]]) {
    const { P, a } = app();
    P.window.SERVER_URL = 'http://127.0.0.1:9';
    a.fedClient.noteServerLevels(P.window.SERVER_URL, { levels: ['species', 'presence'] });   // a 3.3 server
    const d = det(455, 0.9, 1);
    if (level === undefined) delete d.taxonLevel; else d.taxonLevel = level;
    assert.equal(a.fedClient.trainingLabel(d), steps ? a.fedClient.classIndex('culex') : -1, String(level));
    a.handleDetections([d], T0);
    assert.equal(a.fedClient.localSteps, steps, `${level}: training steps`);
    assert.equal(P.fetches.filter(u => /\/federated\/upload$/.test(u)).length, steps, `${level}: federated uploads`);
    // The row is sent either way (a presence row here: this classifier claims nothing).
    assert.ok(P.xhrs.some(u => /\/detection$/.test(u)), `${level}: the detection row is uploaded`);
  }
  // Through the audio path, with this build's claims rule: nothing is trained.
  const { P, a } = app();
  P.window.SERVER_URL = 'http://127.0.0.1:9';
  a.fedClient.noteServerLevels(P.window.SERVER_URL, { levels: ['species', 'presence'] });
  listen(a, twoMosquitoes(), 500);
  assert.ok(P.xhrs.filter(u => /\/detection$/.test(u)).length >= 1, 'a row went out');
  assert.equal(a.fedClient.localSteps, 0);
  assert.equal(P.fetches.filter(u => /\/federated\//.test(u)).length, 0);
});
