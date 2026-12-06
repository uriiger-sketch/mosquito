'use strict';
// What the room temperature may reveal (docs/TEMPERATURE.md §6). A detection's
// species probabilities (posterior) are PUBLIC, and the model is open source:
// whatever they are conditioned on can be read back from them. So
//  • the climate estimate is looked up only at the point the detection shares
//    (the coarse grid cell moved by the install's secret offset), never at the
//    precise fix (App.currentTemperature);
//  • the identifier's location priors use that point too (App.priorLocation);
//  • a MANUAL reading never shapes the published identification: species,
//    genus and posterior are recomputed without it, while the device keeps the
//    temperature-conditioned result (FederatedLearningClient._publicIdentification);
//  • a manual reading is kept and shared to 0.5 °C (App.settingsFrom,
//    App.setRoomTemperature);
//  • no temperature problem can stop listening (App.applyTemperature).
// Runs the REAL FederatedLearningClient and App methods from index.html in a vm.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const H = require('./helpers');
const C = require('../js/climate.js');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const FLC = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m);
const APP = html.match(/^class App \{[\s\S]*?\n\}\n/m);
const eng = H.loadEngine();
const climate = C.ClimateNormals.fromJSON(JSON.parse(fs.readFileSync(path.join(ROOT, 'assets', 'climate-normals.json'), 'utf8')));
const BKK = [13.75, 100.5];
const DATE = new Date(Date.UTC(2026, 11, 6, 15));

// A page-like vm: wipeable localStorage (optionally throwing), stub DOM helpers.
function page() {
  const store = new Map();
  const el = (value = '') => ({ value, checked: false, placeholder: '', attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } });
  const dom = { '#set-temp-c': el(), '#set-temp-error': el(), '#temp-manual': el(), '#temp-manual-row': el(), '#set-temp-help': el() };
  const ctx = {
    storageBlocked: false, dom, warnings: [],
    localStorage: {
      getItem(k) { if (ctx.storageBlocked) throw new Error('blocked'); return store.has(k) ? store.get(k) : null; },
      setItem(k, v) { if (ctx.storageBlocked) throw new Error('blocked'); store.set(k, String(v)); },
      removeItem(k) { store.delete(k); },
    },
    crypto: globalThis.crypto, Math, JSON, Date, Number, Array, Uint8Array, Uint32Array, parseFloat, String, Error,
    console: { log() {}, warn: (...a) => ctx.warnings.push(a.join(' ')) },
    setTimeout() {}, clearTimeout() {}, fetchWithTimeout() {}, XMLHttpRequest: function () {},
    window: { _app: null, SERVER_URL: '' }, APP_VERSION: '3.1.0',
    $: (sel) => dom[sel] || el(), setHidden() {}, setText: (e, t) => { e.text = t; },
    WINGBEAT_MODEL: eng.WINGBEAT_MODEL,
    pickRoomTemperature: C.pickRoomTemperature, validRoomTemp: C.validRoomTemp, roundRoomTemp: C.roundRoomTemp,
    ClimateNormals: C.ClimateNormals,
  };
  vm.createContext(ctx);
  vm.runInContext(`${FLC[0]}\n${APP[0]}\nthis.FederatedLearningClient = FederatedLearningClient; this.App = App;`, ctx);
  return ctx;
}

// A climate lookup that records where it was asked.
function spyClimate(calls) {
  return { roomTemp: (lat, lng, date) => { calls.push([lat, lng]); return climate.roomTemp(lat, lng, date); } };
}

test('index.html defines FederatedLearningClient and App at top level', () => { assert.ok(FLC); assert.ok(APP); });

test('Auto: the climate is looked up ONLY at the shared point, never at the precise fix', () => {
  // A fix 30 m south of the 30°N edge of a 0.5° climate cell, and a secret
  // offset that puts the shared point north of it: the two are in different
  // climate cells. Only the shared one may be asked.
  const fix = [29.9997, 31.25];                       // the Nile south of Cairo
  const P = page();
  P.localStorage.setItem('mosquitonet_loc_offset', JSON.stringify({ dLat: 0.012, dLng: -0.004 }));
  const fc = new P.FederatedLearningClient();
  const sp = fc.sharedPoint(...fix);
  assert.ok(sp.lat > 30 && fix[0] < 30, 'shared point and fix straddle the climate cell edge');
  const atFix = climate.roomTemp(...fix, DATE), atShared = climate.roomTemp(sp.lat, sp.lng, DATE);
  assert.notEqual(atFix.tempC, atShared.tempC, 'the two cells differ (else this test proves nothing)');

  const calls = [];
  const stub = { settings: { tempMode: 'auto', tempC: 22.5 }, _climate: spyClimate(calls), deviceLat: fix[0], deviceLng: fix[1], fedClient: fc };
  const t = P.App.prototype.currentTemperature.call(stub, DATE);
  assert.deepEqual(calls, [[sp.lat, sp.lng]]);
  assert.deepEqual({ ...t }, { tempC: atShared.tempC, tempSD: atShared.tempSD, source: 'climate' });

  // No shared point → the engine default, and no lookup at all.
  calls.length = 0;
  for (const s of [{ ...stub, fedClient: null }, { ...stub, fedClient: { sharedPoint: () => null } },
                   { ...stub, deviceLat: null, deviceLng: null }]) {
    assert.equal(P.App.prototype.currentTemperature.call(s, DATE), null);
  }
  P.storageBlocked = true;                            // this browser cannot keep the offset
  assert.equal(P.App.prototype.currentTemperature.call({ ...stub, fedClient: new P.FederatedLearningClient() }, DATE), null);
  P.storageBlocked = false;
  assert.deepEqual(calls, []);
  // Manual: the reading, no lookup either.
  const m = P.App.prototype.currentTemperature.call({ ...stub, settings: { tempMode: 'manual', tempC: 22.5 } }, DATE);
  assert.deepEqual({ ...m }, { tempC: 22.5, tempSD: 1, source: 'manual' });
  assert.deepEqual(calls, []);
});

test('the identifier\'s location priors and the native species use the shared point when there is one', () => {
  const P = page();
  const fc = new P.FederatedLearningClient();
  const stub = { deviceLat: BKK[0], deviceLng: BKK[1], fedClient: fc };
  const sp = fc.sharedPoint(...BKK);
  assert.deepEqual({ ...P.App.prototype.priorLocation.call(stub) }, { lat: sp.lat, lng: sp.lng });
  const set = [];
  P.App.prototype.syncClassifierLocation.call({ ...stub, classifier: { setLocation: (a, b) => set.push([a, b]) },
                                               priorLocation: P.App.prototype.priorLocation });
  assert.deepEqual(set, [[sp.lat, sp.lng]]);
  // ~2 km changes nothing a user sees here: the same native species.
  assert.deepEqual([...eng.getNativeSpecies(sp.lat, sp.lng)].sort(), [...eng.getNativeSpecies(...BKK)].sort());
  // Nothing shared (storage blocked): the device's own fix, as before.
  P.storageBlocked = true;
  assert.deepEqual({ ...P.App.prototype.priorLocation.call({ ...stub, fedClient: new P.FederatedLearningClient() }) },
                   { lat: BKK[0], lng: BKK[1] });
  P.storageBlocked = false;
  assert.deepEqual({ ...P.App.prototype.priorLocation.call({ ...stub, deviceLat: null, deviceLng: null }) }, { lat: null, lng: null });
});

// ── What a detection publishes ───────────────────────────────────────────────
// A real detection from the engine (628 Hz tone), with the classifier located
// at the shared point as the app does, then queued by the real client.
function detect(temp, at) {
  const R = H.rng(628), len = 10 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, 628, 0.05, R, 3 * H.SR));
  const { clf, frames } = H.runClassifier(sig, { lat: at ? at.lat : null, lng: at ? at.lng : null, temp });
  const dets = frames.flat();
  assert.ok(dets.length, 'the tone was not detected');
  return { clf, det: dets[dets.length - 1] };
}
// As the client sends it (in this realm: the engine runs in its own vm context).
const top3 = (post) => Array.from(post).filter(o => o.p >= 0.01).slice(0, 3).map(o => ({ id: o.id, p: parseFloat(o.p.toFixed(3)) }));
// The engine's taxonomic rule (MosquitoClassifier._identification).
function named(post, clf) {
  const top = post.post[0];
  if (top.p >= clf.cfg.SPECIES_P) return top.sp;
  return post.post.find(o => o.sp.genus === post.genus[0].genus).sp;
}
function queue(P, clf, det) {
  const fc = new P.FederatedLearningClient();
  P.window._app = { deviceLat: BKK[0], deviceLng: BKK[1], classifier: clf };
  fc.reportDetection({ ...det, confidence: 0.9 });
  return { fc, p: JSON.parse(JSON.stringify(fc._loadQueue().pop())) };
}

test('manual room temperature: the published identification is computed without it; the device keeps the conditioned one', () => {
  const P = page();
  const sp = new P.FederatedLearningClient().sharedPoint(...BKK);   // same storage → same shared point below
  const at = { lat: sp.lat, lng: sp.lng };
  const { clf, det } = detect([34, 1, 'manual'], at);
  assert.equal(det.tempSource, 'manual');
  const { p } = queue(P, clf, det);

  // On the device: conditioned on 34 °C.
  const ctx = { disabled: clf._disabled, lat: sp.lat, lng: sp.lng, tod: null };
  const hot = clf.model.posterior(det.f0, { ...ctx, tempC: 34, tempSD: 1 });
  assert.deepEqual(top3(det.posterior), top3(hot.post));
  // Published: the same f0 and context WITHOUT a temperature, and species,
  // genus and the display fields agree with that posterior.
  const pub = clf.model.posterior(det.f0, ctx);
  assert.deepEqual(p.posterior, top3(pub.post));
  const s = named(pub, clf);
  assert.equal(p.species, s.id);
  assert.equal(p.genus, s.genus);
  assert.deepEqual([p.speciesName, p.disease, p.risk, p.asymptomatic], [s.name, s.disease, s.risk, !!s.asymptomatic]);
  assert.notDeepEqual(p.posterior, top3(det.posterior), 'the 34 °C reading must not be readable from the public posterior');
  assert.notEqual(p.species, det.species.id, 'a hot room names another species on the device (else this test proves less)');
  // The reading itself goes to the operator only, to 0.5 °C.
  assert.deepEqual([p.tempC, p.tempSource], [34, 'manual']);

  // Any other reading publishes exactly the same identification.
  for (const T of [18, 22.5, 29]) {
    clf.setTemperature(T, 1, 'manual');
    const q = queue(P, clf, { ...det, tempC: T, tempSD: 1 }).p;
    assert.deepEqual([q.species, q.genus, q.posterior], [p.species, p.genus, p.posterior], `${T} °C`);
  }
});

test('climate and default: the published identification IS the device\'s (both depend on shared data only)', () => {
  const P = page();
  const sp = new P.FederatedLearningClient().sharedPoint(...BKK);
  const at = { lat: sp.lat, lng: sp.lng };
  const room = climate.roomTemp(sp.lat, sp.lng, DATE);
  for (const temp of [[room.tempC, room.tempSD, 'climate'], undefined]) {
    const { clf, det } = detect(temp, at);
    const { p } = queue(P, clf, det);
    assert.equal(det.tempSource, temp ? 'climate' : 'default');
    assert.deepEqual(p.posterior, top3(det.posterior));
    assert.equal(p.species, det.species.id);
    assert.equal(p.genus, det.genus);
  }
});

test('nothing shared (storage blocked): no location, and an identification that uses none', () => {
  const P = page();
  const { clf, det } = detect([34, 1, 'manual'], { lat: BKK[0], lng: BKK[1] });   // the device's fix: no shared point
  P.storageBlocked = true;
  const { p } = queue(P, clf, det);
  P.storageBlocked = false;
  assert.deepEqual([p.lat, p.lng], [null, null]);
  const pub = clf.model.posterior(det.f0, { disabled: clf._disabled, lat: null, lng: null, tod: null });
  assert.deepEqual(p.posterior, top3(pub.post));
  assert.equal(p.species, named(pub, clf).id);
});

// ── The manual reading: kept and shared to 0.5 °C ────────────────────────────
test('a manual reading is kept to 0.5 °C: when typed, and when loaded from storage', () => {
  const P = page();
  const from = (s) => ({ ...P.App.settingsFrom(s) });
  assert.deepEqual([from({ tempMode: 'manual', tempC: 23.7 }).tempMode, from({ tempMode: 'manual', tempC: 23.7 }).tempC], ['manual', 23.5]);
  for (const [saved, kept] of [[23.74, 23.5], [23.75, 24], [22.5, 22.5], [10.2, 10], [39.9, 40], [26, 26]]) {
    assert.equal(from({ tempMode: 'manual', tempC: saved }).tempC, kept, `${saved}`);
  }
  for (const bad of [9.9, 40.1, NaN, '23', null]) {
    assert.deepEqual([from({ tempMode: 'manual', tempC: bad }).tempMode, from({ tempMode: 'manual', tempC: bad }).tempC], ['auto', null]);
  }
  assert.equal(from(null).tempMode, 'auto');

  const field = P.dom['#set-temp-c'];
  let saves = 0;
  const stub = { settings: { tempMode: 'auto', tempC: null }, saveSettings: () => saves++, applyTemperature() {} };
  const set = (raw, final) => P.App.prototype.setRoomTemperature.call(stub, raw, final);
  field.value = '23.7';
  assert.equal(set('23.7', false), true);              // while typing: kept to 0.5 °C, the field left alone
  assert.deepEqual([stub.settings.tempMode, stub.settings.tempC, field.value], ['manual', 23.5, '23.7']);
  assert.equal(set('23.7', true), true);               // on leaving the field: it shows the kept value
  assert.equal(field.value, '23.5');
  field.value = '21,8';
  set('21,8', true);
  assert.deepEqual([stub.settings.tempC, field.value], [22, '22']);
  field.value = '40.2';
  assert.equal(set('40.2', true), false);              // out of range: refused, the last value stays
  assert.deepEqual([stub.settings.tempC, field.value], [22, '40.2']);
  assert.equal(saves, 3);
});

// ── Robustness ───────────────────────────────────────────────────────────────
test('a temperature failure never escapes applyTemperature: the engine default is used', () => {
  const P = page();
  const got = [];
  const stub = Object.assign(Object.create(P.App.prototype), {
    settings: { tempMode: 'auto', tempC: null }, deviceLat: BKK[0], deviceLng: BKK[1],
    fedClient: new P.FederatedLearningClient(), _climate: { roomTemp() { throw new TypeError('damaged climate data'); } },
    classifier: { setTemperature: (...a) => got.push(a) }, loadClimate() {},
  });
  assert.doesNotThrow(() => stub.applyTemperature());
  assert.deepEqual(got, [[null]], 'the classifier falls back to its default');
  assert.ok(P.warnings.some(w => /damaged climate data/.test(w)));
  // A pickRoomTemperature that throws (any temperature code) is caught too.
  P.pickRoomTemperature = () => { throw new Error('boom'); };
  assert.doesNotThrow(() => stub.applyTemperature());
  assert.deepEqual(got, [[null], [null]]);
});
