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
//  • a row is published at the level of its PUBLIC identification
//    (FederatedLearningClient.publicRow): a species row only where that names a
//    species (FederatedLearningClient.speciesLevel), else a presence row with no
//    taxon at all — whatever the device's own result and temperature source, so
//    a manual reading decides neither whether a row is sent nor what it says;
//    for Auto and the default the public identification IS the device's;
//  • with no shared point the public identification uses no location, no time
//    of day and no native-species list: only the user's own species toggles;
//  • a manual reading is kept and shared to 0.5 °C (App.settingsFrom,
//    App.setRoomTemperature);
//  • no temperature problem can stop listening (App.applyTemperature).
// Runs the REAL FederatedLearningClient and App methods from index.html in a vm.
//
// The claims policy. This build claims no species and no genus (SPECIES_P and
// GENUS_P null: no threshold met the held-out target, docs/CATALOGUE.md), so
// no detection is species-level and every confident one is uploaded as a
// presence row — the "shipped claims policy" test checks exactly that
// (tests/presence-privacy.test.js has the rest of the presence rules). The
// others guard the species path for any build that does claim species: they
// run the engine with the earlier claims rule (CLAIMS: species at posterior
// ≥ 0.6, else genus), so species-level detections exist, and check that the
// rules above hold for them. The f0s and rooms are chosen so each test's
// precondition holds in the refit catalogue (each asserts its own
// precondition, "else this test proves nothing").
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
const CLAIMS = { SPECIES_P: 0.6, GENUS_P: 0 };     // the earlier rule (see above); tests only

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
    window: { _app: null, SERVER_URL: '' }, APP_VERSION: '3.3.0',
    $: (sel) => dom[sel] || el(), setHidden() {}, setText: (e, t) => { e.text = t; },
    WINGBEAT_MODEL: eng.WINGBEAT_MODEL, SPECIES_DB: eng.SPECIES_DB, getNativeSpecies: eng.getNativeSpecies,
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
// A real detection from the engine (a tone at f0 Hz), with the classifier
// located at the shared point as the app does, then queued by the real client.
function detect(temp, at, f0 = 628, cfg = CLAIMS) {
  const R = H.rng(f0), len = 10 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, f0, 0.05, R, 3 * H.SR));
  const { clf, frames } = H.runClassifier(sig, { lat: at ? at.lat : null, lng: at ? at.lng : null, temp, cfg });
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
// Taxon fields: a presence row carries none of them.
const TAXON = ['species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior'];
// A row without what differs between two reports of the same find anyway:
// the event id, the time, the per-report jitter, and the private temperature.
const publicPart = (p) => p && JSON.stringify(Object.fromEntries(Object.entries(p)
  .filter(([k]) => !['eventId', 'ts', 'lat', 'lng', 'tempC', 'tempSource'].includes(k)).sort()));
// Report from a fresh client on an empty queue. p: the row as it goes on the
// wire, or null when the client withheld it.
function queue(P, clf, det) {
  try { P.localStorage.removeItem('mosquitonet_pending_dets'); } catch (e) {}
  const fc = new P.FederatedLearningClient();
  P.window._app = { deviceLat: BKK[0], deviceLng: BKK[1], classifier: clf };
  const sent = fc.reportDetection({ ...det, confidence: 0.9 });
  const q = fc._loadQueue();
  assert.equal(sent, q.length === 1, 'reportDetection returns whether it queued the find');
  return { sent, p: q.length ? JSON.parse(JSON.stringify(q[0])) : null };
}

test('manual room temperature: the published identification is computed without it; the device keeps the conditioned one', () => {
  // 320 Hz in a 16 °C room: Cx. quinquefasciatus on the device (species-level
  // with CLAIMS); without the reading, Toxorhynchites (also species-level).
  const P = page();
  const sp = new P.FederatedLearningClient().sharedPoint(...BKK);   // same storage → same shared point below
  const at = { lat: sp.lat, lng: sp.lng };
  const { clf, det } = detect([16, 1, 'manual'], at, 320);
  assert.equal(det.tempSource, 'manual');
  assert.equal(det.taxonLevel, 'species', 'the device names a species (the app reports only those)');
  const { p } = queue(P, clf, det);
  assert.ok(p, 'sent: the public identification names a species too');

  // On the device: conditioned on 16 °C.
  const ctx = { disabled: clf._disabled, lat: sp.lat, lng: sp.lng, tod: null };
  const cold = clf.model.posterior(det.f0, { ...ctx, tempC: 16, tempSD: 1 });
  assert.deepEqual(top3(det.posterior), top3(cold.post));
  // Published: the same f0 and context WITHOUT a temperature, and species,
  // genus and the display fields agree with that posterior.
  const pub = clf.model.posterior(det.f0, ctx);
  assert.deepEqual(p.posterior, top3(pub.post));
  const s = named(pub, clf);
  assert.equal(p.species, s.id);
  assert.equal(p.genus, s.genus);
  assert.deepEqual([p.speciesName, p.disease, p.risk, p.asymptomatic], [s.name, s.disease, s.risk, !!s.asymptomatic]);
  assert.notDeepEqual(p.posterior, top3(det.posterior), 'the 16 °C reading must not be readable from the public posterior');
  assert.notEqual(p.species, det.species.id, 'a cold room names another species on the device (else this test proves less)');
  // The reading itself goes to the operator only, to 0.5 °C.
  assert.deepEqual([p.tempC, p.tempSource], [16, 'manual']);

  // Any other reading publishes exactly the same identification.
  for (const T of [18, 22.5, 29]) {
    clf.setTemperature(T, 1, 'manual');
    const q = queue(P, clf, { ...det, tempC: T, tempSD: 1 }).p;
    assert.deepEqual([q.species, q.genus, q.posterior], [p.species, p.genus, p.posterior], `${T} °C`);
  }
});

test('manual room temperature: a detection whose public identification is not species-level is sent as a presence row, never as a species', () => {
  // 440 Hz in a 34 °C room: Cx. quinquefasciatus on the device (species-level
  // with CLAIMS), but without the reading the best match is below SPECIES_P.
  // Sent as a species, it would name one the public data cannot support, and
  // mark its row as coming from a phone with a manual reading. It goes as the
  // row its public identification makes: presence, the row a phone without the
  // reading sends for the same sound.
  const P = page();
  const sp = new P.FederatedLearningClient().sharedPoint(...BKK);
  const { clf, det } = detect([34, 1, 'manual'], { lat: sp.lat, lng: sp.lng }, 440);
  assert.equal(det.taxonLevel, 'species');
  assert.ok(P.FederatedLearningClient.speciesLevel(det));
  const pub = clf.identify(det.f0, clf.context({ temperature: false }));
  assert.equal(pub.taxonLevel, 'genus');
  assert.ok(pub.posterior[0].p < clf.cfg.SPECIES_P);
  const before = JSON.stringify(det);
  const { sent, p } = queue(P, clf, det);
  assert.ok(sent);
  assert.equal(p.level, 'presence');
  for (const k of TAXON) assert.ok(!(k in p), `a presence row carries no "${k}"`);
  assert.deepEqual([p.f0, p.frequency, p.confidence, p.tempC, p.tempSource], [+det.f0.toFixed(1), +det.f0.toFixed(1), 0.9, 34, 'manual']);
  assert.equal(JSON.stringify(det), before, 'the detection itself is untouched (History and exports keep it)');
  // Queued: the grid cell moves with it.
  assert.ok(JSON.parse(P.localStorage.getItem('mosquitonet_loc_offset')).cell);
  // Without the reading (the default), the same sound sends the same row.
  clf.setTemperature(null);
  const d0 = { ...det, ...clf.identify(det.f0, clf.context()), tempC: 26, tempSD: 3.5, tempSource: 'default' };
  assert.equal(publicPart(queue(P, clf, d0).p), publicPart(p));
});

test('climate and default: the published identification IS the device\'s (both depend on shared data only)', () => {
  const P = page();
  const sp = new P.FederatedLearningClient().sharedPoint(...BKK);
  const at = { lat: sp.lat, lng: sp.lng };
  const room = climate.roomTemp(sp.lat, sp.lng, DATE);
  for (const temp of [[room.tempC, room.tempSD, 'climate'], undefined]) {
    let speciesN = 0;
    for (const f0 of [290, 320, 400, 455, 628]) {
      const { clf, det } = detect(temp, at, f0);
      const { sent, p } = queue(P, clf, det);
      assert.equal(det.tempSource, temp ? 'climate' : 'default');
      // Every find is sent; as a species exactly when the device names one:
      // the species rows Auto and the default upload are the ones they always did.
      assert.ok(sent, `${f0} Hz`);
      assert.equal(p.level, P.FederatedLearningClient.speciesLevel(det) ? 'species' : 'presence', `${f0} Hz`);
      if (p.level !== 'species') { for (const k of TAXON) assert.ok(!(k in p), `${f0} Hz: ${k}`); continue; }
      speciesN++;
      assert.deepEqual(p.posterior, top3(det.posterior));
      assert.equal(p.species, det.species.id);
      assert.equal(p.genus, det.genus);
    }
    assert.ok(speciesN > 0, 'no species-level detection: this test proves nothing');
  }
});

test('nothing shared (storage blocked): no location, and an identification that uses none', () => {
  // 280 Hz, the device at its Rome fix in a 34 °C room: another species there
  // (Toxorhynchites is not native), Toxorhynchites with no location at all.
  for (const [f0, published] of [[280, 'toxorhynchites'], [628, null]]) {
    const P = page();
    const { clf, det } = detect([34, 1, 'manual'], { lat: 41.9, lng: 12.5 }, f0);   // the device's fix: no shared point
    P.storageBlocked = true;
    const { p } = queue(P, clf, det);
    P.storageBlocked = false;
    const pub = clf.model.posterior(det.f0, { disabled: new Set(), lat: null, lng: null, tod: null });
    if (!published) {
      assert.ok(pub.post[0].p < clf.cfg.SPECIES_P);
      assert.equal(p, null, `${f0} Hz: not species-level, and a presence row needs a shared location`);
      continue;
    }
    assert.ok(p, `${f0} Hz: sent`);
    assert.deepEqual([p.lat, p.lng], [null, null]);
    assert.deepEqual(p.posterior, top3(pub.post));
    assert.equal(p.species, named(pub, clf).id);
    assert.equal(p.species, published);
    assert.notEqual(det.species.id, published, 'the device, at its fix, names another species (else this proves less)');
  }
});

// ── The same, through the app: located by App.onPosition ────────────────────
// An App on the real prototype, a real classifier and stubbed UI, given a
// location fix the way the app gets one (native species and the identifier's
// priors at the shared point, or at the fix when nothing can be shared).
const SECRET = { dLat: 0.004, dLng: -0.006 };
// claims: the classifier's claim thresholds (CLAIMS; null: this build's own).
function located(lat, lng, { blocked = false, claims = CLAIMS } = {}) {
  const P = page();
  P.localStorage.setItem('mosquitonet_loc_offset', JSON.stringify(SECRET));
  P.storageBlocked = blocked;
  const clf = new eng.MosquitoClassifier({ binHz: H.BIN_HZ, sampleRate: H.SR, fftSize: H.N, freqToBin: () => 0 });
  if (claims) Object.assign(clf.cfg, claims);
  clf.setTimeOfDay('night');
  const a = Object.assign(Object.create(P.App.prototype), {
    settings: { tempMode: 'auto', tempC: null }, deviceLat: null, deviceLng: null, gpsAccuracy: null,
    fedClient: new P.FederatedLearningClient(), _climate: climate, classifier: clf,
    _disabledSpecies: clf._disabled, _userToggles: {}, _nativeInitialized: false,
    mapCtrl: { setUserLocation() {} }, setGeo() {}, buildSpeciesPanel() {}, buildSpecBands() {},
    updateTimeOfDay() {}, loadClimate() {}, saveSettings() {},
  });
  P.window._app = a;
  a.onPosition({ coords: { latitude: lat, longitude: lng, accuracy: 10 } });
  return { P, a, clf };
}
// The Detection analyze() builds for f0 (identify(f0, context()) is its
// identification: tests/temperature.test.js).
function deviceDetection(clf, f0) {
  const id = clf.identify(f0, clf.context()), M = clf.model.M;
  return { species: id.species, genus: id.genus, taxonLevel: id.taxonLevel, posterior: id.posterior,
           f0, frequency: f0, confidence: 0.9, range: 'near', snr: 20,
           tempC: clf._temp ? clf._temp.tempC : M.T_MEAN, tempSD: clf._temp ? clf._temp.tempSD : M.T_SD,
           tempSource: clf._temp ? clf._temp.source : 'default' };
}
// Report as App.handleDetections does; the row as sent, or null.
function send(a, det) {
  a.fedClient._saveQueue([]);
  const sent = a.fedClient.reportDetection({ ...det });
  const q = a.fedClient._loadQueue();
  assert.equal(sent, q.length === 1);
  return q.length ? JSON.parse(JSON.stringify(q[0])) : null;
}
const content = (p) => p && JSON.stringify([p.species, p.genus, p.posterior, p.risk, p.disease, p.speciesName, p.asymptomatic]);
const ROME = [41.9, 12.5], MIAMI = [25.77, -80.19];

test('the shipped claims policy: no detection is species-level, so every one is uploaded as a presence row with no taxon, whatever the room, place or pitch', () => {
  const cfg = new eng.MosquitoClassifier({}).cfg;
  assert.deepEqual([cfg.SPECIES_P, cfg.GENUS_P], [null, null], 'this build claims neither level (docs/CATALOGUE.md)');
  // Through the audio path: a real detection is presence-level and queued as
  // a presence row.
  const P0 = page();
  const sp = new P0.FederatedLearningClient().sharedPoint(...BKK);
  for (const [f0, temp] of [[290, undefined], [320, [16, 1, 'manual']], [440, [34, 1, 'manual']], [628, undefined]]) {
    const { clf, det } = detect(temp, { lat: sp.lat, lng: sp.lng }, f0, null);
    assert.equal(det.taxonLevel, 'presence', `${f0} Hz`);
    assert.ok(!P0.FederatedLearningClient.speciesLevel(det));
    const { sent, p } = queue(P0, clf, det);
    assert.ok(sent, `${f0} Hz`);
    assert.equal(p.level, 'presence');
    for (const k of TAXON) assert.ok(!(k in p), `${f0} Hz: a presence row carries no "${k}"`);
  }
  // Every pitch, room, time of day and place an app could be in: a presence
  // row, and the same row whatever the room temperature.
  for (const loc of [BKK, [41.9, 12.5], [25.77, -80.19], [5.6, -0.19]]) {
    const { P, a, clf } = located(...loc, { claims: null });
    for (const tod of ['night', 'day', 'none']) {
      clf.setTimeOfDay(tod);
      const rows = new Map();
      for (const T of [null, 18, 26, 34]) {
        a.settings = T === null ? { tempMode: 'auto', tempC: null } : { tempMode: 'manual', tempC: T };
        a.applyTemperature();
        for (let f0 = 250; f0 <= 900; f0 += 5) {
          const d = deviceDetection(clf, f0);
          assert.equal(d.taxonLevel, 'presence', `${loc} ${tod} ${T} ${f0} Hz`);
          const p = send(a, d);
          assert.equal(p.level, 'presence');
          for (const k of TAXON) assert.ok(!(k in p), `${loc} ${tod} ${T} ${f0} Hz: ${k}`);
          if (rows.has(f0)) assert.equal(publicPart(p), rows.get(f0), `${loc} ${tod} ${T} ${f0} Hz`);
          else rows.set(f0, publicPart(p));
        }
      }
    }
  }
});

test('manual readings from 22 to 30 °C never decide whether a row is sent or what it says: a species row where the public identification names one, else presence', () => {
  for (const loc of [BKK, ROME]) {
    const { P, a, clf } = located(...loc);
    const rows = new Map();                            // f0 → what every reading publishes
    let species = 0, presence = 0, devSpeciesPubNot = 0, pubSpeciesDevNot = 0;
    for (let T = 22; T <= 30; T += 0.5) {
      a.settings.tempMode = 'manual'; a.settings.tempC = T; a.applyTemperature();
      for (let f0 = 250; f0 <= 800; f0 += 5) {
        const d = deviceDetection(clf, f0);
        assert.equal(d.tempSource, 'manual');
        const p = send(a, d);                          // the app reports every confident find
        assert.ok(p, `${f0} Hz at ${T} °C: not sent`);
        const pub = clf.identify(f0, clf.context({ temperature: false }));
        assert.equal(p.level, pub.taxonLevel === 'species' ? 'species' : 'presence', `${f0} Hz at ${T} °C`);
        const dev = P.FederatedLearningClient.speciesLevel(d);
        if (p.level === 'species') {
          species++;
          if (!dev) pubSpeciesDevNot++;
          assert.ok(p.posterior[0].p >= clf.cfg.SPECIES_P, `${f0} Hz at ${T} °C: top public p ${p.posterior[0].p}`);
          assert.equal(p.posterior[0].id, p.species);
        } else {
          presence++;
          if (dev) devSpeciesPubNot++;
          for (const k of TAXON) assert.ok(!(k in p), `${f0} Hz at ${T} °C: ${k}`);
        }
        assert.deepEqual([p.tempC, p.tempSource], [T, 'manual']);
        if (rows.has(f0)) assert.equal(publicPart(p), rows.get(f0), `${f0} Hz at ${T} °C`);
        else rows.set(f0, publicPart(p));
      }
    }
    // Both kinds of row, and readings on which the device's own level differs
    // from the published one both ways (else this test proves less).
    assert.ok(species > 200 && presence > 20 && devSpeciesPubNot > 20 && pubSpeciesDevNot > 0,
              `${loc}: ${species} species rows, ${presence} presence rows; device species/public not ${devSpeciesPubNot}, public species/device not ${pubSpeciesDevNot}`);
  }
});

test('Auto (climate at the shared point) and the default: every detection the device would send is sent, as the device identified it', () => {
  for (const loc of [BKK, ROME, MIAMI]) {
    const { P, a, clf } = located(...loc);
    const S = a.fedClient.sharedPoint(...loc);
    const climates = [0, 6].map(m => climate.roomTemp(S.lat, S.lng, new Date(Date.UTC(2026, m, 15))));
    for (const tod of ['night', 'day', 'none']) {
      clf.setTimeOfDay(tod);
      for (const t of [null, ...climates]) {
        if (t) clf.setTemperature(t.tempC, t.tempSD, 'climate'); else clf.setTemperature(null);
        let n = 0;
        for (let f0 = 250; f0 <= 800; f0 += 5) {
          const d = deviceDetection(clf, f0);
          if (!P.FederatedLearningClient.speciesLevel(d)) continue;
          n++;
          const p = send(a, d);
          assert.ok(p, `${loc} ${tod} ${t ? t.tempC.toFixed(1) : 'default'}: ${f0} Hz not sent`);
          assert.deepEqual([p.species, p.genus, p.posterior], [d.species.id, d.genus, top3(d.posterior)], `${f0} Hz`);
          assert.equal(p.tempSource, t ? 'climate' : 'default');
        }
        assert.ok(n > 10, `${loc}: only ${n} species-level detections`);
      }
    }
  }
});

test('nothing shared: no native-species list either; fixes 300 m either side of a native range\'s edge publish the same rows', () => {
  // At 31.25°E, Mansonia uniformis is native south of 15°N, not north of it.
  // With storage blocked there is no shared point; the device's own native
  // list then comes from its fix (App.priorLocation), the published
  // identification's must not.
  const S = [14.9973, 31.25], N = [15.0027, 31.25];
  assert.ok(eng.getNativeSpecies(...S).has('mansonia_uniformis') && !eng.getNativeSpecies(...N).has('mansonia_uniformis'));
  const south = located(...S, { blocked: true }), north = located(...N, { blocked: true });
  for (const x of [south, north]) {
    assert.equal(x.a.fedClient.sharedPoint(x.a.deviceLat, x.a.deviceLng), null);
    x.clf.setTimeOfDay(null);                          // the device clock, as in the app
  }
  assert.ok(!south.clf._disabled.has('mansonia_uniformis') && north.clf._disabled.has('mansonia_uniformis'),
            'the device\'s native lists differ (else this test proves nothing)');
  const wire = (p) => p && JSON.stringify([content(p), p.lat, p.lng, p.f0, p.tempC, p.tempSource]);
  let devDiff = 0, sent = 0;
  for (const T of [null, 22.5]) {
    for (const x of [south, north]) {
      x.a.settings = T ? { tempMode: 'manual', tempC: T } : { tempMode: 'auto', tempC: null };
      x.a.applyTemperature();
    }
    for (let f0 = 250; f0 <= 800; f0 += 5) {
      const ds = deviceDetection(south.clf, f0), dn = deviceDetection(north.clf, f0);
      if (JSON.stringify(top3(ds.posterior)) !== JSON.stringify(top3(dn.posterior))) devDiff++;
      const ps = send(south.a, ds), pn = send(north.a, dn);
      assert.equal(wire(ps), wire(pn), `${f0} Hz${T ? ` at ${T} °C` : ''}`);
      if (ps) { sent++; assert.equal(ps.lat, null); }
    }
  }
  assert.ok(devDiff > 20 && sent > 10, `${devDiff} device differences, ${sent} rows sent`);

  // Only the user's own choices remain: a species turned off is never published.
  for (const x of [south, north]) { x.a._userToggles.culex = false; x.clf._disabled.add('culex'); }
  for (let f0 = 250; f0 <= 800; f0 += 5) {
    const ps = send(south.a, deviceDetection(south.clf, f0)), pn = send(north.a, deviceDetection(north.clf, f0));
    assert.equal(wire(ps), wire(pn), `${f0} Hz, Culex off`);
    if (ps) assert.ok(ps.species !== 'culex' && !ps.posterior.some(o => o.id === 'culex'), `${f0} Hz publishes Culex`);
  }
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
