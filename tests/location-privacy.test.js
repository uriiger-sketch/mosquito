'use strict';
// What a phone uploads must never average back to its home — not even when the
// browser's storage is wiped between sessions (private tabs, Safari's 7-day
// limit), which redraws the secret offset. Runs the REAL FederatedLearningClient
// from index.html in a vm with a wipeable localStorage. See _locationOffset.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
// The private statistics context every report carries (FederatedLearningClient.statsContext).
const STATS_CONTEXT = ['country', 'os', 'formFactor', 'browser', 'installed', 'sens', 'sampleRate', 'utcOffset'];

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const src = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m);

const HOME = [32.0755, 34.7955];            // ≈ 800 m from the centre of its 0.02° cell
const CELL = [32.07, 34.79];
const M = 111320, COS = Math.cos(HOME[0] * Math.PI / 180);
const metres = (a, b) => Math.hypot((a[0] - b[0]) * M, (a[1] - b[1]) * M * COS);
const SPECIES = { id: 'culex', name: 'Culex', disease: 'West Nile', risk: 'MEDIUM' };
// The finds below are species-level detections (taxonLevel 'species', as the
// engine marks one); this harness has no engine, so the client publishes the
// detection's own fields. Whether any real detection reaches species level is
// the claims policy's business (docs/CATALOGUE.md); here: where it goes.

function harness() {
  let store = new Map();
  const blocked = () => { if (ctx.storageBlocked) throw new Error('SecurityError: storage is disabled'); };
  const ctx = {
    storageBlocked: false,                     // site data blocked: every storage call throws
    localStorage: { getItem: k => (blocked(), store.has(k) ? store.get(k) : null),
                    setItem: (k, v) => (blocked(), store.set(k, String(v))),
                    removeItem: k => (blocked(), store.delete(k)) },
    crypto: globalThis.crypto, console: { log() {}, warn() {} }, Math, JSON, Date, Number, Array,
    Uint8Array, Uint32Array, parseFloat, setTimeout() {}, clearTimeout() {},
    window: { _app: { deviceLat: HOME[0], deviceLng: HOME[1] }, SERVER_URL: '' },
    APP_VERSION: '3.3.0', fetchWithTimeout() {}, XMLHttpRequest: function () {},
  };
  vm.createContext(ctx);
  vm.runInContext(`${src[0]}\nthis.FederatedLearningClient = FederatedLearningClient;`, ctx);
  return {
    ctx,
    // A client on fresh storage.
    client() { store = new Map(); return new ctx.FederatedLearningClient(); },
    // One install (storage kept), reporting from noisy fixes: returns report(lat, lng).
    install() {
      store = new Map();
      const fc = new ctx.FederatedLearningClient();
      return (lat, lng) => {
        Object.assign(ctx.window._app, { deviceLat: lat, deviceLng: lng });
        fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
        const q = fc._loadQueue();
        return [q[q.length - 1].lat, q[q.length - 1].lng];
      };
    },
    // One listening session on fresh storage: a new id and a new secret offset.
    wipedSession(finds) {
      store = new Map();
      const fc = new ctx.FederatedLearningClient();
      for (let i = 0; i < finds; i++) fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
      return fc._loadQueue().map(p => [p.lat, p.lng]);
    },
  };
}

test('index.html defines FederatedLearningClient at top level', () => assert.ok(src));

test('averaging many storage-wiped sessions ends at the grid cell, not the home', () => {
  const h = harness();
  const pts = [];
  for (let s = 0; s < 300; s++) pts.push(...h.wipedSession(4));
  const mean = [pts.reduce((a, p) => a + p[0], 0) / pts.length, pts.reduce((a, p) => a + p[1], 0) / pts.length];
  assert.ok(metres(mean, CELL) < 200, `mean ${metres(mean, CELL).toFixed(0)} m from the cell centre`);
  assert.ok(metres(mean, HOME) > 500, `mean only ${metres(mean, HOME).toFixed(0)} m from the home`);
});

test('every report stays within the documented distance of the true fix', () => {
  // ≤ half a cell diagonal (~1.6 km here) + the ~1.5 km offset.
  const h = harness();
  for (let s = 0; s < 50; s++) {
    for (const p of h.wipedSession(2)) assert.ok(metres(p, HOME) < 3300, `${metres(p, HOME).toFixed(0)} m`);
  }
});

test('GPS noise near a grid line does not split an install between two cells', () => {
  // A home 10 m north of the 32.04° line, fixes with ~25 m of noise: without
  // hysteresis about half the reports land one cell south, and the midpoint of
  // the two clusters pins the home's latitude to the line.
  const h = harness();
  const report = h.install();
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const lats = [];
  for (let i = 0; i < 80; i++) lats.push(report(32.04009 + gauss() * 25 / M, 34.7955 + gauss() * 25 / (M * COS))[0]);
  const spread = Math.max(...lats) - Math.min(...lats);
  // One cell, and no per-report jitter: every report carries the same point.
  assert.equal(spread, 0, `reports span ${spread.toFixed(4)}° — split across cells`);
});

// ── The shared point (FederatedLearningClient.sharedPoint) ────────────────────
// The point a report carries, to 4 decimals: no per-report jitter (dropped in
// 3.3.x: near a public grid line it spread one install's rows over two public
// points). The room temperature's climate estimate and the identifier's
// location priors are evaluated AT it (App.currentTemperature,
// App.priorLocation), so the species probabilities a detection publishes
// depend on shared data only.
const DP4 = (v) => parseFloat(v.toFixed(4));

test('sharedPoint is the queued report location, to 4 decimals, every time', () => {
  const h = harness();
  const fc = h.client();
  for (const [lat, lng] of [HOME, [32.04009, 34.7955], [-33.87, 151.21], [64.15, -21.94], [0.01, 179.999]]) {
    Object.assign(h.ctx.window._app, { deviceLat: lat, deviceLng: lng });
    for (let i = 0; i < 20; i++) {
      fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
      const p = fc._loadQueue().pop();
      const s = fc.sharedPoint(lat, lng);
      assert.deepEqual([p.lat, p.lng], [DP4(s.lat), DP4(s.lng)], `${lat},${lng}`);
    }
    // No jitter of its own: the same point every time, within the documented distance of the fix.
    const s = fc.sharedPoint(lat, lng);
    assert.deepEqual(fc.sharedPoint(lat, lng), s);
    const c = Math.cos(lat * Math.PI / 180), dx = (((s.lng - lng + 540) % 360) - 180) * M * c;
    assert.ok(Math.hypot((s.lat - lat) * M, dx) < 3300, `${lat},${lng}: shared point too far`);
  }
  Object.assign(h.ctx.window._app, { deviceLat: HOME[0], deviceLng: HOME[1] });
});

test('sharedPoint: null without a fix, or when no offset can be kept (storage throws)', () => {
  const h = harness();
  const fc = h.client();
  for (const [lat, lng] of [[null, null], [undefined, undefined], [NaN, 1], [1, Infinity], ['32', '34']]) {
    assert.equal(fc.sharedPoint(lat, lng), null, `${lat},${lng}`);
  }
  h.ctx.storageBlocked = true;
  try {
    const blocked = h.client();
    assert.equal(blocked.sharedPoint(...HOME), null);
    blocked.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455, tempC: 27.3, tempSD: 2.6, tempSource: 'climate' });
    const p = JSON.parse(JSON.stringify(blocked._loadQueue().pop()));
    assert.deepEqual([p.lat, p.lng], [null, null], 'no location without a kept offset');
    assert.ok(!('tempC' in p) && !('tempSource' in p), 'no climate temperature without a shared location');
  } finally { h.ctx.storageBlocked = false; }
});

test('sharedPoint only looks: the grid cell moves when a report is made, exactly as before', () => {
  // A home 10 m north of the 32.04° line; one fix 400 m south (past the
  // hysteresis). Looking at that fix gives the cell a report would store, but
  // stores nothing; a report from there stores it.
  const h = harness();
  const fc = h.client();
  const north = [32.04009, 34.7955], south = [32.0364, 34.7955];
  Object.assign(h.ctx.window._app, { deviceLat: north[0], deviceLng: north[1] });
  fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
  const a = fc.sharedPoint(...north);
  const b = fc.sharedPoint(...south);
  assert.ok(b.lat < a.lat - 0.015, 'the fix south of the line looks at the southern cell');
  assert.deepEqual(fc.sharedPoint(...north), a, 'looking did not move the stored cell');
  Object.assign(h.ctx.window._app, { deviceLat: south[0], deviceLng: south[1] });
  fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
  assert.deepEqual(fc.sharedPoint(...north), b, 'a report from the south stored the southern cell (hysteresis keeps it)');
  Object.assign(h.ctx.window._app, { deviceLat: HOME[0], deviceLng: HOME[1] });
});

test('room temperature: sent as the identification assumed it, to 0.5 °C; a climate value only with a shared location', () => {
  // The climate value was evaluated at the shared point already
  // (App.currentTemperature, tests/temperature-privacy.test.js): the client
  // sends it as it is and evaluates no climate of its own.
  const h = harness();
  const app = h.ctx.window._app;
  app.climateRoomTemp = () => assert.fail('the client must not evaluate the climate itself');
  const fc = h.client();
  // A fixed secret offset (~1.5 km south-east), not a random one: a random
  // offset puts the shared point within 100 m of this home in ~0.4 % of draws,
  // which is the scheme working as designed, not a fault of the report.
  h.ctx.localStorage.setItem('mosquitonet_loc_offset', JSON.stringify({ dLat: -0.009, dLng: 0.006 }));
  const send = (det) => {
    fc.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455, ...det });
    return JSON.parse(JSON.stringify(fc._loadQueue().pop()));     // as it goes on the wire
  };
  let p = send({ tempC: 25.31, tempSD: 2.5, tempSource: 'climate' });
  // Sent from the shared point, never from the fix.
  const s = fc.sharedPoint(...HOME);
  assert.deepEqual([p.lat, p.lng], [DP4(s.lat), DP4(s.lng)]);
  assert.ok(metres([p.lat, p.lng], HOME) > 100, `${metres([p.lat, p.lng], HOME).toFixed(0)} m from the home`);
  assert.deepEqual([p.tempC, p.tempSource], [25.5, 'climate']);
  p = send({ tempC: 22.5, tempSD: 1, tempSource: 'manual' });
  assert.deepEqual([p.tempC, p.tempSource], [22.5, 'manual']);
  p = send({ tempC: 26, tempSD: 3.5, tempSource: 'default' });
  assert.deepEqual([p.tempC, p.tempSource], [26, 'default']);
  p = send({});                                    // an engine without temperature
  assert.ok(!('tempC' in p) && !('tempSource' in p));

  // No shared location → no climate temperature at all (manual and default still go).
  Object.assign(app, { deviceLat: null, deviceLng: null });
  p = send({ tempC: 25.31, tempSD: 2.5, tempSource: 'climate' });
  assert.equal(p.lat, null);
  assert.ok(!('tempC' in p) && !('tempSource' in p));
  p = send({ tempC: 22.5, tempSD: 1, tempSource: 'manual' });
  assert.deepEqual([p.lat, p.tempC, p.tempSource], [null, 22.5, 'manual']);
  Object.assign(app, { deviceLat: HOME[0], deviceLng: HOME[1] });
  delete app.climateRoomTemp;
});

test('a genus-, presence- or unlabelled find is queued as a presence row with no taxon; a withheld one stores no grid cell', () => {
  // This harness has no engine, so the public identification is the find's
  // own (FederatedLearningClient._publicIdentification): anything but
  // species-level is published as presence — "a mosquito was heard here".
  const h = harness();
  const TAXON = ['species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior'];
  for (const taxonLevel of ['genus', 'presence', undefined, 'unknown']) {
    const fc = h.client();
    const det = { species: SPECIES, genus: 'Culex', posterior: [{ id: 'culex', p: 0.9 }], confidence: 0.9, frequency: 455, f0: 455,
                  snr: 12.34, range: 'far', tempC: 22.5, tempSD: 1, tempSource: 'manual' };
    if (taxonLevel !== undefined) det.taxonLevel = taxonLevel;
    assert.equal(fc.reportDetection(det), true, String(taxonLevel));
    const p = JSON.parse(JSON.stringify(fc._loadQueue().pop()));
    assert.equal(p.level, 'presence', String(taxonLevel));
    for (const k of TAXON) assert.ok(!(k in p), `${taxonLevel}: a presence row carries no "${k}"`);
    // (The private statistics context, tests/stats-context.test.js, aside.)
    assert.deepEqual(Object.keys(p).filter(k => !STATS_CONTEXT.includes(k)).sort(), ['appVersion', 'confidence', 'deviceId', 'eventId', 'f0', 'frequency', 'lat', 'level',
                                             'lng', 'range', 'snr', 'tempC', 'tempSource', 'ts'], String(taxonLevel));
    assert.deepEqual([p.confidence, p.frequency, p.f0, p.snr, p.range, p.tempC, p.tempSource], [0.9, 455, 455, 12.3, 'far', 22.5, 'manual']);
    // From the shared point, like any row; queued, so the grid cell moved with it.
    const s = fc.sharedPoint(...HOME);
    assert.deepEqual([p.lat, p.lng], [DP4(s.lat), DP4(s.lng)], String(taxonLevel));
    assert.ok(JSON.parse(h.ctx.localStorage.getItem('mosquitonet_loc_offset')).cell, `${taxonLevel}: a queued row stores its grid cell`);
  }
  // Withheld — a presence row with no shared location says nothing, and one
  // without a wingbeat cannot be stored — and no grid cell is stored either.
  const fc = h.client();
  assert.equal(fc.reportDetection({ species: SPECIES, taxonLevel: 'presence', confidence: 0.9 }), false, 'no f0');
  assert.equal(fc._loadQueue().length, 0);
  const off = h.ctx.localStorage.getItem('mosquitonet_loc_offset');
  assert.ok(!off || JSON.parse(off).cell === undefined, 'a withheld find stores no grid cell');
  Object.assign(h.ctx.window._app, { deviceLat: null, deviceLng: null });
  assert.equal(fc.reportDetection({ taxonLevel: 'presence', confidence: 0.9, frequency: 455, f0: 455 }), false, 'no location');
  Object.assign(h.ctx.window._app, { deviceLat: HOME[0], deviceLng: HOME[1] });
  h.ctx.storageBlocked = true;
  try {
    assert.equal(h.client().reportDetection({ taxonLevel: 'presence', confidence: 0.9, frequency: 455, f0: 455 }), false, 'no kept offset');
  } finally { h.ctx.storageBlocked = false; }
  // A species-level find is still a species row, with its taxon.
  const sp = h.client();
  sp.reportDetection({ species: SPECIES, taxonLevel: 'species', confidence: 0.9, frequency: 455, f0: 455 });
  const q = JSON.parse(JSON.stringify(sp._loadQueue().pop()));
  assert.deepEqual([q.level, q.species, q.speciesName, q.disease, q.risk], ['species', 'culex', 'Culex', 'West Nile', 'MEDIUM']);
});
