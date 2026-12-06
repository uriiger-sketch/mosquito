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

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const src = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m);

const HOME = [32.0755, 34.7955];            // ≈ 800 m from the centre of its 0.02° cell
const CELL = [32.07, 34.79];
const M = 111320, COS = Math.cos(HOME[0] * Math.PI / 180);
const metres = (a, b) => Math.hypot((a[0] - b[0]) * M, (a[1] - b[1]) * M * COS);
const SPECIES = { id: 'culex', name: 'Culex', disease: 'West Nile', risk: 'MEDIUM' };

function harness() {
  let store = new Map();
  const ctx = {
    localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)),
                    removeItem: k => store.delete(k) },
    crypto: globalThis.crypto, console: { log() {}, warn() {} }, Math, JSON, Date, Number, Array,
    Uint8Array, Uint32Array, parseFloat, setTimeout() {}, clearTimeout() {},
    window: { _app: { deviceLat: HOME[0], deviceLng: HOME[1] }, SERVER_URL: '' },
    APP_VERSION: '3.1.0', fetchWithTimeout() {}, XMLHttpRequest: function () {},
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
        fc.reportDetection({ species: SPECIES, confidence: 0.9, frequency: 455, f0: 455 });
        const q = fc._loadQueue();
        return [q[q.length - 1].lat, q[q.length - 1].lng];
      };
    },
    // One listening session on fresh storage: a new id and a new secret offset.
    wipedSession(finds) {
      store = new Map();
      const fc = new ctx.FederatedLearningClient();
      for (let i = 0; i < finds; i++) fc.reportDetection({ species: SPECIES, confidence: 0.9, frequency: 455, f0: 455 });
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
  // ≤ half a cell diagonal (~1.6 km here) + the ~1.5 km offset (+ jitter).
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
  assert.ok(spread < 0.005, `reports span ${spread.toFixed(4)}° — split across cells`);   // jitter alone: ±0.001°
});

test('room temperature: a climate estimate is sent only with the shared location, and computed AT it', () => {
  // The estimate from the precise fix would, near the edge of a climate grid
  // cell, tell which side of the edge the home is on. The client must only ever
  // evaluate the climate at the point it shares (and send none without one).
  const h = harness();
  const calls = [];
  const app = h.ctx.window._app;
  app.climateRoomTemp = (lat, lng) => { calls.push([lat, lng]); return { tempC: 27.26, tempSD: 2.6 }; };
  const fc = h.client();
  const send = (det) => {
    fc.reportDetection({ species: SPECIES, confidence: 0.9, frequency: 455, f0: 455, ...det });
    return JSON.parse(JSON.stringify(fc._loadQueue().pop()));     // as it goes on the wire
  };

  let p = send({ tempC: 25.31, tempSD: 2.5, tempSource: 'climate' });
  assert.deepEqual(calls, [[p.lat, p.lng]], 'climate evaluated at the shared point only');
  assert.ok(metres([p.lat, p.lng], HOME) > 100);
  assert.equal(p.tempC, 27.5);                     // 27.26 at the shared point, to 0.5 °C
  assert.equal(p.tempSource, 'climate');

  p = send({ tempC: 22.26, tempSD: 1, tempSource: 'manual' });
  assert.deepEqual([p.tempC, p.tempSource], [22.5, 'manual']);
  p = send({ tempC: 26, tempSD: 3.5, tempSource: 'default' });
  assert.deepEqual([p.tempC, p.tempSource], [26, 'default']);
  p = send({});                                    // an engine without temperature
  assert.ok(!('tempC' in p) && !('tempSource' in p));

  // No shared location → no climate temperature at all.
  Object.assign(app, { deviceLat: null, deviceLng: null });
  calls.length = 0;
  p = send({ tempC: 25.31, tempSD: 2.5, tempSource: 'climate' });
  assert.equal(p.lat, null);
  assert.deepEqual(calls, []);
  assert.ok(!('tempC' in p) && !('tempSource' in p));
  Object.assign(app, { deviceLat: HOME[0], deviceLng: HOME[1] });
});
