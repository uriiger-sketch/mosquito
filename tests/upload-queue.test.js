'use strict';
// The detection upload queue (FederatedLearningClient.flushDetectionQueue)
// against servers of different versions, and the presence layer's bound
// (MapController.drawPresence). A server before 3.3 refuses a presence row
// with "unknown species: 'None'" (a 400) — the queue must keep such a row, not
// drop it as invalid, and send presence rows only to a server that lists
// 'presence' among its accepted `levels`. No find is ever lost.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const FLC = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m)[0];
const MAP = html.match(/^class MapController \{[\s\S]*?\n\}\n/m)[0];
const CONST = (n) => html.match(new RegExp(`^const ${n}\\s*=.*$`, 'm'))[0];

const URL_A = 'https://api.example.test', URL_B = 'https://backup.example.test';

function page() {
  const store = new Map();
  const ctx = {
    sent: [], timers: [],
    localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)),
                    removeItem: k => store.delete(k) },
    crypto: globalThis.crypto, console: { log() {}, warn() {} }, Math, JSON, Date, Number, Array, Object, Set, Map,
    Uint8Array, Uint32Array, parseFloat, String,
    setTimeout(fn, ms) { ctx.timers.push(ms); return ctx.timers.length; }, clearTimeout() {},
    window: { _app: null, SERVER_URL: URL_A }, APP_VERSION: '3.3.0', fetchWithTimeout() {},
    XMLHttpRequest: function () {
      this.open = (m, u) => { this.method = m; this.url = u; };
      this.setRequestHeader = (k, v) => { (this.headers = this.headers || {})[k] = v; };
      this.send = (b) => { this.body = JSON.parse(b); ctx.sent.push(this); };
    },
  };
  vm.createContext(ctx);
  vm.runInContext(`${FLC}\nthis.FederatedLearningClient = FederatedLearningClient;`, ctx);
  const fc = new ctx.FederatedLearningClient();
  const reply = (status, body) => {
    const x = ctx.sent[ctx.sent.length - 1];
    x.status = status;
    x.responseText = typeof body === 'string' ? body : JSON.stringify(body);
    x.onload();
  };
  const queued = () => Array.from(fc._loadQueue(), p => p.eventId);   // a main-realm array
  return { ctx, fc, reply, queued };
}

const presence = (id) => ({ eventId: id, deviceId: 'd', confidence: 0.9, frequency: 455, level: 'presence', lat: 1, lng: 2 });
const species = (id) => ({ eventId: id, deviceId: 'd', species: 'culex', confidence: 0.9, frequency: 455, level: 'species' });
const ACK = { received: true, detection_id: 1, total_detections: 1, levels: ['species', 'presence'] };

test('a presence row waits until the server lists presence among its levels; species rows go meanwhile', () => {
  const { ctx, fc, reply, queued } = page();
  fc._enqueueDetection(presence('p1'));
  fc._enqueueDetection(species('s1'));
  fc.flushDetectionQueue();                                    // the server's levels are not known yet
  assert.deepEqual(ctx.sent.map(x => x.body.eventId), ['s1']);
  assert.equal(ctx.sent[0].url, `${URL_A}/detection`);
  assert.equal(ctx.sent[0].headers['Content-Type'], 'text/plain');   // a simple request: no preflight
  reply(200, { received: true, detection_id: 7, total_detections: 7 });  // an old server's ack: no levels
  assert.deepEqual(queued(), ['p1']);
  fc.flushDetectionQueue();
  assert.equal(ctx.sent.length, 1, 'nothing sendable: nothing sent');
  // An old server's heartbeat lists no levels: still nothing.
  fc.noteServerLevels(URL_A, { active_now: 1, total_detections: 7 });
  fc.flushDetectionQueue();
  assert.equal(ctx.sent.length, 1);
  // The server rolled forward: its heartbeat lists presence.
  fc.noteServerLevels(URL_A, { total_detections: 7, levels: ['species', 'presence'] });
  fc.flushDetectionQueue();
  assert.deepEqual(ctx.sent.map(x => x.body.eventId), ['s1', 'p1']);
  reply(200, ACK);
  assert.deepEqual(queued(), []);
});

test("a presence row refused as an 'unknown species' is kept, and the server is not sent presence rows again", () => {
  const { ctx, fc, reply, queued } = page();
  fc.noteServerLevels(URL_A, { levels: ['species', 'presence'] });   // a 3.3 server …
  fc._enqueueDetection(presence('p1'));
  fc._enqueueDetection(species('s1'));
  fc.flushDetectionQueue();
  assert.equal(ctx.sent[0].body.eventId, 'p1');
  reply(400, { received: false, reason: "unknown species: 'None'" });   // … rolled back meanwhile
  assert.deepEqual(queued(), ['p1', 's1'], 'kept');
  assert.equal(ctx.timers.length, 1, 'backs off');
  fc.flushDetectionQueue();                                            // the retry: species only
  assert.equal(ctx.sent[1].body.eventId, 's1');
  reply(200, { received: true, detection_id: 2, total_detections: 2 });
  assert.deepEqual(queued(), ['p1']);
  fc.flushDetectionQueue();
  assert.equal(ctx.sent.length, 2);
  // Any other refusal of the server's own is final (a poison row must not block the queue) …
  fc.noteServerLevels(URL_A, { levels: ['species', 'presence'] });
  fc.flushDetectionQueue();
  reply(400, { received: false, reason: 'presence row carries taxon field(s): species' });
  assert.deepEqual(queued(), []);
  // … and a species row refused as an unknown species is dropped, as before.
  fc._enqueueDetection(species('s2'));
  fc.flushDetectionQueue();
  reply(400, { received: false, reason: "unknown species: 'culex_x'" });
  assert.deepEqual(queued(), []);
});

test('levels are per server: after a failover presence rows wait for the new server to answer', () => {
  const { ctx, fc, reply, queued } = page();
  fc.noteServerLevels(URL_A, { levels: ['species', 'presence'] });
  ctx.window.SERVER_URL = URL_B;
  fc._enqueueDetection(presence('p1'));
  fc.flushDetectionQueue();
  assert.equal(ctx.sent.length, 0);
  fc.noteServerLevels(URL_B, { levels: ['species', 'presence'] });
  fc.flushDetectionQueue();
  assert.equal(ctx.sent[0].url, `${URL_B}/detection`);
  // An outage (a platform 404 page, a 5xx) keeps the row.
  reply(404, '<html>Application not found</html>');
  reply(503, { received: false });
  assert.deepEqual(queued(), ['p1']);
});

test('the app notes levels from the heartbeat and stats answers it already reads', () => {
  const init = html.match(/initServer\(\) \{[\s\S]*?\n  \}\n/)[0];
  assert.match(init, /noteServerLevels\(url, data\)/);
  assert.match(init, /applyStats\(data, url\)/);
  assert.match(init, /applyStats\(await resp\.json\(\), url\)/);
});

// ── The presence layer draws a bounded number of squares ──────────────────────
function mapPage() {
  const drawn = [];
  const layer = () => ({ clearLayers() { drawn.length = 0; }, addTo() { return this; } });
  const ctx = {
    drawn, Math, Number, Array, JSON, console, Infinity,
    esc: (s) => String(s),
    L: { layerGroup: layer,
         rectangle: (b, o) => ({ addTo() { drawn.push(b); return this; }, bindPopup() { return this; } }) },
  };
  vm.createContext(ctx);
  vm.runInContext(`${CONST('PRESENCE_COLOR')}\n${CONST('PRESENCE_DRAW_MAX')}\n${MAP}\nthis.MapController = MapController;`, ctx);
  const m = Object.create(ctx.MapController.prototype);
  m.map = {};
  return { ctx, m };
}

test('drawPresence draws at most PRESENCE_DRAW_MAX squares, the busiest, and reports what it left out', () => {
  const { ctx, m } = mapPage();
  const max = vm.runInContext('PRESENCE_DRAW_MAX', ctx);
  assert.equal(max, 2000);
  const cells = [];
  for (let i = 0; i < max + 500; i++) cells.push({ lat: -60 + i * 0.05, lng: 10, total: 1 + (i % 7) });
  cells.push({ lat: 1, lng: 1, total: 999 }, { lat: 'x', lng: 1, total: 5 }, null);
  let seen;
  m.onPresence = (...a) => { seen = a; };
  m.drawPresence(cells, 0.05, 100000, 3);
  assert.equal(ctx.drawn.length, max);
  assert.equal(m.presenceCells[0].total, 999);
  const minDrawn = Math.min(...m.presenceCells.map(c => c.total));
  const left = cells.filter(c => c && Number.isFinite(c.lat) && c.total > minDrawn).length;
  assert.ok(left <= max, 'every square busier than the least busy drawn one is drawn');
  const shown = m.presenceCells.reduce((a, c) => a + c.total, 0);
  assert.deepEqual(seen, [max, shown, 100000 - shown, 3]);
  // A total below what is drawn (an old server) never shows a negative remainder.
  m.drawPresence([{ lat: 1, lng: 1, total: 4 }], 0.05, 2);
  assert.deepEqual(seen, [1, 4, 0, 1]);
});

test('the legend says which detections are not mapped, and never promises them for later', () => {
  const wire = html.match(/this\.mapCtrl\.onPresence {2}= \(squares, n, hidden = 0, k = 1\) => \{[\s\S]*?\n    \};/);
  assert.ok(wire, 'onPresence handler');
  assert.match(wire[0], /more not mapped`/);
  assert.doesNotMatch(wire[0], /not mapped yet/);
  assert.match(wire[0], /a square shows once \$\{k\} phones on \$\{k\} networks have heard mosquitoes there/);
});
