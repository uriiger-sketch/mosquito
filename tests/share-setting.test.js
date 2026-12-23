'use strict';
// Settings → Share detections: the way to say no (and to take a yes back).
// On by default — a detection is shared as the introduction and About → Privacy
// describe. Off, nothing about a detection or this device may leave it: no
// report, nothing kept in the queue for later, no model update, and a heartbeat
// that names neither the device nor the session. Runs the REAL
// FederatedLearningClient and App.settingsFrom from index.html.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const src = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m)[0];
const FIND = { taxonLevel: 'presence', confidence: 0.9, frequency: 455, f0: 455, snr: 12, range: 'near' };

function page(settings) {
  const store = new Map();
  const sent = [];
  const ctx = {
    localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
    crypto: globalThis.crypto, console: { log() {}, warn() {} }, Math, JSON, Date, Number, Array, Map,
    Uint8Array, Uint32Array, parseFloat, setTimeout() {}, clearTimeout() {},
    Intl, navigator: { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148' },
    matchMedia: () => ({ matches: false }),
    window: { _app: { deviceLat: 32.0755, deviceLng: 34.7955, geoState: 'ok', settings, engine: { sampleRate: 48000 } },
              SERVER_URL: 'https://server.test' },
    APP_VERSION: '3.10.0',
    fetchWithTimeout: async (url) => { sent.push(url); return { ok: false, status: 503 }; },
    XMLHttpRequest: function () { this.open = (m, url) => { sent.push(url); }; this.setRequestHeader = () => {}; this.send = () => {}; },
  };
  vm.createContext(ctx);
  vm.runInContext(`${src}\nthis.FederatedLearningClient = FederatedLearningClient;`, ctx);
  return { ctx, sent, fc: new ctx.FederatedLearningClient() };
}

test('sharing is on unless the switch was turned off', () => {
  const settingsFrom = new Function(`${html.match(/^ {2}static settingsFrom\(saved\) \{[\s\S]*?\n {2}\}\n/m)[0].replace('static settingsFrom', 'return function settingsFrom')}`)();
  for (const saved of [undefined, null, {}, { share: true }, { share: 'no' }, { share: 0 }]) {
    assert.equal(settingsFrom(saved).share, true, JSON.stringify(saved));
  }
  assert.equal(settingsFrom({ share: false }).share, false);
  for (const settings of [undefined, {}, { sens: 1 }, { share: true }]) assert.equal(page(settings).fc.sharing(), true);
  assert.equal(page({ share: false }).fc.sharing(), false);
});

test('on: a confident detection is queued for the server, as before', () => {
  const { fc } = page({ sens: 1, share: true });
  assert.equal(fc.reportDetection(FIND), true);
  assert.equal(fc._loadQueue().length, 1);
});

test('off: no report, nothing sent from the queue, no model update', async () => {
  const { fc, sent, ctx } = page({ sens: 1, share: false });
  assert.equal(fc.reportDetection(FIND), false);
  assert.equal(fc._loadQueue().length, 0, 'a report was queued with sharing off');
  // A report queued while sharing was still on must not go out after it is off.
  ctx.window._app.settings.share = true;
  assert.equal(fc.reportDetection(FIND), true);
  ctx.window._app.settings.share = false;
  fc.flushDetectionQueue();
  fc.stepsSinceUpload = 50;
  await fc.aggregateAndUpload();
  assert.deepEqual(sent, [], 'something was sent with sharing off');
  assert.equal(fc.stepsSinceUpload, 50, 'the model update was consumed');
});

test('turning it off deletes what waited to be sent, and the heartbeat names no device', () => {
  const set = html.match(/^ {2}setSetting\(key, value\) \{[\s\S]*?\n {2}\}\n/m)[0];
  assert.match(set, /if \(key === 'share' && !value\) \{ try \{ this\.fedClient\._saveQueue\(\[\]\); \}/);
  const beat = html.match(/const sendHeartbeat = \(\) => \{[\s\S]*?xhr\.send\(body\);/)[0];
  assert.match(beat, /JSON\.stringify\(this\.fedClient\.sharing\(\)\s*\? \{ deviceId: this\.fedClient\.getAnonymousId\(\), sess: this\.sessionStart \|\| 0 \} : \{\}\)/);
  assert.equal((beat.match(/getAnonymousId\(\)/g) || []).length, 1);
});

test('the switch is in Settings, and the app says so where it explains sharing', () => {
  assert.match(html, /<span class="setting-label">Share detections<\/span>\s*<input class="switch" type="checkbox" role="switch" id="set-share" checked>/);
  assert.match(html, /'set-share': 'share'/);
  const onb = html.match(/<dialog class="onb" id="dlg-onboarding"[\s\S]*?<\/dialog>/)[0];
  assert.match(onb, /You can switch sharing off in Settings\./);
  const privacy = html.match(/<details class="acc" id="about-privacy">[\s\S]*?<\/details>/)[0];
  assert.match(privacy, /Settings → Share detections switches all of this off/);
});
