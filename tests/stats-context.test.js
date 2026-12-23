'use strict';
// The private statistics context of a shared detection
// (FederatedLearningClient.statsContext): the country of the phone's time zone,
// a coarse device class, the sensitivity, the sample rate and the UTC offset —
// each from a small closed set the server accepts (federated_server.py:
// OPTIONAL_FIELDS), never published (tests/server/test_stats_context.py). And
// the one new kind of row it allows: a presence row with location off and no
// fix at all, which carries the country instead of a point.
// Runs the REAL FederatedLearningClient from index.html in a vm.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const src = html.match(/^class FederatedLearningClient \{[\s\S]*?\n\}\n/m)[0];
const server = fs.readFileSync(path.join(ROOT, 'federated_server.py'), 'utf8');

const UA = {
  pixel:   'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36',
  galaxyT: 'Mozilla/5.0 (Linux; Android 13; SM-X710) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
  samsung: 'Mozilla/5.0 (Linux; Android 14; SM-S918B) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/26.0 Chrome/122.0.0.0 Mobile Safari/537.36',
  iphone:  'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1',
  iphoneC: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1',
  ipadOS:  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15',
  win:     'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0',
  mac:     'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:133.0) Gecko/20100101 Firefox/133.0',
  linux:   'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 OPR/115.0.0.0',
  cros:    'Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
};

function page({ tz = 'Asia/Jerusalem', nav = { userAgent: UA.pixel, platform: 'Linux armv8l', maxTouchPoints: 5 },
                standalone = true, app = {}, offsetMin = -120 } = {}) {
  const store = new Map();
  class FakeDate extends Date { getTimezoneOffset() { return offsetMin; } }
  const ctx = {
    localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
    crypto: globalThis.crypto, console: { log() {}, warn() {} }, Math, JSON, Date: FakeDate, Number, Array, Map,
    Uint8Array, Uint32Array, parseFloat, setTimeout() {}, clearTimeout() {},
    Intl: { DateTimeFormat: () => ({ resolvedOptions: () => ({ timeZone: tz }) }) },
    navigator: nav, matchMedia: q => ({ matches: q === '(display-mode: standalone)' && standalone }),
    window: { _app: { deviceLat: 32.0755, deviceLng: 34.7955, geoState: 'ok', settings: { sens: 1 },
                      engine: { sampleRate: 48000 }, ...app }, SERVER_URL: '' },
    APP_VERSION: '3.8.0', fetchWithTimeout() {}, XMLHttpRequest: function () { this.open = () => {}; this.setRequestHeader = () => {}; this.send = () => {}; },
  };
  vm.createContext(ctx);
  vm.runInContext(`${src}\nthis.FederatedLearningClient = FederatedLearningClient;`, ctx);
  return ctx;
}
const plain = (o) => JSON.parse(JSON.stringify(o));
const FIND = { taxonLevel: 'presence', confidence: 0.9, frequency: 455, f0: 455, snr: 12, range: 'near' };

test('time zone → country, links included; nothing for UTC or nonsense', () => {
  const F = page().FederatedLearningClient;
  const cases = { 'Asia/Jerusalem': 'IL', 'Asia/Tel_Aviv': 'IL', 'Asia/Calcutta': 'IN', 'Asia/Kolkata': 'IN',
                  'America/Argentina/Buenos_Aires': 'AR', 'America/Buenos_Aires': 'AR', 'Europe/Kiev': 'UA',
                  'Europe/Kyiv': 'UA', 'Africa/Nairobi': 'KE', 'Africa/Lagos': 'NG', 'America/Sao_Paulo': 'BR',
                  'Asia/Ho_Chi_Minh': 'VN', 'Asia/Saigon': 'VN', 'Australia/Sydney': 'AU', 'Pacific/Auckland': 'NZ',
                  'Europe/Oslo': 'NO', 'America/Indiana/Indianapolis': 'US', 'Asia/Kathmandu': 'NP' };
  for (const [tz, cc] of Object.entries(cases)) assert.equal(F.tzCountry(tz), cc, tz);
  for (const tz of ['UTC', 'Etc/UTC', 'Etc/GMT+3', 'GMT', 'Nowhere/Land', '', '/', null, 42]) assert.equal(F.tzCountry(tz), undefined, String(tz));
  assert.equal(page({ tz: 'Africa/Dar_es_Salaam' }).FederatedLearningClient.tzCountry(), 'TZ');
  const broken = page();
  broken.Intl = { DateTimeFormat() { throw new Error('no Intl'); } };
  assert.equal(broken.FederatedLearningClient.tzCountry(), undefined);
});

test('every code in the table is one the server accepts', () => {
  const F = page().FederatedLearningClient;
  const codes = new Set(F.TZ_COUNTRY.split('|').flatMap(g => g.split(':')[1].split(' ').filter((_, i) => i % 2)));
  assert.ok(codes.size > 230);
  for (const c of codes) assert.match(c, /^[A-Z]{2}$/);
});

test('the device class is coarse families only', () => {
  const F = page().FederatedLearningClient;
  const dc = (ua, extra = {}, standalone) => plain(F.deviceClass({ userAgent: ua, ...extra }, standalone));
  assert.deepEqual(dc(UA.pixel, {}, true), { os: 'android', formFactor: 'phone', browser: 'chrome', installed: true });
  assert.deepEqual(dc(UA.galaxyT), { os: 'android', formFactor: 'tablet', browser: 'chrome' });
  assert.deepEqual(dc(UA.samsung), { os: 'android', formFactor: 'phone', browser: 'samsung' });
  assert.deepEqual(dc(UA.iphone, {}, false), { os: 'ios', formFactor: 'phone', browser: 'safari', installed: false });
  assert.deepEqual(dc(UA.iphoneC), { os: 'ios', formFactor: 'phone', browser: 'chrome' });
  assert.deepEqual(dc(UA.ipadOS, { platform: 'MacIntel', maxTouchPoints: 5 }), { os: 'ios', formFactor: 'tablet', browser: 'safari' });
  assert.deepEqual(dc(UA.ipadOS, { platform: 'MacIntel', maxTouchPoints: 0 }), { os: 'macos', formFactor: 'desktop', browser: 'safari' });
  assert.deepEqual(dc(UA.win), { os: 'windows', formFactor: 'desktop', browser: 'edge' });
  assert.deepEqual(dc(UA.mac), { os: 'macos', formFactor: 'desktop', browser: 'firefox' });
  assert.deepEqual(dc(UA.linux), { os: 'linux', formFactor: 'desktop', browser: 'opera' });
  assert.deepEqual(dc(UA.cros), { os: 'chromeos', formFactor: 'desktop', browser: 'chrome' });
  assert.deepEqual(dc(UA.pixel, { userAgentData: { mobile: false } }), { os: 'android', formFactor: 'tablet', browser: 'chrome' });
  assert.deepEqual(dc(''), {});
  assert.deepEqual(plain(F.deviceClass(null)), {});
});

test('a report carries the context, each value inside the server\'s closed sets', () => {
  const P = page();
  const fc = new P.FederatedLearningClient();
  assert.equal(fc.reportDetection(FIND), true);
  const p = plain(fc._loadQueue().pop());
  assert.deepEqual({ country: p.country, os: p.os, formFactor: p.formFactor, browser: p.browser, installed: p.installed,
                     sens: p.sens, sampleRate: p.sampleRate, utcOffset: p.utcOffset },
                   { country: undefined, os: 'android', formFactor: 'phone', browser: 'chrome', installed: true,
                     sens: 1, sampleRate: 48000, utcOffset: 120 });
  assert.ok(Number.isFinite(p.lat), 'located as before');
  assert.ok(!('country' in p), 'a located report sends no time-zone country: the server looks it up at the point');
  // The same vocabularies on both sides.
  const py = (name) => server.match(new RegExp(`^${name}\\s*=\\s*\\(([^)]*)\\)`, 'm'))[1].match(/'([a-z]+)'/g).map(s => s.slice(1, -1));
  const dcs = Object.values(UA).map(ua => plain(P.FederatedLearningClient.deviceClass({ userAgent: ua })));
  for (const d of dcs) {
    assert.ok(py('OS_NAMES').includes(d.os), d.os);
    assert.ok(py('FORM_FACTORS').includes(d.formFactor), d.formFactor);
    assert.ok(py('BROWSERS').includes(d.browser), d.browser);
  }
  const rates = server.match(/^SAMPLE_RATES\s*=\s*\(([^)]*)\)/m)[1].split(',').map(Number);
  assert.deepEqual([...P.FederatedLearningClient.SAMPLE_RATES], rates);
});

test('an unknown or odd value is left out, never sent', () => {
  const P = page({ tz: 'UTC', nav: null, app: { settings: { sens: 7 }, engine: { sampleRate: 44123 } }, offsetMin: 7 });
  const fc = new P.FederatedLearningClient();
  assert.equal(fc.reportDetection(FIND), true);
  const p = plain(fc._loadQueue().pop());
  for (const k of ['country', 'os', 'formFactor', 'browser', 'sens', 'sampleRate', 'utcOffset']) assert.ok(!(k in p), k);
  // Nepal (+5:45) is a real offset.
  const n = page({ tz: 'Asia/Kathmandu', offsetMin: -345 });
  const fn = new n.FederatedLearningClient();
  fn.reportDetection(FIND);
  assert.equal(plain(fn._loadQueue().pop()).utcOffset, 345);
});

test('location off and no fix: a presence row goes with its country and no point', () => {
  for (const geoState of ['denied', 'unavailable']) {
    const P = page({ app: { deviceLat: null, deviceLng: null, geoState } });
    const fc = new P.FederatedLearningClient();
    assert.ok(fc.publicRow(FIND), geoState);
    assert.equal(fc.reportDetection(FIND), true, geoState);
    const p = plain(fc._loadQueue().pop());
    assert.deepEqual([p.level, p.lat, p.lng, p.country], ['presence', null, null, 'IL']);
    assert.equal(P.localStorage.getItem('mosquitonet_loc_offset'), null, 'no secret offset was drawn');
  }
});

test('no country-only row while a fix is sought, with a fix, or without a time-zone country', () => {
  const cases = [
    [{ deviceLat: null, deviceLng: null, geoState: 'searching' }, 'Asia/Jerusalem'],   // waits for the fix
    [{ deviceLat: null, deviceLng: null, geoState: 'asking' }, 'Asia/Jerusalem'],
    [{ deviceLat: null, deviceLng: null, geoState: undefined }, 'Asia/Jerusalem'],
    [{ deviceLat: null, deviceLng: null, geoState: 'denied' }, 'UTC'],                // says nothing
  ];
  for (const [app, tz] of cases) {
    const fc = new (page({ app, tz }).FederatedLearningClient)();
    assert.equal(fc.publicRow(FIND), null, JSON.stringify([app, tz]));
    assert.equal(fc.reportDetection(FIND), false);
  }
  // A fix, but no secret offset can be kept (storage blocked): the native list
  // came from the precise fix, so nothing goes, as before.
  const P = page({ app: { geoState: 'denied' } });
  P.localStorage.getItem = P.localStorage.setItem = () => { throw new Error('blocked'); };
  const fc = new P.FederatedLearningClient();
  assert.equal(fc.reportDetection(FIND), false);
});
