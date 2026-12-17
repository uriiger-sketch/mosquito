'use strict';
/*
 * Proximity guidance and station mode, in the REAL app in headless Chromium
 * with a WAV file as the microphone (docs/INNOVATION.md §4: the phone close to
 * the sleeper is the biggest gain available):
 *  • the placement guide opens at the first listen, before the microphone
 *    starts; it is shown once (its dismissal persists across reloads) and can
 *    be reopened from the Listen screen;
 *  • station mode enters, counts a detection from the fake microphone, logs it
 *    to History, reads no display FFTs, dims, wakes without ending on the
 *    waking tap, and ends with its summary; touch targets, contrast and the
 *    live region are checked on the way;
 *  • without the Wake Lock API it says what to do instead and still works;
 *  • while it runs the page makes no request beyond the existing ones — the
 *    heartbeat, the stats poll and the presence row ("a mosquito was heard
 *    here", with the presence fields only).
 *
 *   npm run test:e2e     (Playwright + Chromium)
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { FIXTURES, writeWav, SR, rng } = require('./make-wav');
const { serve, loadPlaywright, isolateNetwork, pinContext, nightAt, PINNED_ROOM_C } = require('./run-app');

const ROOT = process.env.SITE_ROOT ? path.resolve(process.env.SITE_ROOT) : path.join(__dirname, '..', '..');
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-station-'));
const wavOf = (name) => {
  const wav = path.join(dir, `${name}.wav`);
  if (!fs.existsSync(wav)) writeWav(wav, FIXTURES[name].build(30 * SR, rng(name.length * 7919)));
  return wav;
};
// The app's endpoints, as the page under test lists them (a built site may list
// others). Minified, SERVER_URLS loses its name: there, its CSP connect-src
// lists exactly those servers.
const PAGE = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const SERVER_URLS = ((PAGE.match(/const SERVER_URLS\s*=\s*\[([^\]]*)\]/) || [])[1]
  || (PAGE.match(/connect-src ([^;"]*)/) || [, ''])[1].replace(/'self'/g, '').replace(/\s+/g, ','))
  .split(',').map(s => s.trim().replace(/^['"]|['"]$/g, '')).filter(Boolean);
assert.ok(SERVER_URLS.length, 'the page lists no server');
// Everything a presence row may carry (as tests/e2e/presence.e2e.js).
const PRESENCE_KEYS = new Set(['eventId', 'deviceId', 'confidence', 'frequency', 'ts', 'lat', 'lng',
  'f0', 'range', 'snr', 'appVersion', 'level', 'tempC', 'tempSource',
  // The private statistics context every report carries (not station-specific).
  'country', 'os', 'formFactor', 'browser', 'installed', 'sens', 'sampleRate', 'utcOffset']);

// A fake Screen Wake Lock that grants every request (headless Chromium refuses
// them), so the "screen kept on" path is exercised; or none at all.
// A battery the page can read (navigator.getBattery, as Chromium on Android
// gives it) whose level the test moves, and a clipboard that keeps what the
// page copies.
function fakeBatteryAndClipboard() {
  const bm = window.__bm = { level: 0.8, charging: false, _l: {},
    addEventListener(t, f) { (this._l[t] = this._l[t] || []).push(f); },
    removeEventListener(t, f) { this._l[t] = (this._l[t] || []).filter(x => x !== f); } };
  Object.defineProperty(Navigator.prototype, 'getBattery', { configurable: true, value: () => Promise.resolve(bm) });
  Object.defineProperty(Navigator.prototype, 'clipboard', { configurable: true, get: () => ({
    writeText: (t) => { window.__copied = String(t); return Promise.resolve(); } }) });
}

function fakeWakeLock() {
  const wl = window.__wl = { requests: 0, sentinels: [] };
  Object.defineProperty(Navigator.prototype, 'wakeLock', { configurable: true, get: () => ({
    request: async (type) => {
      wl.requests++;
      const s = { type, released: false, _l: [],
                  addEventListener(ev, f) { if (ev === 'release') this._l.push(f); },
                  release() { if (!this.released) { this.released = true; this._l.forEach(f => f()); } return Promise.resolve(); } };
      wl.sentinels.push(s);
      return s;
    } }) });
}
function noWakeLock() { delete Navigator.prototype.wakeLock; }

async function open(browser, { wav, geo = null, init = [], reducedMotion } = {}) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block', timezoneId: 'UTC',
    permissions: geo ? ['microphone', 'geolocation'] : ['microphone'], geolocation: geo || undefined, reducedMotion });
  await isolateNetwork(ctx);       // never the production API: its requests are recorded, then aborted
  if (geo) await pinContext(ctx, { roomTempC: PINNED_ROOM_C, clockAt: nightAt(geo.longitude) });
  await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
  for (const f of init) await ctx.addInitScript(f);
  const page = await ctx.newPage();
  const errors = [], requests = [];
  page.on('pageerror', e => errors.push(`pageerror: ${e.message}`));
  page.on('console', m => {
    if (m.type() === 'error' && !/Failed to load resource|ERR_FAILED|net::/.test(m.text())) errors.push(`console: ${m.text()}`);
  });
  page.on('request', r => requests.push({ at: Date.now(), method: r.method(), url: r.url(), body: r.postData() }));
  return { ctx, page, errors, requests };
}
const launch = (wav) => loadPlaywright().chromium.launch({ args: [
  '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  `--use-file-for-fake-audio-capture=${wav}`, '--autoplay-policy=no-user-gesture-required',
] });
const goto = async (page, srv) => {
  await page.goto(`http://127.0.0.1:${srv.address().port}/index.html`, { waitUntil: 'load' });
  await page.waitForFunction(() => window._app && window._app.hero);
  await page.waitForTimeout(300);
};
const state = (page) => page.evaluate(() => ({
  place: document.getElementById('dlg-place').open, station: document.getElementById('dlg-station').open,
  running: !!window._app.running, starting: !!window._app._starting,
  seen: localStorage.getItem('mosquitonet_placement_seen'), label: document.getElementById('place-ok-label').textContent }));
const until = async (page, fn, arg, ms, what) => {
  try { await page.waitForFunction(fn, arg, { timeout: ms, polling: 250 }); }
  catch (e) { throw new Error(`timed out after ${ms} ms waiting for ${what}`); }
};
const text = (page, sel) => page.$eval(sel, el => el.textContent.replace(/\s+/g, ' ').trim());
// WCAG contrast of two computed CSS colours (rgb()/rgba(), alpha ignored: all opaque here).
function contrast(a, b) {
  const lum = (c) => { const [r, g, bl] = c.match(/[\d.]+/g).slice(0, 3).map(v => +v / 255)
    .map(v => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)); return 0.2126 * r + 0.7152 * g + 0.0722 * bl; };
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

test('placement guide: at the first listen, once, reopened from the Listen screen; its dismissal persists',
     { timeout: 120000 }, async () => {
  const wav = wavOf('quiet-room');
  const srv = await serve(ROOT);
  const browser = await launch(wav);
  try {
    const { page, errors } = await open(browser, { wav });
    await goto(page, srv);
    assert.deepEqual(await state(page), { place: false, station: false, running: false, starting: false, seen: null, label: 'Got it' },
      'the guide waits for the first listen');
    for (const sel of ['#btn-place', '#btn-station']) {
      const b = await page.$eval(sel, el => [el.offsetWidth, el.offsetHeight]);
      assert.ok(b[0] >= 44 && b[1] >= 44, `${sel} is ${b} px`);
    }

    // First listen: the guide comes first, and its button starts listening.
    await page.click('#btn-listen');
    let s = await state(page);
    assert.ok(s.place && !s.running && !s.starting, `guide before the microphone: ${JSON.stringify(s)}`);
    assert.equal(s.label, 'Start listening');
    for (const sel of ['#place-ok', '#dlg-place [data-close]']) {
      const b = await page.$eval(sel, el => [el.offsetWidth, el.offsetHeight]);
      assert.ok(b[0] >= 44 && b[1] >= 44, `${sel} is ${b} px`);
    }
    assert.equal(await page.$eval('#dlg-place', d => d.getAttribute('aria-labelledby')), 'place-title');
    assert.match(await text(page, '#place-range'), /within about 30 cm\. That is an estimate, not yet measured on real phones: anywhere from about 10 cm to 1 m/);
    assert.equal(await page.$eval('#dlg-place svg.place-fig', el => el.getAttribute('role')), 'img');
    assert.match(await text(page, '#place-fig-t'), /within 30 cm of the sleeper’s head/);
    await page.click('#place-ok');
    await until(page, () => window._app.running, null, 15000, 'listening after "Start listening"');
    s = await state(page);
    assert.ok(!s.place && s.seen === '1', `dismissed and remembered: ${JSON.stringify(s)}`);

    // Second listen: straight to listening.
    await page.click('#btn-listen');                       // stop
    await until(page, () => !window._app.running, null, 5000, 'stopped');
    await page.click('#btn-listen');
    await until(page, () => window._app.running, null, 15000, 'listening again');
    assert.equal((await state(page)).place, false, 'the guide came back');
    await page.click('#btn-listen');
    await until(page, () => !window._app.running, null, 5000, 'stopped');

    // After a reload: still dismissed.
    await goto(page, srv);
    await page.click('#btn-listen');
    await until(page, () => window._app.running || window._app._starting, null, 5000, 'listening after a reload');
    assert.equal((await state(page)).place, false, 'the guide came back after a reload');
    await until(page, () => window._app.running, null, 15000, 'listening after a reload');
    await page.click('#btn-listen');
    await until(page, () => !window._app.running, null, 5000, 'stopped');

    // Reopened from the Listen screen: "Got it" closes it and starts nothing.
    await page.click('#btn-place');
    s = await state(page);
    assert.ok(s.place && s.label === 'Got it' && !s.running, JSON.stringify(s));
    await page.click('#place-ok');
    await page.waitForTimeout(300);
    s = await state(page);
    assert.ok(!s.place && !s.running && !s.starting, `"Got it" only closes: ${JSON.stringify(s)}`);
    assert.deepEqual(errors, [], 'JavaScript errors in the page');

    // A new install that closes the guide with × at its first listen: no
    // listening, but the guide is done with; the next tap starts.
    const fresh = await open(browser, { wav });
    await goto(fresh.page, srv);
    await fresh.page.click('#btn-listen');
    assert.equal((await state(fresh.page)).place, true);
    await fresh.page.click('#dlg-place [data-close]');
    await fresh.page.waitForTimeout(300);
    s = await state(fresh.page);
    assert.ok(!s.place && !s.running && !s.starting && s.seen === '1', `closed with ×: ${JSON.stringify(s)}`);
    await fresh.page.click('#btn-listen');
    await until(fresh.page, () => window._app.running, null, 15000, 'listening after the guide was closed');
    assert.equal((await state(fresh.page)).place, false);
    assert.deepEqual(fresh.errors, [], 'JavaScript errors in the page');
  } finally {
    await browser.close();
    srv.close();
  }
});

test('station mode: enters, counts and logs a detection from the microphone, dims, wakes, ends with a summary; nothing new leaves the phone',
     { timeout: 180000 }, async () => {
  const fx = FIXTURES['mosquito-464'];
  const wav = wavOf('mosquito-464');
  const srv = await serve(ROOT);
  const browser = await launch(wav);
  try {
    const { page, errors, requests } = await open(browser, { wav, geo: { latitude: fx.loc.lat, longitude: fx.loc.lng }, init: [fakeWakeLock, fakeBatteryAndClipboard] });
    await goto(page, srv);

    // Enter: the setup view, then the dark running view (listening starts in the same tap).
    await page.click('#btn-station');
    assert.equal((await state(page)).station, true);
    assert.equal(await text(page, '#st-wl-setup'), 'This browser can keep the screen on while it listens.');
    for (const sel of ['#st-go', '#st-setup [data-close]', '#st-setup .dlg-foot [data-close]', '#st-lure > summary', '.st-toggle']) {
      const b = await page.$eval(sel, el => [el.offsetWidth, el.offsetHeight]);
      assert.ok(b[0] >= 44 && b[1] >= 44, `${sel} is ${b} px`);
    }
    assert.equal(await page.$eval('#st-sum-on', el => el.closest('label').textContent.trim()), 'Show a summary when I end', 'the switch’s name');
    assert.match(await text(page, '#st-lure summary'), /\(untested\)/);
    assert.match(await page.$eval('#st-lure', el => el.textContent), /Untested:.*has not been measured/);
    assert.match(await page.$eval('#st-lure', el => el.textContent), /no flames, candles, dry ice, heaters or hot water/);
    // Everything said in the station's live region (a modal dialog makes the page's own one inert).
    await page.evaluate(() => {
      const el = document.getElementById('st-live'), said = window.__said = [];
      new MutationObserver(() => { if (el.textContent) said.push(el.textContent); }).observe(el, { childList: true, characterData: true, subtree: true });
    });
    const t0 = Date.now();                                    // this machine's clock (requests)
    const pageT0 = await page.evaluate(() => Date.now());     // the page's (pinned) clock
    await page.click('#st-go');
    const startedAt = await page.evaluate(() => window._app.station && window._app.station.start);
    assert.ok(startedAt >= pageT0 && startedAt - pageT0 < 5000, 'the station starts now when nothing was listening');
    assert.deepEqual(await page.evaluate(() => [!document.getElementById('st-run').hidden, document.getElementById('st-setup').hidden,
      document.activeElement && document.activeElement.id, document.getElementById('dlg-station').getAttribute('aria-labelledby')]),
      [true, true, 'st-run', 'st-run-h']);
    assert.equal((await state(page)).seen, '1', 'the station setup covers the placement guide');
    await until(page, () => window._app.running, null, 15000, 'listening');
    await until(page, () => window.__said.some(t => /^Calibrated\. Listening/.test(t)), null, 10000, 'the start announced in the station');
    assert.match((await page.evaluate(() => window.__said)).join(' | '), /Station mode on\.|Calibrating\./);
    await until(page, () => document.getElementById('st-wl').textContent.startsWith('Screen kept on'), null, 5000, 'the wake lock line');
    assert.ok(await page.evaluate(() => window.__wl.requests >= 1 && window._app._wakeLock && !window._app._wakeLock.released));

    // A detection from the fake microphone: counted, announced, in History.
    // The big number is the confident detections; a possible one (below 70 %) is counted beside its label.
    await until(page, () => window._app.station.times.length + window._app.station.possible.length >= 1, null, 60000, 'a detection counted');
    const both = () => page.evaluate(() => { const s = window._app.station; return s ? [s.times.length, s.possible.length] : null; });
    const [d1, p1] = await both(), n1 = d1 + p1;
    assert.match(await text(page, '#st-count-l'), /^detections?( · \d+ possible)?$/);
    // (announced once its confidence reaches 50 %: a weaker one is counted without an announcement)
    await until(page, () => window.__said.some(t => /^(Mosquito detected|Possible mosquito) at /.test(t)), null, 60000, 'the detection announced');
    assert.match((await page.evaluate(() => window.__said)).find(t => /^(Mosquito detected|Possible mosquito) at /.test(t)),
      /^(Mosquito detected|Possible mosquito) at .+\. \d+ detections?(, \d+ possible)? since .+\.$/);
    assert.match(await text(page, '#st-last'), /^Last heard /);
    assert.match(await text(page, '#st-cond'), /^(Quiet room — good|Noisy — a mosquito must be very close|Too loud — detection paused|Measuring…)$/);
    const inHistory = await page.evaluate((t) => window._app.history.events().filter(e => e.t >= t).length, startedAt);
    assert.ok(inHistory >= n1, `History has ${inHistory} since the station started, the count says ${n1}`);
    assert.ok(/^\d+:\d\d(:\d\d)?$/.test(await text(page, '#st-time')), 'time since start');

    // Battery: no display FFT is read in station mode, and the classifier's
    // reads stay at its own rate (≈ 10.8 a second), not the display's.
    const reads = await page.evaluate(async () => {
      const e = window._app.engine, n = { display: 0, raw: 0 };
      const d = e.getFrequencyData, r = e.getRawFrequencyData;
      e.getFrequencyData = function () { n.display++; return d.apply(this, arguments); };
      e.getRawFrequencyData = function () { n.raw++; return r.apply(this, arguments); };
      await new Promise(res => setTimeout(res, 3000));
      e.getFrequencyData = d; e.getRawFrequencyData = r;
      return n;
    });
    assert.equal(reads.display, 0, 'display FFTs read in station mode');
    assert.ok(reads.raw >= 10 && reads.raw <= 3 * 15, `classifier FFT reads in 3 s: ${reads.raw}`);

    // Accessibility: touch targets, focus order, contrast on black (awake and dimmed).
    for (const sel of ['#st-end']) {
      const b = await page.$eval(sel, el => [el.offsetWidth, el.offsetHeight]);
      assert.ok(b[0] >= 44 && b[1] >= 44, `${sel} is ${b}`);
    }
    await page.keyboard.press('Tab');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'st-end', 'Tab reaches End');
    await page.evaluate(() => document.getElementById('st-run').focus());
    const colours = () => page.$$eval('#st-run .st-over, #st-run .st-count, #st-run .st-count-l, #st-run .st-time, #st-run .st-line:not([hidden]), #st-end',
      els => els.filter(el => el.textContent.trim()).map(el => [el.id || el.className, getComputedStyle(el).color]));
    const bg = await page.$eval('#dlg-station', el => getComputedStyle(el).backgroundColor);
    assert.equal(bg, 'rgb(0, 0, 0)');
    for (const [what, c] of await colours()) assert.ok(contrast(c, bg) >= 4.5, `${what} ${c}: ${contrast(c, bg).toFixed(2)}:1`);

    // Dims after 30 s without a touch; the tap that wakes it does not end it.
    await page.evaluate(() => { window._app._lastActivity = Date.now() - 31000; });
    await until(page, () => document.getElementById('dlg-station').classList.contains('dim'), null, 3000, 'dimmed');
    await page.waitForTimeout(1300);                          // past the 1.2 s fade
    for (const [what, c] of await colours()) assert.ok(contrast(c, bg) >= 4.5, `dimmed ${what} ${c}: ${contrast(c, bg).toFixed(2)}:1`);
    await page.click('#st-end');
    assert.deepEqual(await page.evaluate(() => [!!window._app.station, document.getElementById('dlg-station').classList.contains('dim')]),
      [true, false], 'the waking tap ended the station');

    // Network while the station ran: only the existing kinds.
    const tEnd = Date.now();
    await page.waitForTimeout(800);
    const during = requests.filter(r => r.at >= t0 && r.at <= tEnd);
    const kinds = new Set();
    for (const r of during) {
      const u = new URL(r.url);
      const api = SERVER_URLS.includes(u.origin);
      const kind = `${r.method} ${api ? 'api' : u.origin === `http://127.0.0.1:${srv.address().port}` ? 'site' : u.origin}${u.pathname}`;
      kinds.add(kind);
      if (kind === 'POST api/heartbeat') {
        assert.deepEqual(Object.keys(JSON.parse(r.body)).sort(), ['deviceId', 'sess'], 'heartbeat body');
      } else if (kind === 'POST api/detection') {
        const row = JSON.parse(r.body);
        assert.equal(row.level, 'presence', 'a row that is not a presence row');
        for (const k of Object.keys(row)) assert.ok(PRESENCE_KEYS.has(k), `unexpected field ${k} in a row`);
      } else {
        assert.ok(['GET api/federated/stats', 'GET site/assets/climate-normals.json'].includes(kind), `new request in station mode: ${kind}`);
      }
    }
    // The presence row is queued for upload. Here every API request is
    // aborted, so no server has said it takes presence rows ('levels'): the
    // row waits in the queue (FederatedLearningClient._sendable) — kept, not
    // lost — and goes once one does.
    const queued = await page.evaluate(() => JSON.parse(JSON.stringify(window._app.fedClient._loadQueue())));
    assert.ok(queued.length >= 1 || kinds.has('POST api/detection'), `no presence row queued or attempted: ${[...kinds]}`);
    for (const row of queued) {
      assert.equal(row.level, 'presence', 'a queued row that is not a presence row');
      for (const k of Object.keys(row)) assert.ok(PRESENCE_KEYS.has(k), `unexpected field ${k} in a queued row`);
    }
    console.log(`station mode, ${Math.round((tEnd - t0) / 1000)} s: ${during.length} requests, ${[...kinds].sort().join(', ')}`);

    // The battery drops a step while it runs (the browser's levelchange).
    await page.evaluate(() => { window.__bm.level = 0.79; (window.__bm._l.levelchange || []).forEach(f => f()); });

    // End: listening stops, the session is in History, the summary shows.
    const [nD, nP] = await both();
    assert.equal(await page.evaluate(() => +document.getElementById('st-count').textContent) <= nD, true, 'the big number never counts a possible one');
    await page.click('#st-end');
    await until(page, () => !document.getElementById('st-sum').hidden, null, 5000, 'the summary');
    const n = nD;
    assert.equal(await page.evaluate(() => window._app.running), false, 'still listening after End');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'st-sum', 'focus moves to the summary');
    const sum = await text(page, '#st-sum-body');
    assert.match(sum, new RegExp(`^${n} detections? in `), sum);
    if (nP) assert.match(sum, new RegExp(`And ${nP} possible mosquito(es)?: heard at your sensitivity, below 70% confidence`), sum);
    else assert.ok(!/possible mosquito/.test(sum.split('Detections per hour')[0]), sum);
    assert.match(sum, /Detections per hour/);
    if (n) assert.match(sum, /Times/);
    assert.match(sum, /not confirmed/);
    // Field measurements, from the phone only: listening conditions and battery.
    assert.match(sum, /Listening conditions ?(Quiet|Noisy|Too loud, paused|Learning the room) \d+%/, sum);
    assert.match(sum, /Battery ?80% → 79% unplugged over .* \(under an hour: no rate\)\./, sum);
    assert.deepEqual(await page.evaluate(() => Object.values(window.__bm._l).map(a => a.length)), [0, 0],
                     'the battery listeners are removed at End');
    // Copy summary: plain text, counts per hour, no detection times, no place.
    await page.click('#st-copy');
    await until(page, () => typeof window.__copied === 'string', null, 3000, 'the copied summary');
    const copied = await page.evaluate(() => window.__copied);
    assert.match(copied, /^MosquitoNet station summary \(app \d+\.\d+\.\d+, sensitivity 1 of 5\)\n/);
    assert.match(copied, new RegExp(`^Detections: ${n}\\b`, 'm'));
    if (nP) assert.match(copied, new RegExp(`^Possible \\(below 70% confidence, not counted above, never shared\\): ${nP}$`, 'm'));
    assert.match(copied, /^Battery: 80% → 79% unplugged/m);
    assert.ok(!copied.includes(String(fx.loc.lat)) && !copied.includes(String(fx.loc.lng)), 'no place in the copied text');
    const hist = await page.evaluate((t) => ({ ev: window._app.history.events().filter(e => e.t >= t).length,
      last: window._app.history.sessions().slice(-1)[0] }), startedAt);
    assert.equal(hist.ev, n + nP, 'History and the station counts agree');
    assert.ok(hist.last.start >= startedAt && hist.last.start - startedAt < 15000, 'the station session is in History');
    assert.deepEqual([hist.last.detections, hist.last.possible], [n, nP]);
    assert.ok(await page.evaluate(() => window.__wl.sentinels.every(s => s.released)), 'the wake lock was kept after End');
    await page.click('#st-sum [data-close]');
    assert.equal((await state(page)).station, false);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'btn-station', 'focus back where it was');
    assert.deepEqual(errors, [], 'JavaScript errors in the page');
  } finally {
    await browser.close();
    srv.close();
  }
});

test('station mode without the Wake Lock API: says what to do instead, still counts, Escape ends it; reduced motion',
     { timeout: 150000 }, async () => {
  const fx = FIXTURES['mosquito-628'];
  const wav = wavOf('mosquito-628');
  const srv = await serve(ROOT);
  const browser = await launch(wav);
  try {
    const { page, errors } = await open(browser, { wav, geo: { latitude: fx.loc.lat, longitude: fx.loc.lng },
                                                   init: [noWakeLock], reducedMotion: 'reduce' });
    await goto(page, srv);
    assert.equal(await page.evaluate(() => 'wakeLock' in navigator), false);
    await page.click('#btn-station');
    assert.match(await text(page, '#st-wl-setup'), /^This browser can’t keep the screen on\. Set auto-lock to Never while charging/);
    assert.equal(await page.$eval('#st-wl-setup', el => el.dataset.ok), 'false');
    // No summary this time: the choice is remembered.
    await page.click('.st-toggle');                           // the whole row is the switch's label
    assert.equal(await page.$eval('#st-sum-on', el => el.checked), false);
    await page.click('#st-go');
    assert.deepEqual(await page.evaluate(() => JSON.parse(localStorage.getItem('mosquitonet_station_v1'))), { summary: false });
    await until(page, () => window._app.running, null, 15000, 'listening without a wake lock');
    await until(page, () => document.getElementById('st-wl').textContent, null, 5000, 'the wake lock line');
    assert.match(await text(page, '#st-wl'), /can’t keep the screen on/);
    assert.equal(await page.$eval('#st-wl', el => el.dataset.tone), 'warn');
    // Nothing moves: transitions are off under reduced motion.
    const dur = await page.$eval('#st-count', el => parseFloat(getComputedStyle(el).transitionDuration));
    assert.ok(dur < 0.01, `transition ${dur} s under reduced motion`);
    await until(page, () => window._app.station.times.length + window._app.station.possible.length >= 1, null, 60000, 'a detection counted');
    const [n, nPoss] = await page.evaluate(() => [window._app.station.times.length, window._app.station.possible.length]);
    const counts = `${n} detection${n === 1 ? '' : 's'}${nPoss ? ` · ${nPoss} possible` : ''}`;

    await page.keyboard.press('Escape');
    await until(page, () => !document.getElementById('dlg-station').open, null, 5000, 'Escape ends the station');
    assert.equal(await page.evaluate(() => window._app.running), false);
    assert.ok((await text(page, '#toast-text')).startsWith(`Station ended · ${counts} in `), await text(page, '#toast-text'));
    assert.equal(await page.evaluate(() => document.activeElement.id), 'btn-station', 'focus back where it was');
    // Back on the Listen screen: the session is there.
    await until(page, (k) => document.getElementById('ro-session-sub').textContent === `Last session · ${k}`, counts, 5000, 'the session on the Listen screen');
    assert.deepEqual(errors, [], 'JavaScript errors in the page');
  } finally {
    await browser.close();
    srv.close();
  }
});
