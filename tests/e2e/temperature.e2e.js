'use strict';
/*
 * Room temperature in the real app (docs/TEMPERATURE.md), headless Chromium:
 *   • "Auto" turns the location into a climate estimate — looked up at the
 *     point detections share, not at the fix; on a pinned date, exactly the
 *     value js/climate.js gives there — which the classifier gets and every
 *     History entry / export records;
 *   • a manual "Room temperature" (Settings → Advanced) is validated, saved,
 *     survives a reload, and overrides the climate;
 *   • the BUILT site's service worker serves the climatology offline, and the
 *     page loads it under its CSP;
 *   • damaged climate data never stops listening: the default is used.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const { serve, loadPlaywright, isolateNetwork, pinContext, nightAt } = require('./run-app');
const { FIXTURES, writeWav, SR, rng } = require('./make-wav');

const ROOT = path.join(__dirname, '..', '..');
const C = require('../../js/climate.js');
const CLIMATE = C.ClimateNormals.fromJSON(JSON.parse(fs.readFileSync(path.join(ROOT, 'assets', 'climate-normals.json'), 'utf8')));
const SITE = process.env.SITE_ROOT ? path.resolve(process.env.SITE_ROOT) : ROOT;
const BANGKOK = FIXTURES['mosquito-464'].loc;

const until = (page, fn, arg, ms, what) =>
  page.waitForFunction(fn, arg, { timeout: ms }).catch((e) => { throw new Error(`timed out waiting for ${what}: ${e.message}`); });
const temp = (page) => page.evaluate(() => {
  const c = window._app.classifier;
  return c && c._temp ? { ...c._temp } : null;
});

test('Auto uses the local climate; a manual room temperature is saved, survives a reload and overrides it; History records both',
  { timeout: 150000 }, async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-temp-'));
    const wav = path.join(dir, 'mosquito.wav');
    writeWav(wav, FIXTURES['mosquito-464'].build(30 * SR, rng(4242)));
    const srv = await serve(SITE);
    const { chromium } = loadPlaywright();
    const browser = await chromium.launch({ args: [
      '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
      `--use-file-for-fake-audio-capture=${wav}`, '--autoplay-policy=no-user-gesture-required',
    ] });
    const errors = [];
    try {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, permissions: ['microphone', 'geolocation'],
        geolocation: { latitude: BANGKOK.lat, longitude: BANGKOK.lng }, serviceWorkers: 'block' });
      await isolateNetwork(ctx);
      // The climate estimate is for today's date: pin it (6 December, night in Bangkok).
      const day = nightAt(BANGKOK.lng);
      await pinContext(ctx, { clockAt: day });
      await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
      const page = await ctx.newPage();
      page.on('pageerror', e => errors.push(`pageerror: ${e.message}`));
      page.on('console', m => {
        if (m.type() === 'error' && !/Failed to load resource|ERR_FAILED|net::/.test(m.text())) errors.push(`console: ${m.text()}`);
      });
      const url = `http://127.0.0.1:${srv.address().port}/index.html`;
      await page.goto(url, { waitUntil: 'load' });
      await page.waitForFunction(() => window._app);
      assert.equal(await page.evaluate(() => window._app._climate), null, 'climate data must not load at start-up');

      // ── Auto: location → climate (at the shared point) → classifier → History ──
      await page.evaluate(() => window._app.startFromGesture());
      await until(page, () => window._app.classifier && window._app.classifier._temp &&
                              window._app.classifier._temp.source === 'climate', null, 30000, 'the climate temperature');
      const auto = await temp(page);
      const at = await page.evaluate(([la, ln]) => ({ ...window._app.fedClient.sharedPoint(la, ln), today: new Date().toISOString() }),
                                     [BANGKOK.lat, BANGKOK.lng]);
      assert.equal(at.today.slice(0, 10), '2026-12-06', 'the pinned date');
      const want = CLIMATE.roomTemp(at.lat, at.lng, day);        // Bangkok, December: ≈ 28.3 ± 2.6 °C
      assert.ok(Math.abs(auto.tempC - want.tempC) < 1e-9 && Math.abs(auto.tempSD - want.tempSD) < 1e-9,
                `${JSON.stringify(auto)} vs ${JSON.stringify(want)} at the shared point`);
      assert.ok(auto.tempC > 27.5 && auto.tempC < 29.5 && auto.tempSD > 2 && auto.tempSD < 3.5, JSON.stringify(auto));
      // Settings → Room temperature says so (rounded).
      assert.match(await page.evaluate(() => document.querySelector('#set-temp-help').textContent),
                   new RegExp(`^Auto: about ${Math.round(want.tempC)} °C \\(± ${Math.round(want.tempSD)}\\)`));
      await until(page, () => window._app.history.events().some(e => e.tempSource === 'climate'), null, 45000,
                  'a detection recorded with the climate temperature');
      const ev = await page.evaluate(() => window._app.history.events().find(e => e.tempSource === 'climate'));
      assert.ok(Math.abs(ev.tempC - auto.tempC) < 0.06, `${ev.tempC} vs ${auto.tempC}`);
      const csv = await page.evaluate(() => window._app.history.toCSV());
      const [head, ...rows] = csv.trim().split('\r\n');
      assert.match(head, /,temp_c,temp_source$/);
      assert.ok(rows.some(r => r.endsWith(`,${ev.tempC},climate`)), csv);
      const json = JSON.parse(await page.evaluate(() => window._app.history.toJSON()));
      assert.ok(json.events.some(e => e.tempSource === 'climate' && e.tempC === ev.tempC));

      // ── Manual, through the Settings sheet ──
      await page.click('#btn-settings');
      await page.click('#set-advanced > summary');
      await page.click('label[for="temp-manual"]');
      assert.equal(await page.isVisible('#set-temp-c'), true);
      // Choosing "Set" alone changes nothing: an estimate is not a reading.
      assert.equal((await temp(page)).source, 'climate');
      assert.equal(await page.inputValue('#set-temp-c'), '');
      assert.match(await page.textContent('#set-temp-help'), /^Enter the temperature/);
      await page.fill('#set-temp-c', '22.5');
      await page.press('#set-temp-c', 'Tab');
      assert.deepEqual(await temp(page), { tempC: 22.5, tempSD: 1, source: 'manual' });
      assert.match(await page.textContent('#set-temp-help'), /22\.5 °C/);
      await page.fill('#set-temp-c', '55');                      // out of range: refused, the 22.5 stays
      await page.press('#set-temp-c', 'Tab');
      assert.equal(await page.isVisible('#set-temp-error'), true);
      assert.deepEqual(await temp(page), { tempC: 22.5, tempSD: 1, source: 'manual' });
      const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('mosquitonet_settings_v1')));
      assert.deepEqual([saved.tempMode, saved.tempC], ['manual', 22.5]);

      // ── Reload: still manual, and it wins over the climate ──
      await page.reload({ waitUntil: 'load' });
      await page.waitForFunction(() => window._app);
      assert.equal(await page.isChecked('#temp-manual'), true);
      assert.equal(await page.inputValue('#set-temp-c'), '22.5');
      await page.evaluate(() => window._app.startFromGesture());
      await page.evaluate(() => window._app.loadClimate());      // climate data present as well
      await until(page, () => window._app._climate && window._app.classifier, null, 30000, 'climate data and the classifier');
      await page.evaluate(() => window._app.applyTemperature());
      assert.deepEqual(await temp(page), { tempC: 22.5, tempSD: 1, source: 'manual' });
      await until(page, () => window._app.history.events().some(e => e.tempSource === 'manual' && e.tempC === 22.5), null, 45000,
                  'a detection recorded with the manual temperature');

      // ── Back to Auto ──
      await page.click('#btn-settings');
      if (!(await page.evaluate(() => document.getElementById('set-advanced').open))) await page.click('#set-advanced > summary');
      await page.click('label[for="temp-auto"]');
      assert.equal((await temp(page)).source, 'climate');
      assert.equal(await page.isVisible('#set-temp-c'), false);
      assert.deepEqual(errors, [], 'errors in the page');
    } finally {
      await browser.close();
      srv.close();
    }
  });

// ── Offline, on the built site (needs `npm ci` for the minifiers) ─────────────
function minifiersMissing() {
  try { require.resolve('terser', { paths: [ROOT] }); return false; } catch (e) { return 'minifiers missing: npm ci'; }
}
const SKIP = !process.env.CI && minifiersMissing();

test('the built site serves the climatology from its service worker offline, under its CSP', { skip: SKIP, timeout: 120000 }, async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-temp-site-'));
  const site = path.join(tmp, 'site');
  execFileSync('bash', [path.join(ROOT, 'tools', 'build-site.sh'), site], { stdio: 'pipe',
    env: { ...process.env, SITE_RUN: '7', SITE_SHA: '0123456789abcdef0123456789abcdef01234567', SERVER_URLS: 'http://127.0.0.1:9' } });
  assert.ok(fs.existsSync(path.join(site, 'assets', 'climate-normals.json')), 'the data file ships');
  assert.ok(fs.existsSync(path.join(site, 'js', 'climate.js')), 'the code ships');
  const srv = await serve(site);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext();                     // service workers allowed
    await isolateNetwork(ctx);
    await ctx.addInitScript(() => {
      window.__csp = [];
      document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
      try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {}
    });
    const page = await ctx.newPage();
    const origin = `http://127.0.0.1:${srv.address().port}`;
    await page.goto(`${origin}/`, { waitUntil: 'load' });
    await page.evaluate(() => Promise.race([navigator.serviceWorker.ready,
      new Promise((_, reject) => setTimeout(() => reject(new Error('no active service worker after 30 s')), 30000))]));
    await page.reload({ waitUntil: 'load' });
    await page.waitForFunction(() => window._app && navigator.serviceWorker.controller, null, { timeout: 30000 });
    await ctx.setOffline(true);
    // The app's own lazy loader, offline: precached by the service worker.
    await page.evaluate(() => { Object.assign(window._app, { deviceLat: 59.91, deviceLng: 10.75 }); window._app.loadClimate(); });
    await until(page, () => window._app._climate, null, 20000, 'the climatology, offline');
    const r = await page.evaluate(() => ({ jan: window._app._climate.monthly(59.91, 10.75)[0], t: window._app.currentTemperature() }));
    assert.ok(r.jan < 2 && r.jan > -10, `Oslo January ${r.jan}`);
    assert.equal(r.t.source, 'climate');
    assert.deepEqual(await page.evaluate(() => window.__csp), [], 'CSP violations');
  } finally {
    await browser.close();
    srv.close();
  }
});

// ── Damaged climate data (a bad regeneration, a corrupted cache entry) ────────
test('damaged climate data never stops listening: the engine default is used', { timeout: 150000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-temp-bad-'));
  const wav = path.join(dir, 'mosquito.wav');
  writeWav(wav, FIXTURES['mosquito-464'].build(30 * SR, rng(4243)));
  const good = JSON.parse(fs.readFileSync(path.join(ROOT, 'assets', 'climate-normals.json'), 'utf8'));
  const damaged = {
    'no grid origin (refused on load)': (d) => { delete d.mean.lat0; },
    'impossible values (loaded, no estimate)': (d) => { d.zero = 1e9; },
  };
  const srv = await serve(SITE);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({ args: [
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
    `--use-file-for-fake-audio-capture=${wav}`, '--autoplay-policy=no-user-gesture-required',
  ] });
  try {
    for (const [name, damage] of Object.entries(damaged)) {
      const doc = JSON.parse(JSON.stringify(good));
      damage(doc);
      const ctx = await browser.newContext({ permissions: ['microphone', 'geolocation'],
        geolocation: { latitude: BANGKOK.lat, longitude: BANGKOK.lng }, serviceWorkers: 'block' });
      await isolateNetwork(ctx);
      await ctx.route(u => u.pathname.endsWith('/assets/climate-normals.json'),
                      r => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(doc) }));
      await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
      const page = await ctx.newPage();
      const errors = [];
      page.on('pageerror', e => errors.push(`pageerror: ${e.message}`));
      page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|ERR_FAILED|net::/.test(m.text())) errors.push(m.text()); });
      await page.goto(`http://127.0.0.1:${srv.address().port}/index.html`, { waitUntil: 'load' });
      await page.waitForFunction(() => window._app);
      await page.evaluate(() => window._app.startFromGesture());
      // The data has been read (and kept, or refused) …
      await until(page, () => window._app._climate || window._app._climateFailAt, null, 30000, `${name}: the climate data`);
      // … and listening goes on, restarts, and uses the default temperature.
      await page.evaluate(() => window._app.stopListening());
      await page.evaluate(() => window._app.startListening());
      await until(page, () => window._app.running && window._app.classifier, null, 15000, `${name}: listening again`);
      const st = await page.evaluate(() => ({ running: window._app.running, mic: window._app._micError,
        temp: window._app.classifier._temp, t: window._app.currentTemperature() }));
      assert.deepEqual(st, { running: true, mic: null, temp: null, t: null }, name);
      await until(page, () => window._app.history.events().some(e => e.tempSource === 'default'), null, 45000,
                  `${name}: a detection at the default temperature`);
      assert.deepEqual(errors, [], `${name}: errors in the page`);
      await ctx.close();
    }
  } finally {
    await browser.close();
    srv.close();
  }
});
