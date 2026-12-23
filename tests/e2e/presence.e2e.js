'use strict';
/*
 * End to end, a presence row: the REAL app in headless Chromium hears a
 * mosquito (a WAV file as the microphone, a location granted), and because
 * this build names no species (docs/CATALOGUE.md) the confident detection is
 * queued as a PRESENCE row — "a mosquito was heard here", no taxon at all
 * (docs/CATALOGUE.md §6). The REAL backend (federated_server.py) stores it;
 * it is then served by /log with level 'presence' and none of the taxon
 * fields, and drawn by the map's "mosquitoes heard" layer at the same public
 * point, with a popup that names no mosquito.
 *
 *   npm run test:e2e     (Playwright + Chromium, and the server's Python deps)
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { FIXTURES, writeWav, SR, rng } = require('./make-wav');
const { serve, loadPlaywright, isolateNetwork, pinContext, nightAt, PINNED_ROOM_C } = require('./run-app');
const { SKIP, freePort, getJSON, until, startServer, stopServer, writeSite } = require('./backend');

// Never in a presence row, on the wire or served: anything that names or
// describes a taxon.
const TAXON = ['species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior'];
// Everything a presence row may carry (index.html reportDetection).
const PRESENCE_KEYS = new Set(['eventId', 'deviceId', 'confidence', 'frequency', 'ts', 'lat', 'lng',
  'f0', 'range', 'snr', 'appVersion', 'level', 'tempC', 'tempSource',
  // The private statistics context (FederatedLearningClient.statsContext): never published.
  'country', 'os', 'formFactor', 'browser', 'installed', 'sens', 'sampleRate', 'utcOffset']);

test('a heard mosquito is queued as a presence row, stored, served by /log and drawn on the map without any taxon',
     { skip: SKIP, timeout: 180000 }, async () => {
  const fx = FIXTURES['mosquito-464'];
  const wav = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'mn-e2e-')), 'mosquito-464.wav');
  writeWav(wav, fx.build(30 * SR, rng('mosquito-464'.length * 7919)));

  const log = [];
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-data-'));
  const apiPort = await freePort();
  const live = `http://127.0.0.1:${apiPort}`;
  // One phone here: its square is public at once (in production a square needs
  // PRESENCE_MIN_INSTALLS phones; tests/server/test_public_privacy.py).
  const api = await startServer(apiPort, dataDir, log, { PRESENCE_MIN_INSTALLS: '1' });
  const siteRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-site-'));
  writeSite(siteRoot, [live]);
  const srv = await serve(siteRoot);
  const site = `http://127.0.0.1:${srv.address().port}`;

  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({ args: [
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
    `--use-file-for-fake-audio-capture=${wav}`, '--autoplay-policy=no-user-gesture-required',
  ] });
  const pageLog = [];
  try {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, serviceWorkers: 'block',
      permissions: ['microphone', 'geolocation'], geolocation: { latitude: fx.loc.lat, longitude: fx.loc.lng },
      timezoneId: 'UTC' });
    await isolateNetwork(ctx);      // only the two local servers
    // As tests/e2e/detection.e2e.js: the room temperature and the clock pinned,
    // so the detection does not depend on when the test runs.
    await pinContext(ctx, { roomTempC: PINNED_ROOM_C, clockAt: nightAt(fx.loc.lng) });
    await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(`pageerror: ${e.message}`));
    page.on('console', m => pageLog.push(m.text()));
    const sent = [];                // every /detection body the app sent
    page.on('request', r => {
      if (r.method() === 'POST' && r.url() === `${live}/detection`) sent.push(JSON.parse(r.postData()));
    });

    await page.goto(`${site}/index.html`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app, null, { timeout: 15000 });
    await page.waitForTimeout(800);
    await page.evaluate(() => (window._app.startFromGesture || window._app.startListening).call(window._app));

    // 1. Heard, queued as a presence row, and stored by the real server.
    const stored = await until(() => getJSON(`${live}/log?level=presence`)
      .then(r => r.detections.length && r.detections), 60000, 'a presence row stored');
    await until(() => page.evaluate(() => window._app.fedClient._loadQueue().length === 0), 10000, 'acked row dequeued');
    await page.evaluate(() => window._app.stopListening && window._app.stopListening());

    assert.ok(sent.length >= 1, 'the app sent no /detection');
    for (const body of sent) {
      assert.equal(body.level, 'presence', `sent at level ${body.level}`);
      for (const k of TAXON) assert.ok(!(k in body), `the sent row carries ${k}`);
      for (const k of Object.keys(body)) assert.ok(PRESENCE_KEYS.has(k), `unexpected field ${k}`);
      assert.ok(body.confidence >= 0.7, `sent below the upload gate: ${body.confidence}`);
      // The statistics context, from the real page: a device class, the level and the audio rate.
      assert.ok(body.os && body.formFactor && body.browser, `device class ${body.os}/${body.formFactor}/${body.browser}`);
      assert.ok(Number.isInteger(body.sens) && Number.isInteger(body.sampleRate) && Number.isInteger(body.utcOffset),
                `sens ${body.sens}, sampleRate ${body.sampleRate}, utcOffset ${body.utcOffset}`);
      assert.ok(Math.abs(body.f0 - fx.f0) <= 10, `sent f0 ${body.f0} vs ${fx.f0} Hz`);
      // The shared point (a grid cell, offset), to 4 decimals: near the fix, never the fix.
      assert.ok(Number.isFinite(body.lat) && Number.isFinite(body.lng), 'no shared location');
      assert.ok(Math.abs(body.lat - fx.loc.lat) < 0.05 && Math.abs(body.lng - fx.loc.lng) < 0.05, 'location far from the fix');
      assert.ok(body.lat !== fx.loc.lat || body.lng !== fx.loc.lng, 'the precise fix was sent');
      // No per-report jitter: every row of this install carries the same point.
      assert.deepEqual([body.lat, body.lng], [sent[0].lat, sent[0].lng], 'rows from one shared point differ');
    }

    // 2. /log serves it with level 'presence' and none of the taxon fields
    //    (nor the private room temperature).
    const row = stored[0];
    assert.equal(row.level, 'presence');
    for (const k of [...TAXON, 'tempC', 'tempSource', 'eid']) assert.ok(!(k in row), `/log row carries ${k}`);
    assert.ok(Math.abs(row.f0 - fx.f0) <= 10, `stored f0 ${row.f0}`);
    // Public: the time to the UTC hour, the app version as major.minor.
    assert.match(row.ts, /^\d{4}-\d\d-\d\dT\d\d:00:00Z$/, `public time ${row.ts}`);
    assert.ok(!('conf_updated' in row));
    if (row.appVersion !== undefined) assert.match(row.appVersion, /^\d+\.\d+$/, `public version ${row.appVersion}`);
    const all = await getJSON(`${live}/log`);
    assert.ok(all.detections.every(r => r.level === 'presence'), 'a species row from a build that names none');
    const hs = await getJSON(`${live}/hotspots`);
    assert.deepEqual([hs.hotspots.length, hs.approaching.length], [0, 0], 'a species cell from a presence row');
    assert.ok(hs.presence_total >= 1 && hs.presence.length >= 1);

    // 3. The map's "mosquitoes heard" layer draws it at the row's public point.
    await page.click('#tab-map');                 // as a user opens the map
    const cells = await until(() => page.evaluate(() => {
      const m = window._app.mapCtrl;
      return m && m.presenceCells && m.presenceCells.length && JSON.parse(JSON.stringify(m.presenceCells));
    }), 20000, 'the presence layer');
    assert.ok(cells.some(c => Math.abs(c.lat - row.lat) < 1e-9 && Math.abs(c.lng - row.lng) < 1e-9),
      `no square at the /log point ${row.lat}, ${row.lng}: ${JSON.stringify(cells)}`);
    assert.equal(cells.reduce((a, c) => a + c.total, 0), all.detections.length);
    const drawn = await page.evaluate(() => document.querySelectorAll('#map path.presence-cell').length);
    assert.equal(drawn, cells.length, 'squares in the DOM');
    const popup = await page.evaluate(() => {
      const layer = window._app.mapCtrl.presenceLayer.getLayers()[0];
      layer.openPopup();
      const el = document.querySelector('.leaflet-popup-content');
      return { text: el.textContent, html: el.innerHTML,
               names: SPECIES_DB.flatMap(s => [s.name, s.disease.split('/')[0].trim()]), stroke: layer.options.color,
               colours: SPECIES_DB.map(s => s.color) };
    });
    assert.match(popup.text, /Mosquitoes heard/);
    assert.match(popup.text, /no species is claimed/);
    for (const n of popup.names) assert.ok(!popup.text.includes(n), `the popup names ${n}`);
    assert.ok(!popup.colours.includes(popup.stroke), 'a species colour on the presence layer');
    assert.doesNotMatch(popup.html, /<(?!\/?(b|br|small)>)/, 'unexpected markup in the popup');
    const legend = await page.evaluate(() => document.querySelector('#lg-presence').textContent);
    assert.match(legend, /in \d+ squares?/, `legend: ${legend}`);
    assert.deepEqual(errors, [], 'JavaScript errors in the page');
  } catch (e) {
    console.log(`# server log:\n${log.join('').split('\n').filter(l => !l.includes('GET /health')).slice(-30).join('\n')}`);
    console.log(`# page console:\n${pageLog.slice(-30).join('\n')}`);
    throw e;
  } finally {
    await browser.close();
    srv.close();
    await stopServer(api);
  }
});
