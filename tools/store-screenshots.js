#!/usr/bin/env node
'use strict';
/*
 * App Store screenshots, taken from the real app:
 *
 *   node tools/store-screenshots.js [out-dir]        (default appstore/screenshots/en-US)
 *
 * The app runs in headless Chromium at the two sizes App Store Connect asks
 * for — iPhone 6.9" (1320 × 2868) and iPad 13" (2064 × 2752) — with a
 * synthetic mosquito as the microphone (the end-to-end tests' fixture), the
 * inside a stand-in for the native shell (the bridge the end-to-end test
 * simulates), so every screen reads as it does in the store build. Nothing is
 * drawn on top: each picture is the app in use, as App Review requires.
 * The only outside hosts it may reach are the OpenStreetMap tile servers, for
 * the map's background. The API is never contacted — no test detection can
 * reach the live map; the heartbeat is answered here with this one device
 * listening and nothing else, so the status shows “online” without a made-up
 * community.
 * Needs Playwright with Chromium.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { serve, loadPlaywright, pinContext, nightAt, PINNED_ROOM_C } = require('../tests/e2e/run-app');
const { FIXTURES, writeWav, SR, rng } = require('../tests/e2e/make-wav');

const ROOT = path.join(__dirname, '..');
const OUT = path.resolve(process.argv[2] || path.join(ROOT, 'appstore', 'screenshots', 'en-US'));
const DEVICES = [
  { name: 'iphone-6.9', viewport: { width: 440, height: 956 }, scale: 3 },      // 1320 × 2868
  { name: 'ipad-13',    viewport: { width: 1032, height: 1376 }, scale: 2 },    // 2064 × 2752
];
const BANGKOK = { latitude: 13.7563, longitude: 100.5018 };
const TILES = /^([a-c]\.)?tile\.openstreetmap\.org$/;
const LOCAL = new Set(['127.0.0.1', 'localhost', '[::1]']);
const ALONE = JSON.stringify({ active_now: 1, unique_devices: 1, total_sessions: 1, total_detections: 0, total_rounds: 0,
                               levels: ['species', 'presence'] });

// The native shell, as far as the page can tell (tests/e2e/native-shell.e2e.js).
function fakeShell(at) {
  const fix = () => ({ timestamp: Date.now(), coords: { latitude: at.latitude, longitude: at.longitude, accuracy: 20 } });
  window.Capacitor = {
    isNativePlatform: () => true,
    getPlatform: () => 'ios',
    nativePromise: (plugin, method, options) => new Promise((resolve) => {
      setTimeout(() => resolve(plugin === 'Geolocation' && method === 'getCurrentPosition' ? fix() : { on: !!(options && options.on) }), 30);
    }),
    nativeCallback: (plugin, method, options, cb) => { setTimeout(() => cb(fix()), 30); return 'watch-1'; },
  };
  try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {}
}

async function shoot(browser, port, dev) {
  const ctx = await browser.newContext({
    viewport: dev.viewport, deviceScaleFactor: dev.scale, isMobile: true, hasTouch: true,
    permissions: ['microphone'], serviceWorkers: 'block',
    colorScheme: 'dark', locale: 'en-US', timezoneId: 'Asia/Bangkok',
  });
  let tiles = 0;
  await ctx.route((url) => !LOCAL.has(url.hostname), (r) => {
    const url = new URL(r.request().url());
    if (TILES.test(url.hostname)) { tiles++; return r.continue(); }
    if (url.pathname === '/heartbeat' || url.pathname === '/federated/stats') {
      return r.fulfill({ status: 200, contentType: 'application/json', headers: { 'Access-Control-Allow-Origin': '*' }, body: ALONE });
    }
    return r.abort();
  });
  await pinContext(ctx, { roomTempC: PINNED_ROOM_C, clockAt: nightAt(BANGKOK.longitude) });
  await ctx.addInitScript(fakeShell, BANGKOK);
  const page = await ctx.newPage();
  const n = { i: 0 };
  const snap = async (label) => {
    await page.waitForTimeout(600);
    const file = path.join(OUT, `${dev.name}-${++n.i}-${label}.png`);
    await page.screenshot({ path: file, type: 'png' });
    console.log(path.relative(ROOT, file));
  };
  const closeDialogs = () => page.evaluate(() => document.querySelectorAll('dialog[open]').forEach((d) => d.close()));
  try {
    await page.goto(`http://127.0.0.1:${port}/index.html`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app, null, { timeout: 15000 });
    await page.waitForTimeout(800);
    await page.evaluate(() => window._app.startFromGesture());
    await page.waitForTimeout(1500);
    await closeDialogs();                                         // the placement guide of a first listen
    // Listening, a mosquito heard.
    await page.waitForFunction(() => {
      const c = window._app.classifier;
      return c && c.getState().detections.some((d) => d.confidence >= 0.7);
    }, null, { timeout: 40000 });
    await page.waitForTimeout(2500);
    await snap('listen');
    // 2 · What it heard: the wingbeat on the spectrogram, the species it is consistent with.
    if (dev.viewport.width < 700) {                               // a phone: below the fold
      await page.evaluate(() => document.querySelector('#spec-title').closest('.card').scrollIntoView({ block: 'start' }));
      await snap('spectrogram');
      await page.evaluate(() => document.querySelector('#panel-listen').scrollTo?.(0, 0));
    }
    // The map: vectors where their disease is transmitted.
    await page.click('#tab-map');
    await page.waitForTimeout(1500);
    await page.evaluate(() => { const m = window._app.mapCtrl.map; m.setView([12, 104], 5, { animate: false }); });
    await page.waitForLoadState('networkidle').catch(() => {});
    await page.waitForTimeout(2500);
    await snap('map');
    // History.
    await page.click('#tab-history');
    await snap('history');
    // Station mode, set up for a night.
    await page.click('#tab-listen');
    await page.evaluate(() => window._app.openStation());
    await snap('station');
    await closeDialogs();
    // Privacy, in the app's own words.
    await page.click('#tab-about');
    await page.evaluate(() => {
      const d = document.querySelector('#about-privacy');
      d.open = true;
      d.scrollIntoView({ block: 'start' });
    });
    await snap('privacy');
    return tiles;
  } finally {
    await ctx.close();
  }
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-shots-'));
  const wav = path.join(tmp, 'mosquito.wav');
  writeWav(wav, FIXTURES['mosquito-464'].build(30 * SR, rng(7919)));
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({ args: [
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
    `--use-file-for-fake-audio-capture=${wav}`, '--autoplay-policy=no-user-gesture-required',
  ] });
  try {
    for (const dev of DEVICES) {
      const tiles = await shoot(browser, srv.address().port, dev);
      if (!tiles) console.warn(`${dev.name}: no map tiles were loaded — the map picture has no background (is tile.openstreetmap.org reachable?)`);
    }
  } finally {
    await browser.close();
    srv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
