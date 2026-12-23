'use strict';
/*
 * The App Store build, as far as it can be run without a phone: the real page
 * in headless Chromium with the native shell's bridge (window.Capacitor)
 * simulated the way Capacitor's native-bridge.js behaves. What must hold there:
 * the page asks the SHELL for the position — once, never the WebView, whose own
 * prompt would be a second one in the name of "localhost" — keeps the screen on
 * through the shell, counts as an installed app, registers no service worker,
 * and shows neither install steps, other platforms' instructions nor the
 * operator console. The native half (Swift, the plugin, the permission
 * prompts) is compiled by CI on macOS and still needs a run on a device.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const { serve, loadPlaywright, isolateNetwork } = require('./run-app');

const ROOT = process.env.SITE_ROOT ? path.resolve(process.env.SITE_ROOT) : path.join(__dirname, '..', '..');

function fakeShell() {
  const log = window.__shell = { calls: [], webGeo: 0, idleTimerDisabled: false };
  const fix = () => ({ timestamp: Date.now(), coords: { latitude: 32.08, longitude: 34.78, accuracy: 25 } });
  const run = (plugin, method, options) => {
    log.calls.push(`${plugin}.${method}`);
    if (plugin === 'KeepAwake' && method === 'set') { log.idleTimerDisabled = !!options.on; return { on: !!options.on }; }
    if (plugin === 'Geolocation' && method === 'getCurrentPosition') return fix();
    if (plugin === 'Geolocation' && method === 'clearWatch') return {};
    throw Object.assign(new Error(`no such method ${plugin}.${method}`), { code: 'UNIMPLEMENTED' });
  };
  window.Capacitor = {
    isNativePlatform: () => true,
    getPlatform: () => 'ios',
    nativePromise: (plugin, method, options) => new Promise((resolve, reject) => {
      setTimeout(() => { try { resolve(run(plugin, method, options)); } catch (e) { reject(e); } }, 50);
    }),
    nativeCallback: (plugin, method, options, cb) => {
      log.calls.push(`${plugin}.${method}`);
      setTimeout(() => cb(fix()), 50);
      return 'watch-1';
    },
  };
  // The WebView's own geolocation: asking it is the bug this test exists for.
  const web = { getCurrentPosition() { log.webGeo++; }, watchPosition() { log.webGeo++; return 1; }, clearWatch() {} };
  Object.defineProperty(Navigator.prototype, 'geolocation', { get: () => web, configurable: true });
  try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {}
}

test('inside the native shell: location and screen-on through the shell, store-only screens', { timeout: 60000 }, async () => {
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ viewport: { width: 430, height: 932 } });
    await isolateNetwork(ctx);
    await ctx.addInitScript(fakeShell);
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(`http://127.0.0.1:${srv.address().port}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app);

    // Location: one request, then the watch — both through the plugin.
    await page.evaluate(() => window._app.acquireGeolocation());
    await page.waitForFunction(() => window._app.geoState === 'ok' && window._app._watchId === 'watch-1');
    let shell = await page.evaluate(() => window.__shell);
    assert.deepEqual(shell.calls, ['Geolocation.getCurrentPosition', 'Geolocation.watchPosition']);
    assert.equal(shell.webGeo, 0, 'the WebView was asked for the position: iOS would prompt a second time');

    // The screen: the page's ordinary Wake Lock request holds the shell's idle timer.
    const held = await page.evaluate(async () => {
      const lock = await navigator.wakeLock.request('screen');
      const on = window.__shell.idleTimerDisabled;
      await lock.release();
      return { on, off: window.__shell.idleTimerDisabled, released: lock.released };
    });
    assert.deepEqual(held, { on: true, off: false, released: true });

    const state = await page.evaluate(async () => {
      const shown = (sel) => { const el = document.querySelector(sel); return !!el && getComputedStyle(el).display !== 'none'; };
      const regs = 'serviceWorker' in navigator ? (await navigator.serviceWorker.getRegistrations()).length : 0;
      return {
        native: document.documentElement.classList.contains('native'),
        platform: window._app.platform,
        installed: window._app.fedClient.statsContext({ located: true }).installed,
        serviceWorkers: regs,
        install: shown('#about-install'), advanced: shown('#about-advanced'), banner: shown('#pwa-install-banner'),
        privacy: shown('#about-privacy'),
        steps: [...document.querySelectorAll('#dlg-mic .plat[data-platform], #dlg-geo .plat[data-platform]')]
          .filter((d) => getComputedStyle(d).display !== 'none').map((d) => d.dataset.platform),
        open: [...document.querySelectorAll('.plat[data-platform="app"]')].every((d) => d.open),
        webOnly: [...document.querySelectorAll('[data-web-only]')].some((d) => getComputedStyle(d).display !== 'none'),
      };
    });
    assert.deepEqual(state, {
      native: true, platform: 'app', installed: true, serviceWorkers: 0,
      install: false, advanced: false, banner: false, privacy: true,
      steps: ['app', 'app'], open: true, webOnly: false,
    });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    srv.close();
  }
});

test('in a browser nothing of the shell shows: the page is the web app it was', { timeout: 60000 }, async () => {
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ serviceWorkers: 'block' });
    await isolateNetwork(ctx);
    await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
    const page = await ctx.newPage();
    await page.goto(`http://127.0.0.1:${srv.address().port}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app);
    const state = await page.evaluate(() => {
      const shown = (sel) => getComputedStyle(document.querySelector(sel)).display !== 'none';
      return {
        native: document.documentElement.classList.contains('native'),
        platform: window._app.platform,
        install: shown('#about-install'), advanced: shown('#about-advanced'),
        appSteps: [...document.querySelectorAll('.plat[data-platform="app"], [data-native-only]')]
          .filter((d) => getComputedStyle(d).display !== 'none').length,
      };
    });
    assert.deepEqual(state, { native: false, platform: 'desktop', install: true, advanced: true, appSteps: 0 });
  } finally {
    await browser.close();
    srv.close();
  }
});
