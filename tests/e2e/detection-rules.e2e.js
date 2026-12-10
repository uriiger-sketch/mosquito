'use strict';
/*
 * What the App makes of the engine's detections (App.handleDetections), in the
 * real page: every detection the engine reports is an event, shown and kept in
 * History, a "possible mosquito" until its confidence reaches CONF_UPLOAD (no
 * cut below that: the sensitivity level is the operating point); an alert only
 * from CONF_ALERT; from CONF_UPLOAD it is confident — shared with the map and
 * one training step for the shared model, which is sent after every such
 * step. One insect (track, or a new track at its wingbeat) is one event,
 * whatever its updates.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const { serve, loadPlaywright, isolateNetwork } = require('./run-app');

const ROOT = process.env.SITE_ROOT ? path.resolve(process.env.SITE_ROOT) : path.join(__dirname, '..', '..');

test('confidence rules: show everything as possible, alert ≥ 50 %, share + train once ≥ 70 %', { timeout: 60000 }, async () => {
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ serviceWorkers: 'block' });
    await isolateNetwork(ctx);                                   // offline backend: uploads queue
    await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(`http://127.0.0.1:${srv.address().port}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app && window._app.fedClient);

    await page.evaluate(() => {
      const app = window._app;
      window.__said = []; app.announce = (t) => window.__said.push(t);
      app.session = { start: Date.now(), detections: 0, possible: 0 };
    });
    const feed = (conf, trackId, f0 = 455) => page.evaluate(([c, t, f]) => {
      const app = window._app;
      const det = { species: SPECIES_DB.find(s => s.id === 'culex'), genus: 'Culex', confidence: c, frequency: f, f0: f,
                    posterior: [{ id: 'culex', p: 0.9 }], taxonLevel: 'species', trackId: t, snr: 14, range: 'near' };
      app.handleDetections([det], Date.now());
      return { events: app.history.events().length, steps: app.fedClient.localSteps,
               queued: app.fedClient._loadQueue().length, locked: !!app._lastLock,
               counts: [app.session.detections, app.session.possible], alerts: window.__said.length };
    }, [conf, trackId, f0]);

    // The "1 %" candidate: the engine reported it at the chosen level, so it is shown — as possible, silently.
    const possible = await feed(0.01, 1);
    assert.deepEqual(possible, { events: 1, steps: 0, queued: 0, locked: true, counts: [0, 1], alerts: 0 }, 'a 1 % detection is a possible mosquito');
    assert.equal(await page.evaluate(() => window._app.history.events()[0].conf), 0.01);
    assert.deepEqual(await feed(0.49, 1), possible, '49 %: the same event, still without an alert');

    const alerted = await feed(0.6, 2);                          // the same insect on a new track: alert, not yet confident
    assert.deepEqual(alerted, { events: 1, steps: 0, queued: 0, locked: true, counts: [0, 1], alerts: 1 });
    assert.match(await page.evaluate(() => window.__said[0]), /^Possible mosquito, 60 percent confidence\./);

    const confident = await feed(0.8, 2);                        // it becomes confident
    assert.deepEqual(confident, { events: 1, steps: 1, queued: 1, locked: true, counts: [1, 0], alerts: 1 }, 'shared and trained once');
    assert.deepEqual(await feed(0.95, 2), confident, 'still once per insect');
    assert.deepEqual(await feed(0.3, 2), confident, 'a dip on a counted insect changes nothing');

    // Another insect (another wingbeat) that stays below 70 %: possible, never shared, never trained on.
    const other = await feed(0.69, 3, 700);
    assert.deepEqual(other, { events: 2, steps: 1, queued: 1, locked: true, counts: [1, 1], alerts: 2 });
    assert.equal(await page.evaluate(() => window._app.fedClient._loadQueue().every(r => r.confidence >= 0.7)), true);

    assert.equal(await page.evaluate(() => window._app.fedClient.UPLOAD_EVERY), 1, 'an update after every confident step');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    srv.close();
  }
});
