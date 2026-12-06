'use strict';
/*
 * How a detection is PRESENTED, in the real page: presence first ("Mosquito
 * detected" from CONF_UPLOAD, "Possible mosquito" from CONF_MIN), then the
 * measured wingbeat, then the species it is "consistent with" from the
 * engine's posterior, labelled unconfirmed — sound alone can't confirm the
 * species. Disease risk only as "If this is …". The same order in the toast,
 * the History list and the share text, and every History record and export
 * marks its identification as acoustic and unconfirmed.
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { serve, loadPlaywright, isolateNetwork } = require('./run-app');

const ROOT = process.env.SITE_ROOT ? path.resolve(process.env.SITE_ROOT) : path.join(__dirname, '..', '..');
// The CSV columns of earlier versions, in order: readers index them by position.
const OLD_COLUMNS = ['timestamp', 'species_id', 'species', 'common_name', 'genus', 'risk', 'confidence', 'f0_hz',
                     'range', 'snr_db', 'lat', 'lng', 'taxon_level', 'species_probability', 'male_probability'];

test('detection result: presence first, measured wingbeat, species "consistent with" (unconfirmed)', { timeout: 90000 }, async () => {
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: true, viewport: { width: 390, height: 844 } });
    await isolateNetwork(ctx);
    await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(`http://127.0.0.1:${srv.address().port}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app && window._app.history);

    // One Aedes-like insect, as the engine reports it (contract: js/detector.js).
    const feed = (conf) => page.evaluate((c) => {
      const app = window._app;
      const det = {
        species: SPECIES_DB.find(s => s.id === 'aedes_aegypti'), genus: 'Aedes', taxonLevel: 'species', genusP: 0.85,
        confidence: c, frequency: 612.4, f0: 612.4, snr: 14, range: 'near', trackId: 7, maleP: 0.3,
        posterior: [{ id: 'aedes_aegypti', p: 0.62 }, { id: 'aedes_albopictus', p: 0.21 }, { id: 'culex_pipiens', p: 0.09 }, { id: 'culex', p: 0.03 }],
        genusPosterior: [{ genus: 'Aedes', p: 0.85 }, { genus: 'Culex', p: 0.13 }],
      };
      const now = Date.now();
      app.handleDetections([det], now);
      app.renderHeroState('detected', { phase: 'detected', detections: [det] }, now);   // what the analysis loop renders
    }, conf);
    const text = (sel) => page.$eval(sel, el => el.textContent.replace(/\s+/g, ' ').trim());

    // ── A 60 % detection while History is open: toast + History list ──────────
    await page.evaluate(() => window._app.selectTab('history'));
    await feed(0.6);
    await page.waitForSelector('#det-toast.show');
    assert.equal(await text('#dt-title'), 'Possible mosquito', 'toast headline is presence, 50–70 %');
    assert.equal(await text('#dt-sub'), 'Wingbeat 612 Hz · 60%');
    assert.equal(await text('#dt-cand'), 'Consistent with Ae. aegypti · unconfirmed');
    const row = () => page.$eval('#hist-recent .evt', li => ({
      name: li.querySelector('.evt-name').textContent, meta: li.querySelector('.evt-meta').textContent,
      id: li.querySelector('.evt-id').textContent.replace(/\s+/g, ' ').trim() }));
    let r = await row();
    assert.equal(r.name, 'Possible mosquito');
    assert.match(r.meta, /^Wingbeat 612 Hz · 60% · near · could be a male \(30%\)$/);
    assert.equal(r.id, 'Consistent with Ae. aegypti 62%, Ae. albopictus 21%, Cx. pipiens 9% · unconfirmed');

    // The stored record: the old fields, plus the posterior and the method.
    const rec = await page.evaluate(() => window._app.history.events()[0]);
    assert.equal(rec.identification, 'acoustic_unconfirmed');
    assert.deepEqual(rec.cands, [{ id: 'aedes_aegypti', p: 0.62 }, { id: 'aedes_albopictus', p: 0.21 }, { id: 'culex_pipiens', p: 0.09 }]);
    for (const k of ['t', 'sp', 'name', 'common', 'genus', 'risk', 'level', 'pSp', 'conf', 'f0', 'range', 'snr', 'lat', 'lng', 'maleP']) {
      assert.ok(k in rec, `History record keeps "${k}"`);
    }
    assert.equal(rec.sp, 'aedes_aegypti');

    // ── Exports, through the buttons ──────────────────────────────────────────
    const download = async (btn) => {
      const [d] = await Promise.all([page.waitForEvent('download'), page.click(btn)]);
      return fs.readFileSync(await d.path(), 'utf8');
    };
    const csv = (await download('#btn-export-csv')).trim().split('\r\n').map(l => l.split(','));
    assert.deepEqual(csv[0].slice(0, OLD_COLUMNS.length), OLD_COLUMNS, 'existing CSV columns unchanged, in order');
    const col = (name) => csv[1][csv[0].indexOf(name)];
    assert.equal(col('identification'), 'acoustic_unconfirmed');
    assert.equal(col('candidates'), 'aedes_aegypti:0.62 aedes_albopictus:0.21 culex_pipiens:0.09');
    assert.equal(col('species_id'), 'aedes_aegypti');
    assert.equal(col('f0_hz'), '612.4');
    const json = JSON.parse(await download('#btn-export-json'));
    assert.equal(json.events[0].identification, 'acoustic_unconfirmed');
    assert.equal(json.events[0].sp, 'aedes_aegypti');
    assert.match(json.note, /acoustic/);

    // ── The live result card (Listen) ─────────────────────────────────────────
    await page.evaluate(() => window._app.selectTab('listen'));
    await feed(0.6);
    await page.waitForSelector('#det-card:not([hidden])');
    assert.equal(await text('#det-name'), 'Possible mosquito');
    assert.equal(await text('#hero-title'), 'Possible mosquito', 'the dial leads with presence too');
    assert.equal(await text('#dial-sub'), 'Wingbeat 612 Hz · 60% confidence');

    await feed(0.85);                                            // same insect, now confident
    assert.equal(await text('#det-name'), 'Mosquito detected', 'from 70 %: "Mosquito detected"');
    assert.equal(await text('#hero-title'), 'Mosquito detected');
    assert.equal(await text('#det-f0'), '612Hz', 'measured wingbeat');
    assert.equal(await text('#det-f0-sub'), 'measured');
    assert.equal(await text('#det-id-h'), 'Consistent with');
    assert.equal(await text('#det-unconf'), 'Unconfirmed');
    assert.match(await text('#det-id-note'), /^Sound alone can’t confirm the species/);
    const cands = await page.$$eval('#det-cands li', lis => lis.map(li => li.textContent.replace(/\s+/g, ' ').trim()));
    assert.deepEqual(cands, ['Aedes aegypti Yellow Fever Mosquito 62%', 'Aedes albopictus Asian Tiger Mosquito 21%',
                             'Culex pipiens Northern House Mosquito 9%'], 'the posterior, best first, with probabilities');
    assert.match(await text('#det-alts'), /By genus: Aedes 85% · Culex 13%/);
    assert.match(await text('#det-alts'), /Could be a male mosquito \(30%\) — males don’t bite\./);
    assert.match(await text('#det-disease'), /^If this is Aedes aegypti, it can carry /, 'disease only as a conditional');
    // Reading order: presence → wingbeat → "Consistent with" → conditional risk.
    const order = await page.evaluate(() => ['#det-name', '#det-f0', '#det-id-h', '#det-disease'].map(s => document.querySelector(s))
      .every((el, i, a) => i === 0 || (a[i - 1].compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)));
    assert.ok(order, 'card order: headline, wingbeat, consistent with, conditional risk');

    // History follows the same insect to "Mosquito detected".
    await page.evaluate(() => { window._app.history.flush(); window._app.renderHistory(); });
    r = await row();
    assert.equal(r.name, 'Mosquito detected');
    assert.match(r.meta, /^Wingbeat 612 Hz · 85%/);

    // ── Share text ────────────────────────────────────────────────────────────
    await page.evaluate(() => { navigator.share = async (d) => { window.__shared = d; }; });
    await page.click('#det-share');
    const shared = await page.evaluate(() => window.__shared);
    assert.match(shared.text, /heard a mosquito \(wingbeat 612 Hz, 85% confidence\)/);
    assert.match(shared.text, /consistent with Aedes aegypti — unconfirmed/);
    assert.doesNotMatch(shared.text, /I just detected a/);

    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    srv.close();
  }
});

test('About says what sound can and cannot tell you, and links the measured performance', { timeout: 60000 }, async () => {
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
    await page.evaluate(() => window._app.selectTab('about'));
    const sec = await page.$eval('#about-limits', d => ({ open: d.open, text: d.textContent.replace(/\s+/g, ' '),
      link: d.querySelector('a[href$="docs/REAL_DATA.md"]') && d.querySelector('a[href$="docs/REAL_DATA.md"]').href }));
    assert.ok(sec.open, 'open by default');
    assert.match(sec.text, /What sound can and cannot tell you/);
    assert.match(sec.text, /close to the phone in a quiet room/);
    for (const w of ['temperature', 'individual', 'males and females', 'physiological state']) assert.match(sec.text, new RegExp(w));
    assert.match(sec.text, /screening and awareness tool/);
    assert.match(sec.text, /does not replace traps/);
    assert.ok(sec.link, 'links docs/REAL_DATA.md');
    assert.doesNotMatch(sec.text, /\d+(\.\d+)? ?%/, 'no hard-coded performance numbers');
    // No species-count claims anywhere a visitor or a search engine reads.
    const html = await page.content();
    assert.doesNotMatch(html, /(Identifies|Detects) 12 species/i);
  } finally {
    await browser.close();
    srv.close();
  }
});

test('map popups of a detection: presence, wingbeat, species unconfirmed', { timeout: 60000 }, async () => {
  const srv = await serve(ROOT);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ serviceWorkers: 'block' });
    await isolateNetwork(ctx);                                   // no tiles: the map still opens
    await ctx.addInitScript(() => { try { localStorage.setItem('mosquitonet_onboarded', '1'); } catch (e) {} });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(`http://127.0.0.1:${srv.address().port}/`, { waitUntil: 'load' });
    await page.waitForFunction(() => window._app);
    await page.evaluate(() => window._app.selectTab('map'));
    await page.waitForFunction(() => window._app.mapCtrl.map, null, { timeout: 15000 });
    const popups = await page.evaluate(() => {
      const m = window._app.mapCtrl;
      m.DENSITY_THRESHOLD = 1;                                   // draw the cluster square at once
      m.addLocalDetection(13.75, 100.5, SPECIES_DB.find(s => s.id === 'aedes_aegypti'), { f0: 612.4, conf: 0.6 });
      const out = [];
      m.map.eachLayer(l => { const p = l.getPopup && l.getPopup(); if (p && /Consistent with/.test(p.getContent())) out.push(p.getContent()); });
      return out.map(h => h.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
    });
    assert.equal(popups.length, 2, JSON.stringify(popups));
    const pulse = popups.find(p => p.startsWith('Possible mosquito'));
    assert.ok(pulse, `presence-first popup: ${JSON.stringify(popups)}`);
    assert.match(pulse, /^Possible mosquito Wingbeat 612 Hz · 60% Consistent with Ae\. aegypti · unconfirmed/);
    assert.match(popups.find(p => p !== pulse), /Consistent with Ae\. aegypti · unconfirmed/);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    srv.close();
  }
});
