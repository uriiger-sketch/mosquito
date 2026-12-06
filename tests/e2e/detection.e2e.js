'use strict';
/*
 * End-to-end detection tests: the REAL app in headless Chromium, with a WAV
 * file as the microphone. Exercises Web Audio capture, the AnalyserNode path,
 * the rAF analysis loop, the classifier, and the rendered UI together.
 *
 * The identification also depends on the room temperature and the time of day,
 * so the runs that expect a mosquito pin both (run-app.js: 26 °C set by hand,
 * 23:00 local solar time on a fixed day); otherwise the result would depend on
 * the date and hour of the run (in Auto the app uses the local climate for
 * today). The no-detection runs pin only the clock: a reading set by hand
 * (± 1 °C) narrows every species band, and with it what can pass as a
 * mosquito, so they keep the app's own default (Auto: 26 ± 3.5 °C here, with
 * no location).
 *
 * The claims policy (docs/CATALOGUE.md): on held-out recordings from other
 * labs neither the species nor the genus could be told from the wingbeat, so
 * this build names neither. A mosquito run therefore asserts presence, the
 * measured wingbeat, a presence-level result, and a card that says plainly
 * that sound can't tell the species or the genus — not a genus. (Until the
 * catalogue refit these runs asserted the majority genus; that claim was right
 * on held-out real recordings no more often than chance.)
 *
 *   npm run test:e2e            (needs Playwright + Chromium)
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { FIXTURES, writeWav, SR, rng } = require('./make-wav');
const { runApp, nightAt, PINNED_ROOM_C } = require('./run-app');
const eng = require('../../tools/lib/load-engine')();

const SECONDS = +(process.env.E2E_SECONDS || 18);
const SETTLE_S = 5;                    // ignore calibration + vote warm-up
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-e2e-'));

const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; };

for (const [name, fx] of Object.entries(FIXTURES)) {
  test(`${name}: ${fx.expect === 'none' ? 'no detection' : 'detects a mosquito, names no species or genus'}`, { timeout: (SECONDS + 60) * 1000 }, async () => {
    const wav = path.join(dir, `${name}.wav`);
    if (!fs.existsSync(wav)) writeWav(wav, fx.build(30 * SR, rng(name.length * 7919)));
    // A real browser's fake-microphone pipeline is timing-sensitive under CPU
    // load (capture can start late): one retry, always logged, so a flaky pass
    // is visible and a consistent failure still fails.
    let uiText = '', run;
    for (let attempt = 1; attempt <= 2; attempt++) {
      run = await runApp(wav, {
        seconds: SECONDS, lat: fx.loc ? fx.loc.lat : null, lng: fx.loc ? fx.loc.lng : null,
        roomTempC: fx.expect === 'none' ? null : PINNED_ROOM_C, clockAt: nightAt(fx.loc ? fx.loc.lng : 0),
        onPage: async (page) => { uiText = await page.evaluate(() => document.body.innerText); },
      });
      const got = run.samples.slice(SETTLE_S * 2).some(s => s.dets.length);
      if (run.errors.length || (fx.expect === 'none') === !got) break;
      if (attempt === 1) console.log(`# RETRY ${name}: first attempt ${got ? 'detected' : 'detected nothing'} (expect ${fx.expect})`);
    }
    const { samples, errors } = run;
    assert.deepEqual(errors, [], 'JavaScript errors in the page');
    assert.ok(samples.length >= SECONDS, 'engine produced no state snapshots');
    const settled = samples.slice(SETTLE_S * 2);
    const dets = settled.flatMap(s => s.dets);

    if (fx.expect === 'none') {
      assert.equal(dets.length, 0, `false alarm(s): ${JSON.stringify(dets.slice(0, 3))}`);
      return;
    }
    // Every result was identified at the pinned room temperature.
    for (const d of dets) assert.deepEqual([d.tempC, d.tempSource], [PINNED_ROOM_C, 'manual'], 'room temperature not pinned');
    const hitFrac = settled.filter(s => s.dets.length).length / settled.length;
    assert.ok(hitFrac >= 0.4, `a mosquito locked in only ${(hitFrac * 100).toFixed(0)} % of snapshots`);
    // Presence level: no species or genus claimed (MosquitoClassifier.claimLevel).
    const levels = [...new Set(dets.map(d => d.level))];
    assert.deepEqual(levels, ['presence'], `claim levels ${JSON.stringify(levels)}`);
    // The location reached the identifier: the app turned off the species not
    // native here, so even the unclaimed best match is a native one.
    const native = eng.getNativeSpecies(fx.loc.lat, fx.loc.lng);
    for (const d of dets) assert.ok(native.has(d.id), `best match ${d.id} is not native at ${fx.loc.lat}, ${fx.loc.lng}`);
    const f0 = median(dets.map(d => d.f0));
    assert.ok(Math.abs(f0 - fx.f0) <= 8, `measured f0 ${f0.toFixed(1)} Hz vs true ${fx.f0} Hz`);
    // Presence first, then the measured wingbeat, then the species — only as
    // "consistent with", marked unconfirmed (innerText: CSS uppercase applies) —
    // and plainly that sound can't tell the species or the genus.
    assert.match(uiText, /Mosquito detected|Possible mosquito/, 'presence-first headline');
    const hz = uiText.match(/Wingbeat (\d+)\s*Hz/);
    assert.ok(hz && Math.abs(+hz[1] - fx.f0) <= 8, `UI wingbeat ${hz && hz[1]} Hz vs true ${fx.f0} Hz`);
    assert.match(uiText, /consistent with/i);
    assert.match(uiText, /unconfirmed/i);
    assert.match(uiText, /can’t tell the species or the genus/, 'the card says what sound can’t tell');
    assert.doesNotMatch(uiText, /If this is /, 'no disease named for a match the app can’t stand behind');
    assert.doesNotMatch(uiText, /species uncertain/i, 'no species-first wording left');
  });
}
