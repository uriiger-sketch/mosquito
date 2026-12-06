'use strict';
// Presence rows (docs/CATALOGUE.md §6). This build names no species and no
// genus, so every confident detection is published as a PRESENCE row — "a
// mosquito was heard here" — with no taxon at all. What such a row may depend
// on, and what it may never depend on:
//
//  (a) whether a row is sent, and every public field it carries, depend only on
//      shared data — the shared point, the wingbeat f0, the confidence and the
//      user's own settings — never on the precise fix, the native-species list
//      at the fix, or a manual room temperature;
//  (b) the acoustic fields it publishes (confidence, snr, range, f0) depend on
//      the sound, the sensitivity and the enabled species only: never on the
//      species posterior, the location / time-of-day priors or the room
//      temperature (js/detector.js: the species-range gate is temperature-free);
//  (c) so the gate — confidence ≥ CONF_UPLOAD — is the same for a manual, a
//      climate and the default room temperature;
//  (d) the install's grid cell moves only when a row is actually queued;
//  (e) one event, one row; the per-event and per-device cooldowns apply;
//  (f) no new field links one device's rows across days.
// The private room temperature (tempC, tempSource: the operator's admin view
// only, never public; tests/temperature-privacy.test.js) is the one field that
// does carry a manual reading, exactly as before.
// Runs the REAL engine, and the REAL FederatedLearningClient and App methods
// from index.html in a vm.
const test = require('node:test');
const assert = require('node:assert/strict');
const H = require('./helpers');

const eng = H.loadEngine();
const CLAIMS = { SPECIES_P: 0.6, GENUS_P: 0 };     // the earlier claims rule (tests only)
const only = (ids) => new Set(eng.SPECIES_DB.map(s => s.id).filter(id => !ids.includes(id)));
const R1 = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : String(v));

// ── (b) The engine: the acoustic fields ──────────────────────────────────────
// Every field of a Detection that is not its identification, per frame, as a
// string: two runs with the same string reported the same insects, at the same
// moments, with the same acoustic evidence.
const acoustic = (frames) => JSON.stringify(frames.map(fs => fs.map(d =>
  [d.trackId, R1(d.f0, 4), R1(d.frequency, 4), R1(d.confidence, 6), R1(d.snr, 4), d.range, R1(d.voteFraction, 4), d.mode || ''].join('/'))));
const tone = (f0, seed, start = 3, seconds = 12) => {
  const R = H.rng(seed), len = seconds * H.SR;
  return { R, len, sig: H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, f0, 0.05, R, start * H.SR)) };
};
const TEMPS = [undefined, [16, 1, 'manual'], [26, 1, 'manual'], [34, 1, 'manual'], [27.3, 2.5, 'climate']];

test('(b, c) whether there is a detection, and its confidence, snr, range and f0, do not depend on the room temperature, the priors or the claims rule', () => {
  // 800 Hz with only Culiseta annulata enabled: inside its range at the
  // default temperature (as a male), outside it in a 16 °C room. The species-
  // range gate used to take the temperature, so a manual 16 °C reading made
  // this mosquito vanish (a row withheld because of a reading).
  const culiseta = only(['culiseta_annulata']);
  const clf0 = new eng.MosquitoClassifier({});
  const z = (T) => clf0.model.posterior(800, { disabled: culiseta, lat: null, lng: null, tod: null,
                                               ...(T ? { tempC: T, tempSD: 1 } : {}) }).zMin;
  assert.ok(z(null) <= 3.5 && z(16) > 3.5, `zMin ${z(null)} / ${z(16)}: else this test proves less`);

  let n = 0;
  for (const [f0, disabled] of [[800, culiseta], [455, undefined], [628, undefined]]) {
    const { sig } = tone(f0, f0);
    const runs = [];
    for (const temp of TEMPS) runs.push(H.runClassifier(sig, { temp, disabled }));
    // The location and time-of-day priors, and the claims rule, change the
    // identification only.
    for (const [lat, lng] of [[13.75, 100.5], [41.9, 12.5]]) {
      runs.push(H.runClassifier(sig, { lat, lng, disabled, onFrame: (i, t, d, c) => { if (i === 0) c.setTimeOfDay('night'); } }));
    }
    runs.push(H.runClassifier(sig, { disabled, cfg: CLAIMS, temp: [16, 1, 'manual'] }));
    const ref = acoustic(runs[0].frames);
    const dets = runs[0].frames.flat();
    assert.ok(dets.length > 20, `${f0} Hz: detected in ${dets.length} frames`);
    n += dets.length;
    runs.forEach((r, i) => assert.equal(acoustic(r.frames), ref, `${f0} Hz, run ${i}`));
    // …while the identification does change with them (else this proves less).
    const ids = new Set(runs.map(r => JSON.stringify(r.frames.flat().map(d => [d.species.id, d.taxonLevel, d.posterior[0].p.toFixed(3)]))));
    assert.ok(ids.size > 1, `${f0} Hz: every run identified alike`);
  }
  assert.ok(n > 100);
});

test('(b) confidence does not depend on the room temperature through "acoustic busyness"', () => {
  // A mosquito at 300 Hz (Toxorhynchites) while a second insect-like tone at
  // 800 Hz plays; only Toxorhynchites and Culiseta are enabled. Confidence
  // counts strong tones that could not be a mosquito in the last 30 s. In a
  // 16 °C room the 800 Hz tone is outside every enabled species' range, so it
  // used to count — and the reading lowered the mosquito's confidence (peak
  // 0.961 → 0.939).
  const disabled = only(['toxorhynchites', 'culiseta_annulata']);
  const clf0 = new eng.MosquitoClassifier({});
  const ctx = { disabled, lat: null, lng: null, tod: null };
  assert.ok(clf0.model.posterior(800, ctx).zMin <= 3.5 && clf0.model.posterior(800, { ...ctx, tempC: 16, tempSD: 1 }).zMin > 3.5,
            'else this test proves nothing');
  const R = H.rng(7), len = 16 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, 800, 0.05, R, 2 * H.SR), H.mosquitoTone(len, 300, 0.05, R, 8 * H.SR));
  const mosquito = (frames) => frames.flat().filter(d => Math.abs(d.f0 - 300) < 30);
  const runs = TEMPS.map(temp => H.runClassifier(sig, { temp, disabled }).frames);
  assert.ok(mosquito(runs[0]).length > 20);
  for (const fr of runs) assert.equal(acoustic(fr), acoustic(runs[0]));
  // Both tones are reported in every room.
  for (const fr of runs) assert.ok(fr.flat().some(d => Math.abs(d.f0 - 800) < 80));
});
