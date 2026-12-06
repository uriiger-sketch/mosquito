#!/usr/bin/env node
'use strict';
/*
 * What knowing the room temperature is worth to the species identifier, on the
 * evaluation's synthetic ground-truth population (docs/TEMPERATURE.md).
 *
 * The bare f0 posterior only (SpeciesModel.posterior: no location, no time of
 * day, no detector): a female of one of the 12 catalogued species, uniformly,
 * at room temperature T, f0 from tools/eval/population.js (per-species CV
 * 4-8 % and temperature coefficient 1-2 %/°C, unknown to the identifier),
 * measured to 0.4 %. The identifier is given no temperature (its default
 * N(26, 3.5²)), an estimate with error SD s (as from the climate; told SD s),
 * or a thermometer reading (SD 1). Two worlds: the eval corpus's rooms,
 * N(26, 3²) clipped to [18, 34], and a wide one, U(16, 34).
 *
 *   node tools/eval/temperature-gain.js [trials per row, default 40000]
 */
const path = require('path');
const ROOT = path.join(__dirname, '..', '..');
const { SpeciesModel, SPECIES_DB } = require('../lib/load-engine')({ root: ROOT });
const P = require('./population');
const { rng } = require('../lib/dsp');

const N = Math.max(1000, parseInt(process.argv[2], 10) || 40000);
const model = new SpeciesModel();

function run(drawT, given) {
  const R = rng(12345);
  let top1 = 0, logp = 0;
  for (let n = 0; n < N; n++) {
    const sp = R.pick(SPECIES_DB);
    const T = drawT(R);
    const f0 = P.femaleF0(sp, R, T) * Math.exp(0.004 * R.g());
    const post = model.posterior(f0, { lat: null, lng: null, ...given(T, R) });
    const e = post && post.post.find(x => x.id === sp.id);
    if (post && post.post[0].id === sp.id) top1++;
    logp += Math.log(Math.max(1e-6, e ? e.p : 0));
  }
  return [(100 * top1 / N).toFixed(1), (logp / N).toFixed(3)];
}

const WORLDS = [
  ['eval rooms: N(26, 3²) in [18, 34]', P.drawTemperature],
  ['wide rooms: U(16, 34)', (R) => R.range(16, 34)],
];
const GIVEN = [
  ['no temperature (default 26 ± 3.5)', () => ({})],
  ['estimate, error SD 4', (T, R) => ({ tempC: T + 4 * R.g(), tempSD: 4 })],
  ['estimate, error SD 2.5', (T, R) => ({ tempC: T + 2.5 * R.g(), tempSD: 2.5 })],
  ['thermometer, error SD 1', (T, R) => ({ tempC: T + R.g(), tempSD: 1 })],
];
console.log(`${N} trials per row; top-1 species accuracy (%), mean log posterior of the true species`);
for (const [world, drawT] of WORLDS) {
  console.log(`\n${world}`);
  for (const [label, given] of GIVEN) {
    const [acc, lp] = run(drawT, given);
    console.log(`  ${label.padEnd(36)} ${acc.padStart(5)} %   ${lp}`);
  }
}
