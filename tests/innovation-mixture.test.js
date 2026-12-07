'use strict';
// Core maths of tools/innovation/mixture.js (population composition by
// mixture deconvolution; docs/INNOVATION.md §A).
const test = require('node:test');
const assert = require('node:assert');
const M = require('../tools/innovation/mixture');
const { rng } = require('../tools/lib/dsp');
const eng = require('../tools/lib/load-engine')();

function draw(R, comps, pi, N, T = 26) {
  const out = [];
  for (let i = 0; i < N; i++) {
    let u = R.u(), k = 0;
    while (k < pi.length - 1 && u > pi[k]) { u -= pi[k]; k++; }
    const p = M.compAt(comps[k], T, 0);
    out.push(p.mu + p.sd * R.g());
  }
  return out;
}

test('components agree with the app identifier (SpeciesModel mu, sd, muM, sdM)', () => {
  const sm = new eng.SpeciesModel();
  const comps = M.catalogueComponents(eng);
  for (const [T, sdT] of [[26, 3.5], [31, 1], [20, 0]]) {
    for (const sp of eng.SPECIES_DB) {
      const ref = sm._params(sp, T, sdT);
      const f = M.compAt(comps.find(c => c.key === `${sp.id}:F`), T, sdT), m = M.compAt(comps.find(c => c.key === `${sp.id}:M`), T, sdT);
      assert.ok(Math.abs(f.mu - ref.mu) < 1e-9 && Math.abs(f.sd - ref.sd) < 1e-9, `${sp.id} ♀ at ${T}±${sdT}`);
      assert.ok(Math.abs(m.mu - ref.muM) < 1e-9 && Math.abs(m.sd - ref.sdM) < 1e-9, `${sp.id} ♂ at ${T}±${sdT}`);
    }
  }
});

test('EM recovers known proportions of well-separated components', () => {
  const comps = [M.makeComponent('A', Math.log(450), 0.06), M.makeComponent('B', Math.log(600), 0.06), M.makeComponent('C', Math.log(800), 0.06)];
  const pi = [0.2, 0.5, 0.3];
  const xs = draw(rng(1), comps, pi, 4000);
  const rho = M.em(M.likMatrix(xs, comps)).rho;
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(rho[k] - pi[k]) < 0.03, `component ${k}: ${rho[k]} vs ${pi[k]}`);
});

test('observed-information SE matches the expected-information CRLB', () => {
  const sd = 0.06, comps = [M.makeComponent('A', Math.log(600), sd), M.makeComponent('B', Math.log(600) + sd, sd)];   // Δ/σ = 1
  const N = 20000, xs = draw(rng(2), comps, [0.3, 0.7], N);
  const lik = M.likMatrix(xs, comps), rho = M.em(lik).rho;
  const seObs = M.covFromInfo(M.observedInfo(lik, rho), 1).se[0];
  const seExp = M.covFromInfo(M.expectedInfo(M.densityGrid(comps), [0.3, 0.7]), N).se[0];
  assert.ok(Math.abs(seObs / seExp - 1) < 0.15, `observed ${seObs} vs CRLB ${seExp}`);
  // and the CRLB itself is the textbook per-detection value at Δ/σ = 1 (≈ 1.07 at π = 0.3)
  const se1 = M.covFromInfo(M.expectedInfo(M.densityGrid(comps), [0.3, 0.7]), 1).se[0];
  assert.ok(se1 > 0.9 && se1 < 1.25, `SE₁ = ${se1}`);
});

test('identical components are not identifiable: infinite SE and merged in the partition', () => {
  const comps = [M.makeComponent('A', Math.log(600), 0.06), M.makeComponent('B', Math.log(600), 0.06), M.makeComponent('C', Math.log(900), 0.06)];
  const dg = M.densityGrid(comps), rho = [0.3, 0.3, 0.4];
  const cf = M.covFromInfo(M.expectedInfo(dg, rho), 1000);
  assert.strictEqual(cf.se[0], Infinity);
  assert.strictEqual(cf.se[1], Infinity);
  assert.ok(Number.isFinite(cf.se[2]) && cf.se[2] < 0.05);
  const part = M.identifiablePartition(dg, rho, 1000, 0.1);
  const groups = part.groups.map(g => g.slice().sort());
  assert.ok(groups.some(g => g.length === 2 && g[0] === 0 && g[1] === 1), JSON.stringify(groups));
  assert.ok(groups.some(g => g.length === 1 && g[0] === 2), JSON.stringify(groups));
});

test('band truncation: the population share is recovered from in-band detections', () => {
  // B sits half outside the band; the detected share of B is ~halved
  const comps = [M.makeComponent('A', Math.log(500), 0.08), M.makeComponent('B', Math.log(900), 0.08)];
  const band = [262, 900], pi = [0.5, 0.5];
  const xs = draw(rng(3), comps, pi, 20000).filter(x => x >= Math.log(band[0]) && x <= Math.log(band[1]));
  const lik = M.likMatrix(xs, comps, { band });
  const rho = M.em(lik).rho, popPi = M.toPopulation(rho, lik.w);
  assert.ok(rho[1] < 0.4, `detected share of B ${rho[1]}`);
  assert.ok(Math.abs(popPi[1] - 0.5) < 0.02, `population share of B ${popPi[1]}`);
});

test('Gibbs interval covers the truth and has about the CRLB width', () => {
  const sd = 0.06, comps = [M.makeComponent('A', Math.log(600), sd), M.makeComponent('B', Math.log(600) + 2 * sd, sd)];
  const N = 500, pi = [0.3, 0.7];
  const crlb = M.covFromInfo(M.expectedInfo(M.densityGrid(comps), pi), N).se[0];
  let cover = 0, widths = [];
  for (let r = 0; r < 12; r++) {
    const lik = M.likMatrix(draw(rng(100 + r), comps, pi, N), comps);
    const g = M.gibbs(lik, { seed: r + 1, iters: 600, burn: 150, alpha: 1 });
    if (g.rho[0].lo <= pi[0] && pi[0] <= g.rho[0].hi) cover++;
    widths.push(g.rho[0].hi - g.rho[0].lo);
  }
  const w = widths.reduce((a, b) => a + b, 0) / widths.length;
  assert.ok(cover >= 10, `coverage ${cover}/12`);
  assert.ok(w > 2.5 * crlb && w < 5.5 * crlb, `mean width ${w} vs 3.92·CRLB ${3.92 * crlb}`);
});

test('emSharedT recovers a shared room temperature when the composition cannot absorb it', () => {
  // one species: the temperature shift is identified by the pool's pitch.
  // (In rich multi-species pools it is NOT: a common shift is traded against
  // the composition — see `mixture-eval.js night` and docs/INNOVATION.md.)
  const comps = M.catalogueComponents(eng, { ids: ['aedes_aegypti'], sexes: ['F'] });
  const xs = draw(rng(4), comps, [1], 2000, 31);
  const fit = M.emSharedT(xs, comps, { Tmean: 26, Tsd: 3.5, sdT: 0.5 });
  assert.ok(Math.abs(fit.T - 31) < 1, `T̂ = ${fit.T}`);
  assert.ok(fit.Tci[0] <= 31 && 31 <= fit.Tci[1], `interval ${fit.Tci}`);
});
