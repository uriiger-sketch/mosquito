#!/usr/bin/env node
'use strict';
/*
 * Experiments for population-level composition inference (docs/INNOVATION.md §A).
 *
 *   node tools/innovation/mixture-eval.js two         # 2 components: individual accuracy vs proportion error
 *   node tools/innovation/mixture-eval.js pairs       # catalogue pairs: separation, accuracy, N for ±0.05
 *   node tools/innovation/mixture-eval.js catalogue   # per location: Fisher information, identifiable partition
 *   node tools/innovation/mixture-eval.js synthetic   # multi-species pools from the eval corpus's ground truth
 *   node tools/innovation/mixture-eval.js night       # one room-night: unknown shared temperature
 *   node tools/innovation/mixture-eval.js fusion      # trap-survey prior (right and wrong)
 *   node tools/innovation/mixture-eval.js clips --clips <file.json>   # pools resampled from labelled single-insect clips
 *   node tools/innovation/mixture-eval.js all [--clips <file.json>]
 *
 * Options: --reps R (default per experiment), --json <file>.
 * Every random draw is seeded; reruns are identical. Prints Markdown tables.
 * --clips: a JSON array [{ sex: 'F'|'M', session, f0 (Hz) }, …] of one
 * species' sexed single-insect wingbeat values (e.g. from tools/real/transit-f0.js
 * on lab recordings). Clip sets that are not ours to publish stay outside the
 * repository, and so do their results.
 */
const fs = require('fs');
const M = require('./mixture');
const { rng, seedFrom } = require('../lib/dsp');
const P = require('../eval/population');
const eng = require('../lib/load-engine')();
const { SPECIES_DB, getNativeSpecies } = eng;

const BAND = [262, 900];                     // the detector's f0 search band (F_LO..F_HI, js/detector.js)
const SYS = 0.05;                            // systematic term added to intervals (component-model error; see synthetic)
const say = (...a) => console.log(a.join(' '));
const f3 = (v) => (Number.isFinite(v) ? v.toFixed(3) : '∞');
const f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : '∞');
const pc = (v) => (Number.isFinite(v) ? `${(100 * v).toFixed(1)} %` : '—');
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const rms = (a) => Math.sqrt(mean(a.map(x => x * x)));
const GENUS_ABBR = { Anopheles: 'An.', Aedes: 'Ae.', Culex: 'Cx.', Culiseta: 'Cs.', Mansonia: 'Ma.', Toxorhynchites: 'Tx.' };
const short = (c) => c.label.replace(/^(\w+) (\(\w+\) )?/, (m, g) => `${GENUS_ABBR[g] || g[0] + '.'} `);

const LOCS = {
  none: { label: 'no location', lat: null, lng: null },
  rome: { label: 'Rome', lat: 41.9028, lng: 12.4964 },
  telaviv: { label: 'Tel Aviv', lat: 32.0853, lng: 34.7818 },
  accra: { label: 'Accra', lat: 5.6037, lng: -0.187 },
  kisumu: { label: 'Kisumu', lat: -0.1, lng: 34.75 },
  mumbai: { label: 'Mumbai', lat: 19.076, lng: 72.8777 },
};
const natives = (loc) => {
  const L = LOCS[loc];
  if (L.lat === null) return SPECIES_DB.map(s => s.id);
  const s = getNativeSpecies(L.lat, L.lng);
  return SPECIES_DB.filter(sp => s.has(sp.id)).map(sp => sp.id);
};

// Illustrative compositions (NOT survey data): a dominant species, a second,
// the rest sharing 15 %; 20 % of detections-to-be are males.
const COMPOSITION = {
  rome: { culex_pipiens: 0.55, aedes_albopictus: 0.30 },
  telaviv: { culex_pipiens: 0.45, aedes_albopictus: 0.25, ochlerotatus_caspius: 0.15 },
  accra: { anopheles: 0.45, culex: 0.30 },
  kisumu: { anopheles: 0.55, culex: 0.25 },
  mumbai: { culex: 0.45, aedes_aegypti: 0.25, anopheles_stephensi: 0.15 },
  none: {},
};
function populationPi(comps, loc, maleFrac = 0.2) {
  const ids = [...new Set(comps.map(c => c.id))], given = COMPOSITION[loc] || {};
  const used = Object.values(given).reduce((a, b) => a + b, 0);
  const rest = ids.filter(id => !(id in given));
  const wSp = Object.fromEntries(ids.map(id => [id, id in given ? given[id] : (1 - used) / Math.max(1, rest.length)]));
  return comps.map(c => wSp[c.id] * (c.sex === 'M' ? maleFrac : 1 - maleFrac));
}

// The app's own prior over a location's components (SpeciesModel: 1 per
// native female, MALE_PRIOR = 0.25 per male), as a population composition.
const appPrior = (comps) => { const v = comps.map(c => (c.sex === 'M' ? 0.25 : 1)); const s = v.reduce((a, b) => a + b, 0); return v.map(x => x / s); };

// ═══════════════════════════════════════════════════════════════════════════
// two components: what a pool buys when individuals are near chance
// ═══════════════════════════════════════════════════════════════════════════
function bayesAccuracy(dg, pi) {                       // ∫ max_k π_k g_k
  const K = dg.G.length; let s = 0;
  for (let g = 0; g < dg.G[0].length; g++) { let m = 0; for (let k = 0; k < K; k++) m = Math.max(m, pi[k] * dg.G[k][g]); s += m; }
  return s * dg.dx;
}

function expTwo(o) {
  const reps = o.reps ?? 400, N = 1000, pi = 0.3, sd = 0.06;
  say('\n## Two components, equal widths (σ = 0.06 in ln f0), true proportion π = 0.30, N = 1000 per pool\n');
  say(`${reps} simulated pools per row. "Individual accuracy" = Bayes-optimal call of each detection in a 50/50 pool (the best any per-detection identifier can do; chance = 50 %); "classify & count" = share of detections called A by a flat-prior identifier; "mixture" = EM estimate; CI = 95 % posterior interval (data augmentation + Metropolis–Hastings, uniform prior).`);
  say('');
  say('| Separation Δ/σ | Individual accuracy at 50/50 (chance 50 %) | Per-detection SE₁ = 1/√I | N for SE ≤ 0.05 | Mixture: bias / SE (CRLB √(1/NI)) | 95 % CI coverage | Classify & count: mean estimate |');
  say('|---|---|---|---|---|---|---|');
  const rows = [];
  for (const d of [0, 0.1, 0.25, 0.5, 1, 2, 3]) {
    const comps = [M.makeComponent('A', Math.log(600), sd), M.makeComponent('B', Math.log(600) + d * sd, sd)];
    const dg = M.densityGrid(comps);
    const acc = bayesAccuracy(dg, [0.5, 0.5]);
    const cf = M.covFromInfo(M.expectedInfo(dg, [pi, 1 - pi]), 1);
    const se1 = cf.se[0];
    const est = [], cov = [], cc = [];
    if (d > 0) for (let r = 0; r < reps; r++) {
      const R = rng(seedFrom('two', d, r));
      const xs = Array.from({ length: N }, () => (R.u() < pi ? comps[0].mu0 : comps[1].mu0) + sd * R.g());
      const lik = M.likMatrix(xs, comps);
      const e = M.em(lik).rho[0]; est.push(e);
      if (r < Math.min(reps, 100)) { const g = M.gibbs(lik, { seed: r + 1, iters: 800, burn: 200, alpha: 1 }); cov.push(g.rho[0].lo <= pi && pi <= g.rho[0].hi ? 1 : 0); }
      cc.push(xs.filter(x => x < (comps[0].mu0 + comps[1].mu0) / 2).length / N);
    }
    const row = { d, acc, se1, nFor05: (se1 / 0.05) ** 2, bias: est.length ? mean(est) - pi : NaN, se: est.length ? Math.sqrt(mean(est.map(e => (e - mean(est)) ** 2))) : NaN,
      crlb: se1 / Math.sqrt(N), coverage: cov.length ? mean(cov) : NaN, cc: cc.length ? mean(cc) : NaN };
    rows.push(row);
    say(`| ${d} | ${pc(acc)} | ${Number.isFinite(se1) ? f2(se1) : '∞ (not identifiable)'} | ${Number.isFinite(se1) ? Math.ceil(row.nFor05).toLocaleString('en') : 'never'} | ${d > 0 ? `${f3(row.bias)} / ${f3(row.se)} (${f3(row.crlb)})` : '—'} | ${d > 0 ? pc(row.coverage) : '—'} | ${d > 0 ? f3(row.cc) : '—'} |`);
  }
  say('');
  return rows;
}

// ═══════════════════════════════════════════════════════════════════════════
// catalogue pairs
// ═══════════════════════════════════════════════════════════════════════════
function expPairs() {
  const all = M.catalogueComponents(eng);
  const byKey = Object.fromEntries(all.map(c => [c.key, c]));
  // Hypothetical An. gambiae ♀ population pitched at 620 Hz (the overlap case
  // of the brief: a colony or population whose females sit on top of
  // Ae. aegypti ♀), with the catalogue's widths and temperature slope.
  const colony = Object.assign({}, byKey['anopheles:F'], { key: 'colony:F', label: 'An. gambiae ♀ at 620 Hz (hypothetical)', mu0: Math.log(620) });
  const pairs = [
    ['aedes_aegypti:F', 'colony:F'], ['aedes_aegypti:F', 'culex_pipiens:F'], ['aedes_aegypti:F', 'aedes_albopictus:F'],
    ['culex_pipiens:F', 'mansonia_uniformis:F'], ['anopheles:F', 'culex:F'], ['anopheles:F', 'anopheles_stephensi:F'],
    ['culex:M', 'aedes_aegypti:F'], ['anopheles:M', 'mansonia_uniformis:F'], ['anopheles:F', 'anopheles:M'], ['aedes_aegypti:F', 'aedes_aegypti:M'],
    ['culex_pipiens:F', 'toxorhynchites:F'],
  ];
  const get = (k) => (k === 'colony:F' ? colony : byKey[k]);
  const rows = [];
  for (const known of [false, true]) {
    const temp = known ? { T: 26, sdT: 1 } : { T: 26, sdT: 3.5 };
    say(`\n## Catalogue pairs, 50/50, ${known ? 'room temperature known to ±1 °C' : 'room temperature unknown (σ_T = 3.5 °C, as SpeciesModel)'}\n`);
    say('| Pair | Centres (Hz, 26 °C) | Separation Δ/σ | Individual accuracy (Bayes) | SE₁ | N for SE ≤ 0.05 | N for SE ≤ 0.10 |');
    say('|---|---|---|---|---|---|---|');
    for (const [a, b] of pairs) {
      const ca = get(a), cb = get(b), comps = [ca, cb];
      const dg = M.densityGrid(comps, { temp });
      const p = dg.params, d = Math.abs(p[0].mu - p[1].mu) / Math.sqrt((p[0].sd ** 2 + p[1].sd ** 2) / 2);
      const acc = bayesAccuracy(dg, [0.5, 0.5]);
      const se1 = M.covFromInfo(M.expectedInfo(dg, [0.5, 0.5]), 1).se[0];
      rows.push({ known, a: ca.label, b: cb.label, d, acc, se1 });
      say(`| ${ca.label} vs ${cb.label} | ${Math.exp(p[0].mu).toFixed(0)} / ${Math.exp(p[1].mu).toFixed(0)} | ${d.toFixed(2)} | ${pc(acc)} | ${f2(se1)} | ${Math.ceil((se1 / 0.05) ** 2).toLocaleString('en')} | ${Math.ceil((se1 / 0.1) ** 2).toLocaleString('en')} |`);
    }
  }
  say('');
  return rows;
}

// ═══════════════════════════════════════════════════════════════════════════
// per location: information, identifiable partition
// ═══════════════════════════════════════════════════════════════════════════
const groupLabel = (comps, g) => g.map(k => short(comps[k])).join(' + ');

function expCatalogue() {
  const out = {};
  for (const loc of ['none', 'rome', 'telaviv', 'accra', 'mumbai']) {
    const comps = M.catalogueComponents(eng, { ids: natives(loc) });
    const pi = populationPi(comps, loc);
    out[loc] = {};
    say(`\n## ${LOCS[loc].label}: ${comps.length} components (${comps.length / 2} native species × 2 sexes), illustrative composition, detector band ${BAND[0]}–${BAND[1]} Hz\n`);
    for (const tk of ['unknown', 'known']) {
      const temp = tk === 'known' ? { T: 26, sdT: 1 } : { T: 26, sdT: 3.5 };
      const dg = M.densityGrid(comps, { temp, band: BAND });
      const rho = M.detectedFromPopulation(pi, dg.w);
      const I = M.expectedInfo(dg, rho), ev = M.symEig(I).values;
      const cond = ev[0] > 0 ? ev[ev.length - 1] / ev[0] : Infinity;
      const se = M.covFromInfo(I, 1000).se;
      const sexF = comps.map((c, k) => k).filter(k => comps[k].sex === 'F');
      const cf1000 = M.covFromInfo(I, 1000);
      say(`**Temperature ${tk}** (σ_T = ${tk === 'known' ? '1' : '3.5'} °C). Condition number of the per-detection Fisher information: ${cond.toExponential(1)}; smallest eigenvalue ${ev[0].toExponential(1)}. Female share of detections: SE at N = 1000 = ${f3(M.groupSE(cf1000, sexF))}. Median component SE at N = 1000: ${f3(se.slice().sort((a, b) => a - b)[Math.floor(se.length / 2)])}.`);
      say('');
      say('| N detections | Identifiable groups (SE ≤ 0.10 each) | Number of groups |');
      say('|---|---|---|');
      out[loc][tk] = { cond, partitions: {} };
      for (const N of [100, 1000, 10000]) {
        const part = M.identifiablePartition(dg, rho, N, 0.1);
        out[loc][tk].partitions[N] = part.groups.map(g => g.map(k => comps[k].key));
        const txt = part.groups.map((g, i) => `{${groupLabel(comps, g)}} ${f2(part.se[i])}`).join('; ');
        say(`| ${N.toLocaleString('en')} | ${txt} | ${part.groups.length} of ${comps.length} |`);
      }
      say('');
    }
  }
  return out;
}

// ═══════════════════════════════════════════════════════════════════════════
// synthetic pools from the eval corpus's ground truth (model mismatch built in)
// ═══════════════════════════════════════════════════════════════════════════
// Ground truth (tools/eval/population.js): per-species CV in [4, 8] %, per-
// species temperature coefficient in [1, 2] %/°C, room T ~ N(26, 3²) clipped
// to [18, 34] per detection, males × U(1.3, 1.6), measurement error 0.4 %.
// The estimator uses the catalogue's model (CV 6 %, 1.5 %/°C, σ_T 3.5 °C,
// male × 1.42 ± 0.07): the mismatch is deliberate.
function drawPool(R, comps, pi, nDetected, o = {}) {
  const cum = []; let s = 0; for (const p of pi) { s += p; cum.push(s); }
  const xs = [], truth = [], Ts = [];
  let drawn = 0;
  const Tshared = o.sharedT ?? null;
  while (xs.length < nDetected) {
    const u = R.u() * s; let k = 0; while (k < cum.length - 1 && cum[k] < u) k++;
    const c = comps[k], sp = SPECIES_DB.find(q => q.id === c.id);
    const T = Tshared !== null ? Tshared + (o.withinSdT ?? 0) * R.g() : P.drawTemperature(R);
    let f = P.femaleF0(sp, R, T) * (c.sex === 'M' ? R.range(P.POP.MALE_RATIO[0], P.POP.MALE_RATIO[1]) : 1);
    f *= Math.exp(0.004 * R.g());
    drawn++;
    if (f < BAND[0] || f > BAND[1]) continue;              // not trackable: never detected
    xs.push(Math.log(f)); truth.push(k); Ts.push(T);
  }
  return { xs, truth, Ts, drawn };
}

function partitionStats(comps, groups, pi, est) {
  return groups.map(g => ({ g, truth: g.reduce((a, k) => a + pi[k], 0), est: g.reduce((a, k) => a + est[k], 0) }));
}

function idAccuracy(lik, comps, truth, rho) {
  let sp = 0, ge = 0, sx = 0;
  for (let i = 0; i < truth.length; i++) {
    const post = M.individualPosterior(lik, rho, i);
    const bySp = {}, byGe = {}; let pm = 0;
    post.forEach((p, k) => { bySp[comps[k].id] = (bySp[comps[k].id] || 0) + p; byGe[comps[k].genus] = (byGe[comps[k].genus] || 0) + p; if (comps[k].sex === 'M') pm += p; });
    const arg = (o) => Object.entries(o).sort((a, b) => b[1] - a[1])[0][0];
    const t = comps[truth[i]];
    if (arg(bySp) === t.id) sp++;
    if (arg(byGe) === t.genus) ge++;
    if ((pm > 0.5) === (t.sex === 'M')) sx++;
  }
  const n = truth.length;
  return { species: sp / n, genus: ge / n, sex: sx / n };
}

function expSynthetic(o) {
  const reps = o.reps ?? 40, out = {};
  for (const loc of ['rome', 'accra', 'mumbai']) {
    const comps = M.catalogueComponents(eng, { ids: natives(loc) });
    const pi = populationPi(comps, loc);
    const dgU = M.densityGrid(comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
    out[loc] = [];
    say(`\n## Synthetic pools — ${LOCS[loc].label} (${comps.length} components; ground truth from tools/eval/population.js, estimator = catalogue model; band ${BAND[0]}–${BAND[1]} Hz)\n`);
    say(`${reps} pools per N. Groups = the identifiable partition computed from each pool's own estimate (SE ≤ 0.10 at that N). Error = |estimated − true| population share of each reported group, averaged over groups and pools. Coverage = share of reported groups whose 95 % Gibbs interval contains the truth. Sex = female share of all mosquitoes. Individual top-1 accuracy over all detections, three priors: the app's flat prior, the pool's own estimate (empirical Bayes) and the true composition (oracle).`);
    say('');
    say('| N | Groups reported (median) | Mean abs. error per group | 95 % coverage: statistical / ⊕ ±0.05 systematic | Female share: true / est. ± SE | Species top-1: flat / EB / oracle | Genus top-1: flat / EB / oracle |');
    say('|---|---|---|---|---|---|---|');
    for (const N of [100, 300, 1000, 3000]) {
      const errs = [], covs = [], covsSys = [], ng = [], fem = [], femSE = [], accF = [], accE = [], accO = [];
      let femTrue = 0;
      for (let r = 0; r < reps; r++) {
        const R = rng(seedFrom('synthetic', loc, N, r));
        const pool = drawPool(R, comps, pi, N);
        const lik = M.likMatrix(pool.xs, comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
        const fit = M.em(lik);
        const part = M.identifiablePartition(dgU, fit.rho, N, 0.1);
        const g = M.gibbs(lik, { seed: r + 11, iters: 1000, burn: 300, groups: part.groups.concat([comps.map((c, k) => k).filter(k => comps[k].sex === 'F')]) });
        const piHat = M.toPopulation(fit.rho, lik.w);
        const stats = partitionStats(comps, part.groups, pi, piHat);
        stats.forEach((s, i) => {
          errs.push(Math.abs(s.est - s.truth)); const gi = g.groups[i].pi;
          covs.push(gi.lo <= s.truth && s.truth <= gi.hi ? 1 : 0);
          covsSys.push(gi.lo - SYS <= s.truth && s.truth <= gi.hi + SYS ? 1 : 0);
        });
        ng.push(part.groups.length);
        femTrue = comps.reduce((a, c, k) => a + (c.sex === 'F' ? pi[k] : 0), 0);
        const gf = g.groups[g.groups.length - 1].pi; fem.push(gf.mean); femSE.push(gf.sd);
        const flat = M.detectedFromPopulation(appPrior(comps), lik.w), oracle = M.detectedFromPopulation(pi, lik.w);
        accF.push(idAccuracy(lik, comps, pool.truth, flat)); accE.push(idAccuracy(lik, comps, pool.truth, fit.rho)); accO.push(idAccuracy(lik, comps, pool.truth, oracle));
      }
      const med = ng.slice().sort((a, b) => a - b)[Math.floor(ng.length / 2)];
      const A = (arr, k) => pc(mean(arr.map(a => a[k])));
      const three = (k) => [accF, accE, accO].map(arr => mean(arr.map(x => x[k])));
      const row = { N, groups: med, err: mean(errs), coverage: mean(covs), coverageSys: mean(covsSys), femTrue, femEst: mean(fem), femSE: mean(femSE),
        acc: { species: three('species'), genus: three('genus'), sex: three('sex') } };
      out[loc].push(row);
      say(`| ${N} | ${med} of ${comps.length} | ${f3(row.err)} | ${pc(row.coverage)} / ${pc(row.coverageSys)} | ${f3(femTrue)} / ${f3(row.femEst)} ± ${f3(row.femSE)} | ${A(accF, 'species')} / ${A(accE, 'species')} / ${A(accO, 'species')} | ${A(accF, 'genus')} / ${A(accE, 'genus')} / ${A(accO, 'genus')} |`);
    }
    // what the groups are at N = 1000 (one pool)
    const R = rng(seedFrom('synthetic-show', loc));
    const pool = drawPool(R, comps, pi, 1000);
    const lik = M.likMatrix(pool.xs, comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
    const fit = M.em(lik), piHat = M.toPopulation(fit.rho, lik.w);
    const part = M.identifiablePartition(dgU, fit.rho, 1000, 0.1);
    const g = M.gibbs(lik, { seed: 5, iters: 1500, burn: 300, groups: part.groups });
    say('');
    say(`One pool of 1,000 detections (${pool.drawn} mosquitoes flew; ${pool.drawn - 1000} were outside the band): what would be reported`);
    say('');
    say('| Group | True share (population) | Maximum likelihood | Posterior mean [95 % interval] |');
    say('|---|---|---|---|');
    part.groups.forEach((grp, i) => {
      const t = grp.reduce((a, k) => a + pi[k], 0), e = grp.reduce((a, k) => a + piHat[k], 0), q = g.groups[i].pi;
      say(`| ${groupLabel(comps, grp)} | ${f3(t)} | ${f3(e)} | ${f3(q.mean)} [${f3(q.lo)}–${f3(q.hi)}] |`);
    });
    say('');
  }
  return out;
}

// ═══════════════════════════════════════════════════════════════════════════
// one room-night: a shared unknown temperature
// ═══════════════════════════════════════════════════════════════════════════
function expNight(o) {
  const reps = o.reps ?? 60, loc = 'rome';
  const comps = M.catalogueComponents(eng, { ids: natives(loc) });
  const pi = populationPi(comps, loc);
  say(`\n## One room-night (${LOCS[loc].label} natives): all detections share one unknown temperature (within-night σ 0.5 °C)\n`);
  say(`${reps} nights per row; night temperature ~ N(26, 3²). L1 = Σ|π̂ − π| over the ${comps.length} components (0 = perfect, 2 = disjoint). "Marginal": components widened for an unknown temperature (the app today). "Shared T": temperature estimated jointly with the composition (profile likelihood, prior N(26, 3.5²)). "T known": a thermometer reading ±0.5 °C.`);
  say('');
  say('| Detections per night | L1, marginal | L1, shared T (estimated) | L1, T known | |T̂ − T| (°C), median | T within its 95 % profile interval |');
  say('|---|---|---|---|---|---|');
  const rows = [];
  for (const N of [20, 50, 150]) {
    const a = [], b = [], c = [], te = [], tc = [];
    for (let r = 0; r < reps; r++) {
      const R = rng(seedFrom('night', N, r));
      const T = P.drawTemperature(R);
      const pool = drawPool(R, comps, pi, N, { sharedT: T, withinSdT: 0.5 });
      const l1 = (piHat) => piHat.reduce((s, v, k) => s + Math.abs(v - pi[k]), 0);
      const likM = M.likMatrix(pool.xs, comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
      a.push(l1(M.toPopulation(M.em(likM).rho, likM.w)));
      const sh = M.emSharedT(pool.xs, comps, { band: BAND, sdT: 0.5, step: 0.5 });
      b.push(l1(sh.pi)); te.push(Math.abs(sh.T - T)); tc.push(sh.Tci[0] - 0.25 <= T && T <= sh.Tci[1] + 0.25 ? 1 : 0);
      const likK = M.likMatrix(pool.xs, comps, { temp: { T: T + 0.5 * R.g(), sdT: 0.7 }, band: BAND });
      c.push(l1(M.toPopulation(M.em(likK).rho, likK.w)));
    }
    const medTe = te.slice().sort((x, y) => x - y)[Math.floor(te.length / 2)];
    rows.push({ N, marginal: mean(a), shared: mean(b), known: mean(c), Terr: medTe, Tcov: mean(tc) });
    say(`| ${N} | ${f3(mean(a))} | ${f3(mean(b))} | ${f3(mean(c))} | ${f2(medTe)} | ${pc(mean(tc))} |`);
  }
  say('');
  return rows;
}

// ═══════════════════════════════════════════════════════════════════════════
// data fusion: a trap-survey prior (Dirichlet), right and wrong
// ═══════════════════════════════════════════════════════════════════════════
function expFusion(o) {
  const reps = o.reps ?? 60, loc = 'telaviv';
  const comps = M.catalogueComponents(eng, { ids: natives(loc) });
  const pi = populationPi(comps, loc);
  // a "wrong" survey: the shares of the two dominant species swapped (same sex)
  const swap = { culex_pipiens: 'aedes_albopictus', aedes_albopictus: 'culex_pipiens' };
  const piWrong = comps.map(c => pi[comps.findIndex(d => d.id === (swap[c.id] || c.id) && d.sex === c.sex)]);
  say(`\n## Fusion with a trap survey (${LOCS[loc].label} natives, ${comps.length} components)\n`);
  say(`Prior = Dirichlet(α₀ · ρ_survey) on the detected composition (ρ_survey = the survey's population shares passed through the detector band). α₀ is the survey's weight in "equivalent detections". "Wrong survey": the two dominant species swapped. ${reps} pools per cell; L1 error of the population composition (posterior mean), and species top-1 of individual calls using the posterior mean as prior.`);
  say('');
  say('| N | No survey (α₀ = 0.5 per component) | Right survey, α₀ = 30 | Right survey, α₀ = 300 | Wrong survey, α₀ = 30 | Wrong survey, α₀ = 300 |');
  say('|---|---|---|---|---|---|');
  const rows = [];
  for (const N of [20, 100, 500]) {
    const cells = [];
    for (const [prior, a0] of [[null, 0], [pi, 30], [pi, 300], [piWrong, 30], [piWrong, 300]]) {
      const l1s = [], accs = [];
      for (let r = 0; r < reps; r++) {
        const R = rng(seedFrom('fusion', N, r));
        const pool = drawPool(R, comps, pi, N);
        const lik = M.likMatrix(pool.xs, comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
        const alpha = prior ? M.detectedFromPopulation(prior, lik.w).map(v => Math.max(1e-3, a0 * v)) : 0.5;
        const g = M.gibbs(lik, { seed: r + 3, iters: 600, burn: 200, alpha });
        const piHat = g.pi.map(s => s.mean), rhoHat = g.rho.map(s => s.mean);
        l1s.push(piHat.reduce((s, v, k) => s + Math.abs(v - pi[k]), 0));
        accs.push(idAccuracy(lik, comps, pool.truth, rhoHat).species);
      }
      cells.push({ l1: mean(l1s), acc: mean(accs) });
    }
    rows.push({ N, cells });
    say(`| ${N} | ${cells.map(c => `L1 ${f2(c.l1)}, top-1 ${pc(c.acc)}`).join(' | ')} |`);
  }
  say('');
  return rows;
}

// ═══════════════════════════════════════════════════════════════════════════
// Labelled clips: real sexed single-insect f0 values, pools with known sex ratios
// ═══════════════════════════════════════════════════════════════════════════
const silverman = (v) => { const m = mean(v), s = Math.sqrt(mean(v.map(x => (x - m) ** 2))); const q = (p) => { const a = v.slice().sort((x, y) => x - y); return a[Math.floor(p * (a.length - 1))]; }; return 0.9 * Math.min(s, (q(0.75) - q(0.25)) / 1.34) * Math.pow(v.length, -0.2); };
// KDE reference components (Gaussian kernel, Silverman bandwidth) → a
// likelihood object compatible with em()/gibbs(), and a density grid for
// the expected information.
function kdeLik(xs, refs, band) {
  const K = refs.length, N = xs.length, L = new Float64Array(N * K);
  const lo = band ? Math.log(band[0]) : -Infinity, hi = band ? Math.log(band[1]) : Infinity;
  // With a band: shape = kernel density of the IN-BAND reference points (renormalised
  // to the band), selection w = empirical in-band fraction of the reference (the
  // kernel's spill across the band edge would otherwise bias w).
  const used = refs.map(r => r.filter(m => m >= lo && m <= hi));
  const bw = used.map(silverman);
  const norm = used.map((r, k) => (band ? mean(r.map(m => M.Phi((hi - m) / bw[k]) - M.Phi((lo - m) / bw[k]))) : 1));
  for (let i = 0; i < N; i++) for (let k = 0; k < K; k++) {
    let s = 0; for (const m of used[k]) s += M.npdf(xs[i], m, bw[k]);
    L[i * K + k] = s / used[k].length / norm[k];
  }
  const w = Float64Array.from(refs, (r, k) => used[k].length / r.length);
  // EM/Gibbs use L as the density of a DETECTED observation; w converts ρ → π.
  return { L, N, K, w, nIn: used.map(r => r.length), nRef: refs.map(r => r.length) };
}
function kdeGrid(refs, band, n = 1500) {
  const bw = refs.map(silverman);
  let lo = Math.min(...refs.flat()) - 5 * Math.max(...bw), hi = Math.max(...refs.flat()) + 5 * Math.max(...bw);
  if (band) { lo = Math.max(lo, Math.log(band[0])); hi = Math.min(hi, Math.log(band[1])); }
  const dx = (hi - lo) / (n - 1), xs = Array.from({ length: n }, (_, i) => lo + i * dx);
  const lik = kdeLik(xs, refs, band);
  const G = refs.map((r, k) => Float64Array.from(xs, (x, i) => lik.L[i * refs.length + k]));
  return { G, dx, w: lik.w };
}
const gaussLik = (xs, refs, band) => {
  const comps = refs.map((r, k) => { const m = mean(r); return M.makeComponent(`c${k}`, m, Math.sqrt(mean(r.map(x => (x - m) ** 2)))); });
  return M.likMatrix(xs, comps, { band });
};
// Classify-and-count threshold: where the two reference densities cross
// (equal priors), with the reference set's own true/false positive rates.
function bayesThreshold(refF, refM) {
  const lo = Math.log(550), hi = Math.log(1100), n = 400, grid = Array.from({ length: n }, (_, i) => lo + i * (hi - lo) / (n - 1));
  const gl = kdeLik(grid, [refF, refM]);
  let thr = Math.log(682);
  for (let i = 0; i < n; i++) if (gl.L[i * 2 + 1] > gl.L[i * 2]) { thr = grid[i]; break; }
  return { thr, tpr: refM.filter(x => x > thr).length / refM.length, fpr: refF.filter(x => x > thr).length / refF.length };
}
function binomial(R, n, p) { let k = 0; for (let i = 0; i < n; i++) if (R.u() < p) k++; return k; }
function betaDraw(R, a, b) { const x = M.dirichlet(R, [a, b]); return x[0]; }
function shuffle(R, a) { const b = a.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(R.u() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; }
function resample(R, src, n) { return Array.from({ length: n }, () => src[Math.floor(R.u() * src.length)]); }

function expClips(o) {
  if (!o.clips || !fs.existsSync(o.clips)) { say('\n(clips: no --clips file given; skipped)\n'); return null; }
  const clips = JSON.parse(fs.readFileSync(o.clips, 'utf8')).filter(c => c.f0 !== null && c.f0 > 0);
  const F = clips.filter(c => c.sex === 'F'), Mm = clips.filter(c => c.sex === 'M');
  const reps = o.reps ?? 200, out = {};
  say(`\n## Labelled clips (${o.species}): pools with known sex ratio (${F.length} female, ${Mm.length} male clips with an f0)\n`);

  // F1: random half split (reference / pool source), pools resampled
  say('### F1 — reference and pools from disjoint random halves (same sessions)\n');
  say(`${reps} pools per cell, each resampled from the pool half (each clip male with probability = the true share, i.e. binomial composition); components = kernel density of ln f0 of the reference half per sex. "Classify & count" = share of clips above the reference Bayes threshold; "ACC" = classify & count adjusted by the reference half's error rates. CRLB = Cramér–Rao SE from the reference densities.`);
  say('');
  say('| N | True male share | Mixture: bias / RMSE (CRLB) | 95 % CI coverage, mean width | Classify & count: bias | ACC: bias / RMSE |');
  say('|---|---|---|---|---|---|');
  out.f1 = [];
  for (const N of [10, 30, 100, 300]) for (const p of [0.1, 0.5, 0.8]) {
    const est = [], cov = [], wid = [], ccb = [], acc = [], crlbs = [];
    for (let r = 0; r < reps; r++) {
      const R = rng(seedFrom('clips-f1', r));
      const fS = shuffle(R, F.map(c => Math.log(c.f0))), mS = shuffle(R, Mm.map(c => Math.log(c.f0)));
      const refF = fS.slice(0, fS.length >> 1), poolF = fS.slice(fS.length >> 1), refM = mS.slice(0, mS.length >> 1), poolM = mS.slice(mS.length >> 1);
      const R2 = rng(seedFrom('clips-f1-pool', N, p, r));
      const nM = binomial(R2, N, p), xs = resample(R2, poolM, nM).concat(resample(R2, poolF, N - nM));
      const lik = kdeLik(xs, [refF, refM]);
      const e = M.em(lik).rho[1]; est.push(e - p);
      if (r < 100) { const g = M.gibbs(lik, { seed: r + 1, iters: 800, burn: 200, alpha: 1 }); cov.push(g.rho[1].lo <= p && p <= g.rho[1].hi ? 1 : 0); wid.push(g.rho[1].hi - g.rho[1].lo); }
      const { thr, tpr, fpr } = bayesThreshold(refF, refM);
      const cc = xs.filter(x => x > thr).length / N;
      ccb.push(cc - p); acc.push(Math.min(1, Math.max(0, (cc - fpr) / (tpr - fpr))) - p);
      if (r < 20) crlbs.push(M.covFromInfo(M.expectedInfo(kdeGrid([refF, refM]), [1 - p, p]), N).se[0]);
    }
    const row = { N, p, bias: mean(est), rmse: rms(est), crlb: mean(crlbs), coverage: mean(cov), width: mean(wid), ccBias: mean(ccb), accBias: mean(acc), accRmse: rms(acc) };
    out.f1.push(row);
    say(`| ${N} | ${p} | ${f3(row.bias)} / ${f3(row.rmse)} (${f3(row.crlb)}) | ${pc(row.coverage)}, ${f3(row.width)} | ${f3(row.ccBias)} | ${f3(row.accBias)} / ${f3(row.accRmse)} |`);
  }
  say('');

  // F2: leave sessions out
  say('### F2 — leave sessions out (reference from the other recording sessions)\n');
  const sessions = (arr) => [...new Set(arr.map(c => c.session))];
  // every session with ≥ 20 clips is held out on its own; smaller ones together
  const groupsOf = (arr) => { const n = {}; for (const c of arr) n[c.session] = (n[c.session] || 0) + 1; const big = sessions(arr).filter(s => n[s] >= 20), small = sessions(arr).filter(s => n[s] < 20); return big.map(s => [s]).concat(small.length ? [small] : []); };
  const fGroups = groupsOf(F), mGroups = groupsOf(Mm);
  say(`Pools of N = 200 at a true male share of 0.5, resampled from the held-out female and male sessions; reference densities from all OTHER sessions. ${Math.min(reps, 100)} pools per row.`);
  say('');
  say('| Held-out ♀ sessions | Held-out ♂ session (median f0) | Reference ♂ median f0 | Mixture: estimate (bias) | 95 % CI coverage | Classify & count | Gaussian components: estimate |');
  say('|---|---|---|---|---|---|---|');
  out.f2 = [];
  const medHz = (v) => Math.exp(v.slice().sort((a, b) => a - b)[Math.floor(v.length / 2)]);
  for (const fg of fGroups) for (const mg of mGroups) {
    const ho = (c) => fg.includes(c.session) || mg.includes(c.session);
    const refF = F.filter(c => !ho(c)).map(c => Math.log(c.f0)), refM = Mm.filter(c => !ho(c)).map(c => Math.log(c.f0));
    const poolF = F.filter(c => fg.includes(c.session)).map(c => Math.log(c.f0)), poolM = Mm.filter(c => mg.includes(c.session)).map(c => Math.log(c.f0));
    const est = [], cov = [], cc = [], ge = [];
    const { thr } = bayesThreshold(refF, refM);
    for (let r = 0; r < Math.min(reps, 100); r++) {
      const R = rng(seedFrom('clips-f2', fg.join(), mg.join(), r));
      const nM = binomial(R, 200, 0.5), xs = resample(R, poolM, nM).concat(resample(R, poolF, 200 - nM));
      const lik = kdeLik(xs, [refF, refM]);
      est.push(M.em(lik).rho[1]);
      if (r < 50) { const g = M.gibbs(lik, { seed: r + 1, iters: 600, burn: 200, alpha: 1 }); cov.push(g.rho[1].lo <= 0.5 && 0.5 <= g.rho[1].hi ? 1 : 0); }
      cc.push(xs.filter(x => x > thr).length / 200);
      ge.push(M.em(gaussLik(xs, [refF, refM])).rho[1]);
    }
    const row = { fg: fg.join('+'), mg: mg.join('+'), poolMHz: medHz(poolM), refMHz: medHz(refM), est: mean(est), coverage: mean(cov), cc: mean(cc), gauss: mean(ge) };
    out.f2.push(row);
    say(`| ${fg.length > 2 ? `${fg.length} small sessions` : fg.join(', ')} | ${mg.join(', ')} (${row.poolMHz.toFixed(0)} Hz) | ${row.refMHz.toFixed(0)} Hz | ${f3(row.est)} (${row.est - 0.5 >= 0 ? '+' : ''}${f3(row.est - 0.5)}) | ${pc(row.coverage)} | ${f3(row.cc)} | ${f3(row.gauss)} |`);
  }
  say('');

  // F3: band truncation (the phone detector only tracks 262–900 Hz)
  say(`### F3 — what the phone detector would see: only f0 inside ${BAND[0]}–${BAND[1]} Hz is ever detected\n`);
  say(`Each pool: N mosquitoes fly (each male with probability 0.5); only in-band ones are detected. The reference half gives each sex's in-band fraction w (empirical, with its Beta posterior propagated into the interval). "Naive" = estimated male share among detections; "corrected" = π = (ρ/w)/Σ(ρ/w). ${Math.min(reps, 100)} pools per row.`);
  say('');
  say('| Mosquitoes per pool | Detected (mean) | w♀ / w♂ (reference) | Naive male share | Corrected male share | 95 % coverage (corrected) |');
  say('|---|---|---|---|---|---|');
  out.f3 = [];
  for (const N0 of [100, 400, 1600]) {
    const nv = [], co = [], cv = [], nd = []; let wF = 0, wM = 0;
    for (let r = 0; r < Math.min(reps, 100); r++) {
      const R = rng(seedFrom('clips-f3', r));
      const fS = shuffle(R, F.map(c => Math.log(c.f0))), mS = shuffle(R, Mm.map(c => Math.log(c.f0)));
      const refF = fS.slice(0, fS.length >> 1), poolF = fS.slice(fS.length >> 1), refM = mS.slice(0, mS.length >> 1), poolM = mS.slice(mS.length >> 1);
      const R2 = rng(seedFrom('clips-f3-pool', N0, r));
      const nM = binomial(R2, N0, 0.5), flown = resample(R2, poolM, nM).concat(resample(R2, poolF, N0 - nM));
      const xs = flown.filter(x => x >= Math.log(BAND[0]) && x <= Math.log(BAND[1]));
      nd.push(xs.length);
      const lik = kdeLik(xs, [refF, refM], BAND);
      wF = lik.w[0]; wM = lik.w[1];
      const fit = M.em(lik);
      nv.push(fit.rho[1]); co.push(M.toPopulation(fit.rho, lik.w)[1]);
      if (r < 50) {
        const g = M.gibbs(lik, { seed: r + 1, iters: 600, burn: 200, alpha: 1, keep: true });
        // w itself is estimated from the reference half: draw it from its Beta posterior per sample
        const Rw = rng(seedFrom('clips-f3-w', r)), nIn = lik.nIn, nRef = lik.nRef;
        const ws = g.samples.map(() => nIn.map((k, j) => betaDraw(Rw, k + 0.5, nRef[j] - k + 0.5)));
        const q = M.summarise(g.samples, ws).pi[1];
        cv.push(q.lo <= 0.5 && 0.5 <= q.hi ? 1 : 0);
      }
    }
    const row = { N0, detected: mean(nd), wF, wM, naive: mean(nv), corrected: mean(co), coverage: mean(cv) };
    out.f3.push(row);
    say(`| ${N0} | ${row.detected.toFixed(0)} | ${f3(wF)} / ${f3(wM)} | ${f3(row.naive)} | ${f3(row.corrected)} | ${pc(row.coverage)} |`);
  }
  say('');

  // F4: the app's catalogue as components (misspecified if the clips' population differs)
  say('### F4 — the same pools with the app\'s catalogue as components (no location)\n');
  out.f4 = {};
  for (const [name, ids] of [[`${o.species} only (catalogue ♀ and ♂)`, [o.species]], ['all catalogue species × 2 sexes', null]]) {
    const comps = M.catalogueComponents(eng, ids ? { ids } : {});
    const R = rng(seedFrom('clips-f4', name));
    say(`**Components: ${name}**`);
    say('');
    say('| Pool (all f0-bearing clips, in band) | Estimated composition (top groups, population shares) |');
    say('|---|---|');
    for (const [pn, pool] of [['all females', F], ['50/50 resampled, N = 400', resample(R, Mm, 200).concat(resample(R, F, 200))]]) {
      const xs = pool.map(c => Math.log(c.f0)).filter(x => x >= Math.log(BAND[0]) && x <= Math.log(BAND[1]));
      const lik = M.likMatrix(xs, comps, { temp: { T: 26, sdT: 3.5 }, band: BAND });
      const piHat = M.toPopulation(M.em(lik).rho, lik.w);
      const top = piHat.map((v, k) => [v, comps[k].label]).sort((a, b) => b[0] - a[0]).slice(0, 5).filter(t => t[0] > 0.01);
      out.f4[`${name}|${pn}`] = top;
      say(`| ${pn} (${xs.length} in band) | ${top.map(t => `${t[1]} ${f3(t[0])}`).join('; ')} |`);
    }
    say('');
  }

  // F5: the clips' real females + a synthetic catalogue species at a similar pitch
  say(`### F5 — the clips' real females mixed with synthetic ${o.versus} ♀ (catalogue model)\n`);
  {
    const R = rng(seedFrom('clips-f5'));
    const fS = shuffle(R, F.map(c => Math.log(c.f0)));
    const refF = fS.slice(0, fS.length >> 1), poolF = fS.slice(fS.length >> 1);
    const aeg = M.catalogueComponents(eng, { ids: [o.versus], sexes: ['F'] })[0];
    const ap = M.compAt(aeg, 26, 3.5);
    const refA = Array.from({ length: 2000 }, () => ap.mu + ap.sd * R.g());
    const rows = [];
    for (const N of [100, 1000, 10000]) {
      const est = [];
      for (let r = 0; r < 40; r++) {
        const R2 = rng(seedFrom('clips-f5-pool', N, r));
        const nG = binomial(R2, N, 0.5), xs = resample(R2, poolF, nG).concat(Array.from({ length: N - nG }, () => ap.mu + ap.sd * R2.g()));
        const lik = kdeLik(xs, [refF, refA.slice(0, 600)]);
        est.push(M.em(lik).rho[0]);
      }
      const crlb = M.covFromInfo(M.expectedInfo(kdeGrid([refF, refA.slice(0, 600)]), [0.5, 0.5]), N).se[0];
      rows.push({ N, sd: Math.sqrt(mean(est.map(e => (e - mean(est)) ** 2))), bias: mean(est) - 0.5, crlb });
    }
    out.f5 = rows;
    say(`True share of the clips' females 0.5; 40 pools per N; components = their kernel density vs ${o.versus} ♀ (${Math.exp(ap.mu).toFixed(0)} Hz, σ ${ap.sd.toFixed(3)} at 26 ± 3.5 °C).`);
    say('');
    say('| N | Estimate: bias / SD across pools | CRLB SE |');
    say('|---|---|---|');
    for (const r of rows) say(`| ${r.N.toLocaleString('en')} | ${f3(r.bias)} / ${f3(r.sd)} | ${f3(r.crlb)} |`);
    say('');
  }
  return out;
}

// ═══════════════════════════════════════════════════════════════════════════
function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  const what = a[0] || 'all';
  const o = { reps: opt('--reps', null) ? +opt('--reps') : undefined, clips: opt('--clips', null), species: opt('--species', 'anopheles'), versus: opt('--versus', 'aedes_aegypti') };
  const out = {};
  const t0 = Date.now();
  const run = (name, fn) => { if (what === name || what === 'all') { const t = Date.now(); out[name] = fn(o); console.error(`[${name}] ${((Date.now() - t) / 1000).toFixed(1)} s`); } };
  run('two', expTwo); run('pairs', expPairs); run('catalogue', expCatalogue); run('synthetic', expSynthetic);
  run('night', expNight); run('fusion', expFusion); run('clips', expClips);
  const j = opt('--json', null);
  if (j) fs.writeFileSync(j, JSON.stringify(out, null, 1));
  console.error(`total ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}

if (require.main === module) main();
module.exports = { drawPool, populationPi, natives, kdeLik, kdeGrid, bayesAccuracy, BAND, LOCS };
