#!/usr/bin/env node
'use strict';
// Identification ceiling of the synthetic eval corpus (tools/eval/population.js)
// for a checkout's catalogue and engine — the yardstick for the identification
// floors in tools/eval/thresholds.json (docs/CATALOGUE.md §8).
//   node tools/eval/ceiling.js [--root <checkout>]      (default: this one)
// The corpus draws a female's f0 = freq·(1 + tc·(T − 26))·exp(cv·g), T ~ N(26, 3)
// clipped to [18, 34], with per-species cv ∈ [4, 8] %, tc ∈ [1, 2] %/°C
// (seeded, fixed per species). Species are equally likely ('none' location).
//  • Bayes: the classifier that knows these generative densities exactly
//    (numerical integration over T) — the best any f0-only identifier can do
//    on this corpus.
//  • Engine: the checkout's SpeciesModel posterior on the true f0 (no
//    measurement error, no location, no time of day, default temperature):
//    the expected top-1 the quick eval's 24 trials sample.
const path = require('path');
const a = process.argv.slice(2), i = a.indexOf('--root');
const root = path.resolve(i >= 0 ? a[i + 1] : path.join(__dirname, '..', '..'));
const eng = require('../lib/load-engine')({ root });
const P = require('./population');
const { rng } = require('../lib/dsp');
const DB = eng.SPECIES_DB;
const truth = DB.map(sp => ({ sp, ...P.speciesTruth(sp) }));
// T grid for the clipped normal (point masses at the clips).
const Ts = [], Tw = [];
const phi = (z) => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
function erf(x) { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }
const dT = 0.05;
for (let T = 18; T <= 34 + 1e-9; T += dT) { Ts.push(T); Tw.push(phi((T - 26) / 3) / 3 * dT); }
Tw[0] += Phi((18 - 26) / 3); Tw[Tw.length - 1] += 1 - Phi((34 - 26) / 3);
function dens(t, f) {          // p(f | species) under the corpus
  let s = 0;
  for (let i = 0; i < Ts.length; i++) {
    const mu = Math.log(t.sp.freq * (1 + t.tc * (Ts[i] - 26)));
    const z = (Math.log(f) - mu) / t.cv;
    s += Tw[i] * Math.exp(-z * z / 2) / (t.cv * Math.sqrt(2 * Math.PI) * f);
  }
  return s;
}
const m = new eng.SpeciesModel();
const ctx = { disabled: new Set(), lat: null, lng: null, tod: null };
const R = rng(20261206), N = 2000;
let bS = 0, bG = 0, eS = 0, eG = 0, n = 0;
for (const t of truth) {
  for (let k = 0; k < N; k++) {
    const T = Math.min(34, Math.max(18, 26 + 3 * R.g()));
    const f = P.femaleF0(t.sp, R, T);
    const d = truth.map(u => dens(u, f));
    const iS = d.indexOf(Math.max(...d));
    const g = {}; truth.forEach((u, i) => { g[u.sp.genus] = (g[u.sp.genus] || 0) + d[i]; });
    const gBest = Object.keys(g).reduce((a, b) => g[a] >= g[b] ? a : b);
    bS += truth[iS].sp.id === t.sp.id; bG += gBest === t.sp.genus;
    const post = m.posterior(f, ctx);
    eS += post.post[0].id === t.sp.id; eG += post.genus[0].genus === t.sp.genus;
    n++;
  }
}
const pct = (x) => (100 * x / n).toFixed(1);
console.log(JSON.stringify({ root, n, bayes: { species: pct(bS), genus: pct(bG) }, engine: { species: pct(eS), genus: pct(eG) } }));
