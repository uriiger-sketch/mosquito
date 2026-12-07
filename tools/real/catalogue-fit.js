#!/usr/bin/env node
'use strict';
/*
 * Catalogue refit and claims policy from labelled PUBLIC recordings
 * (docs/CATALOGUE.md). Same clips, f0 and groups as tools/real/benchmark.js
 * (prepareItems; folds from splits.js via benchmark-eval.groupFolds).
 *
 *   node tools/real/catalogue-fit.js [--cache <dir>] [--jobs 2]
 *        [--baseline-root <checkout of the shipped engine>] [--json out.json]
 *
 * 1. Per species × site set ("unit": one species at one site, BioDCASE domains
 *    being sites): a female/male/outlier mixture of ln f0 (fitSet), the male
 *    component at the genus' published male/female ratio (js/species.js
 *    maleRatio), a uniform outlier component over the f0 band, MAP-EM with a
 *    Dirichlet prior that favours females. The LOWER component is the female.
 * 2. Reading rules (docs/CATALOGUE.md §1.1; readUnits). Octave rule
 *    (pre-stated): a unit whose female centre is an octave (±12 %) and > 3 SD
 *    away from its species' other units is flagged; if its own harmonics show
 *    the measured f0 to be its fundamental, the discrepancy is outside the
 *    wingbeat estimate and the unit is left out of the fit (never out of the
 *    scoring). One-mode sex rule: a unit with one mode and no sex labels is
 *    read as females unless only the male reading fits its species.
 * 3. Random effects per catalogue entry: centre = mean of the unit female
 *    centres (ln f0); spread² = mean within-unit female variance + between-unit
 *    variance (method of moments) minus the assumed lab-to-lab temperature
 *    variance (β·SD_LAB)², which the model replaces by its own room-temperature
 *    term. freq = e^centre / (1 + β(T_LAB − T_REF)). Entries without data keep
 *    their literature centre; their spread is widened by the median between-unit
 *    SD of the measured entries.
 * 4. Nested leave-one-site-out: every clip is scored with a catalogue fitted
 *    without its site (HumBug + Abuzz) or domain (BioDCASE). The two bodies are
 *    never pooled (BioDCASE may contain the same recordings), so a fold trains
 *    on its own body only.
 * 5. Claims policy: posterior thresholds for naming a species / a genus chosen
 *    by nested grouped CV (inner folds choose, the outer held-out group scores).
 */
const fs = require('fs');
const path = require('path');
const S = require('./splits');
const E = require('./benchmark-eval');
const D = require('./benchmark-data');

// ── pre-stated constants (docs/CATALOGUE.md §1; changing one is a new analysis) ──
const RULES = {
  MIN_CLIPS: 20,                 // clips with f0 a unit needs to enter the fit
  T_LAB: 27, SD_LAB: 1,          // assumed insectary temperature (°C) and its lab-to-lab SD
  BAND: [250, 1100],             // f0 measurement band (benchmark-f0 TONAL): the outlier component
  PRIOR: { F: 3, M: 1, O: 1 },   // Dirichlet on (female, male, outlier) weights
  MIN_SD: 0.02,                  // floor of a unit's within-unit SD (ln f0)
  OCTAVE_TOL: Math.log(1.12),    // |ln ratio| within ±12 % of ln 2 …
  OCTAVE_Z: 3, OCTAVE_MIN_SD: 0.05, //  … and > 3 SD (≥ 0.05) from the other units' median
  HARM_MAJORITY: 0.5,            // > half the unit's clips with H2 > H1 or a line at f0/2 → estimator octave error
  ONE_MODE_SHARE: 0.2,           // minor mixture component below this share: a one-mode unit (cannot tell its own sex)
  SEXED_MIN: 0.5,                // units with at least this share of sex-labelled clips are never re-read
  TARGET_PRECISION: 0.80, MIN_COVERAGE: 0.05,
  GRID: Array.from({ length: 50 }, (_, i) => +(0.50 + 0.01 * i).toFixed(2)).concat([0.995]),
};

// Dataset species (benchmark-data albert9 names) → catalogue entry they fit.
const ENTRY = {
  'Anopheles gambiae': 'anopheles', 'Anopheles arabiensis': 'anopheles', 'Anopheles stephensi': 'anopheles_stephensi',
  'Aedes aegypti': 'aedes_aegypti', 'Aedes albopictus': 'aedes_albopictus',
  'Culex quinquefasciatus': 'culex', 'Culex pipiens': 'culex_pipiens',
};

const LN2PI = Math.log(2 * Math.PI);
const lnN = (x, m, s) => -0.5 * LN2PI - Math.log(s) - 0.5 * ((x - m) / s) ** 2;
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const variance = (v) => { const m = mean(v); return v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1); };

// ── 1. mixture of one unit ───────────────────────────────────────────────
// xs: ln f0; known[i]: 'female' | 'male' | null (sexed clips keep their sex);
// rho = ln(male/female ratio); sdR = MALE_RATIO_SD. Several starts; the best
// log-posterior wins (a one-sex unit: the Dirichlet prior makes it female).
function fitSet(xs, known, rho, sdR, R = RULES) {
  const n = xs.length, lo = Math.log(R.BAND[0]), hi = Math.log(R.BAND[1]), lnU = -Math.log(hi - lo);
  const q = (p) => E.quantile(xs, p), med = q(0.5);
  const mad = 1.4826 * E.quantile(xs.map(x => Math.abs(x - med)), 0.5);
  const a = R.PRIOR;
  let best = null;
  for (const [mu0, pf0] of [[med, 0.8], [q(0.25), 0.6], [q(0.1), 0.5], [med - rho, 0.2]]) {
    let mu = mu0, s = Math.min(0.15, Math.max(R.MIN_SD, mad)), pF = pf0, pO = 0.05, pM = 1 - pF - pO, lp = -Infinity, rF, rM, rO;
    for (let it = 0; it < 1000; it++) {
      const sM = Math.sqrt(s * s + sdR * sdR);
      let ll = 0, nF = 0, nM = 0, nO = 0, wx = 0, ww = 0;
      rF = new Float64Array(n); rM = new Float64Array(n); rO = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const x = xs[i];
        let f = known[i] === 'male' ? 0 : pF * Math.exp(lnN(x, mu, s));
        let m = known[i] === 'female' ? 0 : pM * Math.exp(lnN(x, mu + rho, sM));
        const o = x >= lo && x <= hi ? pO * Math.exp(lnU) : 0;
        const t = f + m + o || 1e-300;
        ll += Math.log(t); rF[i] = f / t; rM[i] = m / t; rO[i] = o / t;
        nF += rF[i]; nM += rM[i]; nO += rO[i];
        wx += rF[i] * x / (s * s) + rM[i] * (x - rho) / (sM * sM); ww += rF[i] / (s * s) + rM[i] / (sM * sM);
      }
      const lpNew = ll + (a.F - 1) * Math.log(pF) + (a.M - 1) * Math.log(Math.max(pM, 1e-300)) + (a.O - 1) * Math.log(Math.max(pO, 1e-300));
      const tot = n + a.F + a.M + a.O - 3;
      pF = (nF + a.F - 1) / tot; pM = (nM + a.M - 1) / tot; pO = (nO + a.O - 1) / tot;
      pF = Math.max(pF, 1e-9); pM = Math.max(pM, 1e-9); pO = Math.max(pO, 1e-9);
      if (ww > 0) mu = wx / ww;
      // Female spread from the female clips; from the male clips (less the ratio
      // spread) when a unit has almost no females.
      let sf = 0; for (let i = 0; i < n; i++) sf += rF[i] * (xs[i] - mu) ** 2;
      if (nF >= 5) s = Math.sqrt(sf / nF);
      else { let sm = 0; for (let i = 0; i < n; i++) sm += rM[i] * (xs[i] - mu - rho) ** 2; s = Math.sqrt(Math.max(0, sm / Math.max(nM, 1e-9) - sdR * sdR)); }
      s = Math.max(R.MIN_SD, s);
      if (Math.abs(lpNew - lp) < 1e-9) { lp = lpNew; break; }
      lp = lpNew;
    }
    let nF = 0, nM = 0, nO = 0; for (let i = 0; i < n; i++) { nF += rF[i]; nM += rM[i]; nO += rO[i]; }
    const r = { mu, s, pF, pM, pO, nF, nM, nO, lp, n };
    if (!best || r.lp > best.lp + 1e-9) best = r;
  }
  return best;
}

// ── 2. harmonic evidence for a flagged unit (reads its audio) ─────────────
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const k = i + j + len / 2, vr = re[k] * cr - im[k] * ci, vi = re[k] * ci + im[k] * cr;
        re[k] = re[i + j] - vr; im[k] = im[i + j] - vi; re[i + j] += vr; im[i + j] += vi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}
// Level (dB over the median of ±150 Hz) of the strongest bin within ±3 % of f,
// in the clip's mean power spectrum (Blackman, ≈ 0.5 s frames, half hop).
function harmonicLevels(x, sr, f0) {
  const N = 1 << Math.ceil(Math.log2(sr * 0.5)), acc = new Float64Array(N / 2), re = new Float64Array(N), im = new Float64Array(N);
  for (let st = 0; st + N <= x.length; st += N >> 1) {
    for (let i = 0; i < N; i++) { re[i] = x[st + i] * (0.42 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)) + 0.08 * Math.cos(4 * Math.PI * i / (N - 1))); im[i] = 0; }
    fft(re, im);
    for (let i = 0; i < N / 2; i++) acc[i] += re[i] * re[i] + im[i] * im[i];
  }
  const df = sr / N;
  const level = (f) => {
    if (f >= sr / 2 - 50) return NaN;
    const i0 = Math.round(f * 0.97 / df), i1 = Math.round(f * 1.03 / df), w = Math.round(150 / df);
    let mx = 0; for (let i = i0; i <= i1; i++) mx = Math.max(mx, acc[i]);
    const nb = []; for (let i = Math.max(1, i0 - w); i < Math.min(acc.length, i1 + w); i++) if (i < i0 || i > i1) nb.push(acc[i]);
    nb.sort((p, q) => p - q);
    return 10 * Math.log10(mx / (nb[nb.length >> 1] || 1e-30));
  };
  return { h1: level(f0), h2: level(2 * f0), half: level(f0 / 2) };
}
const _harm = new Map();
function harmonicEvidence(unit) {
  if (_harm.has(unit.key)) return _harm.get(unit.key);
  let n = 0, sub = 0; const h1 = [], h2 = [], half = [];
  for (const it of unit.items) {
    const t = it.load(); if (!t.x || !t.x.length) continue;
    const L = harmonicLevels(t.x, t.sr, it.f0);
    n++; h1.push(L.h1); h2.push(L.h2); half.push(L.half);
    if (L.h2 > L.h1 || L.half >= 6) sub++;
  }
  const med = (v) => E.quantile(v.filter(Number.isFinite), 0.5);
  const r = { clips: n, fracSubharmonic: n ? sub / n : NaN, h1Db: med(h1), h2Db: med(h2), halfDb: med(half) };
  r.estimatorOctave = r.fracSubharmonic > RULES.HARM_MAJORITY;
  _harm.set(unit.key, r);
  return r;
}

// ── units ────────────────────────────────────────────────────────────────
const unitSite = (it) => (it.dataset === 'biodcase' ? 'BioDCASE ' + it.site : it.site);
const bodyOf = (it) => (it.dataset === 'biodcase' ? 'BioDCASE' : 'HumBug+Abuzz');
function makeUnits(items, eng) {
  const by = new Map();
  for (const it of items) {
    const sp = D.albert9(it.label);
    if (!it.f0 || !sp || !ENTRY[sp]) continue;
    const key = `${sp} | ${unitSite(it)}`;
    if (!by.has(key)) by.set(key, { key, species: sp, entry: ENTRY[sp], site: unitSite(it), group: it.site, body: bodyOf(it), items: [] });
    by.get(key).items.push(it);
  }
  const units = [...by.values()].filter(u => u.items.length >= RULES.MIN_CLIPS);
  for (const u of units) {
    const e = eng.SPECIES_DB.find(s => s.id === u.entry);
    u.rho = Math.log(e.maleRatio ?? eng.WINGBEAT_MODEL.MALE_RATIO);
    u.fit = fitSet(u.items.map(it => Math.log(it.f0)), u.items.map(it => it.sex || null), u.rho, eng.WINGBEAT_MODEL.MALE_RATIO_SD);
    u.recordings = new Set(u.items.map(it => it.recording)).size;
    u.sexed = u.items.filter(it => it.sex).length / u.items.length;
    // Sampling variance of the female centre: one value per recording where
    // recordings are known (clips of a recording are not independent); per
    // clip for BioDCASE, whose source recordings are not identified.
    const nEff = u.body === 'BioDCASE' ? Math.max(1, u.fit.nF) : Math.max(1, Math.min(u.fit.nF, u.recordings));
    u.se2 = u.fit.s ** 2 / nEff;
  }
  return units;
}

// The per-unit reading rules over a set of units (per catalogue entry), each
// unit judged against the median of its species' OTHER units in the set
// (robust SD = 1.4826 × MAD of their ln centres, floored at OCTAVE_MIN_SD):
//  · octave rule (§1.1): |d| within ±12 % of an octave and > 3 SD → the unit's
//    harmonics decide: estimator octave error → corrected by ln 2; otherwise
//    the discrepancy is not the estimator's → the unit is left out of the fit;
//  · one-mode sex rule (§1.1; added after the first fit, before any validation
//    number was read): an unsexed unit whose minor mixture component holds
//    < ONE_MODE_SHARE of its clips cannot tell its own sex. It is read as
//    females (the prior) unless that reading is > 3 SD above the others while
//    the male reading (centre − ln ratio) is within 3 SD: then as males.
// Returns { kept, flags }; the units themselves are not modified.
function readUnits(units, log = null) {
  const kept = [], flags = [];
  for (const u of units) {
    const others = units.filter(v => v.entry === u.entry && v !== u).map(v => v.fit.mu);
    let unit = u, flag = null;
    if (others.length >= 2) {
      const m = E.quantile(others, 0.5), sd = Math.max(RULES.OCTAVE_MIN_SD, 1.4826 * E.quantile(others.map(x => Math.abs(x - m)), 0.5));
      const d = u.fit.mu - m, z = RULES.OCTAVE_Z * sd;
      const f = u.fit, minor = Math.min(f.nF, f.nM) / f.n;
      if (Math.abs(Math.abs(d) - Math.LN2) <= RULES.OCTAVE_TOL && Math.abs(d) > z) {
        const h = harmonicEvidence(u);
        flag = { key: u.key, rule: 'octave', ratio: Math.exp(d), sdOthers: sd, harmonic: h, action: h.estimatorOctave ? 'corrected' : 'excluded' };
        unit = flag.action === 'excluded' ? null : { ...u, fit: { ...f, mu: f.mu - Math.sign(d) * Math.LN2 } };
      } else if (u.sexed < RULES.SEXED_MIN && minor < RULES.ONE_MODE_SHARE && d > z && Math.abs(d - u.rho) <= z) {
        flag = { key: u.key, rule: 'one-mode sex', ratio: Math.exp(d), sdOthers: sd, maleZ: (d - u.rho) / sd, action: 'read as males' };
        unit = { ...u, fit: { ...f, mu: f.mu - u.rho } };
      }
    }
    if (flag) { flags.push(flag); if (log) log(u, flag); }
    if (unit) kept.push(unit);
  }
  return { kept, flags };
}

// ── 3. random effects → catalogue ────────────────────────────────────────
function fitCatalogue(unitsIn, eng, { readRules = true } = {}) {
  const W = eng.WINGBEAT_MODEL, beta = W.TEMP_COEF, units = readRules ? readUnits(unitsIn).kept : unitsIn;
  const per = {};
  for (const u of units) (per[u.entry] = per[u.entry] || []).push(u);
  const est = {};
  for (const [id, us] of Object.entries(per)) {
    const mus = us.map(u => u.fit.mu), within2 = mean(us.map(u => u.fit.s ** 2));
    const tau2raw = us.length >= 2 ? Math.max(0, variance(mus) - mean(us.map(u => u.se2))) : null;
    est[id] = { units: us.map(u => u.key), k: us.length, centre: mean(mus), within2, tau2raw };
  }
  const multi = Object.values(est).filter(e => e.tau2raw !== null);
  const adj = (t2) => Math.max(0, t2 - (beta * RULES.SD_LAB) ** 2);
  const tauMed = multi.length ? E.quantile(multi.map(e => Math.sqrt(adj(e.tau2raw))), 0.5) : 0.1;
  const db = eng.SPECIES_DB.map(sp0 => {
    const sp = { ...sp0 }, e = est[sp.id];
    if (e) {
      const tau2 = e.tau2raw === null ? tauMed ** 2 : adj(e.tau2raw);
      const cv = Math.sqrt(e.within2 + tau2);
      sp.freq = Math.round(Math.exp(e.centre) / (1 + beta * (RULES.T_LAB - W.T_REF)));
      sp.freqSigma = Math.round(sp.freq * cv * 10) / 10;
      Object.assign(e, { tau: Math.sqrt(tau2), tauFromMedian: e.tau2raw === null, cv, within: Math.sqrt(e.within2) });
      sp.fitted = true;
    } else {
      // The LITERATURE values (js/species.js freqLit; CV the model's
      // literature mid-range), never a refit stored in the catalogue: a fold
      // without units of an entry must not see the full-data fit.
      const cv0 = W.CV;
      sp.freq = sp0.freqLit ?? sp0.freq;
      sp.freqSigma = Math.round(sp.freq * Math.sqrt(cv0 * cv0 + tauMed * tauMed) * 10) / 10;
      sp.fitted = false;
    }
    const c = sp.freqSigma / sp.freq;
    sp.freqRange = [Math.round(sp.freq * Math.exp(-c)), Math.round(sp.freq * Math.exp(c))];
    return sp;
  });
  return { db, est, tauMedian: tauMed };
}

// ── models and scoring ──────────────────────────────────────────────────
function modelFor(eng, db) {
  const m = new eng.SpeciesModel();
  if (db) m.species = db.map(sp => m._params(sp, m.M.T_MEAN, m.M.T_SD));
  return m;
}
// The app's posterior with every species enabled and no location (open set),
// plus a diagnostic closed-set variant: only the catalogue entries the public
// data measure (ENTRY) enabled, as if a location prior had removed the rest.
const MEASURED = new Set(Object.values(ENTRY));
function score(model, f0, cfg) {
  const one = (disabled) => {
    const p = model.posterior(f0, { disabled, lat: null, lng: null, tod: null });
    return { sp: p.post[0].id, spP: p.post[0].p, genus: p.genus[0].genus, genusP: p.genus[0].p, maleP: p.maleP,
             reportable: f0 >= cfg.F_LO && f0 <= cfg.F_HI && p.zMin <= 3.5 };
  };
  const s = one(new Set());
  s.closed = one(new Set(model.species.map(q => q.sp.id).filter(id => !MEASURED.has(id))));
  return s;
}

// Out-of-fold scores: each clip scored with a catalogue fitted without the
// groups in `exclude(g)` for its group g (body-internal; splits.js folds).
function oofScores(items, units, eng, cfg, groupKey, extraExclude = null) {
  const folds = E.groupFolds(items, groupKey);
  if (!E.foldsRespectGroups(items, groupKey, folds)) throw new Error('fold leaks a group');
  const out = new Array(items.length);
  const cats = {};
  for (const f of folds) {
    const drop = new Set([f.group, ...(extraExclude ? extraExclude : [])]);
    const train = units.filter(u => !drop.has(u.group));
    const cat = fitCatalogue(train, eng);
    cats[f.group] = cat;
    const model = modelFor(eng, cat.db);
    for (const i of f.test) out[i] = score(model, items[i].f0, cfg);
  }
  return { scores: out, folds, cats };
}

// ── evaluation tables ────────────────────────────────────────────────────
const TASKS = {
  genus: { sel: it => !!it.genus, truth: it => it.genus, pred: s => s.genus },
  species: { sel: it => !!D.catalogueFor(it.label), truth: it => D.catalogueFor(it.label)[0],
             pred: (s, it) => (D.catalogueFor(it.label).includes(s.sp) ? D.catalogueFor(it.label)[0] : s.sp) },
};
function baccCI(items, truth, pred, keyFn, B = 1000) {
  const stat = (idx) => E.scoreLabels(idx.map(i => truth[i]), idx.map(i => pred[i])).bacc;
  return E.clusterBootstrap(items, keyFn, stat, { B });
}
function taskScores(items, scores, task, keyFn) {
  const idx = items.map((_, i) => i).filter(i => task.sel(items[i]));
  const its = idx.map(i => items[i]), truth = idx.map(i => task.truth(items[i])), pred = idx.map(i => task.pred(scores[i], items[i]));
  const s = E.scoreLabels(truth, pred);
  return { n: s.n, k: s.k, acc: s.acc, bacc: s.bacc, ci: baccCI(its, truth, pred, keyFn), recall: s.recall };
}
function fittedComparator(items, task, keyFn) {
  const its = items.filter(task.sel), lab = (it) => task.truth(it);
  const r = E.logoFitted(its, lab, keyFn);
  const truth = its.map(lab), pred = r.pred.map(p => (p === null ? '(none)' : p));
  const s = E.scoreLabels(truth, pred);
  return { n: s.n, k: s.k, bacc: s.bacc, ci: baccCI(its, truth, pred, keyFn) };
}

// ── 5. claims policy ────────────────────────────────────────────────────
// Class-balanced precision and coverage of "claim when score ≥ θ": every true
// class (dataset species, or genus) carries the same total weight, so a lab's
// over-recorded species cannot buy precision. Raw values too.
function claimStats(rows, level, theta) {
  const cls = level === 'species' ? (r) => r.speciesLabel : (r) => r.genus;
  const count = new Map(); for (const r of rows) count.set(cls(r), (count.get(cls(r)) || 0) + 1);
  let wAll = 0, wClaim = 0, wOk = 0, nClaim = 0, nOk = 0;
  for (const r of rows) {
    const w = 1 / count.get(cls(r)); wAll += w;
    const p = level === 'species' ? r.s.spP : r.s.genusP;
    if (p < theta) continue;
    const ok = level === 'species' ? r.okSpecies : r.okGenus;
    wClaim += w; nClaim++; if (ok) { wOk += w; nOk++; }
  }
  return { theta, precision: wClaim ? wOk / wClaim : NaN, coverage: wAll ? wClaim / wAll : 0,
           rawPrecision: nClaim ? nOk / nClaim : NaN, rawCoverage: rows.length ? nClaim / rows.length : 0, claims: nClaim };
}
function chooseTheta(rows, level) {
  for (const t of RULES.GRID) {
    const c = claimStats(rows, level, t);
    if (c.coverage < RULES.MIN_COVERAGE) return null;          // coverage only falls as θ rises
    if (c.precision >= RULES.TARGET_PRECISION) return t;
  }
  return null;
}
function claimRows(items, scores) {
  const rows = [];
  items.forEach((it, i) => {
    const s = scores[i];
    if (!s || !s.reportable || !it.genus) return;
    const cat = D.catalogueFor(it.label);
    rows.push({ it, s, genus: it.genus, speciesLabel: D.albert9(it.label) || it.label,
                okGenus: s.genus === it.genus, okSpecies: !!cat && cat.includes(s.sp) });
  });
  return rows;
}

function claimsCV(items, units, eng, cfg, keyFn) {
  // Outer: the clip's group held out (scores from the catalogue fitted without it).
  const outer = oofScores(items, units, eng, cfg, keyFn);
  const res = {};
  for (const level of ['species', 'genus']) {
    const perFold = [], heldRows = [];
    for (const f of outer.folds) {
      // Inner: the remaining groups' clips, each scored without its own group
      // AND without the outer group; θ chosen on those.
      const inIdx = f.train;
      const inItems = inIdx.map(i => items[i]);
      const inner = oofScores(inItems, units, eng, cfg, keyFn, [f.group]);
      const theta = chooseTheta(claimRows(inItems, inner.scores), level);
      const testRows = claimRows(f.test.map(i => items[i]), f.test.map(i => outer.scores[i]));
      for (const r of testRows) { r.theta = theta; heldRows.push(r); }
      perFold.push({ group: f.group, theta, n: testRows.length });
    }
    // Held-out, pooled: a row is claimed if its fold's θ exists and it is reached.
    const pooled = (rows) => {
      const cls = level === 'species' ? (r) => r.speciesLabel : (r) => r.genus;
      const count = new Map(); for (const r of rows) count.set(cls(r), (count.get(cls(r)) || 0) + 1);
      let wAll = 0, wClaim = 0, wOk = 0, nClaim = 0, nOk = 0;
      for (const r of rows) {
        const w = 1 / count.get(cls(r)); wAll += w;
        const p = level === 'species' ? r.s.spP : r.s.genusP;
        if (r.theta === null || p < r.theta) continue;
        const ok = level === 'species' ? r.okSpecies : r.okGenus;
        wClaim += w; nClaim++; if (ok) { wOk += w; nOk++; }
      }
      return { precision: wClaim ? wOk / wClaim : NaN, coverage: wAll ? wClaim / wAll : 0, rawPrecision: nClaim ? nOk / nClaim : NaN, rawCoverage: rows.length ? nClaim / rows.length : 0, claims: nClaim, n: rows.length };
    };
    const held = pooled(heldRows);
    const boot = (stat) => E.clusterBootstrap(heldRows, r => keyFn(r.it), (idx) => stat(pooled(idx.map(i => heldRows[i]))), { B: 1000 });
    held.precisionCI = boot(p => p.precision);
    held.coverageCI = boot(p => p.coverage);
    // The threshold to ship: the same choice on every group's out-of-fold scores.
    const allRows = claimRows(items, outer.scores);
    const shipTheta = chooseTheta(allRows, level);
    const curve = RULES.GRID.filter((_, i) => i % 5 === 0 || i === RULES.GRID.length - 1).map(t => claimStats(allRows, level, t));
    res[level] = { perFold, heldOut: held, shipTheta, curveOOF: curve,
                   met: Number.isFinite(held.precision) && held.precision >= RULES.TARGET_PRECISION && held.coverage >= RULES.MIN_COVERAGE };
  }
  return res;
}

// ── main ────────────────────────────────────────────────────────────────
const pct = (v) => (Number.isFinite(v) ? (100 * v).toFixed(1) : '—');
const ci = (c) => (c ? `${pct(c.lo)}–${pct(c.hi)}` : 'n/a');

async function main() {
  const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
  const B = require('./benchmark');
  const loadEngine = require('../lib/load-engine');
  const eng = loadEngine();
  const cfg = new eng.MosquitoClassifier({ sampleRate: 44100, fftSize: 8192 }).cfg;
  const names = 'humbugdb-github,humbug-platform,humbug-culex,biodcase,abuzz'.split(',');
  const { items: all, notes } = await B.prepareItems({ names, cap: 500, capped: ['biodcase'], jobs: +opt('--jobs', 2) });
  const say = (...a) => console.log(a.join(' '));
  say('# Catalogue refit and claims policy — tools/real/catalogue-fit.js\n');
  for (const n of notes) say(`- ${n}`);
  say(`- rules: ${JSON.stringify({ ...RULES, GRID: `${RULES.GRID[0]}…${RULES.GRID[RULES.GRID.length - 1]}` })}`);
  say(`- male model (js/species.js): ratio by genus ${JSON.stringify(Object.fromEntries(eng.SPECIES_DB.map(s => [s.genus, s.maleRatio])))}, MALE_RATIO_SD ${eng.WINGBEAT_MODEL.MALE_RATIO_SD}`);
  // Albert's nine species, the two bodies never pooled.
  const nine = all.filter(it => it.f0 && D.albert9(it.label) && it.sensor !== 'optical');
  const bodies = { 'HumBug+Abuzz': nine.filter(it => it.dataset !== 'biodcase'), BioDCASE: nine.filter(it => it.dataset === 'biodcase') };
  const siteKey = (it) => it.site;
  const units = makeUnits(nine, eng);

  say('\n## 1. Units (species × site): female/male/outlier mixtures\n');
  say('| unit | clips | recordings | sex-labelled | female centre Hz | within SD (ln) | male share | outlier share | male centre Hz |');
  say('|---|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const u of units.slice().sort((a, b) => (a.key < b.key ? -1 : 1))) {
    const f = u.fit;
    say(`| ${u.key} | ${f.n} | ${u.body === 'BioDCASE' ? '—' : u.recordings} | ${pct(u.sexed)} % | ${Math.exp(f.mu).toFixed(0)} | ${f.s.toFixed(3)} | ${pct(f.nM / f.n)} | ${pct(f.nO / f.n)} | ${Math.exp(f.mu + u.rho).toFixed(0)} |`);
  }
  say('\nThe LOWER component is the female: males beat faster than females of the same species (male/female ratio 1.4–1.6 in every genus measured; js/species.js). A one-mode unit cannot tell its own sex (the one-mode sex rule, §2; docs/CATALOGUE.md §1.1).');
  const small = [...new Set(nine.filter(it => ENTRY[D.albert9(it.label)]).map(it => `${D.albert9(it.label)} | ${unitSite(it)}`))].filter(k => !units.some(u => u.key === k));
  say(`\nBelow ${RULES.MIN_CLIPS} clips, not fitted (still scored): ${small.join('; ') || 'none'}.`);

  say('\n## 2. Reading rules: octave rule and one-mode sex rule (all units)\n');
  const { flags } = readUnits(units);
  if (!flags.length) say('No unit flagged.');
  for (const fl of flags) {
    const u = units.find(v => v.key === fl.key);
    if (fl.rule === 'octave') {
      const h = fl.harmonic;
      say(`- octave rule — ${u.key}: female centre ${Math.exp(u.fit.mu).toFixed(0)} Hz = ${fl.ratio.toFixed(2)} × the median of the species' other units (their robust SD ${fl.sdOthers.toFixed(3)}). Harmonics of its clips: H1 ${h.h1Db.toFixed(1)} dB, H2 ${h.h2Db.toFixed(1)} dB over the local median, f0/2 ${h.halfDb.toFixed(1)} dB; ${pct(h.fracSubharmonic)} % of ${h.clips} clips look like a sub-harmonic pick (rule: > ${pct(RULES.HARM_MAJORITY)} % → estimator octave error) → ${fl.action}.`);
    } else {
      say(`- one-mode sex rule — ${u.key}: one mode at ${Math.exp(u.fit.mu).toFixed(0)} Hz = ${fl.ratio.toFixed(2)} × the median of the species' other units (> ${RULES.OCTAVE_Z} × their robust SD ${fl.sdOthers.toFixed(3)}); as males it sits ${fl.maleZ.toFixed(1)} SD from them → ${fl.action} (female centre ${Math.exp(u.fit.mu - u.rho).toFixed(0)} Hz).`);
    }
  }

  say('\n## 3. Refit catalogue (all public units; females at T_REF = 26 °C)\n');
  const full = fitCatalogue(units, eng);
  say('| entry | units | female centre at T_LAB, Hz | freq at 26 °C | within SD | between SD (adj.) | total CV | freqSigma | band ±1σ | literature freq / CV (the earlier catalogue) |');
  say('|---|---:|---:|---:|---:|---:|---:|---:|---|---|');
  for (const sp of full.db) {
    const e = full.est[sp.id], old = eng.SPECIES_DB.find(s => s.id === sp.id);
    say(`| ${sp.id} | ${e ? e.k : 0} | ${e ? Math.exp(e.centre).toFixed(0) : '—'} | **${sp.freq}** | ${e ? e.within.toFixed(3) : '—'} | ${e ? e.tau.toFixed(3) + (e.tauFromMedian ? ' (median)' : '') : '—'} | ${(sp.freqSigma / sp.freq).toFixed(3)} | ${sp.freqSigma} | ${sp.freqRange.join('–')} | ${old.freqLit ?? old.freq} / ${eng.WINGBEAT_MODEL.CV.toFixed(3)} |`);
  }
  say(`\nMedian between-unit SD of the measured entries (used for entries without data, and for an entry with one unit): ${full.tauMedian.toFixed(3)}.`);
  // Sensitivity: each body alone; the reading rules off.
  const sens = {};
  for (const [name, us] of [['HumBug+Abuzz only', units.filter(u => u.body !== 'BioDCASE')], ['BioDCASE only', units.filter(u => u.body === 'BioDCASE')]]) sens[name] = fitCatalogue(us, eng);
  sens['reading rules off'] = fitCatalogue(units, eng, { readRules: false });
  say('\nSensitivity (freq at 26 °C / total CV):\n');
  say(`| entry | all units | ${Object.keys(sens).join(' | ')} |`);
  say(`|---|---|${Object.keys(sens).map(() => '---').join('|')}|`);
  for (const sp of full.db.filter(s => s.fitted)) say(`| ${sp.id} | ${sp.freq} / ${(sp.freqSigma / sp.freq).toFixed(3)} | ${Object.values(sens).map(c => { const q = c.db.find(s => s.id === sp.id); return q.fitted ? `${q.freq} / ${(q.freqSigma / q.freq).toFixed(3)}` : '— (no unit)'; }).join(' | ')} |`);

  // Data check of the male model (not used for anything): units with a clear
  // second component, the ratio a free fit would give.
  say('\nMale model check (not fitted to it): units with ≥ 20 % male share, female/male centres from the fixed-ratio mixture; a free ratio fit per unit:');
  for (const u of units) {
    if (u.fit.nM / u.fit.n < 0.2 || u.fit.nF / u.fit.n < 0.2) continue;
    let best = null;
    for (let r = 1.2; r <= 1.8001; r += 0.01) { const f = fitSet(u.items.map(it => Math.log(it.f0)), u.items.map(it => it.sex || null), Math.log(r), eng.WINGBEAT_MODEL.MALE_RATIO_SD); if (!best || f.lp > best.lp) best = { r, lp: f.lp }; }
    say(`- ${u.key}: female ${Math.exp(u.fit.mu).toFixed(0)} Hz, male share ${pct(u.fit.nM / u.fit.n)} %; free-ratio maximum ${best.r.toFixed(2)} (literature ${Math.exp(u.rho).toFixed(2)})`);
  }

  // ── 4. nested leave-one-group-out ──
  say('\n## 4. Nested leave-one-site-out validation (no location; temperature unknown)\n');
  const baseRoot = opt('--baseline-root', null);
  const baseEng = baseRoot ? loadEngine({ root: path.resolve(baseRoot) }) : null;
  const summary = { rules: RULES, units: units.map(u => ({ key: u.key, entry: u.entry, body: u.body, clips: u.fit.n, recordings: u.body === 'BioDCASE' ? null : u.recordings,
    sexLabelled: u.sexed, femaleHz: Math.exp(u.fit.mu), withinSD: u.fit.s, maleShare: u.fit.nM / u.fit.n, outlierShare: u.fit.nO / u.fit.n,
    rule: flags.find(f => f.key === u.key) || null })),
    catalogue: full.db.map(sp => ({ id: sp.id, freq: sp.freq, freqSigma: sp.freqSigma, freqRange: sp.freqRange, fitted: sp.fitted, ...(full.est[sp.id] || {}) })),
    tauMedian: full.tauMedian, sensitivity: Object.fromEntries(Object.entries(sens).map(([k, c]) => [k, c.db.filter(s => s.fitted).map(s => ({ id: s.id, freq: s.freq, cv: s.freqSigma / s.freq }))])),
    validation: {}, claims: {} };
  say('| body | task | species enabled | K | shipped catalogue | refit catalogue (nested) | fitted f0-only (LOSO) | chance |');
  say('|---|---|---|---:|---|---|---|---:|');
  const baseCfg = baseEng ? new baseEng.MosquitoClassifier({ sampleRate: 44100, fftSize: 8192 }).cfg : null;
  const baseModel = baseEng ? modelFor(baseEng, null) : null;
  const perBody = {};
  for (const [bname, its] of Object.entries(bodies)) {
    const bodyUnits = units.filter(u => u.body === bname);
    const oof = oofScores(its, bodyUnits, eng, cfg, siteKey);
    const baseScores = baseEng ? its.map(it => score(baseModel, it.f0, baseCfg)) : null;
    perBody[bname] = { oof, baseScores };
    summary.validation[bname] = {};
    for (const [tk, task] of Object.entries(TASKS)) {
      const fitted = fittedComparator(its, task, siteKey);
      for (const variant of ['open', 'closed']) {
        const pick = (arr) => (variant === 'open' ? arr : arr.map(s => s.closed));
        const refit = taskScores(its, pick(oof.scores), task, siteKey);
        const base = baseScores ? taskScores(its, pick(baseScores), task, siteKey) : null;
        summary.validation[bname][`${tk}:${variant}`] = { refit, shipped: base, fitted, chance: 1 / refit.k, groups: oof.folds.length };
        say(`| ${bname} (${oof.folds.length} groups) | ${tk === 'genus' ? 'genus' : 'catalogue species'} | ${variant === 'open' ? 'all 12 (the app, no location)' : 'the 6 measured (diagnostic)'} | ${refit.k} | ${base ? `${pct(base.bacc)} [${ci(base.ci)}]` : '—'} | **${pct(refit.bacc)}** [${ci(refit.ci)}] | ${variant === 'open' ? `${pct(fitted.bacc)} [${ci(fitted.ci)}]` : '″'} | ${pct(1 / refit.k)} |`);
      }
    }
  }
  say('\nBalanced accuracy, % [95 % CI: cluster bootstrap over the held-out groups]. Catalogue species: the six entries with data (clips whose label has an entry). The fitted comparator knows only the classes of its training groups (no open set).');

  // What the shipped rule claimed (no fit involved: the shipped catalogue never
  // saw these data): species named at posterior ≥ its SPECIES_P; a genus shown
  // for every other reportable clip.
  if (baseEng) {
    say(`\nShipped rule on the same clips (species named at posterior ≥ ${baseCfg.SPECIES_P}; otherwise the genus shown):\n`);
    say('| body | level | claims | precision, class-balanced [CI] | raw precision | coverage of reportable clips |');
    say('|---|---|---:|---|---:|---:|');
    for (const [bname, its] of Object.entries(bodies)) {
      const rows = claimRows(its, perBody[bname].baseScores);
      const stat = (level, th) => (idx) => claimStats(idx.map(i => rows[i]), level, th).precision;
      const out = {};
      for (const [level, th] of [['species', baseCfg.SPECIES_P], ['genus', 0]]) {
        const c = claimStats(rows, level, th);
        c.precisionCI = E.clusterBootstrap(rows, r => siteKey(r.it), stat(level, th), { B: 1000 });
        out[level] = c;
        say(`| ${bname} | ${level === 'species' ? 'species named' : 'genus shown'} | ${c.claims} | ${pct(c.precision)} [${ci(c.precisionCI)}] | ${pct(c.rawPrecision)} | ${pct(c.rawCoverage)} |`);
      }
      summary.validation[bname].shippedClaims = out;
    }
  }

  // ── 5. claims policy ──
  say('\n## 5. Claims policy: nested grouped CV of the posterior thresholds\n');
  say(`Target (pre-stated): class-balanced precision ≥ ${pct(RULES.TARGET_PRECISION)} % at coverage ≥ ${pct(RULES.MIN_COVERAGE)} % of reportable clips, on held-out groups, in BOTH bodies.\n`);
  say('| body | level | θ per held-out group | held-out precision [CI] | held-out coverage [CI] | raw precision / coverage | met | θ on all OOF scores |');
  say('|---|---|---|---|---|---|---|---|');
  for (const [bname, its] of Object.entries(bodies)) {
    const bodyUnits = units.filter(u => u.body === bname);
    const r = claimsCV(its, bodyUnits, eng, cfg, siteKey);
    summary.claims[bname] = r;
    for (const level of ['species', 'genus']) {
      const x = r[level];
      say(`| ${bname} | ${level} | ${x.perFold.map(p => `${p.group.replace(/,.*$/, '')}: ${p.theta ?? 'none'}`).join('; ')} | ${pct(x.heldOut.precision)} [${ci(x.heldOut.precisionCI)}] | ${pct(x.heldOut.coverage)} [${ci(x.heldOut.coverageCI)}] | ${pct(x.heldOut.rawPrecision)} / ${pct(x.heldOut.rawCoverage)} | ${x.met ? 'yes' : 'no'} | ${x.shipTheta ?? 'none'} |`);
    }
  }
  say('\nOut-of-fold precision / coverage against θ (class-balanced; raw precision in brackets), for the record:\n');
  for (const [bname, r] of Object.entries(summary.claims)) for (const level of ['species', 'genus']) {
    say(`- ${bname}, ${level}: ${r[level].curveOOF.map(c => `θ ${c.theta}: ${pct(c.precision)} (${pct(c.rawPrecision)}) / ${pct(c.coverage)}`).join('; ')}`);
  }
  const decision = {};
  for (const level of ['species', 'genus']) {
    const met = Object.values(summary.claims).every(r => r[level].met);
    const th = Object.values(summary.claims).map(r => r[level].shipTheta);
    decision[level] = met && th.every(t => t !== null) ? Math.max(...th) : null;
  }
  summary.decision = decision;
  say(`\nDecision: species level ${decision.species === null ? 'NEVER claimed' : `claimed at posterior ≥ ${decision.species}`}; genus level ${decision.genus === null ? 'NEVER claimed' : `claimed at posterior ≥ ${decision.genus}`}.`);

  // Upload effect: before 3.3 only species-level identifications were
  // uploaded (FederatedLearningClient.speciesLevel); since then the rest go as
  // presence rows (docs/CATALOGUE.md §6). Fraction of clips with an f0 that
  // would be species-level (and reportable), before and after.
  say('\n## 7. Upload effect on the real benchmark (no location)\n');
  say('| body | clips with f0 | reportable | species-level before (shipped, posterior ≥ 0.6) | species-level after |');
  say('|---|---:|---:|---:|---:|');
  summary.upload = {};
  for (const [bname, its] of Object.entries(bodies)) {
    const b = perBody[bname].baseScores, a = perBody[bname].oof.scores;
    const rep = b ? b.filter(s => s.reportable).length : NaN;
    const before = b ? b.filter(s => s.reportable && s.spP >= baseCfg.SPECIES_P).length : NaN;
    const after = decision.species === null ? 0 : a.filter(s => s.reportable && s.spP >= decision.species).length;
    summary.upload[bname] = { clips: its.length, reportable: rep, before, after };
    say(`| ${bname} | ${its.length} | ${rep} | ${before} (${pct(before / its.length)} %) | ${after} (${pct(after / its.length)} %) |`);
  }

  say('\n## 8. Catalogue values (js/species.js)\n');
  say('```');
  for (const sp of full.db) say(`${sp.id.padEnd(22)} freq ${String(sp.freq).padStart(4)}  freqSigma ${String(sp.freqSigma).padStart(5)}  freqRange [${sp.freqRange.join(', ')}]${sp.fitted ? '' : '   (literature centre, widened)'}`);
  say('```');
  const out = opt('--json', null);
  if (out) {
    const round = (k, v) => (typeof v === 'number' ? +v.toPrecision(5) : v instanceof Set ? [...v] : (k === 'it' || k === 'items' ? undefined : v));
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, JSON.stringify({ description: 'Catalogue refit and claims-policy validation (docs/CATALOGUE.md). Derived statistics only; no audio. Sources: Abuzz (CC0 1.0), BioDCASE 2026 Task 5 development set (CC BY 4.0), HumBugDB recordings (CC BY 4.0); the HumBug classification-platform An. arabiensis pieces (no licence stated) enter only the scored accuracies — tools/real/SOURCES.md.',
      command: 'node tools/real/catalogue-fit.js ' + args.filter((a, i) => a !== '--cache' && args[i - 1] !== '--cache' && a !== '--baseline-root' && args[i - 1] !== '--baseline-root').join(' '), ...summary }, round, 1) + '\n');
  }
}

if (require.main === module) main().catch(e => { console.error(e); process.exit(1); });
module.exports = { RULES, ENTRY, fitSet, fitCatalogue, readUnits, makeUnits, modelFor, score, claimStats, chooseTheta, harmonicLevels, oofScores };
