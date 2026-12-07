#!/usr/bin/env node
'use strict';
/*
 * Tune and evaluate the detector on REAL recordings (tools/real/SOURCES.md),
 * grouped by recording and site (tools/real/splits.js).
 *
 *   node tools/real/tune.js cache        # spectra of every recording, once (~2 min)
 *   node tools/real/tune.js sweep configs.json --scheme loso|dev-test [--fold NAME]
 *        --side dev|test [--plaus model.json|folds.json] [--jobs 2] > results.json
 *
 * Protocol
 *   • Every fold of the scheme is evaluated on ONE side: --side dev to choose
 *     parameters, --side test only to report a configuration already chosen.
 *     Sides are whole recordings and whole sites (splits.js), never parts of
 *     a recording. Each recording is streamed on its own from its start, with
 *     the app's 2 s start-up calibration.
 *   • A config is { level, ...constant overrides }. --plaus replaces the
 *     learned plausibility model: a train.js model ({ model }) for every fold,
 *     or train.js --folds-out ({ folds: { name: model } }) so each fold is
 *     scored with the model fitted without that fold's test sites.
 *   • Ground truth "a mosquito is audible" comes from a detector-INDEPENDENT
 *     estimator: per-bin whitening by the recording's median (removes
 *     stationary lines, e.g. the 284.5 Hz line present throughout the CDC
 *     culture-room recordings), harmonic sum H1+0.7H2+0.5H3 over 380–900 Hz,
 *     tone ≥ 12 dB above its ±150 Hz neighbourhood and ≥ 12 dB above its own
 *     bin's median, nothing at f0/2. A 10-s window with ≥ 3 such frames is
 *     "audible". Recall = audible windows with ≥ 1 detection / audible windows,
 *     separately for the CDC cultures and the field recordings.
 *   • False alarms: detection events (counted like the app) per hour on the
 *     real non-mosquito recordings.
 *   • ESC-50 is NOT used here — it is the held-out false-alarm test
 *     (tools/real/realdata.js).
 */
const fs = require('fs');
const path = require('path');
const os = require('os');
const { spawn } = require('child_process');
const H = require('../../tests/helpers');
const R = require('./realdata');
const S = require('./splits');
const ST = require('../eval/stats');

const SR = 44100, N = H.N, HOP = H.HOP, BINS = 1120;     // keep 0–6 kHz (sources are ≤ 4 kHz)
const CACHE = process.env.REAL_CACHE || path.join(os.tmpdir(), 'mn-real-cache');
const MOZZ = process.env.MOZZBNN_DIR || '/home/user/humbug-mosquito/mozzbnn/Code/lib/VAD-Humbug/input';
const FILES = S.FILES;

// ── 1. cache spectra (whole files; recordings are frame ranges of them) ───
function cache() {
  fs.mkdirSync(CACHE, { recursive: true });
  for (const f of FILES) {
    const out = path.join(CACHE, `${f.name}.f32`);
    if (fs.existsSync(out)) continue;
    const { x, sr } = R.readWav(path.join(MOZZ, f.file));
    const y = R.resample(x, sr, SR);
    const excl = f.kind === 'mosquito'
      ? fs.readFileSync(path.join(MOZZ, 'speech_labels', f.file.replace(/\.wav$/, '.txt')), 'utf8')
          .trim().split(/\n/).map(l => l.trim().split(/\s+/).map(Number)).filter(a => a.length >= 2) : [];
    const nF = Math.floor((y.length - N) / HOP) + 1, buf = new Float32Array(nF * BINS), t = [], ex = [];
    for (let i = 0; i < nF; i++) {
      const fr = y.subarray(i * HOP, i * HOP + N), db = H.analyserDb(fr);
      for (let k = 0; k < BINS; k++) buf[i * BINS + k] = Number.isFinite(db[k]) ? db[k] : -300;
      const tt = (i * HOP + N) / SR;
      t.push(tt); ex.push(excl.some(([a, b]) => tt >= a && tt - N / SR < b) ? 1 : 0);
    }
    fs.writeFileSync(out, Buffer.from(buf.buffer));
    fs.writeFileSync(path.join(CACHE, `${f.name}.json`), JSON.stringify({ frames: nF, bins: BINS, excl: ex }));
    console.error(`cached ${f.name}: ${nF} frames`);
  }
}

// Cached spectra of a file, by cache name (a recording's .file).
const loaded = new Map();
function load(name) {
  if (loaded.has(name)) return loaded.get(name);
  const meta = JSON.parse(fs.readFileSync(path.join(CACHE, `${name}.json`), 'utf8'));
  const b = fs.readFileSync(path.join(CACHE, `${name}.f32`));
  const d = { ...meta, spec: new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4) };
  loaded.set(name, d);
  return d;
}

// A recording's cached file plus its frame range [from, to).
function span(rec) {
  const data = load(rec.file), [from, to] = S.frameRange(rec, data.frames);
  return { data, from, to };
}

// ── 2. independent "audible mosquito" labels ──────────────────────────────
const BIN = SR / N;
function audibleFrames(spec, from, to, f0s = null) {   // f0s: optional Float32Array(to-from) of tone f0s
  const kLo = Math.round(380 / BIN), kHi = Math.round(900 / BIN), kMax = 3 * kHi + 2, nb = Math.round(150 / BIN);
  const n = to - from, med = new Float64Array(kMax + 1), col = new Float64Array(n);
  for (let k = 1; k <= kMax; k++) {                       // per-bin median power over the recording
    for (let i = 0; i < n; i++) col[i] = Math.pow(10, spec[(from + i) * BINS + k] / 10);
    med[k] = col.slice().sort()[n >> 1] + 1e-30;
  }
  const out = new Uint8Array(n), W = new Float64Array(kMax + 2);
  const m3 = (k) => Math.max(W[k - 1], W[k], W[k + 1]);
  for (let i = 0; i < n; i++) {
    for (let k = 1; k <= kMax; k++) W[k] = Math.pow(10, spec[(from + i) * BINS + k] / 10) / med[k];
    let best = -1, bs = 0;
    for (let k = kLo; k <= kHi; k++) { const s = W[k] + 0.7 * m3(2 * k) + 0.5 * m3(3 * k); if (s > bs) { bs = s; best = k; } }
    if (best < 0 || W[best] < 16) continue;
    const loc = []; for (let k = best - nb; k <= best + nb; k++) loc.push(W[k]);
    loc.sort((a, b) => a - b);
    if (W[best] < 15.85 * loc[loc.length >> 1]) continue;
    if (m3(Math.round(best / 2)) > 0.3 * W[best]) continue;
    out[i] = 1;
    if (f0s) f0s[i] = best * BIN;
  }
  return out;
}

// 10-s windows from the recording's start with ≥ 3 audible frames.
const W10 = Math.round(10 * SR / HOP);
function audibleWindows(lab) {
  const w = [];
  for (let s = 0; s + W10 <= lab.length; s += W10) { let c = 0; for (let i = s; i < s + W10; i++) c += lab[i]; w.push(c >= 3); }
  return w;
}

// Labels of the mosquito/field recordings in recs (all, by default); memoised
// because a sweep asks for the same recordings once per configuration.
const labelMemo = new Map();
function labelsFor(recs = S.RECORDINGS) {
  const L = {};
  for (const r of recs) {
    if (r.kind === 'background') continue;
    if (!labelMemo.has(r.id)) { const { data, from, to } = span(r); labelMemo.set(r.id, audibleFrames(data.spec, from, to)); }
    L[r.id] = labelMemo.get(r.id);
  }
  return L;
}

// ── 3. run one configuration over one recording ───────────────────────────
const eng = H.loadEngine();
const FULL = new Float32Array(N / 2);
function runRecording(rec, cfg, level = 3) {
  const { data, from, to } = span(rec);
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN });
  // cfg.level selects a shipped sensitivity level; other keys override constants.
  const { level: lv, ...over } = cfg || {};
  clf.setSensitivity(lv || level);
  if (Object.keys(over).length) clf._tune(over);
  clf.setTimeOfDay('none');
  if (rec.loc) clf.setLocation(rec.loc[0], rec.loc[1]);
  clf.beginCalibration();
  const calib = Math.round(2 * SR / HOP), dets = [];
  for (let i = from; i < to; i++) {
    if (i - from === calib) clf.endCalibration();
    FULL.fill(-160);
    FULL.set(data.spec.subarray(i * BINS, i * BINS + BINS));
    const d = clf.analyze(FULL, null);
    dets.push(i - from < calib || data.excl[i] ? [] : d.map(q => ({ track: q.trackId, genus: q.genus, sp: q.species.id, level: q.taxonLevel, conf: q.confidence })));
  }
  return dets;
}

function countEvents(dets) {
  const byTrack = new Map(), byGenus = {}, evs = [];
  dets.forEach((ds, i) => {
    const t = i * HOP / SR;
    for (const d of ds) {
      let ev = byTrack.get(d.track);
      if (!ev) { const g = byGenus[d.genus]; if (g && t - g.last < 60) ev = g; }
      if (!ev) { ev = { t, last: t, genus: d.genus, sp: d.sp, level: d.level }; evs.push(ev); }
      ev.last = t; if (d.level === 'species') { ev.sp = d.sp; ev.level = 'species'; }
      byTrack.set(d.track, ev); byGenus[d.genus] = ev;
    }
  });
  return evs;
}

// Counts of one recording; aggregate() sums them over any set of recordings.
function evaluateRecording(rec, cfg, labels) {
  const dets = runRecording(rec, cfg);
  const evs = countEvents(dets), r = { site: rec.site, kind: rec.kind, events: evs.length, hours: +(dets.length * HOP / SR / 3600).toFixed(4) };
  if (rec.kind !== 'background') {
    const win = audibleWindows(labels[rec.id]);
    let h = 0;
    win.forEach((a, k) => { if (a && dets.slice(k * W10, (k + 1) * W10).some(d => d.length)) h++; });
    r.audibleWindows = win.filter(Boolean).length; r.detectedWindows = h;
  }
  if (rec.kind === 'mosquito') {
    r.genusOk = evs.filter(e => e.genus === rec.genus).length;
    const sl = evs.filter(e => e.level === 'species');
    r.speciesN = sl.length; r.speciesOk = sl.filter(e => e.sp === rec.sp).length;
  }
  return r;
}

// Totals and 95 % intervals over a set of recordings. The intervals are
// sampling intervals INSIDE those recordings (Wilson over 10-s windows, exact
// Poisson over events); they do not cover site-to-site variation, which only
// the spread across folds shows.
function aggregate(files) {
  const rs = Object.values(files);
  const sum = (kind, k) => rs.filter(r => r.kind === kind).reduce((s, r) => s + (r[k] || 0), 0);
  const prop = (k, n) => n ? { value: +(k / n).toFixed(3), ci95: ST.wilson(k, n).map(v => +v.toFixed(3)), k, n } : null;
  const rate = (k, T) => T ? { value: +(k / T).toFixed(2), ci95: ST.poissonRateCI(k, T).map(v => +v.toFixed(2)), k, hours: +T.toFixed(3) } : null;
  const gN = sum('mosquito', 'events'), sN = sum('mosquito', 'speciesN');
  return {
    cdcRecall: prop(sum('mosquito', 'detectedWindows'), sum('mosquito', 'audibleWindows')),
    fieldRecall: prop(sum('field', 'detectedWindows'), sum('field', 'audibleWindows')),
    fieldEventsPerHour: rate(sum('field', 'events'), sum('field', 'hours')),
    bgFAperHour: rate(sum('background', 'events'), sum('background', 'hours')),
    genusAcc: gN ? +(sum('mosquito', 'genusOk') / gN).toFixed(3) : null,
    speciesAcc: sN ? +(sum('mosquito', 'speciesOk') / sN).toFixed(3) : null,
    speciesN: sN,
  };
}

// The plausibility model a fold is scored with (null = the engine's own).
function plausFor(plaus, foldName) {
  if (!plaus) return null;
  if (plaus.folds) {
    if (!plaus.folds[foldName]) throw new Error(`--plaus has no model for fold ${foldName}`);
    return plaus.folds[foldName].model || plaus.folds[foldName];
  }
  return plaus.model || plaus;
}

function evaluate(cfg, fold, side, labels, plaus = null) {
  const m = plausFor(plaus, fold.name), c = m ? { ...cfg, PLAUS_MODEL: m } : cfg;
  const files = {};
  for (const rec of S.recordingsFor(fold, side)) files[rec.id] = evaluateRecording(rec, c, labels);
  return { cfg, scheme: fold.scheme, fold: fold.name, side, sites: side === 'test' ? fold.testSites : fold.devSites,
           plaus: m ? 'refit' : 'shipped', files, ...aggregate(files) };
}

// ── CLI ───────────────────────────────────────────────────────────────────
function main() {
  const [cmd, arg, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  if (cmd === 'cache') return cache();
  const scheme = opt('--scheme', null), side = opt('--side', null), only = opt('--fold', null);
  if ((cmd === 'sweep' || cmd === 'worker') && (!scheme || !side)) {
    console.error('sweep needs --scheme loso|dev-test and --side dev|test (see splits.js)');
    process.exit(2);
  }
  if (cmd === 'worker') {                       // internal: evaluate work[j] for j ≡ part (mod jobs)
    const configs = JSON.parse(fs.readFileSync(arg, 'utf8')), part = +opt('--part', 0), jobs = +opt('--jobs', 1);
    const plaus = opt('--plaus', null) ? JSON.parse(fs.readFileSync(opt('--plaus'), 'utf8')) : null;
    const folds = S.folds(scheme).filter(f => !only || f.name === only);
    const work = configs.flatMap((cfg, i) => folds.map(f => ({ i, cfg, f })));
    for (let j = part; j < work.length; j += jobs) {
      const { i, cfg, f } = work[j];
      process.stdout.write(JSON.stringify({ i, ...evaluate(cfg, f, side, labelsFor(S.recordingsFor(f, side)), plaus) }) + '\n');
    }
    return;
  }
  if (cmd === 'sweep') {
    const jobs = +opt('--jobs', 2);
    const pass = ['--scheme', scheme, '--side', side, ...(only ? ['--fold', only] : []), ...(opt('--plaus') ? ['--plaus', opt('--plaus')] : [])];
    const procs = Array.from({ length: jobs }, (_, p) => new Promise((res, rej) => {
      const c = spawn(process.execPath, [__filename, 'worker', arg, ...pass, '--part', String(p), '--jobs', String(jobs)]);
      let out = ''; c.stdout.on('data', d => { out += d; process.stderr.write('.'); });
      c.stderr.on('data', d => process.stderr.write(d));
      c.on('close', code => code ? rej(new Error(`worker ${p} exited ${code}`)) : res(out));
    }));
    Promise.all(procs).then(outs => {
      const rows = outs.join('').trim().split('\n').filter(Boolean).map(l => JSON.parse(l))
        .sort((a, b) => a.i - b.i || a.fold.localeCompare(b.fold));
      // Pooled over folds: each recording scored by the fold that held it out
      // (LOSO --side test: every site exactly once).
      const pooled = [...new Set(rows.map(r => r.i))].map(i => {
        const rs = rows.filter(r => r.i === i), files = Object.assign({}, ...rs.map(r => r.files));
        return { i, cfg: rs[0].cfg, scheme, side, folds: rs.map(r => r.fold), ...aggregate(files) };
      });
      process.stdout.write(JSON.stringify({ folds: rows, pooled }, null, 1) + '\n');
    });
    return;
  }
  console.error('usage: tune.js cache | sweep <configs.json> --scheme loso|dev-test --side dev|test [--fold NAME] [--plaus FILE] [--jobs N]');
  process.exit(2);
}

if (require.main === module) main();
module.exports = { FILES, evaluate, evaluateRecording, aggregate, countEvents, labelsFor, load, span, cache, audibleFrames, audibleWindows, W10 };
