#!/usr/bin/env node
'use strict';
/*
 * Tune and evaluate the detector on REAL recordings (tools/real/SOURCES.md),
 * grouped by recording and site (tools/real/splits.js).
 *
 *   node tools/real/tune.js cache        # spectra of every recording, once (~2 min)
 *   node tools/real/tune.js labels <dir> # G0's audible frames and tones, for runs at another geometry (MN_FFT / MN_HOP)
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
 *   • That recall counts a detection at ANY pitch, so a false alarm inside a
 *     mosquito recording scores as a hit. Two controls are reported beside it
 *     (scoreRecording):
 *       f0-matched recall — the window counts only if a detection in it has
 *         its f0 within ±6 % (F0_TOL) of the independent tone f0 of an audible
 *         frame of the same window. Windows whose only agreement is at an
 *         octave (detection ≈ 2× or ≈ ½× the tone) are counted separately and
 *         are NOT hits: the tone estimator searches 380–900 Hz and the engine
 *         262–900 Hz, so "½×" can be the engine on a fundamental the estimator
 *         cannot see, or a sub-harmonic error; the count shows how many.
 *       chance rate — share of the 10-s windows of the real BACKGROUND
 *         recordings with ≥ 1 detection: the same statistic on audio with no
 *         mosquito. A recall gain no larger than the rise of this rate is not
 *         a gain. (Also given: the same share over the windows of the mosquito
 *         recordings that are NOT audible — same phone and room, but faint
 *         insects below the estimator's 12 dB are in there, so it is an upper
 *         bound on chance, not a false-alarm rate.)
 *   • False alarms: detection events (counted like the app) per hour on the
 *     real non-mosquito recordings.
 *   • What reaches the USER (docs/REAL_DATA.md, "Sixth round"): all of the above
 *     counts every detection the engine reports. The app turns detections into
 *     events (index.html App.handleDetections; appEvents below mirrors it) and
 *     shows an event as "Mosquito detected", shares it, only once its peak
 *     confidence has reached CONF_UPLOAD; until this round it also dropped a
 *     new event below a confidence of 0.50. Every recording therefore carries
 *     `app` (and every aggregate `tiers`): the same window counts restricted
 *     to the detections of events the app keeps, and to those of events that
 *     have reached CONF_UPLOAD, under both rules.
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

// Geometry: tests/helpers.js (MN_FFT / MN_HOP; 8192 / 4096 = G0 unless set). At
// another geometry (docs/REAL_DATA.md, "Seventh round") the TRUTH stays G0's:
// the hop must divide 4096, a recording's frames are G0's range × M, a 10-s
// window is the same samples, and the audible frames and tone f0s are read
// from REAL_LABELS (written at G0 by `tune.js labels <dir>`), every frame
// taking the label of the G0 frame it lies in. REAL_CACHE must then be a cache
// made at that geometry (`tune.js cache` refuses to mix them).
const SR = 44100, N = H.N, HOP = H.HOP, N0 = S.N, HOP0 = S.HOP, G0 = N === N0 && HOP === HOP0, M = HOP0 / HOP;
if (M % 1) throw new Error(`the hop must divide ${HOP0} (got ${HOP})`);
const BINS = Math.round(1120 * N / N0);                   // keep 0–6 kHz (sources are ≤ 4 kHz)
const LABELS = process.env.REAL_LABELS || null;
// MN_JITTER=q (samples, `cache` only): the app without a capture worklet reads
// the analyser at the first DISPLAY frame at or after each hop (index.html
// _frame; 735 samples at 44.1 kHz and 60 Hz), so spectrum i covers the N
// samples from ⌈i·HOP / q⌉·q, not from i·HOP. The engine is still told HOP,
// and the truth is still G0's exact-hop labels (REAL_LABELS), at G0 too.
const JITTER = +process.env.MN_JITTER || 0;
const startOf = (i) => JITTER ? Math.ceil(i * HOP / JITTER) * JITTER : i * HOP;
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
    let nF = Math.floor((y.length - N) / HOP) + 1;
    while (nF > 0 && startOf(nF - 1) + N > y.length) nF--;
    const buf = new Float32Array(nF * BINS), t = [], ex = [];
    for (let i = 0; i < nF; i++) {
      const fr = y.subarray(startOf(i), startOf(i) + N), db = H.analyserDb(fr);
      for (let k = 0; k < BINS; k++) buf[i * BINS + k] = Number.isFinite(db[k]) ? db[k] : -300;
      const tt = (startOf(i) + N) / SR;
      t.push(tt); ex.push(excl.some(([a, b]) => tt >= a && tt - N / SR < b) ? 1 : 0);
    }
    fs.writeFileSync(out, Buffer.from(buf.buffer));
    fs.writeFileSync(path.join(CACHE, `${f.name}.json`), JSON.stringify({ frames: nF, bins: BINS, excl: ex,
      ...(G0 ? {} : { n: N, hop: HOP, frames0: Math.floor((y.length - N0) / HOP0) + 1 }), ...(JITTER ? { jitter: JITTER } : {}) }));
    console.error(`cached ${f.name}: ${nF} frames`);
  }
}

// Cached spectra of a file, by cache name (a recording's .file).
const loaded = new Map();
function load(name) {
  if (loaded.has(name)) return loaded.get(name);
  const meta = JSON.parse(fs.readFileSync(path.join(CACHE, `${name}.json`), 'utf8'));
  if ((meta.n || N0) !== N || (meta.hop || HOP0) !== HOP) throw new Error(`REAL_CACHE ${CACHE} holds ${meta.n || N0} / ${meta.hop || HOP0} spectra, this run is ${N} / ${HOP}`);
  if ((meta.jitter || 0) !== JITTER) throw new Error(`REAL_CACHE ${CACHE} was made with MN_JITTER=${meta.jitter || 0}, this run has ${JITTER}`);
  const b = fs.readFileSync(path.join(CACHE, `${name}.f32`));
  const d = { ...meta, spec: new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4) };
  loaded.set(name, d);
  return d;
}

// A recording's cached file plus its frame range [from, to).
// Off G0: G0's range × M, less the last frames whose window would reach past
// the end of G0's last window (so no frame mixes two recordings there either).
function span(rec) {
  const data = load(rec.file);
  if (G0) { const [from, to] = S.frameRange(rec, data.frames); return { data, from, to }; }
  const [f0, t0] = S.frameRange(rec, data.frames0);
  return { data, from: f0 * M, to: Math.max(f0 * M, Math.min(data.frames, t0 * M, Math.floor((t0 * HOP0 + HOP0 - N) / HOP) + 1)) };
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
// (Off G0 a window is G0's 108 frames × M and needs 3 × M audible frames: the same windows.)
const W10 = Math.round(10 * SR / HOP0) * M;
function audibleWindows(lab) {
  const w = [];
  for (let s = 0; s + W10 <= lab.length; s += W10) { let c = 0; for (let i = s; i < s + W10; i++) c += lab[i]; w.push(c >= 3 * M); }
  return w;
}

// Labels of the mosquito/field recordings in recs (all, by default); memoised
// because a sweep asks for the same recordings once per configuration.
// tonesFor: the independent tone f0 (Hz) of every audible frame, 0 elsewhere.
const labelMemo = new Map(), toneMemo = new Map();
function label(r) {
  if (labelMemo.has(r.id)) return;
  const { data, from, to } = span(r), f0s = new Float32Array(to - from);
  if (G0 && !JITTER) { labelMemo.set(r.id, audibleFrames(data.spec, from, to, f0s)); toneMemo.set(r.id, f0s); return; }
  if (!LABELS) throw new Error('off 8192 / 4096 (or with MN_JITTER) the labels are G0\'s: set REAL_LABELS to a directory written by `tune.js labels` at G0');
  const g = JSON.parse(fs.readFileSync(path.join(LABELS, `${r.id}.json`), 'utf8')), lab = new Uint8Array(to - from);
  if (Math.ceil((to - from) / M) > g.lab.length) throw new Error(`${r.id}: ${to - from} frames need more than the ${g.lab.length} G0 labels`);
  for (let i = 0; i < to - from; i++) { const j = Math.floor(i / M); lab[i] = g.lab[j]; f0s[i] = g.tones[j]; }
  labelMemo.set(r.id, lab); toneMemo.set(r.id, f0s);
}
// G0's labels of every mosquito / field recording, for runs at another geometry.
function writeLabels(dir) {
  if (!G0 || JITTER) throw new Error('labels are written at 8192 / 4096 with exact hops only');
  fs.mkdirSync(dir, { recursive: true });
  for (const r of S.RECORDINGS) {
    if (r.kind === 'background') continue;
    label(r);
    fs.writeFileSync(path.join(dir, `${r.id}.json`), JSON.stringify({ lab: Array.from(labelMemo.get(r.id)), tones: Array.from(toneMemo.get(r.id)) }));
  }
}
function labelsFor(recs = S.RECORDINGS) {
  const L = {};
  for (const r of recs) { if (r.kind === 'background') continue; label(r); L[r.id] = labelMemo.get(r.id); }
  return L;
}
function tonesFor(recs = S.RECORDINGS) {
  const L = {};
  for (const r of recs) { if (r.kind === 'background') continue; label(r); L[r.id] = toneMemo.get(r.id); }
  return L;
}

// ── 3. run one configuration over one recording ───────────────────────────
const eng = H.loadEngine();
const FULL = new Float32Array(N / 2);
function runRecording(rec, cfg, level = 3) {
  const { data, from, to } = span(rec);
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
  // cfg.level selects a shipped sensitivity level; other keys override constants.
  const { level: lv, ...over } = cfg || {};
  clf.setSensitivity(lv ?? level);                      // level 0 is a level, not "missing"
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
    // Array.from: plain arrays of this realm, not the engine's vm realm. f0 and
    // mode ('burst' = _burstDetection, 'lock' = a voted track) are kept for the
    // f0-matched scoring and for per-path analysis.
    dets.push(i - from < calib || data.excl[i] ? [] : Array.from(d, q => ({ track: q.trackId, genus: q.genus, sp: q.species.id, level: q.taxonLevel, conf: q.confidence,
                                                                             f0: q.f0, mode: q.mode || 'lock' })));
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

// ── What the app makes of the detections ──────────────────────────────────
// App.handleDetections on per-frame detections (realdata.js appEvents; one
// frame = one call, HOP/SR seconds apart): { evs, tag } with tag[i][j] = null
// (the user never sees detection j of frame i) or { ev, conf }.
const APP = R.APP, OLD_CONF_MIN = R.OLD_CONF_MIN;
function appEvents(dets, opts = {}) {
  return R.appEvents(dets.map((ds, i) => ({ t: i * HOP / SR, dets: ds })), opts);
}

// The window counts of scoreRecording over a subset of the detections
// (keep(i, j) → count detection j of frame i), and which events have a
// detection at the tone's pitch (ev.matched, for the events of `tag`).
function windowCounts(rec, dets, lab, tones, keep, tag = null) {
  const nWin = Math.floor(dets.length / W10), win = rec.kind === 'background' ? null : audibleWindows(lab);
  const x = { windowsDetected: 0, detectedWindows: 0, f0MatchedWindows: 0 };
  for (let k = 0; k < nWin; k++) {
    let any = false, m = false;
    for (let i = k * W10; i < (k + 1) * W10; i++) for (let j = 0; j < dets[i].length; j++) {
      if (!keep(i, j)) continue;
      any = true;
      if (!win || !win[k] || !tones) continue;
      const ev = tag && tag[i][j] ? tag[i][j].ev : null;
      if (m && (!ev || ev.matched)) continue;
      for (let q = k * W10; q < (k + 1) * W10; q++) if (lab[q] && f0Relation(dets[i][j].f0, tones[q]) === 1) { m = true; if (ev) ev.matched = true; break; }
    }
    if (any) x.windowsDetected++;
    if (any && win && win[k]) { x.detectedWindows++; if (m) x.f0MatchedWindows++; }
  }
  return x;
}

// A recording as the app's user gets it (scoreRecording's `app`). Four tiers:
//   all        every detection is an event (confMin 0): the windows are those of
//              all engine detections; `events` are the APP's events, which join
//              by wingbeat (±10 %), where `events` of scoreRecording joins by genus
//   confident  … the detections of events that have reached CONF_UPLOAD
//   old        the app until the sixth round: a new event needs confidence ≥ 0.50
//   oldConfident  … of those, the events that have reached CONF_UPLOAD
// Each: { events, eventsMatched, windowsDetected, detectedWindows, f0MatchedWindows }.
// eventsMatched: events with a detection within ±6 % of an audible tone of its
// own 10-s window (always 0 on a background recording).
function appScore(rec, dets, lab = null, tones = null) {
  const out = {};
  for (const [name, confMin] of [['all', 0], ['old', OLD_CONF_MIN]]) {
    const { evs, tag } = appEvents(dets, { confMin });
    const vis = windowCounts(rec, dets, lab, tones, (i, j) => !!tag[i][j], tag);
    const conf = windowCounts(rec, dets, lab, tones, (i, j) => !!tag[i][j] && tag[i][j].conf);
    const cEvs = evs.filter(e => e.tConf !== null);
    out[name] = { events: evs.length, eventsMatched: evs.filter(e => e.matched).length, ...vis };
    out[name === 'all' ? 'confident' : 'oldConfident'] = { events: cEvs.length, eventsMatched: cEvs.filter(e => e.matched).length, ...conf };
  }
  return out;
}
const TIERS = ['all', 'confident', 'old', 'oldConfident'];

// Does a detection at fd agree with the independent tone at ft? 1 = the same
// pitch (±F0_TOL), 2 = an octave above (fd ≈ 2·ft), 3 = an octave below
// (fd ≈ ft/2), 0 = neither. ±6 %: a 10-s window holds passes that glide at
// ≈ 65 Hz/s (docs/REAL_DATA.md) and the burst path reports the median of
// bursts agreeing within 3–6 %, while two unrelated pitches in 380–900 Hz agree
// this closely by chance about one time in seven (0.12 / ln(900/380)).
const F0_TOL = 0.06;
function f0Relation(fd, ft, tol = F0_TOL) {
  if (!(fd > 0) || !(ft > 0)) return 0;
  if (Math.abs(fd - ft) <= tol * ft) return 1;
  if (Math.abs(fd - 2 * ft) <= tol * 2 * ft) return 2;
  if (Math.abs(fd - ft / 2) <= tol * ft / 2) return 3;
  return 0;
}

// Counts of one recording from its per-frame detections; aggregate() sums them
// over any set of recordings. dets[i]: detections of frame i ({ track, genus,
// sp, level, f0 }); lab / tones: the recording's audible-frame flags and tone
// f0s (labelsFor / tonesFor; not needed for a background recording).
//   windows, windowsDetected          every whole 10-s window / those with ≥ 1 detection
//   audibleWindows, detectedWindows   audible ones / those with ≥ 1 detection at any pitch
//   f0MatchedWindows                  … with a detection within ±6 % of an audible frame's tone
//   octaveOnlyWindows                 … with none, but one at 2× or ½× a tone (not a hit)
//   octaveHalfWindows                 … of those, with one at ½× a tone
function scoreRecording(rec, dets, lab = null, tones = null) {
  const evs = countEvents(dets), r = { site: rec.site, kind: rec.kind, events: evs.length, hours: +(dets.length * HOP / SR / 3600).toFixed(4) };
  const nWin = Math.floor(dets.length / W10), hit = new Uint8Array(nWin);
  for (let k = 0; k < nWin; k++) for (let i = k * W10; i < (k + 1) * W10; i++) if (dets[i].length) { hit[k] = 1; break; }
  const x = { windows: nWin, windowsDetected: hit.reduce((s, v) => s + v, 0) };
  if (rec.kind !== 'background') {
    const win = audibleWindows(lab);
    let h = 0, m = 0, oct = 0, half = 0;
    win.forEach((a, k) => {
      if (!a || !hit[k]) return;
      h++;
      if (!tones) return;
      const seen = [false, false, false, false];
      for (let i = k * W10; i < (k + 1) * W10 && !seen[1]; i++) for (const d of dets[i]) {
        for (let j = k * W10; j < (k + 1) * W10 && !seen[1]; j++) if (lab[j]) seen[f0Relation(d.f0, tones[j])] = true;
      }
      if (seen[1]) m++; else if (seen[2] || seen[3]) { oct++; if (seen[3]) half++; }
    });
    r.audibleWindows = win.filter(Boolean).length; r.detectedWindows = h;
    if (tones) Object.assign(x, { f0MatchedWindows: m, octaveOnlyWindows: oct, octaveHalfWindows: half });
  }
  if (rec.kind === 'mosquito') {
    r.genusOk = evs.filter(e => e.genus === rec.genus).length;
    const sl = evs.filter(e => e.level === 'species');
    r.speciesN = sl.length; r.speciesOk = sl.filter(e => e.sp === rec.sp).length;
  }
  Object.assign(r, x);                 // the earlier fields first, in their earlier order
  r.app = appScore(rec, dets, lab, tones);
  return r;
}

function evaluateRecording(rec, cfg, labels, tones = null) {
  const bg = rec.kind === 'background';
  return scoreRecording(rec, runRecording(rec, cfg), bg ? null : labels[rec.id], bg ? null : (tones || tonesFor([rec]))[rec.id]);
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
    // Controls of the any-pitch recall above (header): f0-matched recall,
    // octave-only agreements (not hits), and the chance rate on backgrounds.
    cdcRecallF0: prop(sum('mosquito', 'f0MatchedWindows'), sum('mosquito', 'audibleWindows')),
    fieldRecallF0: prop(sum('field', 'f0MatchedWindows'), sum('field', 'audibleWindows')),
    cdcOctaveOnly: prop(sum('mosquito', 'octaveOnlyWindows'), sum('mosquito', 'audibleWindows')),
    fieldOctaveOnly: prop(sum('field', 'octaveOnlyWindows'), sum('field', 'audibleWindows')),
    bgChance: prop(sum('background', 'windowsDetected'), sum('background', 'windows')),
    cdcInaudible: prop(sum('mosquito', 'windowsDetected') - sum('mosquito', 'detectedWindows'), sum('mosquito', 'windows') - sum('mosquito', 'audibleWindows')),
    fieldInaudible: prop(sum('field', 'windowsDetected') - sum('field', 'detectedWindows'), sum('field', 'windows') - sum('field', 'audibleWindows')),
    // What reaches the user (appScore): per tier, pitch-matched recall (CDC,
    // field, pooled), background events (the app's) and chance rate, and of
    // the tier's events on ALL recordings the share on a mosquito or field
    // recording at the tone's pitch (`matchedShare`; background events and
    // events at another pitch count against it).
    tiers: rs.every(r => r.app) ? Object.fromEntries(TIERS.map(t => {
      const s = (kind, k) => rs.filter(r => r.kind === kind).reduce((a, r) => a + (r.app[t][k] || 0), 0);
      const ev = s('mosquito', 'events') + s('field', 'events') + s('background', 'events'), evM = s('mosquito', 'eventsMatched') + s('field', 'eventsMatched');
      return [t, {
        cdcRecallF0: prop(s('mosquito', 'f0MatchedWindows'), sum('mosquito', 'audibleWindows')),
        fieldRecallF0: prop(s('field', 'f0MatchedWindows'), sum('field', 'audibleWindows')),
        recallF0: prop(s('mosquito', 'f0MatchedWindows') + s('field', 'f0MatchedWindows'), sum('mosquito', 'audibleWindows') + sum('field', 'audibleWindows')),
        bgEvents: s('background', 'events'), bgChance: prop(s('background', 'windowsDetected'), sum('background', 'windows')),
        events: ev, eventsMatched: evM, matchedShare: prop(evM, ev),
      }];
    })) : undefined,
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
  if (cmd === 'labels') return writeLabels(arg);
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
module.exports = { FILES, evaluate, evaluateRecording, runRecording, scoreRecording, f0Relation, F0_TOL, aggregate, countEvents,
                   appEvents, appScore, windowCounts, APP, OLD_CONF_MIN, TIERS,
                   labelsFor, tonesFor, load, span, cache, audibleFrames, audibleWindows, W10, BINS, N, HOP, M, G0, JITTER, startOf };
