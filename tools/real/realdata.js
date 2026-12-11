#!/usr/bin/env node
'use strict';
/*
 * Real-audio evaluation of the detection engine.
 *
 * Runs the UNMODIFIED engine (js/species.js + js/detector.js, loaded as the
 * page loads them) over published, real recordings and reports what a user of
 * the app would have seen: time locked, detection EVENTS (counted like the app:
 * one per tracked insect, a re-acquired track of the same genus within 60 s is
 * the same insect — the app's rule before 3.3, kept so the published numbers in
 * docs/REAL_DATA.md stay reproducible; since 3.3 the app and tools/real/lab.js
 * re-acquire by wingbeat, ±10 %), genus/species of each event, and the measured
 * wingbeat f0.
 *
 * Sources (see tools/real/SOURCES.md; audio is NOT committed — run
 * tools/real/fetch.sh to clone it):
 *   • HumBug project (Univ. of Oxford) — MozzBNN repository: phone recordings
 *     (8 kHz) of CDC insect-culture Ae. aegypti, Ae. albopictus and
 *     Cx. quinquefasciatus, field recordings from Ifakara (Tanzania) and the DRC,
 *     and real non-mosquito backgrounds (bus stop, construction site, speech).
 *   • ESC-50 (Piczak 2015): 2,000 labelled 5-s real recordings, 50 classes.
 *
 *   node tools/real/realdata.js [--only name,name] [--json out.json] [--level 3]      (0 … 5)
 *        [--root <engine checkout>] [--plaus model.json]
 *
 * MozzBNN whole files are DESCRIPTIVE, not held out, for the shipped engine:
 * its operating points were chosen on part of every one of them (held-out
 * MozzBNN numbers come from tools/real/tune.js with tools/real/splits.js).
 * ESC-50 was never used for any choice. Its 95 % intervals: exact Poisson on
 * the event count, and a bootstrap that resamples whole freesound SOURCE
 * recordings (ESC-50 cuts several clips from one recording; they share a
 * microphone and a scene, so they are not independent).
 */
const fs = require('fs');
const path = require('path');
const H = require('../../tests/helpers');
const S = require('./splits');
const ST = require('../eval/stats');

const SR = 44100, N = H.N, HOP = H.HOP;
const MOZZ = process.env.MOZZBNN_DIR || '/home/user/humbug-mosquito/mozzbnn/Code/lib/VAD-Humbug/input';
const ESC = process.env.ESC50_DIR || '/home/user/karolpiczak/esc-50';

// ── WAV I/O (PCM 16-bit, any rate; channels averaged) ─────────────────────
function readWav(file) {
  const b = fs.readFileSync(file);
  if (b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new Error(`not a WAV: ${file}`);
  let off = 12, fmt = null;
  while (off + 8 <= b.length) {
    const id = b.toString('ascii', off, off + 4), sz = b.readUInt32LE(off + 4), body = off + 8;
    if (id === 'fmt ') fmt = { format: b.readUInt16LE(body), ch: b.readUInt16LE(body + 2), sr: b.readUInt32LE(body + 4), bits: b.readUInt16LE(body + 14) };
    if (id === 'data') {
      // PCM 16- or 24-bit (WAVE_FORMAT_EXTENSIBLE 0xFFFE carries PCM too).
      if (!fmt || (fmt.format !== 1 && fmt.format !== 0xFFFE) || (fmt.bits !== 16 && fmt.bits !== 24)) {
        throw new Error(`unsupported WAV format in ${file}`);
      }
      const bps = fmt.bits / 8, full = fmt.bits === 16 ? 32768 : 8388608;
      const rd = fmt.bits === 16 ? (o) => b.readInt16LE(o) : (o) => b.readIntLE(o, 3);
      const n = Math.floor(Math.min(sz, b.length - body) / (bps * fmt.ch)), x = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < fmt.ch; c++) s += rd(body + bps * (i * fmt.ch + c));
        x[i] = s / fmt.ch / full;
      }
      return { x, sr: fmt.sr };
    }
    off = body + sz + (sz & 1);
  }
  throw new Error(`no data chunk in ${file}`);
}

// Band-limited resampling: polyphase windowed-sinc (Blackman), ±24 zero
// crossings, cut-off at 0.95 × the lower Nyquist. The rate ratio is reduced to
// L/M (44100/8000 = 441/80), so every output sample uses one of L precomputed
// phases exactly. The app hears the room at 44.1 kHz; 8 kHz phone audio simply
// has nothing above 4 kHz, as on a cheap handset.
function resample(x, from, to) {
  if (from === to) return x;
  const g = (a, b) => (b ? g(b, a % b) : a), d = g(from, to), L = to / d, M = from / d;
  const fc = 0.95 * Math.min(from, to) / 2 / from;        // cycles per input sample
  const half = Math.ceil(24 / (2 * fc)), taps = 2 * half;
  const bank = Array.from({ length: L }, (_, ph) => {      // phase ph: output at input time c + ph/L
    const frac = ph / L, h = new Float64Array(taps);
    let w = 0;
    for (let j = 0; j < taps; j++) {
      const dd = frac - (j - half + 1), u = dd / half;
      if (u <= -1 || u >= 1) continue;
      const win = 0.42 + 0.5 * Math.cos(Math.PI * u) + 0.08 * Math.cos(2 * Math.PI * u);
      h[j] = (dd === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * dd) / (Math.PI * dd)) * win;
      w += h[j];
    }
    for (let j = 0; j < taps; j++) h[j] /= (w || 1);       // unity DC gain
    return h;
  });
  const n = Math.floor(x.length * L / M), y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const num = i * M, c = Math.floor(num / L), h = bank[num - c * L];
    let s = 0;
    for (let j = 0, k = c - half + 1; j < taps; j++, k++) if (k >= 0 && k < x.length) s += x[k] * h[j];
    y[i] = s;
  }
  return y;
}

// Seconds excluded from a file (e.g. narrated speech before a culture recording).
function readSegments(file) {
  if (!fs.existsSync(file)) return [];
  return fs.readFileSync(file, 'utf8').split(/\r?\n/).map(l => l.trim().split(/\s+/).map(Number))
    .filter(a => a.length >= 2 && Number.isFinite(a[0]) && Number.isFinite(a[1])).map(a => [a[0], a[1]]);
}

// ── Drive the engine like the app (2 s calibration, then hop-by-hop) ──────
// plaus: a plausibility model to use instead of the engine's own (train.js
// output); patch(clf): a diagnostic change to the classifier (labelled.js).
function analyse(x, { level = 3, lat = null, lng = null, exclude = [], eng, plaus = null, patch = null }) {
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: SR / N, hopSamples: HOP,
    freqToBin: (hz) => Math.min(Math.round(hz / (SR / N)), N / 2 - 1) });   // legacy engine shape too
  clf.setSensitivity(level);
  if (plaus) clf._tune({ PLAUS_MODEL: plaus });
  if (patch) patch(clf);
  clf.setLocation(lat, lng);
  if (typeof clf.setTimeOfDay === 'function') clf.setTimeOfDay('none');
  if (typeof clf.getActivityFactor === 'function') clf.getActivityFactor = () => 1.0;   // pre-v3 engines
  clf.beginCalibration();
  const calib = Math.round(2 * SR / HOP);
  const frames = [];
  const inExcl = (t) => exclude.some(([a, b]) => t >= a && t < b);
  let i = 0;
  for (let end = N; end <= x.length; end += HOP, i++) {
    if (i === calib) clf.endCalibration();
    const fr = x.subarray(end - N, end);
    const dets = clf.analyze(H.analyserDb(fr), Float32Array.from(fr));
    const t = end / SR;
    frames.push({ t, excl: inExcl(t) || inExcl(t - N / SR), cal: i < calib,
                  dets: dets.map(d => ({ sp: d.species.id, genus: d.genus, level: d.taxonLevel, f0: d.f0,
                                         conf: d.confidence, track: d.trackId,
                                         pSp: ((d.posterior || []).find(p => p.id === d.species.id) || {}).p || 0,
                                         maleP: d.maleP, genusP: Object.fromEntries((d.genusPosterior || []).map(g => [g.genus, g.p])) })) });
  }
  return frames;
}

// Event counting as App.handleDetections counted before 3.3 (genus re-acquisition;
// see the header). tools/real/lab.js appEvents mirrors the current app.
function events(frames) {
  const evs = [], byTrack = new Map(), byGenus = {};
  for (const f of frames) {
    if (f.excl || f.cal) continue;
    for (const d of f.dets) {
      const tk = d.track ?? d.sp;                          // engines without track ids: per species
      let ev = byTrack.get(tk);
      if (!ev) { const g = byGenus[d.genus]; if (g && f.t - g.last < 60) ev = g; }
      if (!ev) { ev = { t: f.t, last: f.t, genus: d.genus, sp: d.sp, level: d.level, pSp: d.pSp, peak: d.conf, f0s: [] }; evs.push(ev); }
      ev.last = f.t; ev.peak = Math.max(ev.peak, d.conf); ev.f0s.push(d.f0);
      if (d.level === 'species' && (ev.level !== 'species' || d.pSp > ev.pSp)) { ev.sp = d.sp; ev.level = 'species'; ev.pSp = d.pSp; }
      byTrack.set(tk, ev); byGenus[d.genus] = ev;
    }
  }
  return evs;
}

// ── What the app makes of the detections ──────────────────────────────────
// The app's constants, read from index.html so this counting cannot drift
// from the app (defaults = the values of the sixth round).
const APP = (() => {
  const out = { CONF_UPLOAD: 0.70, LOCAL_CD_S: 60, REACQUIRE_TOL: 0.10, source: 'built-in' };
  try {
    const html = fs.readFileSync(path.join(__dirname, '..', '..', 'index.html'), 'utf8');
    const num = (name) => { const m = html.match(new RegExp(`^const\\s+${name}\\s*=\\s*([0-9.]+)`, 'm')); return m ? +m[1] : null; };
    const u = num('CONF_UPLOAD'), c = num('LOCAL_CD'), t = num('REACQUIRE_TOL');
    if (u !== null && c !== null && t !== null) Object.assign(out, { CONF_UPLOAD: u, LOCAL_CD_S: c / 1000, REACQUIRE_TOL: t, source: 'index.html' });
  } catch (e) { /* defaults */ }
  return out;
})();
const OLD_CONF_MIN = 0.50;     // the app's CONF_MIN until the sixth round: a new event below it was dropped

// App.handleDetections on analysed frames ({ t, dets, cal?, excl? }; one frame
// = one call): an event per engine track; a track not seen before joins the
// latest event heard less than LOCAL_CD ago whose wingbeat is within
// ±REACQUIRE_TOL of its own; otherwise it starts an event, if its confidence
// is ≥ confMin (0: every detection is an event, the app since the sixth round;
// OLD_CONF_MIN: the app before). An event's peak is the highest confidence of
// its detections so far; from peak ≥ confUpload it is confident ("Mosquito
// detected", shared once). Returns the events and, per frame and detection,
// tag[i][j] = null (dropped: the user never sees it) or { ev, conf } with conf
// = the event was confident at that frame, this detection included.
function appEvents(frames, { confMin = 0, confUpload = APP.CONF_UPLOAD, cd = APP.LOCAL_CD_S, tol = APP.REACQUIRE_TOL } = {}) {
  const evs = [], byTrack = new Map(), tag = new Array(frames.length);
  let recent = [];
  for (let i = 0; i < frames.length; i++) {
    const fr = frames[i], ds = fr.cal || fr.excl ? [] : fr.dets, t = fr.t;
    tag[i] = fr.dets.length ? new Array(fr.dets.length).fill(null) : [];
    if (!ds.length) continue;
    for (const [tk, e] of byTrack) if (t - e.last > 600) byTrack.delete(tk);   // the app forgets a track after 10 min
    recent = recent.filter(e => t - e.last < cd);
    for (let j = 0; j < ds.length; j++) {
      const d = ds[j], conf = Number.isFinite(d.conf) ? d.conf : 0, tk = d.track ?? null;
      let ev = tk !== null ? byTrack.get(tk) || null : null;
      if (!ev && Number.isFinite(d.f0)) {
        for (const e of recent) {
          if (t - e.last < cd && Number.isFinite(e.f0) && Math.abs(e.f0 - d.f0) <= tol * d.f0 && (!ev || e.last > ev.last)) ev = e;
        }
      }
      if (!ev && conf < confMin) continue;
      if (!ev) { ev = { t, last: t, peak: conf, f0: null, genus: d.genus, n: 0, tConf: null }; evs.push(ev); recent.push(ev); }
      ev.last = t; ev.peak = Math.max(ev.peak, conf); ev.n++;
      if (Number.isFinite(d.f0)) ev.f0 = d.f0;
      if (tk !== null) byTrack.set(tk, ev);
      if (ev.tConf === null && ev.peak >= confUpload) ev.tConf = t;
      tag[i][j] = { ev, conf: ev.tConf !== null };
    }
  }
  return { evs, tag };
}
// Events of analysed frames in the four tiers (tune.js appScore): every
// detection an event (`all`) and, of those, the events that reach CONF_UPLOAD
// (`confident`); the app until the sixth round (`old`: a new event needs
// OLD_CONF_MIN) and its confident events (`oldConfident`).
function appTiers(frames) {
  const a = appEvents(frames, { confMin: 0 }), o = appEvents(frames, { confMin: OLD_CONF_MIN });
  return { all: a, old: o, events: { all: a.evs, confident: a.evs.filter(e => e.tConf !== null), old: o.evs, oldConfident: o.evs.filter(e => e.tConf !== null) } };
}
const TIERS = ['all', 'confident', 'old', 'oldConfident'];

const median = (a) => { if (!a.length) return null; const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };
const pct = (a, q) => { if (!a.length) return null; const s = [...a].sort((p, r) => p - r); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

function summarise(name, frames, truth) {
  const live = frames.filter(f => !f.excl && !f.cal);
  const hours = live.length * HOP / SR / 3600;
  const locked = live.filter(f => f.dets.length).length / (live.length || 1);
  const evs = events(frames);
  const f0 = live.flatMap(f => f.dets.map(d => d.f0)).filter(Number.isFinite);
  const genus = {}, species = {};
  for (const e of evs) { genus[e.genus] = (genus[e.genus] || 0) + 1; if (e.level === 'species') species[e.sp] = (species[e.sp] || 0) + 1; }
  const out = { name, truth, minutes: +(hours * 60).toFixed(1), lockedFraction: +locked.toFixed(3),
                events: evs.length, eventsPerHour: +(evs.length / (hours || 1)).toFixed(1),
                uploadable: evs.filter(e => e.level === 'species' && e.peak >= 0.7).length,
                genus, species,
                // Events as the app forms them (appTiers): shown, confident, and the same until the sixth round.
                app: (ev => Object.fromEntries(TIERS.map(k => [k, ev[k].length])))(appTiers(frames).events),
                f0: f0.length ? { p10: +pct(f0, 0.1).toFixed(1), median: +median(f0).toFixed(1), p90: +pct(f0, 0.9).toFixed(1), n: f0.length } : null };
  if (truth && truth.genus) {
    const ok = evs.filter(e => e.genus === truth.genus).length;
    out.genusAccuracy = evs.length ? +(ok / evs.length).toFixed(3) : null;
    if (truth.species) {
      const sl = evs.filter(e => e.level === 'species');
      out.speciesLevelEvents = sl.length;
      out.speciesAccuracy = sl.length ? +(sl.filter(e => e.sp === truth.species).length / sl.length).toFixed(3) : null;
    }
  }
  return out;
}

// ── Corpus ────────────────────────────────────────────────────────────────
// MozzBNN files and their sites come from splits.js (one list for every tool).
// The field files and the indoor-speech background are scored with their
// labelled speech left in, as in every published run.
const NO_EXCLUDE = new Set(['ifakara-field', 'drc-field', 'speech-background']);
const MOZZ_FILES = S.FILES.map(f => ({
  name: f.name, file: f.file, kind: f.kind === 'background' ? 'background' : 'mosquito',
  truth: f.genus ? { genus: f.genus, species: f.sp } : null, loc: f.loc ? { lat: f.loc[0], lng: f.loc[1] } : null,
  noExclude: NO_EXCLUDE.has(f.name), sites: [...new Set(S.RECORDINGS.filter(r => r.file === f.name).map(r => r.site))] }));

// ESC-50 clips by category, with the freesound source recording each was cut from.
function escFiles() {
  const meta = path.join(ESC, 'meta', 'esc50.csv');
  if (!fs.existsSync(meta)) return [];
  const rows = fs.readFileSync(meta, 'utf8').trim().split('\n').slice(1).map(l => l.split(','));
  const byCat = {};
  for (const r of rows) (byCat[r[3]] = byCat[r[3]] || []).push({ file: path.join(ESC, 'audio', r[0]), src: r[5] });
  return Object.entries(byCat).map(([cat, clips]) => ({ name: `esc50-${cat}`, clips, kind: cat === 'insects' ? 'insects' : 'background' }));
}

// FA/h with 95 % intervals: exact Poisson, and a bootstrap over source
// recordings (seeded, reproducible).
function escSummary(clips, B = 2000) {
  const ev = clips.reduce((s, c) => s + c.events, 0), h = clips.reduce((s, c) => s + c.minutes, 0) / 60;
  const bySrc = new Map();
  for (const c of clips) { const g = bySrc.get(c.src) || { e: 0, m: 0 }; g.e += c.events; g.m += c.minutes; bySrc.set(c.src, g); }
  const g = [...bySrc.values()];
  let s = 0x9E3779B9;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const v = [];
  for (let b = 0; b < B; b++) {
    let e = 0, m = 0;
    for (let i = 0; i < g.length; i++) { const q = g[Math.floor(u() * g.length)]; e += q.e; m += q.m; }
    v.push(e / (m / 60));
  }
  v.sort((p, q) => p - q);
  return { events: ev, hours: +h.toFixed(3), clips: clips.length, sourceRecordings: g.length, perHour: +(ev / h).toFixed(2),
           poissonCI95: ST.poissonRateCI(ev, h).map(x => +x.toFixed(2)),
           bootstrapCI95: [+v[Math.floor(0.025 * B)].toFixed(2), +v[Math.floor(0.975 * B)].toFixed(2)] };
}

function main() {
  const a = process.argv.slice(2);
  const opt = (k) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : null; };
  const only = opt('--only') ? new Set(opt('--only').split(',')) : null;
  const level = +(opt('--level') || 3);
  const eng = H.loadEngine(opt('--root') ? { root: path.resolve(opt('--root')) } : {});
  const plaus = opt('--plaus') ? (j => j.model || j)(JSON.parse(fs.readFileSync(opt('--plaus'), 'utf8'))) : null;
  const results = [], escClips = [], escApp = Object.fromEntries(TIERS.map(k => [k, 0]));
  const t0 = Date.now();

  for (const f of MOZZ_FILES) {
    if (only && !only.has(f.name)) continue;
    const file = path.join(MOZZ, f.file);
    if (!fs.existsSync(file)) { console.warn(`skip ${f.name}: ${file} missing (run tools/real/fetch.sh)`); continue; }
    const { x, sr } = readWav(file);
    const y = resample(x, sr, SR);
    const exclude = f.noExclude ? [] : readSegments(path.join(MOZZ, 'speech_labels', f.file.replace(/\.wav$/, '.txt')));
    const frames = analyse(y, { level, lat: f.loc ? f.loc.lat : null, lng: f.loc ? f.loc.lng : null, exclude, eng, plaus });
    const s = { ...summarise(f.name, frames, f.truth), kind: f.kind, sites: f.sites, heldOut: false, sourceRate: sr };
    // Same audio with NO location prior: how much does GPS carry identification?
    if (f.truth && f.truth.species) {
      const s0 = summarise(f.name, analyse(y, { level, exclude, eng, plaus }), f.truth);
      s.noLocation = { genusAccuracy: s0.genusAccuracy, speciesAccuracy: s0.speciesAccuracy, speciesLevelEvents: s0.speciesLevelEvents };
    }
    results.push(s);
    console.log(JSON.stringify(s));
  }

  for (const c of escFiles()) {
    if (only && !only.has(c.name) && !only.has('esc50')) continue;
    // ESC-50 clips are independent 5-s recordings: run each on its own, after
    // 2 s of its own quietest-start calibration (prepend 2 s of the clip's
    // first 0.5 s, looped — the app always calibrates on the room first).
    let evs = 0, minutes = 0, locked = 0, frames = 0;
    const genus = {}, f0 = [], app = Object.fromEntries(TIERS.map(k => [k, 0]));
    for (const { file, src } of c.clips) {
      const { x, sr } = readWav(file);
      const y0 = resample(x, sr, SR);
      const lead = y0.subarray(0, Math.round(0.5 * SR)), pre = new Float32Array(Math.round(2.2 * SR));
      for (let i = 0; i < pre.length; i++) pre[i] = lead[i % lead.length] * 0.25;
      const y = new Float32Array(pre.length + y0.length); y.set(pre); y.set(y0, pre.length);
      const fr = analyse(y, { level, eng, plaus });
      const s = summarise(c.name, fr, null);
      evs += s.events; minutes += s.minutes; frames += fr.length;
      for (const k of TIERS) app[k] += s.app[k];
      if (c.kind === 'background') { escClips.push({ src, events: s.events, minutes: s.minutes }); for (const k of TIERS) escApp[k] += s.app[k]; }
      locked += fr.filter(q => !q.cal && q.dets.length).length;
      for (const [g, n] of Object.entries(s.genus)) genus[g] = (genus[g] || 0) + n;
      for (const q of fr) for (const d of q.dets) f0.push(d.f0);
    }
    const s = { name: c.name, kind: c.kind, clips: c.clips.length, minutes: +minutes.toFixed(1), events: evs,
                eventsPerHour: +(evs / (minutes / 60 || 1)).toFixed(1), clipsWithEvent: null, genus, app,
                f0: f0.length ? { median: +median(f0).toFixed(1), n: f0.length } : null };
    results.push(s);
    if (evs || c.kind === 'insects') console.log(JSON.stringify(s));
  }

  const esc = escClips.length ? { ...escSummary(escClips), app: escApp } : null;
  const out = opt('--json');
  if (out) fs.writeFileSync(out, JSON.stringify({ level, plaus: opt('--plaus') || 'engine', generated: new Date().toISOString(), seconds: (Date.now() - t0) / 1000, esc50: esc, results }, null, 1));
  if (esc) console.log(`\nESC-50 (held out, ${esc.clips} clips, 49 non-insect classes): ${esc.events} events in ${esc.hours} h → ${esc.perHour}/h ` +
                      `(95 %: Poisson ${esc.poissonCI95.join('–')}; bootstrap over ${esc.sourceRecordings} source recordings ${esc.bootstrapCI95.join('–')})`);
  if (esc) console.log(`ESC-50 as the app forms events (wingbeat ±10 %, 60 s): shown ${escApp.all} (confident, ≥ 0.70: ${escApp.confident}); until the sixth round, ` +
                      `when a new event needed confidence ≥ ${OLD_CONF_MIN}: counted ${escApp.old} (confident ${escApp.oldConfident})`);
  // Roll-up
  const bg = results.filter(r => r.kind === 'background');
  const bgMin = bg.reduce((s, r) => s + r.minutes, 0), bgEv = bg.reduce((s, r) => s + r.events, 0);
  console.log(`\nREAL BACKGROUND: ${bgEv} detection events in ${(bgMin / 60).toFixed(2)} h → ${(bgEv / (bgMin / 60 || 1)).toFixed(2)} false alarms/hour`);
  for (const r of results.filter(r => r.kind === 'mosquito')) {
    console.log(`MOSQUITO ${r.name.padEnd(24)} locked ${(r.lockedFraction * 100).toFixed(0)}% · ${r.events} events · genus ok ${r.genusAccuracy ?? '–'} · species ok ${r.speciesAccuracy ?? '–'} (n=${r.speciesLevelEvents ?? '–'}) · f0 median ${r.f0 ? r.f0.median : '–'} Hz [p10 ${r.f0 ? r.f0.p10 : '–'}, p90 ${r.f0 ? r.f0.p90 : '–'}]`);
  }
}

if (require.main === module) main();
module.exports = { readWav, resample, analyse, events, summarise, appEvents, appTiers, APP, OLD_CONF_MIN, TIERS };
