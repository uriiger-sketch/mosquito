#!/usr/bin/env node
'use strict';
/*
 * Held-out evaluation against HUMAN labels: the HumBug coarse-labelled Culex
 * recordings in HumBug-Mosquito/MFCC_features ("mfcc_weak - Culex": 57 phone
 * recordings, 8 kHz, 49.9 min; 5,824 one-second mosquito-presence labels from
 * the HumBug Zooniverse crowd-labelling, Kiskin et al. 2020). Verified
 * independent of the MozzBNN CDC Culex recording used for tuning (max
 * normalised cross-correlation 0.24). No parameter is fitted or chosen on it,
 * so it needs no dev/test grouping (tools/real/splits.js) — with one caveat:
 * the male-wingbeat component of the species model was added after looking
 * at this set's results, and it also widens the frequency range the engine
 * accepts. --no-male removes that component to show how much it moves the
 * numbers. The recordings are not in the HumBugDB metadata (none of the 57
 * ids), so whether they share a cage, phone or day is unknown.
 *
 *   node tools/real/labelled.js [--root <engine checkout>] [--levels 1,2,3,4,5] [--json out.json]     (levels 0 … 5)
 *        [--plaus model.json] [--no-male]
 *
 * Per file, the engine runs exactly as in the app (2 s calibration). Scores:
 *   episodes  labelled seconds merged across gaps ≤ 2 s (= one insect pass)
 *   recall    episodes with a detection frame within ±1 s
 *   unlabelled detection events  app-style events (tools/real/realdata.js
 *             events()) with no labelled second within ±2 s — an UPPER bound
 *             on false alarms (crowd labels miss faint mosquitoes)
 *   genus     genus of events that overlap a labelled episode (truth: Culex)
 * 95 % intervals resample whole RECORDINGS (cluster bootstrap): episodes of
 * one recording share an insect population, a phone and a room.
 *   tiers     what the app's user gets of it (realdata.js appTiers; docs/REAL_DATA.md,
 *             "Sixth round"): episodes with a detection frame of an event the app
 *             shows (`all`: every detection is an event) or of an event that has
 *             reached CONF_UPLOAD (`confident`), and the same for the app until
 *             the sixth round (`old`: a new event needed confidence ≥ 0.50;
 *             `oldConfident`); events and unlabelled events of each tier are the
 *             APP's events (joined by wingbeat ±10 %), not the genus-joined ones above.
 */
const fs = require('fs');
const path = require('path');
const H = require('../../tests/helpers');
const R = require('./realdata');

const DIR = process.env.HUMBUG_CULEX_DIR ||
  '/home/user/datasets/HumBug-Mosquito_MFCC_features/mfcc_weak - Culex/inputs';
const SR = 44100;

// Seeded cluster bootstrap of a ratio Σa/Σb over per-recording pairs.
function bootRatio(pairs, scale = 1, B = 2000) {
  let s = 0x85EBCA6B;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const v = [];
  for (let b = 0; b < B; b++) {
    let a = 0, d = 0;
    for (let i = 0; i < pairs.length; i++) { const p = pairs[Math.floor(u() * pairs.length)]; a += p[0]; d += p[1]; }
    if (d > 0) v.push(scale * a / d);
  }
  v.sort((p, q) => p - q);
  return [v[Math.floor(0.025 * v.length)], v[Math.floor(0.975 * v.length)]].map(x => +x.toFixed(3));
}

// Diagnostic: no male component (its mean pushed out of reach, so it neither
// adds probability nor widens the accepted f0 range).
function noMale(clf) { for (const m of clf.model.species) m.muM = Infinity; }

function labels() {
  const by = new Map();
  for (const line of fs.readFileSync(path.join(DIR, 'label.csv'), 'utf8').trim().split('\n')) {
    const [, id, a, b] = line.split(',').map(Number);
    if (!Number.isFinite(id)) continue;
    if (!by.has(id)) by.set(id, []);
    by.get(id).push([a, b]);
  }
  return by;
}

function episodes(segs) {
  const s = [...segs].sort((p, q) => p[0] - q[0]), out = [];
  for (const [a, b] of s) {
    const last = out[out.length - 1];
    if (last && a - last[1] <= 2) last[1] = Math.max(last[1], b); else out.push([a, b]);
  }
  return out;
}

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  const root = opt('--root', null);
  const eng = H.loadEngine(root ? { root: path.resolve(root) } : {});
  const levels = opt('--levels', '1,2,3,4,5').split(',').map(Number);
  const plaus = opt('--plaus', null) ? (j => j.model || j)(JSON.parse(fs.readFileSync(opt('--plaus'), 'utf8'))) : null;
  const patch = a.includes('--no-male') ? noMale : null;
  const lab = labels();
  const files = fs.readdirSync(path.join(DIR, 'audio')).filter(f => f.endsWith('.wav')).sort();
  const audio = files.map(f => {
    const { x, sr } = R.readWav(path.join(DIR, 'audio', f));
    return { id: +f.replace('.wav', ''), y: R.resample(x, sr, SR), seconds: x.length / sr };
  });
  const out = [];
  for (const level of levels) {
    let eps = 0, hit = 0, evN = 0, evUnl = 0, minutes = 0, genusOk = 0, genusN = 0;
    let inFrames = 0, culexCand = 0, maleSum = 0;
    const genus = {}, perRec = [];
    const tiers = Object.fromEntries(R.TIERS.map(k => [k, { detectedEpisodes: 0, events: 0, unlabelledEvents: 0 }]));
    for (const f of audio) {
      const ep = episodes(lab.get(f.id) || []);
      const frames = R.analyse(f.y, { level, eng, plaus, patch });
      minutes += f.seconds / 60;
      const det = frames.filter(q => !q.cal && q.dets.length).map(q => q.t);
      const rec = { eps: ep.length, hit: 0, unl: 0, min: f.seconds / 60 };
      for (const [s, e] of ep) { eps++; if (det.some(t => t >= s - 1 && t <= e + 1)) { hit++; rec.hit++; } }
      perRec.push(rec);
      // Identification inside labelled episodes, frame by frame.
      for (const q of frames) {
        if (q.cal || !q.dets.length || !ep.some(([s, e]) => q.t >= s - 1 && q.t <= e + 1)) continue;
        const d = q.dets[0]; inFrames++;
        if ((d.genusP && d.genusP.Culex || 0) >= 0.2) culexCand++;
        maleSum += Number.isFinite(d.maleP) ? d.maleP : 0;
      }
      const app = R.appTiers(frames);
      for (const k of R.TIERS) {
        const tag = (k === 'all' || k === 'confident' ? app.all : app.old).tag, conf = k === 'confident' || k === 'oldConfident';
        const dt = frames.filter((q, i) => tag[i].some(x => x && (!conf || x.conf))).map(q => q.t);
        for (const [s, e] of ep) if (dt.some(t => t >= s - 1 && t <= e + 1)) tiers[k].detectedEpisodes++;
        for (const ev of app.events[k]) { tiers[k].events++; if (!ep.some(([s, e]) => ev.last >= s - 2 && ev.t <= e + 2)) tiers[k].unlabelledEvents++; }
      }
      for (const ev of R.events(frames)) {
        evN++;
        const ov = ep.some(([s, e]) => ev.last >= s - 2 && ev.t <= e + 2);
        if (!ov) { evUnl++; rec.unl++; }
        else { genusN++; if (ev.genus === 'Culex') genusOk++; genus[ev.genus] = (genus[ev.genus] || 0) + 1; }
      }
    }
    const r = { level, files: audio.length, minutes: +minutes.toFixed(1), episodes: eps, detectedEpisodes: hit,
                recall: +(hit / (eps || 1)).toFixed(3), recallCI95: bootRatio(perRec.map(q => [q.hit, q.eps])),
                recordingsWithEpisodes: perRec.filter(q => q.eps).length,
                events: evN, unlabelledEvents: evUnl,
                unlabelledPerHour: +(evUnl / (minutes / 60)).toFixed(1), unlabelledPerHourCI95: bootRatio(perRec.map(q => [q.unl, q.min]), 60).map(x => +x.toFixed(1)),
                genusAccuracy: genusN ? +(genusOk / genusN).toFixed(3) : null, genusOfLabelledEvents: genus,
                culexCandidateFrames: inFrames ? +(culexCand / inFrames).toFixed(3) : null,
                meanMaleP: inFrames ? +(maleSum / inFrames).toFixed(3) : null, tiers };
    out.push(r);
    console.log(JSON.stringify(r));
  }
  const j = opt('--json', null);
  if (j) fs.writeFileSync(j, JSON.stringify({ root: root || '.', plaus: opt('--plaus', 'engine'), noMale: !!patch, generated: new Date().toISOString(), results: out }, null, 1));
}

if (require.main === module) main();
