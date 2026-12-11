#!/usr/bin/env node
'use strict';
/*
 * Collect track-level training rows for the learned flight-plausibility model.
 *
 *   node tools/real/collect.js <out.jsonl> [--min-age 0.35] [--synth-minutes 3]
 *        [--synth-seeds dev|test] [--no-real] [--cfg '{"MAX_TRACKS":8}']
 *
 * --cfg: engine constants of the structure the model is fitted for (a model
 * scores the tracks and features of ONE tracker: docs/REAL_DATA.md, "Fourth round").
 *
 * One row per (vote-eligible track, frame): the plausibility features the
 * engine computes for that track (MosquitoClassifier._plausibility), the hard
 * physics vetoes it tripped, a label and a weight 1/(frames of that track), so
 * every TRACK contributes equally regardless of how long it lived.
 *
 * Every real recording of tools/real/splits.js is streamed WHOLE, on its own,
 * from its start (2 s calibration), and every row carries its recording (rec)
 * and site. No split is applied here: train.js and accumulate-sim.js pick the
 * rows of a fold's dev or test side from splits.js, so a recording can never
 * contribute to both.
 *
 *   label 1  tracks ≥ 300 Hz in a real mosquito recording (train.js keeps the
 *            ones that follow the independently detected tone,
 *            tools/real/tune.js audibleFrames)
 *   label 0  tracks in real non-mosquito recordings, and in synthetic adversary
 *            scenes (tools/eval/corpus.js) generated with the --synth-seeds
 *            seeds (dev: training; test: reporting only) — except midges and
 *            male mosquitoes, which are genuinely mosquito-like
 *
 * Features deliberately exclude f0 and absolute level (see train.js).
 */
const fs = require('fs');
const T = require('./tune');
const S = require('./splits');
const H = require('../../tests/helpers');
const C = require('../eval/corpus');
const Sy = require('../eval/synth');
const { rng, seedFrom, Analyser } = require('../lib/dsp');

const SR = 44100, N = H.N, HOP = H.HOP, BIN = SR / N, BINS = T.BINS;
const eng = H.loadEngine();
// Modulation measurable on quiet insects; tracks eligible from MIN_TRACK_S
// (override with --min-age) so sub-second flight bursts are represented.
// The steadiness gating is the burst path's (js/detector.js: BURST_MIN_SNR,
// BURST_MIN_N, run-edge frames kept), whose features the model scores.
let COLLECT_CFG = { STEADY_MIN_SNR: 4, STEADY_MIN_N: 5, STEADY_EDGE: 0 };

function makeClf(loc) {
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN, hopSamples: HOP });
  clf.setSensitivity(3);
  clf._tune(COLLECT_CFG);
  clf.setTimeOfDay('none');
  if (loc) clf.setLocation(loc[0], loc[1]);
  clf.beginCalibration();
  return clf;
}

const VETO = /^(sub|harmonic-comb|machine|pure)/;
function rowsFromFrame(clf, meta, label, rows, counts, inWindow, toneF0 = 0, tSec = 0) {
  for (const t of clf.ff.tracks) {
    if (!t.feat || t.age < clf.MIN_TRACK || t.T < clf.ff.TAU) continue;
    const f0 = clf._trackF0(t);
    if (!(f0 >= 300 && f0 <= 1000)) continue;
    const key = `${meta.src}#${t.id}`;
    counts.set(key, (counts.get(key) || 0) + 1);
    const f = t.feat;
    // Instantaneous track frequency (latest live frame): real insects glide at
    // ~65 Hz/s, so the track's multi-second mean f0 lags the tone.
    let fNow = f0;
    for (let j = t.hist.length - 1; j >= 0; j--) if (t.hist[j]) { fNow = t.hist[j].f; break; }
    rows.push({ key, y: label, src: meta.src, rec: meta.rec, site: meta.site, kind: meta.kind, t: +tSec.toFixed(3), fNow: +fNow.toFixed(1),
                win: inWindow ? 1 : 0, match: toneF0 > 0 && Math.abs(toneF0 - fNow) <= 20 ? 1 : 0,
                veto: (t.fails || []).some(q => VETO.test(q)),
                x: { pres: f.pres, dfRate: f.dfRate, subFrac: f.subFrac, combFrac: f.combFrac, dom: f.dom,
                     spread: f.spread, hRatio: f.hRatio, zf: f.zf, zl: f.zl, ubf: f.ubf, ubl: f.ubl,
                     slope: f.slope, stN: f.n, hasSt: f.zf !== undefined ? 1 : 0 } });
  }
}

function realRows(rows, counts) {
  for (const rec of S.RECORDINGS) {
    const { data, from, to } = T.span(rec);
    const isMos = rec.kind !== 'background';
    // Per-frame f0 of the independently detected tone (0 = none). A track is a
    // POSITIVE only if on ≥ 30 % of its frames that tone sits within ±20 Hz of
    // the track (train.js): co-existing noise tracks in a mosquito recording
    // are not. Labels use the recording's own median, like tune.js.
    // (T.labelsFor / tonesFor: tune.js audibleFrames on this span; off 8192 / 4096, G0's labels.)
    const toneF0 = isMos ? T.tonesFor([rec])[rec.id] : new Float32Array(to - from);
    const audible = isMos ? T.labelsFor([rec])[rec.id] : null;
    const win = new Uint8Array(to - from);
    if (isMos) T.audibleWindows(audible).forEach((a, k) => { if (a) win.fill(1, k * T.W10, (k + 1) * T.W10); });
    const clf = makeClf(rec.loc), full = new Float32Array(N / 2), calib = Math.round(2 * SR / HOP);
    for (let i = from; i < to; i++) {
      if (i - from === calib) clf.endCalibration();
      full.fill(-160); full.set(data.spec.subarray(i * BINS, i * BINS + BINS));
      clf.analyze(full, null);
      if (i - from < calib || data.excl[i]) continue;
      rowsFromFrame(clf, { src: rec.id, rec: rec.id, site: rec.site, kind: rec.kind }, isMos ? 1 : 0, rows, counts,
                    isMos && win[i - from], isMos ? toneF0[i - from] : 0, (i - from) * HOP / SR);
    }
    console.error(`  ${rec.id} (${rec.site}): rows so far ${rows.length}`);
  }
}

function synthRows(seeds, minutes, rows, counts) {
  const skip = new Set(['insect_midge', 'mosquito_male']);
  for (const [cls, def] of Object.entries(C.CLASSES)) {
    if (skip.has(cls)) continue;
    const seed = seedFrom(seeds, 'plaus', cls, 0);
    const scene = new Sy.Scene(SR, [new C.RoomNoise(SR, rng(seedFrom(seed, 'room'))), def.make(SR, rng(seed))]);
    const clf = makeClf(null), an = new Analyser(N), frame = new Float32Array(N);
    const hops = Math.floor(minutes * 60 * SR / HOP), calib = Math.round(2 * SR / HOP);
    let filled = 0, fi = 0;
    for (let h = 0; h < hops; h++) {
      const blk = scene.next(HOP);
      frame.copyWithin(0, HOP);
      for (let i = 0; i < HOP; i++) { const v = blk[i]; frame[N - HOP + i] = v > 1 ? 1 : v < -1 ? -1 : v; }
      filled += HOP; if (filled < N) continue;
      if (fi === calib) clf.endCalibration();
      clf.analyze(an.db(frame), frame);
      if (fi++ >= calib) rowsFromFrame(clf, { src: `synth:${cls}`, kind: 'synthetic', seeds }, 0, rows, counts, false, 0, fi * HOP / SR);
    }
  }
  console.error(`  synthetic adversaries (${seeds} seeds): rows so far ${rows.length}`);
}

function main() {
  const a = process.argv.slice(2);
  const out = a[0], opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  if (!out || a.includes('--split')) {
    console.error('usage: collect.js <out.jsonl> [--min-age S] [--synth-minutes M] [--synth-seeds dev|test] [--no-real] [--cfg JSON]\n' +
                  '(no --split: rows of whole recordings carry rec/site; train.js selects sides via splits.js)');
    process.exit(2);
  }
  const seeds = opt('--synth-seeds', 'dev'), minutes = +opt('--synth-minutes', 3);
  if (seeds !== 'dev' && seeds !== 'test') throw new Error('--synth-seeds must be dev or test');
  if (opt('--min-age', null)) COLLECT_CFG = { ...COLLECT_CFG, MIN_TRACK_S: +opt('--min-age') };
  if (opt('--cfg', null)) COLLECT_CFG = { ...COLLECT_CFG, ...JSON.parse(opt('--cfg')) };
  const rows = [], counts = new Map();
  if (!a.includes('--no-real')) realRows(rows, counts);
  if (minutes > 0) synthRows(seeds, minutes, rows, counts);
  const match = new Map();
  for (const r of rows) if (r.y) match.set(r.key, (match.get(r.key) || 0) + r.match);
  const fd = fs.openSync(out, 'w');
  for (const r of rows) {
    r.w = 1 / counts.get(r.key);
    if (r.y) r.trackMatch = +(match.get(r.key) / counts.get(r.key)).toFixed(3);
    fs.writeSync(fd, JSON.stringify(r) + '\n');
  }
  fs.closeSync(fd);
  const by = {};
  for (const r of rows) { const k = `${r.y}:${r.site || r.kind}`; by[k] = by[k] || { rows: 0, tracks: new Set() }; by[k].rows++; by[k].tracks.add(r.key); }
  console.error(Object.entries(by).map(([k, v]) => `${k} rows=${v.rows} tracks=${v.tracks.size}`).join('\n'));
}

if (require.main === module) main();
