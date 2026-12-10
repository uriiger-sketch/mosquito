#!/usr/bin/env node
'use strict';
/*
 * Label-side physics of the analysis geometry (docs/REAL_DATA.md, "Seventh
 * round: analysis window and hop"). Descriptive: nothing here chooses anything.
 *
 *   node tools/real/geometry.js diag [--json out.json]
 *
 * Runs the detector-independent tone estimator (tune.js audibleFrames) on the
 * spectra of REAL_CACHE at the geometry of this run (MN_FFT / MN_HOP,
 * tests/helpers.js; 8192 / 4096 unless set) and prints, per mosquito / field
 * recording:
 *   • audible seconds (audible frames × hop) and audible 10-s windows by THIS
 *     geometry's estimator (same thresholds: tone ≥ 12 dB above its ±150 Hz
 *     neighbourhood and above its own bin's median), and how many of G0's
 *     audible windows are among them (off G0; needs REAL_LABELS);
 *   • the tone's pitch rate |Δf| / hop between consecutive audible frames
 *     (f by parabolic interpolation of the tone bin in dB; pairs more than
 *     3 bins apart are another tone and are left out): quartiles and 90th pct.
 *     The estimator noise of a pair is ≈ 0.95 × 0.47 bin / √SNR / hop, printed
 *     beside it at the 12 dB the label requires (an upper bound of the noise);
 *   • runs of consecutive audible frames: count, median and 90th pct length,
 *     and the share of runs (and of audible frames in such runs) shorter than
 *     2, 4 and 8 frames. At G0 the same shares are also given for hops 2048 and
 *     1024 under the conversion "a run of n frames is n × 93 ms of tone".
 */
const fs = require('fs');
const T = require('./tune');
const S = require('./splits');

const SR = 44100, N = T.N, HOP = T.HOP, BIN = SR / N, BINS = T.BINS, HOP_S = HOP / SR;
const q = (a, p) => a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : NaN;

function diagRecording(rec) {
  const { data, from, to } = T.span(rec), n = to - from, f0s = new Float32Array(n);
  const lab = T.audibleFrames(data.spec, from, to, f0s);
  // Interpolated tone frequency of an audible frame.
  const fOf = (i) => {
    const k = Math.round(f0s[i] / BIN), o = (from + i) * BINS;
    const a = data.spec[o + k - 1], b = data.spec[o + k], c = data.spec[o + k + 1], den = a - 2 * b + c;
    return (k + (den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / den)) : 0)) * BIN;
  };
  const rates = [], runs = [];
  let run = 0, pairs = 0, jumps = 0;
  for (let i = 0; i < n; i++) {
    if (lab[i]) {
      run++;
      if (i > 0 && lab[i - 1]) {
        pairs++;
        if (Math.abs(f0s[i] - f0s[i - 1]) > 3.5 * BIN) jumps++;
        else rates.push(Math.abs(fOf(i) - fOf(i - 1)) / HOP_S);
      }
    } else if (run) { runs.push(run); run = 0; }
  }
  if (run) runs.push(run);
  rates.sort((a, b) => a - b); runs.sort((a, b) => a - b);
  const frames = runs.reduce((s, v) => s + v, 0);
  const shorter = (m, scale = 1) => {            // runs of fewer than m frames at a hop `scale` times denser
    const r = runs.filter(v => v * scale < m);
    return { runs: +(r.length / (runs.length || 1)).toFixed(3), frames: +(r.reduce((s, v) => s + v, 0) / (frames || 1)).toFixed(3) };
  };
  const win = T.audibleWindows(lab), out = {
    site: rec.site, kind: rec.kind, hours: +(n * HOP_S / 3600).toFixed(3),
    audibleSeconds: +(frames * HOP_S).toFixed(1), audibleShare: +(frames / n).toFixed(4),
    audibleWindows: win.filter(Boolean).length, windows: win.length,
    rate: { pairs, jumps, q25: +q(rates, 0.25).toFixed(1), median: +q(rates, 0.5).toFixed(1), q75: +q(rates, 0.75).toFixed(1), p90: +q(rates, 0.9).toFixed(1),
            noiseAt12dB: +(0.954 * 0.47 * BIN / Math.sqrt(15.85) / HOP_S).toFixed(1) },
    runs: { count: runs.length, medianFrames: q(runs, 0.5), p90Frames: q(runs, 0.9), medianMs: Math.round(q(runs, 0.5) * HOP_S * 1000), p90Ms: Math.round(q(runs, 0.9) * HOP_S * 1000),
            lt2: shorter(2), lt4: shorter(4), lt8: shorter(8) },
  };
  if (T.G0) out.runs.atHop = { 2048: { lt2: shorter(2, 2), lt4: shorter(4, 2), lt8: shorter(8, 2) }, 1024: { lt2: shorter(2, 4), lt4: shorter(4, 4), lt8: shorter(8, 4) } };
  else {
    const w0 = T.audibleWindows(T.labelsFor([rec])[rec.id]);
    out.g0Windows = w0.filter(Boolean).length;
    out.g0WindowsAlsoHere = w0.filter((a, k) => a && win[k]).length;
  }
  return out;
}

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  if (a[0] !== 'diag') { console.error('usage: geometry.js diag [--json out.json]   (MN_FFT / MN_HOP, REAL_CACHE, REAL_LABELS: see header)'); process.exit(2); }
  const res = { n: N, hop: HOP, recordings: {} };
  for (const rec of S.RECORDINGS) if (rec.kind !== 'background') res.recordings[rec.id] = diagRecording(rec);
  if (opt('--json', null)) fs.writeFileSync(opt('--json'), JSON.stringify(res, null, 1));
  const pc = (v) => (100 * v).toFixed(0) + ' %';
  console.log(`Geometry ${N} / ${HOP} (window ${(1000 * N / SR).toFixed(0)} ms, hop ${(1000 * HOP_S).toFixed(0)} ms, bin ${BIN.toFixed(2)} Hz)\n`);
  console.log('| Recording | Audible s (share) | Audible windows' + (T.G0 ? '' : ' (of G0\'s)') + ' | Pitch rate Hz/s: q25 / median / q75 / p90 (pairs; jumps left out; noise at 12 dB) | Runs: n, median / p90 ms | Runs < 2 / 4 / 8 frames (share of audible frames in them) |');
  console.log('|---|---|---|---|---|---|');
  for (const [id, r] of Object.entries(res.recordings)) {
    console.log(`| ${id} | ${r.audibleSeconds} (${(100 * r.audibleShare).toFixed(1)} %) | ${r.audibleWindows}/${r.windows}` + (T.G0 ? '' : ` (${r.g0WindowsAlsoHere}/${r.g0Windows})`) +
      ` | ${r.rate.q25} / ${r.rate.median} / ${r.rate.q75} / ${r.rate.p90} (${r.rate.pairs}; ${r.rate.jumps}; ${r.rate.noiseAt12dB}) | ${r.runs.count}, ${r.runs.medianMs} / ${r.runs.p90Ms}` +
      ` | ${pc(r.runs.lt2.runs)} (${pc(r.runs.lt2.frames)}) / ${pc(r.runs.lt4.runs)} (${pc(r.runs.lt4.frames)}) / ${pc(r.runs.lt8.runs)} (${pc(r.runs.lt8.frames)}) |`);
  }
  if (T.G0) {
    console.log('\nThe same runs at a denser hop (a run of n frames = n × 93 ms of tone): share of runs shorter than 2 / 4 / 8 frames\n');
    console.log('| Recording | hop 4096 | hop 2048 | hop 1024 |\n|---|---|---|---|');
    for (const [id, r] of Object.entries(res.recordings)) {
      const f = (x) => `${pc(x.lt2.runs)} / ${pc(x.lt4.runs)} / ${pc(x.lt8.runs)}`;
      console.log(`| ${id} | ${f(r.runs)} | ${f(r.runs.atHop[2048])} | ${f(r.runs.atHop[1024])} |`);
    }
  }
}

if (require.main === module) main();
module.exports = { diagRecording };
