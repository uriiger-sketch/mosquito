#!/usr/bin/env node
'use strict';
/*
 * Where does the engine lose a real mosquito? Instruments the UNMODIFIED
 * engine from outside on the real recordings of tools/real/splits.js (the
 * cache of tune.js), frame by frame, and reports (docs/REAL_DATA.md, "Third
 * round"):
 *
 *   node tools/real/diagnose.js <out.json> [--level 3] [--plaus folds.json|model.json]
 *        [--cfg '{"CONSTANT":value}'] [--recs id,id]        (Markdown tables on stdout)
 *
 * A description of whole recordings with a fixed engine: nothing is fitted or
 * chosen here, so every recording of splits.js (S.RECORDINGS) is used, each
 * streamed on its own from its start exactly as tune.js runRecording does.
 * With --plaus folds.json each recording is scored with the plausibility
 * model fitted without its site.
 *
 * Unit: the AUDIBLE FRAMES of the detector-independent estimator
 * (tune.js audibleFrames) and its tone f0; H1 bin = the strongest of the
 * estimator's bin ± 1.
 *
 *  1. Noise floor under the tone — does the per-bin floor learn the mosquito?
 *       net excess   engine floor at the H1 bin over the median floor of the
 *                    bins within ±150 Hz (±3 bins around H1 left out), minus
 *                    the same quantity of the recording-median spectrum (the
 *                    recording's own colour), dB;
 *       loss, tracks whitened SNR against a shadow floor that follows the
 *                    engine's update rule exactly but is frozen in every bin
 *                    within ±2 bins of H1/H2/H3 of a live engine track, minus
 *                    the engine's (before the local normaliser), dB: what
 *                    holding the floor under tracks could give back;
 *       loss, oracle the same with the floor frozen within ±2 bins of the
 *                    INDEPENDENT tone's H1/H2/H3 on every frame within ±1 s of
 *                    an audible frame. An upper bound that also freezes the
 *                    floor through broadband level changes, which the local
 *                    normaliser removes anyway: read it with the net excess;
 *       flags        calibrating, bin notched, on a track flagged `machine`,
 *                    and which branch updated the floor (strong-line rise or
 *                    the plain average).
 *  2. Frame blanking (BLANK_NORM) — share of audible frames discarded, run
 *     lengths, the mean local normaliser, and how far the tone stands above
 *     the LOCAL level (P / (floor · Z)) in blanked and in kept audible frames.
 *  3. Funnel — the first stage at which each audible frame stops (blanked, no
 *     track and why, track below τ, too young, eligible).
 *  4. Gates — for ELIGIBLE tracks (T ≥ τ, age ≥ BURST_MIN_AGE_S, median f0 in
 *     the search band): which lock-path gates fail, on what share of tracks,
 *     for mosquito tracks that follow the independent tone (tone within ±20 Hz
 *     on ≥ 30 % of their eligible frames, the rule of train.js) against the
 *     tracks of the background recordings; and what the burst path makes of
 *     the same tracks (hard vetoes, continuation mark, model score).
 */
const fs = require('fs');
const T = require('./tune');
const S = require('./splits');
const H = require('../../tests/helpers');

const SR = S.SR, N = S.N, HOP = S.HOP, BIN = SR / N, BINS = 1120, HOP_S = HOP / SR;
const eng = H.loadEngine();

const q = (a, p) => { if (!a.length) return null; const s = Float64Array.from(a).sort(); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const dB = (x) => 10 * Math.log10(x + 1e-300);
const r1 = (x) => (x == null || !Number.isFinite(x) ? null : +x.toFixed(1));
const r2 = (x) => (x == null || !Number.isFinite(x) ? null : +x.toFixed(2));
const share = (a, f) => (a.length ? +(a.filter(f).length / a.length).toFixed(3) : null);

// A fail string of _plausibility → its gate.
const GATE_ORDER = ['short', 'gaps', 'steady:n/a', 'steady', 'pitch', 'vibrato', 'h2>h1', 'harmonic', 'harmonic-comb', 'sub', 'pure',
                    'machine', 'machine-level', 'machine-decay', 'machine:sticky', 'range', 'loud'];
function gateOf(s) {
  if (s === 'machine:sticky') return s;
  if (s.startsWith('steady:n/a')) return 'steady:n/a';
  for (const g of ['machine-decay', 'machine-level', 'machine', 'harmonic-comb', 'harmonic', 'short', 'weak', 'gaps', 'pitch', 'sub', 'h2>h1', 'vibrato', 'pure', 'steady', 'range', 'loud']) if (s.startsWith(g)) return g;
  return s;
}

function diagnoseRecording(rec, level, over) {
  const { data, from, to } = T.span(rec), n = to - from, isMos = rec.kind !== 'background';
  const lab = isMos ? T.labelsFor([rec])[rec.id] : null, tone = isMos ? T.tonesFor([rec])[rec.id] : null;
  const clf = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN });
  clf.setSensitivity(level);
  if (Object.keys(over).length) clf._tune(over);
  clf.setTimeOfDay('none');
  if (rec.loc) clf.setLocation(rec.loc[0], rec.loc[1]);
  const ff = clf.ff, { kMin, kMax, kLo, kHi, nb } = ff;
  let last = null;
  const proc = ff.process.bind(ff);
  ff.process = (db) => (last = proc(db));               // the frame's own verdict (calibrating / blanked / no data)
  clf.beginCalibration();
  const calib = Math.round(2 * SR / HOP), FULL = new Float32Array(N / 2);

  // Recording-median spectrum per bin as a floor (median / ln 2 = the mean of exponential noise).
  const medF = new Float64Array(nb), col = new Float64Array(n);
  for (let k = 1; k < nb; k++) {
    for (let i = 0; i < n; i++) col[i] = Math.pow(10, data.spec[(from + i) * BINS + k] / 10);
    medF[k] = col.slice().sort()[n >> 1] / 0.693 + 1e-30;
  }
  // Oracle hold: frame → protected bins (stamp array, one per frame only where needed).
  const oracle = new Array(n).fill(null);
  if (isMos) {
    const R = Math.round(1 / HOP_S);
    for (let i = 0; i < n; i++) if (lab[i]) {
      const kb = Math.round(tone[i] / BIN);
      for (let j = Math.max(0, i - R); j <= Math.min(n - 1, i + R); j++) {
        const m = oracle[j] || (oracle[j] = new Uint8Array(nb));
        for (let h = 1; h <= 3; h++) for (let d = -2; d <= 2; d++) if (h * kb + d < nb) m[h * kb + d] = 1;
      }
    }
  }
  const shT = new Float64Array(nb), shO = new Float64Array(nb), prot = new Uint8Array(nb), notchPre = new Uint8Array(nb);
  const step = (sh, k, p, hold, notched) => {            // FarFieldTracker.process §1, one bin
    if (hold) return;
    if (notched) sh[k] += ff.aNotch * (p - sh[k]);
    else if (p > 4 * sh[k]) sh[k] *= 1 + ff.strongRise;
    else sh[k] += ff.aNoise * (p - sh[k]);
    if (sh[k] < 1e-16) sh[k] = 1e-16;
  };
  const nbr = Math.round(150 / BIN), tmp = [];
  const nbMed = (arr, k) => { tmp.length = 0; for (let d = -nbr; d <= nbr; d++) if (Math.abs(d) > 3 && k + d > 1 && k + d < nb) tmp.push(arr[k + d]); tmp.sort((a, b) => a - b); return tmp[tmp.length >> 1]; };

  const aud = [], tracks = new Map(), runs = [];
  const cnt = { post: 0, blanked: 0, loud: 0, trackFrames: 0, tracksSum: 0, mBlanked: [] };
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (i === calib) clf.endCalibration();
    FULL.fill(-160);
    FULL.set(data.spec.subarray((from + i) * BINS, (from + i) * BINS + BINS));
    const isAud = isMos && lab[i] === 1;
    let kt = 0, pre = 0, preNotch = false;
    if (isAud) {
      const kb = Math.round(tone[i] / BIN);
      kt = kb; for (let d = -1; d <= 1; d++) if (FULL[kb + d] > FULL[kt]) kt = kb + d;
      pre = ff.noise[kt]; preNotch = ff.notches.length > 0 && ff._notched(kt);
    }
    // State BEFORE the frame, as the floor update of this frame sees it.
    prot.fill(0);
    for (const t of ff.tracks) {
      const h = t.hist[t.hist.length - 1], f = h ? h.f : t.k * BIN;
      for (let hh = 1; hh <= 3; hh++) { const kc = Math.round(hh * f / BIN); for (let d = -2; d <= 2; d++) if (kc + d >= 0 && kc + d < nb) prot[kc + d] = 1; }
    }
    const anyNotch = ff.notches.length > 0;
    if (anyNotch) for (let k = kMin - 1; k <= kMax + 1; k++) notchPre[k] = ff._notched(k) ? 1 : 0;

    const dets = clf.analyze(FULL, null);
    const fr = last || {};
    if (fr.calibrating) { shT.set(ff.noise); shO.set(ff.noise); }
    else if (!fr.noData) {
      for (let k = kMin - 1; k <= kMax + 1; k++) {
        const p = ff.P[k], nt = anyNotch && notchPre[k];
        step(shT, k, p, prot[k], nt);
        step(shO, k, p, oracle[i] && oracle[i][k], nt);
      }
    }
    const postCal = i >= calib && !fr.calibrating && !fr.noData;
    let zMean = 0; for (let b = 0; b < ff.nBlk; b++) zMean += ff._zb[b];
    zMean /= ff.nBlk;
    if (postCal) {
      cnt.post++;
      if (fr.loud) cnt.loud++;
      if (ff.blanked) { cnt.blanked++; run++; cnt.mBlanked.push(zMean); } else { if (run) runs.push(run); run = 0; }
    }

    // ── gates of every eligible track on this frame ──
    const live = [];
    if (postCal && !ff.blanked) {
      for (const t of ff.tracks) {
        const h = t.hist[t.hist.length - 1], fNow = h ? h.f : t.k * BIN;
        const elig = t.T >= ff.TAU && t.age >= clf.BURST_MIN_AGE;
        let info = null;
        if (elig) {
          // The lock path as analyze() judged it on this frame …
          const gset = new Set((t.fails ? Array.from(t.fails) : t.reason ? [t.reason] : []).map(gateOf));
          if (t.reason && t.reason.startsWith('range')) gset.add('range');
          // … and the burst path's view of the same track (dry: no side effects).
          const pb = clf._plausibility(t, { minSnr: clf.cfg.BURST_MIN_SNR, minN: clf.cfg.BURST_MIN_N, edge: 0, dry: true });
          const hard = (pb.fails || []).filter(s => /^(sub|harmonic-comb|machine|pure)/.test(s)).map(gateOf);
          const pr = clf._plausP(pb.feat);
          info = { gset, hard, pr };
          let a = tracks.get(t.id);
          if (!a) tracks.set(t.id, a = { n: 0, match: 0, gate: {}, allPass: 0, hardN: 0, prMax: 0, burstCont: false, burst: false, locked: false, f: [], age: 0, feats: [] });
          a.n++; a.age = t.age; a.f.push(fNow);
          if (isMos && tone[i] > 0 && Math.abs(tone[i] - fNow) <= 20) a.match++;
          for (const g of gset) a.gate[g] = (a.gate[g] || 0) + 1;
          if (!gset.size) a.allPass++;
          if (hard.length) a.hardN++;
          a.prMax = Math.max(a.prMax, pr);
          if (t.burstCont) a.burstCont = true;
          if (t.burst && !t.burstCont) a.burst = true;
          if (t.locked) a.locked = true;
          const x = pb.feat;
          if (a.feats.length < 400) a.feats.push({ pres: x.pres, dfRate: x.dfRate, snr1: x.snr1, dom: x.dom, spread: x.spread, hRatio: x.hRatio, combFrac: x.combFrac, zf: x.zf, zl: x.zl, pr });
        }
        live.push({ t, fNow, elig, info });
      }
      cnt.trackFrames++; cnt.tracksSum += ff.tracks.length;
    }
    if (!isAud) continue;

    // ── the audible frame: floor, blanking, funnel ──
    const P = Math.pow(10, FULL[kt] / 10), f0 = tone[i];
    const a = { t: i * HOP_S, cal: i < calib || !!fr.calibrating, excl: !!data.excl[from + i], noData: !!fr.noData, blanked: !fr.calibrating && ff.blanked, notched: preNotch, zMean };
    a.net = (dB(ff.noise[kt]) - dB(nbMed(ff.noise, kt))) - (dB(medF[kt]) - dB(nbMed(medF, kt)));
    a.snr = dB(P / ff.noise[kt]); a.local = a.snr - dB(ff.Z[kt]);
    a.lossT = dB(P / shT[kt]) - a.snr; a.lossO = dB(P / shO[kt]) - a.snr;
    a.branch = a.cal ? 'cal' : preNotch ? 'notch' : P > 4 * pre ? 'strong' : 'average';
    if (ff.blanked) a.runPos = run;
    const near = live.filter(x => Math.abs(x.fNow - f0) <= 20), half = live.filter(x => Math.abs(x.fNow - f0 / 2) <= 10);
    if (a.cal) a.stage = 'calibrating';
    else if (a.excl) a.stage = 'excluded';
    else if (a.noData) a.stage = 'no data';
    else if (a.blanked) a.stage = 'blanked';
    else if (!near.length) {
      let sMax = 0;
      for (let d = -2; d <= 2; d++) { const k = kt + d; if (k >= kLo && k <= kHi) sMax = Math.max(sMax, ff.S[k]); }
      a.stage = kt < kLo || kt > kHi ? 'out of band' : half.length ? 'track at f0/2' : ff.veto[kt] ? 'veto'
        : sMax < 0.2 * ff.TAU ? 'statistic' : ff.tracks.length >= ff.cfg.MAX_TRACKS ? 'slots' : 'other';
    } else {
      const b = near.slice().sort((x, y) => y.t.T - x.t.T)[0];
      a.machineTrack = !!b.t.machine;
      if (b.t.T < ff.TAU) a.stage = 'below tau';
      else if (b.t.age < clf.BURST_MIN_AGE) a.stage = 'young';
      else { a.stage = 'eligible'; a.pass = b.info.gset.size === 0; a.cont = !!b.t.burstCont; a.pr = b.info.pr; }
    }
    a.det = dets.some(x => T.f0Relation(x.f0, f0) === 1);
    aud.push(a);
  }
  if (run) runs.push(run);
  return { rec: rec.id, site: rec.site, kind: rec.kind, minutes: n * HOP_S / 60, aud, tracks: [...tracks.values()], cnt, runs, tau: ff.TAU };
}

// ── summaries ─────────────────────────────────────────────────────────────
function recordingSummary(R) {
  const all = R.aud, A = all.filter(a => !a.cal && !a.noData), c = R.cnt;
  const out = { kind: R.kind, minutes: r1(R.minutes),
    framesBlanked: +(c.blanked / Math.max(1, c.post)).toFixed(4), framesLoudKept: +(c.loud / Math.max(1, c.post)).toFixed(4),
    blankRunsS: { median: r2(q(R.runs, 0.5) * HOP_S), p90: r2(q(R.runs, 0.9) * HOP_S), longest: r2(Math.max(0, ...R.runs) * HOP_S) },
    normaliserInBlanked: { median: r2(q(c.mBlanked, 0.5)), p90: r2(q(c.mBlanked, 0.9)) },
    meanLiveTracks: r2(c.tracksSum / Math.max(1, c.trackFrames)) };
  if (!A.length) return out;
  const third = Math.ceil(A.length / 3), bl = A.filter(a => a.blanked), ok = A.filter(a => !a.blanked);
  const d = (X, k) => ({ median: r1(q(X.map(a => a[k]), 0.5)), p10: r1(q(X.map(a => a[k]), 0.1)), p90: r1(q(X.map(a => a[k]), 0.9)), p99: r1(q(X.map(a => a[k]), 0.99)) });
  Object.assign(out, {
    audibleFrames: all.length, afterCalibration: A.length,
    floor: { net: d(A, 'net'), netFirstThird: r1(q(A.slice(0, third).map(a => a.net), 0.5)), netLastThird: r1(q(A.slice(-third).map(a => a.net), 0.5)),
             netShare3: share(A, a => a.net >= 3), netShare6: share(A, a => a.net >= 6),
             lossTracks: d(A, 'lossT'), lossTracksShare3: share(A, a => a.lossT >= 3),
             lossOracle: d(A, 'lossO'), lossOracleShare3: share(A, a => a.lossO >= 3),
             lossOracleKept: d(ok, 'lossO'), lossOracleKeptShare3: share(ok, a => a.lossO >= 3),
             notched: share(A, a => a.notched), machineTrack: share(A, a => a.machineTrack), calibrating: share(all, a => a.cal),
             strongRise: share(A, a => a.branch === 'strong'), average: share(A, a => a.branch === 'average') },
    blanking: { audibleBlanked: share(A, a => a.blanked), normaliserMedian: r2(q(bl.map(a => a.zMean), 0.5)), normaliserP90: r2(q(bl.map(a => a.zMean), 0.9)),
                snrBlanked: d(bl, 'snr'), snrKept: d(ok, 'snr'), localBlanked: d(bl, 'local'), localKept: d(ok, 'local'),
                runPositionS: { median: r2(q(bl.map(a => a.runPos), 0.5) * HOP_S), p90: r2(q(bl.map(a => a.runPos), 0.9) * HOP_S) } },
  });
  const st = {}; for (const a of all) st[a.stage] = (st[a.stage] || 0) + 1;
  const E = all.filter(a => a.stage === 'eligible');
  out.funnel = { stages: st, eligible: E.length, lockAllPass: E.filter(a => a.pass).length, continuation: E.filter(a => a.cont).length,
                 pr06: E.filter(a => a.pr >= 0.6).length, pr08: E.filter(a => a.pr >= 0.8).length, detectionAtPitch: all.filter(a => a.det).length };
  return out;
}

function gateTable(tr) {
  const out = { tracks: tr.length, trackFrames: tr.reduce((s, t) => s + t.n, 0), gates: {} };
  const names = new Set(); for (const t of tr) for (const g of Object.keys(t.gate)) names.add(g);
  for (const g of names) {
    out.gates[g] = { frameShare: +(tr.reduce((s, t) => s + (t.gate[g] || 0), 0) / Math.max(1, out.trackFrames)).toFixed(3),
                     ever: tr.filter(t => t.gate[g]).length, mostly: tr.filter(t => (t.gate[g] || 0) > 0.5 * t.n).length, always: tr.filter(t => (t.gate[g] || 0) === t.n).length };
  }
  out.anyAllPassFrame = tr.filter(t => t.allPass > 0).length;
  out.locked = tr.filter(t => t.locked).length;
  out.hardVetoAlways = tr.filter(t => t.hardN === t.n).length;
  out.continuation = tr.filter(t => t.burstCont).length;
  out.burst = tr.filter(t => t.burst).length;
  out.prMax = Object.fromEntries([0.5, 0.6, 0.7, 0.8].map(th => [th, tr.filter(t => t.prMax >= th).length]));
  out.lengthS = { median: r2(q(tr.map(t => t.age), 0.5) * HOP_S), p90: r2(q(tr.map(t => t.age), 0.9) * HOP_S) };
  const feats = tr.flatMap(t => t.feats);
  const fq = (k) => { const v = feats.map(f => f[k]).filter(Number.isFinite); return v.length ? [0.25, 0.5, 0.75].map(p => +q(v, p).toPrecision(3)) : null; };
  out.features = Object.fromEntries(['pres', 'dfRate', 'snr1', 'dom', 'spread', 'hRatio', 'combFrac', 'zf', 'zl', 'pr'].map(k => [k, fq(k)]));
  out.modulationMeasurable = +(feats.filter(f => Number.isFinite(f.zf)).length / Math.max(1, feats.length)).toFixed(3);
  return out;
}

function trackGroups(Rs, cfg) {
  const G = { cdc: [], field: [], other: [], background: [] };
  for (const R of Rs) for (const t of R.tracks) {
    const fm = q(t.f, 0.5);
    if (!(fm >= cfg.F_LO && fm <= cfg.F_HI)) continue;
    if (R.kind === 'background') G.background.push(t);
    else if (t.match / t.n >= 0.3) (R.kind === 'mosquito' ? G.cdc : G.field).push(t);
    else G.other.push(t);
  }
  return Object.fromEntries(Object.entries(G).map(([k, v]) => [k, gateTable(v)]));
}

// ── Markdown ──────────────────────────────────────────────────────────────
const NAME = { 'cdc-ae-aegypti': 'CDC *Ae. aegypti*', 'cdc-ae-albopictus': 'CDC *Ae. albopictus*', 'cdc-cx-quinquefasciatus': 'CDC *Cx. quinquefasciatus*',
               'ifakara-s1': 'Ifakara session 1', 'ifakara-s2': 'Ifakara session 2', drc: 'DRC', 'bus-stop': 'Bus stop', 'construction-site': 'Construction site', 'speech-background': 'Indoor speech' };
const pc = (x, dgt = 1) => (x == null ? '—' : (100 * x).toFixed(dgt) + ' %');
function markdown(res) {
  const L = [], recs = Object.entries(res.recordings), mos = recs.filter(([, r]) => r.audibleFrames);
  L.push(`Level ${res.level}; plausibility model: ${res.plaus}; constants: ${JSON.stringify(res.cfg)}\n`);
  L.push('**1. Noise floor under the tone (audible frames after calibration)**\n');
  L.push('| Recording | Audible frames | Net floor excess under the tone: median / 90th pct (dB) | … first → last third (dB) | … frames ≥ 3 dB / ≥ 6 dB | SNR lost vs a floor frozen under live tracks: median / 90th / 99th pct (dB) | … frames losing ≥ 3 dB | vs the oracle hold: median / 90th pct (dB), all / kept frames | Notched / machine track / calibrating | Floor update: strong-line rise / plain average |');
  L.push('|---|---|---|---|---|---|---|---|---|---|');
  for (const [id, r] of mos) {
    const f = r.floor;
    L.push(`| ${NAME[id] || id} | ${r.afterCalibration} | ${f.net.median} / ${f.net.p90} | ${f.netFirstThird} → ${f.netLastThird} | ${pc(f.netShare3)} / ${pc(f.netShare6)} | ${f.lossTracks.median} / ${f.lossTracks.p90} / ${f.lossTracks.p99} | ${pc(f.lossTracksShare3)} | ${f.lossOracle.median} / ${f.lossOracle.p90}, ${f.lossOracleKept.median} / ${f.lossOracleKept.p90} | ${pc(f.notched)} / ${pc(f.machineTrack)} / ${pc(f.calibrating)} | ${pc(f.strongRise)} / ${pc(f.average)} |`);
  }
  L.push('\n**2. Frame blanking**\n');
  L.push('| Recording | All frames blanked | Audible frames blanked | Blank runs: median / 90th pct / longest (s) | Mean normaliser in blanked frames: median (audible ones) | Tone above the local level in blanked audible frames: median / 10th pct (dB) | … in kept audible frames: median / 10th pct (dB) | Live tracks, mean (of 4) |');
  L.push('|---|---|---|---|---|---|---|---|');
  for (const [id, r] of recs) {
    const b = r.blanking;
    L.push(`| ${NAME[id] || id} | ${pc(r.framesBlanked)} | ${b ? pc(b.audibleBlanked) : '—'} | ${r.blankRunsS.median} / ${r.blankRunsS.p90} / ${r.blankRunsS.longest} | ${r.normaliserInBlanked.median}${b ? ` (${b.normaliserMedian})` : ''} | ${b ? `${b.localBlanked.median} / ${b.localBlanked.p10}` : '—'} | ${b ? `${b.localKept.median} / ${b.localKept.p10}` : '—'} | ${r.meanLiveTracks} |`);
  }
  L.push('\n**3. Where an audible frame stops**\n');
  const ST = [['calibrating', 'In the 2-s start-up calibration'], ['excluded', 'Excluded (speech label)'], ['blanked', '**Frame blanked** (`BLANK_NORM`)'], ['statistic', 'No track at the tone: track statistic below 0.2 τ'],
              ['veto', 'No track: sub-harmonic veto on the frame'], ['track at f0/2', 'No track at f0, one at f0/2'], ['slots', 'No track: all four track slots held by other tracks'], ['other', 'No track: other (peak merged with a neighbour, association)'],
              ['out of band', 'Tone bin outside the search band'], ['below tau', 'Track at the tone, below τ'], ['young', 'Track ≥ τ, younger than 0.35 s'], ['eligible', 'Track eligible (≥ τ, ≥ 0.35 s)']];
  L.push('| Stage | ' + mos.map(([id]) => NAME[id] || id).join(' | ') + ' |');
  L.push('|---|' + mos.map(() => '---').join('|') + '|');
  L.push('| Audible frames | ' + mos.map(([, r]) => r.audibleFrames).join(' | ') + ' |');
  for (const [k, lab] of ST) L.push(`| ${lab} | ` + mos.map(([, r]) => pc((r.funnel.stages[k] || 0) / r.audibleFrames)).join(' | ') + ' |');
  L.push('| … eligible frames on which every lock-path gate passes | ' + mos.map(([, r]) => `${r.funnel.lockAllPass} of ${r.funnel.eligible}`).join(' | ') + ' |');
  L.push('| … on a track marked a continuation (cannot burst) | ' + mos.map(([, r]) => pc(r.funnel.continuation / Math.max(1, r.funnel.eligible))).join(' | ') + ' |');
  L.push('| … model score ≥ 0.6 / ≥ 0.8 | ' + mos.map(([, r]) => `${pc(r.funnel.pr06 / Math.max(1, r.funnel.eligible))} / ${pc(r.funnel.pr08 / Math.max(1, r.funnel.eligible))}`).join(' | ') + ' |');
  L.push('| Audible frames with a detection at the tone\'s pitch | ' + mos.map(([, r]) => pc(r.funnel.detectionAtPitch / r.audibleFrames)).join(' | ') + ' |');
  const G = res.tracks;
  L.push('\n**4. Gates on eligible tracks** (fail on more than half of the track\'s eligible frames: share (tracks) / fail on every frame)\n');
  L.push(`| Lock-path gate | CDC mosquito tracks (${G.cdc.tracks}) | Field mosquito tracks (${G.field.tracks}) | Background tracks (${G.background.tracks}) | Track-frames failing: CDC / field / background | Background share ÷ mosquito share (CDC + field) |`);
  L.push('|---|---|---|---|---|---|');
  const names = new Set(GATE_ORDER.filter(g => ['cdc', 'field', 'background'].some(k => G[k].gates[g])));
  for (const k of ['cdc', 'field', 'background']) for (const g of Object.keys(G[k].gates)) names.add(g);
  const cell = (g, n) => { const x = g.gates[n]; return x && g.tracks ? `${pc(x.mostly / g.tracks, 0)} (${x.mostly}) / ${pc(x.always / g.tracks, 0)}` : '0 % (0) / 0 %'; };
  const fs_ = (g, n) => (g.gates[n] ? pc(g.gates[n].frameShare, 0) : '0 %');
  for (const n of names) {
    const m = ((G.cdc.gates[n] || {}).mostly || 0) + ((G.field.gates[n] || {}).mostly || 0), mN = G.cdc.tracks + G.field.tracks;
    const b = ((G.background.gates[n] || {}).mostly || 0) / Math.max(1, G.background.tracks);
    L.push(`| \`${n}\` | ${cell(G.cdc, n)} | ${cell(G.field, n)} | ${cell(G.background, n)} | ${fs_(G.cdc, n)} / ${fs_(G.field, n)} / ${fs_(G.background, n)} | ${m ? (b / (m / mN)).toFixed(2) : b ? '∞' : '—'} |`);
  }
  const row = (lab, f) => L.push(`| ${lab} | ${f(G.cdc)} | ${f(G.field)} | ${f(G.background)} | | |`);
  const of = (k, g) => `${k} (${pc(k / Math.max(1, g.tracks), 0)})`;
  row('≥ 1 frame with every lock gate passing', g => of(g.anyAllPassFrame, g));
  row('locked', g => String(g.locked));
  row('burst path: hard veto on every frame', g => of(g.hardVetoAlways, g));
  row('burst path: marked a continuation (cannot burst)', g => of(g.continuation, g));
  row('burst path: best model score ≥ 0.5 / 0.6 / 0.7 / 0.8', g => [0.5, 0.6, 0.7, 0.8].map(t => pc(g.prMax[t] / Math.max(1, g.tracks), 0)).join(' / '));
  row('burst path: counted as a burst at this level', g => of(g.burst, g));
  row('track length: median / 90th pct (s)', g => `${g.lengthS.median} / ${g.lengthS.p90}`);
  L.push('\n**5. Track features, quartiles 25 / 50 / 75 %** (burst-path gating; `MosquitoClassifier._plausibility`)\n');
  L.push(`| Feature | CDC mosquito tracks | Field mosquito tracks | Other tracks in mosquito recordings (${G.other.tracks}) | Background tracks |`);
  L.push('|---|---|---|---|---|');
  for (const k of Object.keys(G.cdc.features)) L.push(`| ${k} | ` + ['cdc', 'field', 'other', 'background'].map(g => (G[g].features[k] || []).join(' / ')).join(' | ') + ' |');
  L.push('| modulation measurable (share of frames) | ' + ['cdc', 'field', 'other', 'background'].map(g => pc(G[g].modulationMeasurable)).join(' | ') + ' |');
  return L.join('\n');
}

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  if (!a[0] || a[0].startsWith('--')) {
    console.error('usage: diagnose.js <out.json> [--level N] [--plaus folds.json|model.json] [--cfg JSON] [--recs id,id]');
    process.exit(2);
  }
  const level = +opt('--level', 3), cfg = opt('--cfg', null) ? JSON.parse(opt('--cfg')) : {};
  const plaus = opt('--plaus', null) ? JSON.parse(fs.readFileSync(opt('--plaus'), 'utf8')) : null;
  const only = opt('--recs', null) ? opt('--recs').split(',') : null;
  const modelFor = (rec) => !plaus ? null : plaus.folds ? (plaus.folds[rec.site].model || plaus.folds[rec.site]) : (plaus.model || plaus);
  const res = { level, cfg, plaus: !plaus ? 'shipped' : plaus.folds ? 'fitted without the recording\'s site' : 'given', recordings: {} };
  const Rs = [];
  let engCfg = null;
  for (const rec of S.RECORDINGS) {
    if (only && !only.includes(rec.id)) continue;
    const m = modelFor(rec), R = diagnoseRecording(rec, level, { ...cfg, ...(m ? { PLAUS_MODEL: m } : {}) });
    Rs.push(R);
    res.recordings[rec.id] = recordingSummary(R);
    console.error(`${rec.id}: ${R.aud.length} audible frames, ${R.tracks.length} eligible tracks`);
  }
  engCfg = new eng.MosquitoClassifier({ sampleRate: SR, fftSize: N, binHz: BIN }).cfg;
  res.tracks = trackGroups(Rs, { F_LO: cfg.F_LO || engCfg.F_LO, F_HI: cfg.F_HI || engCfg.F_HI });
  fs.writeFileSync(a[0], JSON.stringify(res, null, 1));
  console.log(markdown(res));
}

if (require.main === module) main();
module.exports = { diagnoseRecording, recordingSummary, gateTable, gateOf };
