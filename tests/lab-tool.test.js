'use strict';
// tools/real/lab.js — the lab/field recording analysis (docs/LAB_PROTOCOL.md).
// Synthetic recordings with KNOWN truth: two "colonies" 4 % apart in wingbeat
// f0, males 1.45× females, f0 rising 1.5 %/°C, two phones (one 44.1 kHz and
// quiet, one 48 kHz, twice as noisy, with a −0.4 % clock error), a mosquito
// tone falling as 1/r with distance in pink noise. The tool must recover the
// colony effect, the temperature slope, a sensible d50 per phone, the phone
// bias, and flag the planted data-quality problems. Plus statistics checked
// against scipy, the estimator against tools/real/tune.js, and schema errors.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const H = require('./helpers');
const { FIXTURES, rng: wavRng } = require('./e2e/make-wav');
const L = require('../tools/real/lab');
const S = require('../tools/real/lab-stats');

const ROOT = path.join(__dirname, '..');
const LN_T = Math.log(1.015);                     // true temperature slope: 1.5 %/°C
const COLONY_B = 1.04;                            // colony B beats 4 % faster
const MALE = 1.45;
const PHONES = {
  P1: { model: 'SynthPhone A', sr: 44100, noise: 0.003, clock: 1 },
  P2: { model: 'SynthPhone B', sr: 48000, noise: 0.006, clock: 0.996 },   // clock 0.4 % slow → f0 reads 0.4 % low
};

function wav16(file, x, sr) {
  const n = x.length, b = Buffer.alloc(44 + 2 * n);
  b.write('RIFF', 0); b.writeUInt32LE(36 + 2 * n, 4); b.write('WAVE', 8); b.write('fmt ', 12);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sr, 24);
  b.writeUInt32LE(2 * sr, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(2 * n, 40);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, x[i])) * 32767), 44 + 2 * i);
  fs.writeFileSync(file, b);
}
// Room noise: the e2e fixtures' pink-noise generator, rescaled.
function pink(n, rms, seed) {
  const x = FIXTURES['quiet-room'].build(n, wavRng(seed)), k = rms / 0.003;
  for (let i = 0; i < n; i++) x[i] *= k;
  return x;
}
function record(dir, file, { phone, seconds, toneStart = 0, f0 = 0, amp = 0, seed }) {
  const p = PHONES[phone], n = Math.round(seconds * p.sr), x = pink(n, p.noise, seed);
  if (amp > 0) {
    const m = H.mosquitoTone(n, f0 * p.clock, amp, H.rng(seed + 7), Math.round(toneStart * p.sr), p.sr);
    for (let i = 0; i < n; i++) x[i] += m[i];
  }
  wav16(path.join(dir, file), x, p.sr);
}
const csvCell = (v) => { if (v === undefined || v === null) return ''; const s = String(v); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
function writeMeta(file, rows) {
  fs.writeFileSync(file, [L.COLUMNS.join(','), ...rows.map(r => L.COLUMNS.map(c => csvCell(r[c])).join(','))].join('\n') + '\n');
}
function baseRow(phone, session, trial, extra) {
  const p = PHONES[phone];
  return { file: `${session}_${trial}_${phone}.wav`, session_id: session, trial_id: trial, date: '2027-01-12', start_time: '10:00', lights_on: '06:00',
           role: 'test', phone_id: phone, phone_model: p.model, os: 'TestOS 1', recorder_app: 'synth 1', recorded_format: 'wav',
           sample_rate_hz: p.sr, voice_processing: 'off', mic_orientation: 'flat_bottom_toward_cage', background: 'quiet',
           temp_c: 26, rh_pct: 60, pressure_hpa: 1000, ...extra };
}

// ── the synthetic study ───────────────────────────────────────────────────
function buildStudy(dir) {
  const rows = [], R = H.rng(20270112);
  let seed = 1000;
  // Range: caged females of colony A, 1/r amplitude, ±25 % trial-to-trial loudness
  // (flight position/activity). Phones rotate: P1 at D[r], P2 at D[r+3].
  const D = [5, 10, 20, 40, 80, 160], A10 = 0.0016;
  for (let cage = 1; cage <= 2; cage++) {
    for (let r = 0; r < 6; r++) {
      const trial = `T${cage}${r}`, loud = Math.exp(0.25 * R.g());
      for (const [phone, d] of [['P1', D[r]], ['P2', D[(r + 3) % 6]]]) {
        record(dir, `S01_${trial}_${phone}.wav`, { phone, seconds: 12, toneStart: 4, f0: 560, amp: A10 * (10 / d) * loud, seed: seed++ });
        rows.push(baseRow(phone, 'S01', trial, { experiment: 'range', distance_cm: d, species: 'Culex pipiens', colony: 'A', sex: 'female',
          n_mosquitoes: 3, cage_id: `R${cage}`, age_days: 5, fed_status: 'sugar', room_only_until_s: 4, score_from_s: 5, flight_observed: 'yes' }));
      }
    }
  }
  // Empty-cage negative controls.
  for (const phone of ['P1', 'P2']) {
    record(dir, `S01_T90_${phone}.wav`, { phone, seconds: 12, seed: seed++ });
    rows.push(baseRow(phone, 'S01', 'T90', { experiment: 'range', distance_cm: 10, sex: 'none', n_mosquitoes: 0, cage_id: 'E1',
      room_only_until_s: 4, score_from_s: 5 }));
  }
  // Colony × sex × temperature, one cage per cell, five temperatures; P2 also
  // records the 20/26/32 °C trials (balanced), so its clock bias is measurable.
  const truth = [];
  let t = 0;
  for (const colony of ['A', 'B']) for (const sex of ['female', 'male']) for (const T of [20, 23, 26, 29, 32]) {
    const trial = `C${String(++t).padStart(2, '0')}`;
    const f0 = 560 * (colony === 'B' ? COLONY_B : 1) * (sex === 'male' ? MALE : 1) * Math.exp(LN_T * (T - 26) + 0.01 * R.g());
    truth.push({ trial, colony, sex, T, f0 });
    for (const phone of (T % 6 === 2 ? ['P1', 'P2'] : ['P1'])) {
      record(dir, `S01_${trial}_${phone}.wav`, { phone, seconds: 8, toneStart: 3, f0, amp: 0.01, seed: seed++ });
      rows.push(baseRow(phone, 'S01', trial, { experiment: 'colony', distance_cm: 10, species: 'Culex pipiens', colony, sex, n_mosquitoes: 8,
        cage_id: `K${t}`, age_days: colony === 'B' ? null : 4, fed_status: 'sugar', temp_c: T, start_time: `${10 + (t % 8)}:15`,
        room_only_until_s: 3, score_from_s: 4, flight_observed: 'yes' }));
    }
  }
  rows.find(r => r.file === 'S01_C01_P2.wav').sample_rate_hz = 44100;   // planted: metadata disagrees with the file
  // Free flight with the insect audible from the first second (no room-only
  // lead): whitened by the matched empty-room control instead of itself.
  record(dir, 'S01_T81_P1.wav', { phone: 'P1', seconds: 12, toneStart: 0, f0: 600, amp: 0.004, seed: seed++ });
  rows.push(baseRow('P1', 'S01', 'T81', { experiment: 'free_flight', mic_orientation: 'flat_screen_up', species: 'Culex pipiens', colony: 'A',
    sex: 'female', n_mosquitoes: 20, age_days: 5, fed_status: 'sugar', score_from_s: 2 }));
  // Recorder check: P1 steady but overloaded (clipped); P2 fades like a noise suppressor.
  for (const phone of ['P1', 'P2']) {
    const p = PHONES[phone], n = 20 * p.sr, x = pink(n, p.noise, seed++);
    for (let i = 0; i < n; i++) x[i] += (phone === 'P1' ? 1.3 : 0.1 * (1 - 0.8 * i / n)) * Math.sin(2 * Math.PI * 600 * i / p.sr);
    wav16(path.join(dir, `S01_T00_${phone}.wav`), x, p.sr);
    rows.push(baseRow(phone, 'S01', 'T00', { experiment: 'device_check', distance_cm: 20, tone_hz: 600, score_from_s: 2, temp_c: null, rh_pct: null }));
  }
  // A compressed file the tool cannot read.
  fs.writeFileSync(path.join(dir, 'S01_T99_P1.m4a'), Buffer.from('\0\0\0\x18ftypM4A \0\0\0\0'));
  rows.push(baseRow('P1', 'S01', 'T99', { file: 'S01_T99_P1.m4a', recorded_format: 'm4a', experiment: 'colony', distance_cm: 10, species: 'Culex pipiens',
    colony: 'A', sex: 'female', n_mosquitoes: 8, cage_id: 'K99', age_days: 4, fed_status: 'sugar', score_from_s: 4 }));
  writeMeta(path.join(dir, 'metadata.csv'), rows);
  return { rows, truth };
}

let study = null;
function getStudy() {
  if (!study) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-lab-'));
    const built = buildStudy(dir);
    const t0 = Date.now();
    const out = L.runLab({ dir, boot: 1000 });
    study = { dir, ...built, ...out, seconds: (Date.now() - t0) / 1000 };
    // LAB_TEST_REPORT=/some/prefix keeps the synthetic report for a look.
    if (process.env.LAB_TEST_REPORT) {
      fs.writeFileSync(`${process.env.LAB_TEST_REPORT}.md`, out.markdown);
      fs.writeFileSync(`${process.env.LAB_TEST_REPORT}.json`, JSON.stringify(out.report, null, 1));
    }
  }
  return study;
}
test.after(() => { if (study) fs.rmSync(study.dir, { recursive: true, force: true }); });

// ── end to end ────────────────────────────────────────────────────────────
test('recovers the colony effect, the temperature slope and the sex ratio', () => {
  const { report } = getStudy(), M = report.f0.model;
  assert.equal(M.trials, 20);
  assert.equal(M.referenceColony, 'A');
  const c = M.colonyEffects[0];
  assert.equal(c.term, 'colony B vs A');
  assert.ok(Math.abs(c.percent - 4) < 1.2, `colony effect ${c.percent} % (truth +4 %)`);
  assert.ok(c.lo > 0 && c.lo < 4 && c.hi > 4, `CI [${c.lo}, ${c.hi}] should contain 4 and exclude 0`);
  const T = M.temperature;
  assert.ok(Math.abs(T.percentPerC - 1.5) < 0.2, `temperature ${T.percentPerC} %/°C (truth 1.5)`);
  assert.ok(T.lo < 1.5 && T.hi > 1.5, `temperature CI [${T.lo}, ${T.hi}]`);
  assert.ok(Math.abs(M.maleFemaleRatio.ratio - MALE) < 0.03, `male/female ${M.maleFemaleRatio.ratio}`);
  assert.ok(M.residualSd < 0.03);
  // Table: f0 standardised to 26 °C close to the generating values.
  const cell = report.f0.byColonySex.find(r => r.colony === 'B' && r.sex === 'female');
  assert.ok(Math.abs(cell.f0At26Hz / (560 * COLONY_B) - 1) < 0.02, `B female at 26 °C: ${cell.f0At26Hz} Hz`);
  assert.equal(cell.slopeSource, 'fitted');
  // Session effects cannot be fitted with one session; air density can (pressure, RH given).
  assert.equal(M.withSessionEffects, undefined);
  assert.ok(Math.abs(M.airDensity.corrWithTemperature) > 0.99);
});

test('independent f0 per recording matches the generated wingbeat', () => {
  const { report, truth } = getStudy();
  for (const tr of truth) {
    const r = report.f0.perRecording.find(q => q.file === `S01_${tr.trial}_P1.wav`);
    assert.ok(r.tonalFrames >= 30, `${r.file}: ${r.tonalFrames} tonal frames`);
    assert.equal(r.whitening, 'room_only_lead');
    assert.ok(Math.abs(r.median / tr.f0 - 1) < 0.006, `${r.file}: ${r.median} Hz vs ${tr.f0.toFixed(1)} Hz`);
  }
});

test('no room-only lead: the matched empty control whitens, so a continuously audible insect is still measured', () => {
  const { report } = getStudy();
  const r = report.recordings.find(q => q.file === 'S01_T81_P1.wav');
  assert.equal(r.whitening, 'matched_control');
  assert.equal(r.whiteningControl, 'S01_T90_P1.wav');            // same session, phone and background
  assert.ok(r.f0.tonalFraction > 0.8, `tonal fraction ${r.f0.tonalFraction}`);
  assert.ok(Math.abs(r.f0.median / 600 - 1) < 0.005, `f0 ${r.f0.median} Hz`);
  const ff = report.freeFlight.find(q => q.phoneModel === 'SynthPhone A');
  assert.equal(ff.recordings, 1);
  assert.equal(ff.withEvent, 1);
  assert.ok(!report.warnings.some(w => w.code === 'self_whitened'));
});

test('detection range: P(detect) falls with distance, d50 per phone is sensible', () => {
  const { report } = getStudy();
  const g = (m) => report.range.find(r => r.phoneModel === m && r.level === 3);
  const a = g('SynthPhone A'), b = g('SynthPhone B');
  assert.equal(a.evaluable, 12); assert.equal(b.evaluable, 12);
  assert.equal(a.byDistance[0].p, 1, 'every 5 cm trial detected');
  assert.equal(a.byDistance[a.byDistance.length - 1].p, 0, 'no 160 cm trial detected');
  for (const d of a.byDistance) assert.ok(d.lo <= d.p && d.p <= d.hi);
  // Amplitude threshold ≈ 4e-4 in this noise → ≈ 40 cm for the quiet phone, ≈ half for the noisy one.
  assert.ok(a.fit.declines && a.fit.d50Cm >= 20 && a.fit.d50Cm <= 80, `phone A d50 ${a.fit.d50Cm} cm`);
  assert.ok(b.fit.declines && b.fit.d50Cm >= 8 && b.fit.d50Cm <= 45, `phone B d50 ${b.fit.d50Cm} cm`);
  assert.ok(a.fit.d50Cm > b.fit.d50Cm, 'the noisier phone has the shorter range');
  for (const f of [a.fit, b.fit]) {
    assert.ok(f.d50Lo === null || f.d50Lo < f.d50Cm);
    assert.ok(f.d50Hi === null || f.d50Hi > f.d50Cm);
    assert.ok(f.oddsRatioPerDoubling < 1);
  }
});

test('negative controls, recorder check and phone bias', () => {
  const { report } = getStudy();
  for (const fa of report.falseAlarms) assert.equal(fa.events, 0, `${fa.phoneModel}: ${fa.events} false alarms`);
  assert.ok(report.falseAlarms[0].perHourHi > 0, 'a zero count still has an upper bound');
  const d1 = report.deviceCheck.find(d => d.phone === 'P1'), d2 = report.deviceCheck.find(d => d.phone === 'P2');
  assert.ok(d1.steady && Math.abs(d1.toneHz - 600) < 6);
  assert.ok(!d2.steady && d2.driftDb < -5, `fading tone drift ${d2.driftDb} dB`);
  const b1 = report.f0.bias.find(b => b.phone === 'P1'), b2 = report.f0.bias.find(b => b.phone === 'P2');
  assert.ok(b2.trials >= 12, `${b2.trials} trials`);   // 12 colony trials + range trials both phones heard
  assert.ok(Math.abs(b2.medianPercent - b1.medianPercent + 0.4) < 0.15, `P2 − P1 = ${(b2.medianPercent - b1.medianPercent).toFixed(3)} % (clock −0.4 %)`);
});

test('data-quality warnings: clipping, sample-rate mismatch, lossy file, missing covariates', () => {
  const { report, markdown } = getStudy();
  const codes = new Set(report.warnings.map(w => w.code));
  for (const c of ['clipping', 'sample_rate_mismatch', 'not_wav', 'lossy', 'missing_covariate', 'not_steady']) assert.ok(codes.has(c), `warning ${c}`);
  const clip = report.warnings.find(w => w.code === 'clipping');
  assert.match(clip.message, /S01_T00_P1\.wav/);
  const m4a = report.warnings.find(w => w.code === 'not_wav');
  assert.match(m4a.message, /ffmpeg -n -i "S01_T99_P1\.m4a" -c:a pcm_s16le "S01_T99_P1\.wav"/);
  assert.ok(report.input.skipped.some(s => s.file === 'S01_T99_P1.m4a'));
  const miss = report.warnings.find(w => w.code === 'missing_covariate' && w.column === 'age_days');
  assert.match(miss.message, /16 recording/);   // colony B: 10 trials, 6 of them on both phones
  assert.match(markdown, /## Detection range/);
  assert.match(markdown, /colony B vs A: \+\d\.\d\d %/);
});

test('deterministic: the same input gives a byte-identical report', () => {
  const { dir, rows } = getStudy();
  const sub = path.join(dir, 'subset');
  fs.mkdirSync(sub);
  const pick = rows.filter(r => ['S01_C03_P1.wav', 'S01_C13_P1.wav', 'S01_T10_P1.wav', 'S01_T90_P2.wav'].includes(r.file));
  for (const r of pick) fs.copyFileSync(path.join(dir, r.file), path.join(sub, r.file));
  writeMeta(path.join(sub, 'metadata.csv'), pick);
  const a = L.runLab({ dir: sub, boot: 200 }), b = L.runLab({ dir: sub, boot: 200 });
  assert.equal(JSON.stringify(a.report), JSON.stringify(b.report));
  assert.equal(a.markdown, b.markdown);
  assert.ok(!JSON.stringify(a.report).includes(sub), 'no absolute paths in the report');
});

// ── the estimator is the project's ────────────────────────────────────────
test('tonalF0 reproduces tune.js audibleFrames exactly (band 380–900 Hz, self-whitening)', () => {
  const T = require('../tools/real/tune');
  const R = H.rng(5), n = 20 * H.SR, x = H.whiteNoise(n, 0.002, R);
  // Intermittent passes (the estimator's premise): 0.6 s bursts every 2 s.
  const tone = H.mosquitoTone(n, 610, 0.004, R);
  for (let i = 0; i < n; i++) if ((i / H.SR) % 2 < 0.6) x[i] += tone[i];
  const sp = L.spectra(x, 1120);                  // tune.js cache layout: 1120 bins
  const idx = Array.from({ length: sp.nF }, (_, i) => i);
  const mine = L.tonalF0(sp, idx, idx, [380, 900]);
  const ref = T.audibleFrames(sp.spec, 0, sp.nF);
  const flags = new Uint8Array(sp.nF); for (const t of mine) flags[t.i] = 1;
  assert.deepEqual(Array.from(flags), Array.from(ref));
  assert.ok(mine.length > 20);
  const f0s = new Float32Array(sp.nF);
  T.audibleFrames(sp.spec, 0, sp.nF, f0s);
  for (const t of mine) {
    assert.equal(t.bin * H.BIN_HZ, f0s[t.i]);
    assert.ok(Math.abs(t.f0 - t.bin * H.BIN_HZ) <= 0.5 * H.BIN_HZ + 1e-9);
  }
  assert.ok(Math.abs(S.median(mine.map(t => t.f0)) / 610 - 1) < 0.005);
});

// ── statistics (reference values from scipy 1.18) ─────────────────────────
test('statistics agree with scipy', () => {
  const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} vs ${b}`);
  close(S.chi2inv(0.975, 2), 7.377758908227871);
  close(S.chi2inv(0.025, 10), 3.2469727802368413);
  close(S.chi2inv(0.975, 200), 241.05789550631093);
  close(S.poissonCI(0).hi, 3.6888794541139354);
  close(S.poissonCI(5).lo, 1.6234863901184207);
  close(S.poissonCI(5).hi, 11.66833207932267);
  const w = S.wilson(3, 5);
  close(w.lo, 0.2307242812760128); close(w.hi, 0.882379225767352);
  assert.equal(S.wilson(0, 5).lo, 0);
  close(S.airDensity(20, 0, 1013.25), 1.2040847588826422);
  // Firth logistic + profile d50 under complete separation (detected < 40 cm, half at 40, none beyond).
  const xs = [], ys = [];
  for (const d of [5, 10, 20, 40, 80, 160]) for (let r = 0; r < 4; r++) { xs.push(Math.log(d)); ys.push(d < 40 ? 1 : d === 40 ? (r < 2 ? 1 : 0) : 0); }
  const p = S.d50Profile(xs, ys);
  close(p.b0, 12.76476363, 1e-6); close(p.b1, -3.46181998, 1e-6);
  close(p.x50, 3.687298507855593, 1e-7); close(p.lo, 3.200456448924263, 1e-7); close(p.hi, 4.175723439005897, 1e-7);
  // OLS recovers exact coefficients from noiseless data; CR1 needs ≥ 2 clusters.
  const X = [], y = [];
  for (let i = 0; i < 12; i++) { X.push([1, i % 2, (i % 5) - 2]); y.push(2 + 0.3 * (i % 2) - 0.1 * ((i % 5) - 2)); }
  const f = S.ols(X, y);
  close(f.beta[0], 2, 1e-12); close(f.beta[1], 0.3, 1e-12); close(f.beta[2], -0.1, 1e-12);
  assert.equal(S.ols(X.map(r => [r[0], r[1], r[1]]), y), null, 'rank-deficient design → null');
  assert.equal(S.cr1(X, f.resid, f.XtXinv, X.map(() => 'one')), null);
});

test('cluster bootstrap is stratified and seeded', () => {
  const units = [];
  for (let c = 0; c < 6; c++) for (let k = 0; k < 3; k++) units.push({ c, s: c % 2, v: c + k / 10 });
  const run = (seed) => S.clusterBootstrap(units, { clusterOf: u => u.c, stratumOf: u => u.s, B: 50, seed,
    stat: smp => [smp.filter(u => u.s === 0).length, smp.filter(u => u.s === 1).length] });
  const a = run(3);
  assert.equal(a.clusters, 6); assert.equal(a.strata, 2); assert.equal(a.failed, 0);
  for (const [n0, n1] of a.values) { assert.equal(n0, 9); assert.equal(n1, 9); }   // 3 clusters × 3 units per stratum, always
  assert.deepEqual(run(3).values, a.values);
});

test('flight evidence: observer or reference recorder; no evidence anywhere keeps all trials', () => {
  const rec = (trial, role, flight, tonal) => ({ row: { experiment: 'range', n_mosquitoes: 3, session_id: 'S1', trial_id: trial, role, flight_observed: flight },
                                                  f0: { tonalFrames: tonal } });
  const e = L.flightEvidence([rec('A', 'test', 'yes', 0), rec('B', 'test', null, 0), rec('B', 'reference', null, 5),
                              rec('C', 'test', 'no', 0), rec('C', 'reference', null, 1), rec('D', 'test', 'no', 0), rec('D', 'reference', null, 9)], { minRefTonal: 3 });
  assert.deepEqual(['A', 'B', 'C', 'D'].map(k => e.byTrial.get(`S1/${k}`).evaluable), [true, true, false, true]);
  assert.deepEqual(e.conflicts, ['S1/D']);
  const none = L.flightEvidence([rec('A', 'test', null, 0), rec('B', 'test', 'unknown', 0)], { minRefTonal: 3 });
  assert.ok(none.noEvidence && [...none.byTrial.values()].every(v => v.evaluable));
});

// ── metadata schema ───────────────────────────────────────────────────────
function tmpMeta(text, files = []) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-lab-csv-'));
  fs.writeFileSync(path.join(dir, 'metadata.csv'), text);
  for (const f of files) fs.writeFileSync(path.join(dir, f), '');
  return dir;
}
function loadErr(dir) {
  try { L.loadMetadata(path.join(dir, 'metadata.csv'), dir); } catch (e) { assert.ok(e instanceof L.LabError, e.stack); return e; } finally { fs.rmSync(dir, { recursive: true, force: true }); }
  assert.fail('expected a LabError');
}
const good = (over = {}) => ({ ...baseRow('P1', 'S01', 'T01', {}), experiment: 'colony', distance_cm: 10, species: 'Culex pipiens', colony: 'A',
                               sex: 'female', n_mosquitoes: 5, cage_id: 'K1', age_days: 4, fed_status: 'sugar', room_only_until_s: 20, score_from_s: 35,
                               flight_observed: 'yes', ...over });
const csv = (rows) => [L.COLUMNS.join(','), ...rows.map(r => L.COLUMNS.map(c => csvCell(r[c])).join(','))].join('\n') + '\n';

test('schema: a missing required column is a clear error', () => {
  const header = L.COLUMNS.filter(c => c !== 'score_from_s' && c !== 'phone_model');
  const e = loadErr(tmpMeta(header.join(',') + '\n' + header.map(() => 'x').join(',') + '\n'));
  assert.match(e.errors.join('\n'), /required column\(s\) missing: phone_model, score_from_s/);
});

test('schema: every bad cell is reported with its line and column, in one error', () => {
  const rows = [
    good({ file: 'S01_T01_P1.wav' }),
    good({ file: 'S01_T02_P1.wav', trial_id: 'T02', sex: 'Femle', distance_cm: 'ten' }),
    good({ file: 'S01_T03_P1.wav', trial_id: 'T03', sex: 'none', n_mosquitoes: 4 }),
    good({ file: 'S01_T04_P1.wav', trial_id: 'T04', cage_id: '', date: '12/01/2027', score_from_s: 1 }),
    good({ file: 'S01_T01_P1.wav', trial_id: 'T05' }),
    good({ file: 'S01_T06_P1.wav', trial_id: 'T06', room_only_until_s: 50, voice_processing: 'maybe' }),
  ];
  const e = loadErr(tmpMeta(csv(rows), ['S01_T01_P1.wav', 'S01_T02_P1.wav', 'S01_T03_P1.wav', 'S01_T04_P1.wav']));
  const all = e.errors.join('\n');
  assert.match(e.message, /problem\(s\) in metadata\.csv/);
  assert.match(all, /line 3 \(S01_T02_P1\.wav\): column 'sex': 'Femle' is not one of: female, male, mixed, none/);
  assert.match(all, /line 3 \(S01_T02_P1\.wav\): column 'distance_cm': 'ten' is not a number/);
  assert.match(all, /line 4 \(S01_T03_P1\.wav\): sex 'none' with n_mosquitoes 4/);
  assert.match(all, /line 5 \(S01_T04_P1\.wav\): column 'date': '12\/01\/2027' is not a date as YYYY-MM-DD/);
  assert.match(all, /line 5 \(S01_T04_P1\.wav\): column 'score_from_s': 1 is outside 2/);
  assert.match(all, /line 5 \(S01_T04_P1\.wav\): column 'cage_id' is required for experiment 'colony'/);
  assert.match(all, /line 7 \(S01_T06_P1\.wav\): column 'voice_processing': 'maybe' is not one of: off, on, unknown/);
  assert.match(all, /line 7 \(S01_T06_P1\.wav\): room_only_until_s \(50\) must not be after score_from_s \(35\)/);
});

test('schema: duplicates and missing files are errors; --skip-missing turns the latter into warnings', () => {
  const rows = [good({ file: 'S01_T01_P1.wav' }), good({ file: 'S01_T01_P1.wav', trial_id: 'T02' }), good({ file: 'S01_T03_P1.wav', trial_id: 'T03' })];
  const e = loadErr(tmpMeta(csv(rows), ['S01_T01_P1.wav']));
  const all = e.errors.join('\n');
  assert.match(all, /line 3: file 'S01_T01_P1\.wav' is also listed on line 2/);
  assert.match(all, /line 4: file 'S01_T03_P1\.wav' not found/);
  const dir = tmpMeta(csv([rows[0], rows[2]]), ['S01_T01_P1.wav']);
  const ok = L.loadMetadata(path.join(dir, 'metadata.csv'), dir, { skipMissing: true });
  fs.rmSync(dir, { recursive: true, force: true });
  assert.equal(ok.rows.find(r => r.file === 'S01_T03_P1.wav')._skip, 'file not found');
  assert.ok(ok.warnings.some(w => w.code === 'missing_file'));
});

test('CSV: Excel BOM, CRLF, quoted commas, semicolons with decimal commas, case-insensitive values', () => {
  const r = good({ notes: 'a, "quoted" note', experiment: 'Colony', sex: 'Female' });
  const text = '﻿' + [L.COLUMNS.join(';'), L.COLUMNS.map(c => (c === 'temp_c' ? '24,5' : csvCell(r[c]).replace(/^([^"].*;.*)$/, '"$1"'))).join(';')].join('\r\n') + '\r\n';
  const dir = tmpMeta(text, ['S01_T01_P1.wav']);
  const { rows } = L.loadMetadata(path.join(dir, 'metadata.csv'), dir);
  fs.rmSync(dir, { recursive: true, force: true });
  assert.equal(rows.length, 1);
  assert.equal(rows[0].temp_c, 24.5);
  assert.equal(rows[0].notes, 'a, "quoted" note');
  assert.equal(rows[0].experiment, 'colony');
  assert.equal(rows[0].sex, 'female');
  assert.throws(() => L.parseCSV('a,b\n"open,1\n'), /never closed/);
});

test('the template matches the schema; its example rows are valid apart from the absent audio', () => {
  const tpl = fs.readFileSync(path.join(ROOT, 'tools/real/lab-metadata.template.csv'), 'utf8');
  const { rows } = L.parseCSV(tpl);
  assert.deepEqual(rows[0].cells, L.COLUMNS);
  const dir = tmpMeta(tpl);
  const e = loadErr(dir);
  assert.ok(e.errors.length === rows.length - 1 && e.errors.every(x => /not found in/.test(x)), e.errors.join('\n'));
});

test('LAB_PROTOCOL.md documents every metadata column', () => {
  const doc = fs.readFileSync(path.join(ROOT, 'docs/LAB_PROTOCOL.md'), 'utf8');
  for (const c of L.COLUMNS) assert.ok(doc.includes(`| \`${c}\``), `column ${c} missing from the schema table`);
});

test('CLI: a bad metadata file exits 1 and names the problem; m4a help names the conversion', () => {
  const dir = tmpMeta('file,session_id\nx.wav,S01\n');
  const r = spawnSync(process.execPath, [path.join(ROOT, 'tools/real/lab.js'), dir], { encoding: 'utf8' });
  fs.rmSync(dir, { recursive: true, force: true });
  assert.equal(r.status, 1, r.stderr);
  assert.match(r.stderr, /required column\(s\) missing: trial_id, date, start_time/);
  assert.match(L.conversionHelp('a b.m4a'), /ffmpeg -n -i "a b\.m4a" -c:a pcm_s16le "a b\.wav"/);
  assert.match(L.conversionHelp('a b.m4a'), /ORIGINAL sample rate|without changing the sample rate/);
});
