#!/usr/bin/env node
'use strict';
/*
 * Physics budgets for docs/INNOVATION.md: proximity (near-field gain, room
 * reverberation, the in-bin ↔ harness SNR mapping and the detection it buys),
 * two-microphone / two-phone tests, horns and resonators, ultrasonic
 * micro-Doppler, and CO₂ from a yeast–sugar lure. Every number printed is
 * computed here from the stated inputs; inputs marked (assumed) or
 * (unverified) are not measurements.
 *
 *   node tools/innovation/budgets.js            # Markdown tables
 *   node tools/innovation/budgets.js --json out.json
 */
const fs = require('fs');
const path = require('path');
const { rng, Analyser } = require('../lib/dsp');
const C = require('../eval/corpus');

const C_SOUND = 343;                           // m/s at 20 °C
const say = (...a) => console.log(a.join(' '));
const db = (x) => 10 * Math.log10(x);
const k = (f) => 2 * Math.PI * f / C_SOUND;

// ── 1. near field ────────────────────────────────────────────────────────────
// Pressure magnitude on the axis of a point dipole: |p| ∝ (1/r)·√(1 + 1/(kr)²)
// (the 1/(jkr) term of the dipole's near field); monopole: |p| ∝ 1/r.
const dipole = (r, f) => Math.sqrt(1 + 1 / (k(f) * r) ** 2) / r;
const monopole = (r) => 1 / r;
const gainDb = (fn, r, f, r0 = 1) => 20 * Math.log10(fn(r, f) / fn(r0, f));

// ── 2. room: direct + reverberant field of the mosquito's own sound ──────────
// Critical distance r_c = 0.057·√(Q·V/T60) (Sabine; Q = directivity factor;
// a dipole on axis has Q = 3). Mean-square pressure ∝ |direct|² + |direct_far(r_c)|².
const criticalDistance = (V, T60, Q) => 0.057 * Math.sqrt(Q * V / T60);
function roomGainDb(r, f, rc, r0 = 1) {
  const ms = (x) => dipole(x, f) ** 2 + monopole(rc) ** 2;   // reverberant level = far-field direct level at r_c
  return db(ms(r) / ms(r0));
}

// ── 3. harness SNR ↔ in-bin SNR (measured on the harness's own room noise) ─
// The evaluation harness defines SNR = fundamental power / broadband room-noise
// power (tools/eval/jobs.js); a field "in-bin" SNR compares the tone's spectral
// peak with the noise in the same FFT bin (44.1 kHz, N = 8192, Blackman — the
// app's analyser). Offset(f) = in-bin − harness SNR for the harness's RoomNoise.
function inBinOffset(freqs, sr = 44100, N = 8192, frames = 64) {
  const an = new Analyser(N), noise = new C.RoomNoise(sr, rng(7)), buf = new Float32Array(N);
  const binHz = sr / N, acc = new Float64Array(N / 2);
  for (let f = 0; f < frames; f++) {
    buf.fill(0); noise.render(buf, 0, f * N, N);
    const d = an.db(buf); for (let i = 0; i < N / 2; i++) acc[i] += 10 ** (d[i] / 10) / frames;
  }
  return freqs.map((f0) => {
    // tone with power p1 = ROOM_RMS² (harness SNR 0 dB), exactly on a bin
    const kb = Math.round(f0 / binHz), A = Math.sqrt(2) * C.ROOM_RMS;
    for (let i = 0; i < N; i++) buf[i] = A * Math.sin(2 * Math.PI * kb * binHz * i / sr);
    const peak = 10 ** (an.db(buf)[kb] / 10);
    let nb = 0, n = 0; for (let i = Math.round(0.95 * kb); i <= Math.round(1.05 * kb); i++) { nb += acc[i]; n++; }
    return { f: f0, offsetDb: db(peak / (nb / n)) };
  });
}

// P(detect | harness SNR): mean over species of the full test's curves, linear interpolation.
function detectionCurve() {
  const j = JSON.parse(fs.readFileSync(path.join(__dirname, '../eval/results/final-full-test.json'), 'utf8'));
  const sp = Object.values(j.detection.perSpecies), snrs = sp[0].curve.map(c => c.snr);
  const p = snrs.map((s, i) => sp.reduce((a, x) => a + x.curve[i].p, 0) / sp.length);
  const at = (s) => { if (s <= snrs[0]) return p[0]; if (s >= snrs[snrs.length - 1]) return p[p.length - 1]; let i = 0; while (snrs[i + 1] < s) i++; const t = (s - snrs[i]) / (snrs[i + 1] - snrs[i]); return p[i] + t * (p[i + 1] - p[i]); };
  return { at, snrs, p, meanSNR50: j.detection.meanSNR50, fa: j.falseAlarms };
}

function main() {
  const a = process.argv.slice(2), jsonOut = a.includes('--json') ? a[a.indexOf('--json') + 1] : null;
  const out = {};
  const dists = [1, 0.5, 0.3, 0.2, 0.1, 0.05];

  say('\n## 1. Proximity: level gain relative to 1 m (dipole source on axis; free field)\n');
  say('| f0 | ' + dists.map(r => `${r * 100} cm`).join(' | ') + ' |');
  say('|---|' + dists.map(() => '---').join('|') + '|');
  out.nearField = {};
  for (const f of [400, 600, 900]) {
    const g = dists.map(r => gainDb(dipole, r, f));
    out.nearField[f] = g;
    say(`| ${f} Hz (dipole) | ${g.map(x => `+${x.toFixed(1)} dB`).join(' | ')} |`);
  }
  say(`| any (monopole) | ${dists.map(r => `+${gainDb(monopole, r, 600).toFixed(1)} dB`).join(' | ')} |`);

  const V = 30, T60 = 0.4, Q = 3, rc = criticalDistance(V, T60, Q);
  out.room = { V, T60, Q, rc };
  say(`\nRoom (assumed bedroom): V = ${V} m³, T60 = ${T60} s, Q = ${Q} → critical distance r_c = ${rc.toFixed(2)} m. With the reverberant field of the mosquito's own tone included (600 Hz):`);
  say('');
  say('| Distance | ' + dists.map(r => `${r * 100} cm`).join(' | ') + ' |');
  say('|---|' + dists.map(() => '---').join('|') + '|');
  const rg = dists.map(r => roomGainDb(r, 600, rc));
  out.room.gain600 = rg;
  say(`| gain vs 1 m | ${rg.map(x => `+${x.toFixed(1)} dB`).join(' | ')} |`);

  const off = inBinOffset([400, 600, 900]);
  out.inBinOffset = off;
  say(`\nIn-bin SNR − harness SNR on the harness's RoomNoise (44.1 kHz, N = 8192, Blackman; tone on a bin centre): ${off.map(o => `${o.f} Hz: ${o.offsetDb.toFixed(1)} dB`).join(', ')}.`);
  const dc = detectionCurve(), o600 = off[1].offsetDb;
  out.detection = [];
  say(`\nDetection probability (mean of 12 species' curves, tools/eval/results/final-full-test.json; mean SNR50 ${dc.meanSNR50.toFixed(1)} dB) for a tone whose in-bin SNR at 1 m is S₁, moved closer (600 Hz, room gain above):\n`);
  say('| In-bin SNR at 1 m | ' + dists.map(r => `${r * 100} cm`).join(' | ') + ' |');
  say('|---|' + dists.map(() => '---').join('|') + '|');
  for (const s1 of [-5, 0, 5, 10]) {
    const cells = dists.map((r, i) => { const h = s1 - o600 + rg[i]; return { r, harness: h, p: dc.at(h) }; });
    out.detection.push({ s1, cells });
    say(`| ${s1} dB | ${cells.map(c => `${Math.round(100 * c.p)} % (${c.harness.toFixed(0)} dB)`).join(' | ')} |`);
  }
  say('\n(cells: P(detect) for a 10 s bout, and the equivalent harness SNR)');

  // ── two microphones: near-field level difference and noise coherence ──
  say('\n## 2. Two microphones\n');
  const dMic = 0.14;
  say(`Diffuse-field noise coherence between two microphones d apart: sinc(kd). Inter-microphone level difference (ILD) for a source on the line through both microphones at distance r from the nearer one (monopole, ${Math.round(dMic * 100)} cm apart; dipole at 600 Hz in brackets):\n`);
  say('| Separation | coherence 400 Hz | 600 Hz | 900 Hz |'); say('|---|---|---|---|');
  const sinc = (x) => Math.sin(x) / x;
  out.coherence = {};
  for (const d of [0.14, 0.5, 1, 2]) { const c = [400, 600, 900].map(f => sinc(k(f) * d)); out.coherence[d] = c; say(`| ${d} m | ${c.map(x => x.toFixed(2)).join(' | ')} |`); }
  say('');
  say('| Source distance | ' + [0.05, 0.1, 0.3, 1, 3].map(r => `${r * 100} cm`).join(' | ') + ' |'); say('|---|---|---|---|---|---|');
  const ild = [0.05, 0.1, 0.3, 1, 3].map(r => ({ r, mono: 20 * Math.log10((r + dMic) / r), dip: 20 * Math.log10(dipole(r, 600) / dipole(r + dMic, 600)) }));
  out.ild = ild;
  say(`| ILD | ${ild.map(x => `${x.mono.toFixed(1)} dB (${x.dip.toFixed(1)})`).join(' | ')} |`);
  // coincidence of two phones
  const lam = dc.fa.pooled.perHour, w = 2, pMatch = 0.04 / Math.log(900 / 262);
  const lamC = 2 * (lam / 3600) ** 2 * w * 3600;
  out.coincidence = { lam, w, pMatch, lamC, lamCf: lamC * pMatch };
  say(`\nTwo phones, independent false alarms at the harness's pooled rate λ = ${lam.toFixed(1)} /h each (adversarial classes, final-full-test): chance coincidences within w = ${w} s: 2λ²w = ${lamC.toFixed(2)} /h; also requiring f0 to agree within ±2 % (uniform in ln f over 262–900 Hz, P = ${pMatch.toFixed(3)}): ${(lamC * pMatch).toFixed(4)} /h. A SHARED source (the same fan, TV or song heard by both) is not independent and is not removed by coincidence; it is removed by the level-difference test (a distant source gives ILD ≈ 0).`);
  const distantClasses = Object.entries(dc.fa.perClass).filter(([n, v]) => v.countsAsFA && /^(machine|music|environment)$/.test(v.group));
  const evDistant = distantClasses.reduce((s, [, v]) => s + v.events, 0), evAll = dc.fa.pooled.events;
  out.distantShare = { evDistant, evAll };
  say(`Share of the pooled false alarms from classes that are normally metres away (machine, music/TV, environment): ${evDistant} of ${evAll} events (${Math.round(100 * evDistant / evAll)} %); voices and other insects can be near.`);

  // ── horn / resonator ──
  say('\n## 3. Horns, resonators, clip-on microphones\n');
  say('| f0 | λ | horn mouth radius for ka = 1 (cut-off) | ka of a 2.5 cm-radius mouth |'); say('|---|---|---|---|');
  out.horn = [];
  for (const f of [400, 600, 900]) { const lam = C_SOUND / f, a1 = 1 / k(f), ka = k(f) * 0.025; out.horn.push({ f, lam, a1, ka }); say(`| ${f} Hz | ${(100 * lam).toFixed(0)} cm | ${(100 * a1).toFixed(1)} cm | ${ka.toFixed(2)} |`); }
  say('A horn or resonator raises the mosquito tone AND the room noise in the same band by the same factor: it improves SNR only against the microphone\'s own self-noise, i.e. only in rooms quieter than the microphone.');

  // ── ultrasonic micro-Doppler ──
  say('\n## 4. Ultrasonic micro-Doppler (phone speaker → mosquito → phone microphone)\n');
  const SL = 70, TS = [-65, -75], NL = 5;     // dB SPL @1 m (unverified), target strength (unverified range), noise in the analysis band (assumed)
  say(`Echo level RL = SL − 40·log10(r / 1 m) + TS (two-way spherical spreading; absorption < 0.1 dB at these ranges). Inputs: SL = ${SL} dB SPL at 1 m near 20 kHz (unverified), TS = ${TS[0]} … ${TS[1]} dB (Rayleigh–Mie body of a few mm at λ = 17 mm; unverified), noise ${NL} dB SPL in the analysis band (assumed). Wing-tip excursion ~1 mm gives a phase-modulation index 4π·Δr/λ ≈ ${(4 * Math.PI * 1 / 17).toFixed(2)} rad, i.e. sidebands at ±f0 comparable to the wing echo.\n`);
  say('| Range | ' + [0.05, 0.1, 0.2, 0.3, 0.5].map(r => `${r * 100} cm`).join(' | ') + ' |'); say('|---|---|---|---|---|---|');
  out.sonar = [0.05, 0.1, 0.2, 0.3, 0.5].map(r => ({ r, snr: TS.map(t => SL - 40 * Math.log10(r) + t - NL) }));
  say(`| echo SNR | ${out.sonar.map(x => `${x.snr[1].toFixed(0)} … ${x.snr[0].toFixed(0)} dB`).join(' | ')} |`);

  // ── CO2 lure ──
  say('\n## 5. CO₂ from a yeast–sugar lure\n');
  const molSucrose = 342.30, Vm = 24.47;      // g/mol; L/mol at 25 °C, 1 atm
  const LperG = 4 * Vm / molSucrose;           // C12H22O11 + H2O → 4 C2H5OH + 4 CO2
  const human = 200;                           // mL/min CO2, resting adult (assumed, textbook order of magnitude; unverified)
  out.co2 = { LperG, human, rows: [] };
  say(`Sucrose fermentation C₁₂H₂₂O₁₁ + H₂O → 4 C₂H₅OH + 4 CO₂: ${LperG.toFixed(3)} L CO₂ per g sucrose (25 °C). Mean rate if fully fermented over the stated time, vs a resting adult's ≈ ${human} mL/min (assumed):\n`);
  say('| Sugar | Over 24 h | Over 48 h | Share of a person (24 h) |'); say('|---|---|---|---|');
  for (const g of [50, 100, 200]) { const r24 = g * LperG * 1000 / 1440, r48 = r24 / 2; out.co2.rows.push({ g, r24, r48 }); say(`| ${g} g | ${r24.toFixed(1)} mL/min | ${r48.toFixed(1)} mL/min | ${Math.round(100 * r24 / human)} % |`); }
  say('');
  if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(out, null, 1));
}

if (require.main === module) main();
module.exports = { dipole, monopole, gainDb, criticalDistance, roomGainDb, inBinOffset, detectionCurve };
