'use strict';
/*
 * Optical wingbeat with a phone camera's rolling shutter — simulator and
 * estimator (docs/INNOVATION.md §C).
 *
 * Physics. A CMOS rolling shutter starts exposing row r at t_r = t0 + r·t_line
 * and integrates for T_e. A mosquito crossing a bright background (a lit
 * screen, a torch-lit card, the sky) casts a shadow whose depth is modulated by
 * the beating wings. Every row samples that modulation at its own time, so one
 * video frame holds a time series with sample interval t_line (≈ 10–30 µs, a
 * 33–100 kHz "line rate") along the rows the shadow covers: the wingbeat
 * appears as stripes with a period of 1 / (f0 · t_line) rows — the camera
 * becomes an optical wingbeat sensor. Requirements that fall out:
 *   • exposure ≪ wingbeat period: the stripe contrast of harmonic h is
 *     multiplied by |sinc(h f0 T_e)| (zero at T_e = 1/f0);
 *   • the shadow must span ≥ 2 periods: (rows covered) · t_line · f0 ≥ 2 —
 *     a sharp image of a 6 mm insect at 30 cm covers ~20 rows: hopeless; the
 *     same insect 2–4 cm from the lens, out of focus, smears into a soft
 *     shadow hundreds of rows tall: workable;
 *   • enough photons per row at short exposure (shot noise).
 *
 * Model (all approximations stated):
 *   • thin lens focused at z_f; an object at z has a geometric blur circle of
 *     angular diameter D·|1/z − 1/z_f| (D = entrance pupil); the blur PSF is
 *     approximated by a Gaussian of the same second moment (σ = diameter/4);
 *   • the insect = 3 Gaussian obscuration blobs (body, two wings) in the image
 *     plane; wings flap about the hinge, θ(t) = (Φ/2)·cos(2πf0 t) (stroke
 *     projected onto the image plane), and feather: projected chord ∝
 *     |cos ψ(t)| with ψ(t) = ψ0·sin(2πf0 t) (gives 2f0 content); blobs add
 *     linearly (overlap ignored); Gaussian ⊛ Gaussian keeps everything analytic;
 *   • the insect translates at v during the frame (rolling-shutter skew is
 *     included automatically, each row sees the insect where it was at t_r);
 *   • sensor: photo-electrons from the background luminance (photometry
 *     below), Poisson (Gaussian approx.) shot noise + read noise, 10-bit
 *     quantisation with the gain set so the background sits at 70 % of range.
 *     No ISP (denoising, sharpening, gamma, compression): see risks in the doc.
 *
 * Photometry: sensor illuminance E_s = π·L·T_lens / (4·N²) lux for a scene of
 * luminance L (cd/m²) at f-number N; photon flux at 555 nm = E_s / 683 W/m²
 * / (h c / λ) = 4.09e15 photons s⁻¹ m⁻² lux⁻¹; electrons = flux · pixel area ·
 * QE (QE includes colour filter and fill factor).
 *
 * Exports: simulateFrame, estimateF0Frame, calibrateLineTime, defaults, sweep helpers.
 */

const { rng, fftComplex } = require('../lib/dsp');  // fftComplex: line-time calibration

const PHOTONS_PER_LUX = 4.09e15;           // photons s⁻¹ m⁻² per lux, 555 nm (1 lm = 1/683 W)

const DEFAULTS = {
  // camera
  rows: 1080, cols: 1920, hfovDeg: 65,       // 1080p video, landscape; horizontal FOV of a main camera (typical)
  tLine: 20e-6, exposure: 1 / 4000,           // line time (s), exposure (s)
  pupil: 2.2e-3, fNumber: 1.8, focus: 0.15,   // entrance pupil (m), f-number, focus distance (m)
  pixel: 1.4e-6, qe: 0.25, readNoise: 2.5, bits: 10, fullWell: 6000, tLens: 0.9,
  // scene
  luminance: 1000,                            // background luminance (cd/m²)
  flicker: 0, flickerHz: 100,                 // mains-lit background: relative modulation and frequency
  // insect
  f0: 600, z: 0.03,                           // wingbeat (Hz), distance from the lens (m)
  bodyLen: 4.5e-3, bodyW: 1.0e-3, wingLen: 3.0e-3, chord: 0.9e-3,
  bodyOpacity: 0.95, wingOpacity: 0.5,
  strokeDeg: 40, featherDeg: 50, harm2: 0.0,  // peak-to-peak stroke, feathering amplitude
  tiltDeg: 30,                                // mean wing elevation out of the image plane (see insectAt)
  speed: 0.3,                                 // translation speed (m/s), random direction in the image plane
};

// angular size of one pixel (rad), blur circle diameter (px) and image scale (px per m at distance z)
function geometry(p) {
  const radPerPx = (p.hfovDeg * Math.PI / 180) / p.cols;
  const blurPx = p.pupil * Math.abs(1 / p.z - 1 / p.focus) / radPerPx;
  const pxPerM = 1 / (p.z * radPerPx);
  return { radPerPx, blurPx, pxPerM };
}

function electronsPerSecond(p) {
  const Es = Math.PI * p.luminance * p.tLens / (4 * p.fNumber * p.fNumber);
  return Es * PHOTONS_PER_LUX * p.pixel * p.pixel * p.qe;
}

// Blob: { x, y (px), s1, s2 (px, along / across), ang (rad), a (peak obscuration) }
function blurBlob(b, sb) {
  const c = Math.cos(b.ang), s = Math.sin(b.ang);
  const v1 = b.s1 * b.s1, v2 = b.s2 * b.s2, vb = sb * sb;
  // covariance R diag(v1, v2) Rᵀ + vb I
  const sxx = c * c * v1 + s * s * v2 + vb, syy = s * s * v1 + c * c * v2 + vb, sxy = c * s * (v1 - v2);
  const det = sxx * syy - sxy * sxy, det0 = v1 * v2;
  return { x: b.x, y: b.y, ixx: syy / det, iyy: sxx / det, ixy: -sxy / det, a: b.a * Math.sqrt(det0 / det), reach: 4 * Math.sqrt(Math.max(sxx, syy)) };
}

// Insect blobs at time t (image-plane pixels).
// Wing kinematics (phenomenological): stroke angle θ(t) = (Φ/2)·cos(2πf0 t);
// the wing sweeps by θ in the image plane and its elevation out of that plane
// is ε(t) = tilt + θ(t), so its projected length ∝ cos ε(t). A heavily
// defocused shadow measures the TOTAL projected area, which varies at f0 only
// through cos ε (tilt ≠ 0) and at 2f0 through feathering: tiltDeg = 0 (stroke
// symmetric about the image plane) is the octave-trap worst case, with almost
// no fundamental. Optical wingbeat recordings normally show a fundamental
// (with strong harmonics), so the default tilt is 30° (an assumption).
function insectAt(p, g, st, t) {
  const k = g.pxPerM, ph = 2 * Math.PI * p.f0 * t + st.phase;
  const theta = (p.strokeDeg * Math.PI / 180 / 2) * (Math.cos(ph) + p.harm2 * Math.cos(2 * ph + 0.7));
  const proj = Math.abs(Math.cos((p.tiltDeg ?? 0) * Math.PI / 180 + theta));
  const feather = Math.abs(Math.cos((p.featherDeg * Math.PI / 180) * Math.sin(ph)));
  const x = st.x0 + st.vx * (t - st.t0), y = st.y0 + st.vy * (t - st.t0);
  const ax = st.axis;                                   // body axis angle in the image
  const blobs = [{ x, y, s1: k * p.bodyLen / 4, s2: k * p.bodyW / 4, ang: ax, a: p.bodyOpacity }];
  for (const side of [-1, 1]) {
    const wa = ax + side * (Math.PI / 2 - theta);       // wings roughly perpendicular to the body, sweeping by θ
    const L = p.wingLen * proj, r = k * L / 2;
    blobs.push({ x: x + r * Math.cos(wa), y: y + r * Math.sin(wa), s1: Math.max(0.3, k * L / 4), s2: Math.max(0.3, k * p.chord / 4 * (0.25 + 0.75 * feather)), ang: wa, a: p.wingOpacity });
  }
  return blobs;
}

// Columns needed around the insect: its image, the blur, the motion during one
// readout, and a margin (even, ≤ the sensor width).
function autoWindow(p0) {
  const p = Object.assign({}, DEFAULTS, p0), g = geometry(p);
  const span = g.pxPerM * (p.bodyLen + 2 * p.wingLen) + 1.5 * g.blurPx + p.speed * g.pxPerM * p.rows * p.tLine + 96;
  return Math.min(p.cols, 2 * Math.ceil(span / 2));
}

// One video frame (only a column window around the insect is rendered).
//   p: parameters (DEFAULTS overridden), R: rng, o: { noInsect, colWindow }
// Returns { img: Float32Array rows×W (DN), bg: background DN level per row (noiseless), W, c0, meta }
function simulateFrame(p0, R, o = {}) {
  const p = Object.assign({}, DEFAULTS, p0);
  const g = geometry(p), H = p.rows;
  const W = o.colWindow || autoWindow(p);
  const sb = g.blurPx / 4;
  const ePerS = electronsPerSecond(p);
  const eBg = ePerS * p.exposure;
  const maxDN = (1 << p.bits) - 1;
  const gain = Math.min(0.7 * maxDN / Math.max(eBg, 1e-9), 64);      // DN per electron (ISO limit 64)
  const t0 = R.u() * 1e-3;
  // insect: centred in the window, random height, direction, phase
  const dir = R.u() * 2 * Math.PI, vPx = p.speed * g.pxPerM;
  const st = { t0, x0: W / 2, y0: H * (0.3 + 0.4 * R.u()), vx: vPx * Math.cos(dir), vy: vPx * Math.sin(dir), axis: R.u() * Math.PI, phase: R.u() * 2 * Math.PI };
  // the insect is placed so that it is centred at the frame's middle row time
  const tMid = t0 + (H / 2) * p.tLine;
  st.x0 -= st.vx * (tMid - t0); st.y0 -= st.vy * (tMid - t0);
  const nSub = Math.min(48, Math.max(1, Math.ceil(p.exposure * p.f0 * 12)));
  const img = new Float32Array(H * W), bgRow = new Float32Array(H);
  const flick = p.flicker, fph = R.u() * 2 * Math.PI;
  for (let r = 0; r < H; r++) {
    const tr = t0 + r * p.tLine;
    // background: mean flicker gain over the exposure window
    let fl = 1;
    if (flick) { let s = 0; for (let j = 0; j < 8; j++) s += 1 + flick * Math.cos(2 * Math.PI * p.flickerHz * (tr + (j + 0.5) * p.exposure / 8) + fph); fl = s / 8; }
    bgRow[r] = eBg * fl * gain;
    const occ = new Float64Array(W);
    if (!o.noInsect) {
      for (let s = 0; s < nSub; s++) {
        const t = tr + (s + 0.5) * p.exposure / nSub;
        for (const b0 of insectAt(p, g, st, t)) {
          const b = blurBlob(b0, sb);
          const dy = r - b.y;
          if (Math.abs(dy) > b.reach) continue;
          const c1 = Math.max(0, Math.floor(b.x - b.reach)), c2 = Math.min(W - 1, Math.ceil(b.x + b.reach));
          for (let c = c1; c <= c2; c++) {
            const dx = c - b.x;
            occ[c] += b.a * Math.exp(-0.5 * (b.ixx * dx * dx + 2 * b.ixy * dx * dy + b.iyy * dy * dy));
          }
        }
      }
      for (let c = 0; c < W; c++) occ[c] /= nSub;
    }
    for (let c = 0; c < W; c++) {
      const e = eBg * fl * Math.max(0, 1 - occ[c]);
      const noisy = e + Math.sqrt(e + p.readNoise * p.readNoise) * R.g();
      img[r * W + c] = Math.min(maxDN, Math.max(0, Math.round(noisy * gain)));
    }
  }
  return { img, bgRow, W, H, gain, eBg, meta: { blurPx: g.blurPx, pxPerM: g.pxPerM, insectPx: g.pxPerM * (p.bodyLen + 2 * p.wingLen), nSub, st } };
}

// ── estimation ───────────────────────────────────────────────────────────────
function movingAverage(x, w) {
  const n = x.length, out = new Float64Array(n), h = Math.max(1, Math.floor(w / 2));
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + x[i];
  for (let i = 0; i < n; i++) { const a = Math.max(0, i - h), b = Math.min(n, i + h + 1); out[i] = (pre[b] - pre[a]) / (b - a); }
  return out;
}

// Recover f0 from one frame.
//   frame: simulateFrame() output (img, W, H); bgImg: a background frame
//   (Float32Array, same size; e.g. the mean of frames without an insect)
//   o: { tLine (s, the CALIBRATED value), fMin 250, fMax 1500, minSnrDb 8,
//        noise: per-pixel SD of D on insect-free frames (see pixelNoise) }
// Returns null (no shadow / no tone) or { f0, snrDb, rows, cycles }.
function estimateF0Frame(frame, bgImg, o = {}) {
  const { img, W, H } = frame, tLine = o.tLine ?? DEFAULTS.tLine;
  const fMin = o.fMin ?? 250, fMax = o.fMax ?? 1500, minSnr = o.minSnrDb ?? 8;
  // 1. relative obscuration D = 1 − I / I_bg
  const D = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) { const b = bgImg[i] || 1; D[i] = 1 - img[i] / b; }
  const noise = o.noise ?? pixelNoise(frame, bgImg);
  // 2. column weights: the shadow's mean depth per column (matched filter across columns)
  const colMean = new Float64Array(W);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) colMean[c] += D[r * W + c];
  for (let c = 0; c < W; c++) colMean[c] /= H;
  const colThr = 3 * noise / Math.sqrt(H);
  const wc = Float64Array.from(colMean, v => (v > colThr ? v : 0));
  const wsum = wc.reduce((a, b) => a + b, 0);
  if (!(wsum > 0)) return null;
  // 3. row profile
  const p = new Float64Array(H);
  for (let r = 0; r < H; r++) { let s = 0; for (let c = 0; c < W; c++) if (wc[c]) s += wc[c] * D[r * W + c]; p[r] = s / wsum; }
  // 3b. spatial cut-off from the COLUMN direction. All pixels of a row are
  //     exposed together, so the shadow's column profile carries its spatial
  //     structure only (no wingbeat stripes). Stripe frequencies below the
  //     highest spatial frequency of the shadow (κ = 1.25 margin) cannot be
  //     told from shape and are not searched.
  let fLow = Math.max(fMin, (o.spatialGuard === false ? 0 : 1.25 * spatialCutoff(D, W, H, noise, o.cutDb ?? 30)) / tLine);
  // 4. envelope: local quadratic fit over 1.5 periods of the lowest searched
  //    frequency (removes the shadow's shape to second order; keeps the
  //    stripes). The search floor is also raised until the shadow spans
  //    ≥ minCycles periods (default 3): fewer cycles cannot be told from shape.
  const pNoise = noise * Math.sqrt(wc.reduce((a, b) => a + b * b, 0)) / wsum;   // per-row noise of p
  const minCycles = o.minCycles ?? 3;
  let env, envMax, r0, r1, n;
  for (let it = 0; it < 4; it++) {
    if (fLow >= fMax) return null;
    env = localQuadratic(p, Math.round(1.5 / (fLow * tLine)));
    envMax = Math.max(...env);
    if (!(envMax > 6 * pNoise)) return null;                                    // no shadow
    r0 = -1; r1 = -1;
    for (let r = 0; r < H; r++) if (env[r] > 0.15 * envMax) { if (r0 < 0) r0 = r; r1 = r; }
    n = r1 - r0 + 1;
    if (n < 16) return null;
    const fCyc = minCycles / (n * tLine);
    if (fCyc <= fLow * 1.01) break;
    fLow = fCyc;
  }
  if (fLow >= fMax) return null;
  // optional: refuse shadows cut by the top or bottom of the frame (tested and
  // NOT used by default: with the cut-off and cycle floor above it only loses
  // good frames, including the ideal full-frame "pupil occluder" case)
  if (o.rejectEdge === true && (env[0] > 0.5 * envMax || env[H - 1] > 0.5 * envMax)) return null;
  // 5. modulation y = p/env − 1 (multiplicative model), weight env² (row noise of p is constant)
  const y = new Float64Array(n), wt = new Float64Array(n);
  for (let i = 0; i < n; i++) { const e = Math.max(env[r0 + i], 0.15 * envMax); y[i] = p[r0 + i] / e - 1; wt[i] = e * e; }
  // 6. maximum-likelihood harmonic fit: weighted least squares of y on
  //    [1, x, x², cos/sin(2π h f t_line i), h = 1..3]; scan f, keep the largest
  //    explained energy, refine by golden section.
  //    Amplitude basis (o.am): 'shift' (default) = {1, env'/env}: the area
  //    term modulates the shadow in proportion (y ∝ 1), the wing-displacement
  //    term as S(r − δ(t)) − S(r) ≈ −S'(r)·δ(t) (y ∝ env'/env); a number k =
  //    polynomial amplitudes of degree k.
  let am = o.am ?? 'shift';
  if (am === 'shift') {
    const g = new Float64Array(n);
    for (let i = 0; i < n; i++) { const a = env[r0 + Math.max(0, i - 1)], b = env[r0 + Math.min(n - 1, i + 1)], e = Math.max(env[r0 + i], 0.15 * envMax); g[i] = (b - a) / ((Math.min(n - 1, i + 1) - Math.max(0, i - 1)) * e) / (fLow * tLine); }
    am = [new Float64Array(n).fill(1), g];
  }
  const fit = (f, hs = 3) => harmonicEnergy(y, wt, f * tLine, hs, am);
  const step = 1 / (8 * n * tLine);
  let best = { e: -1, f: NaN };
  for (let f = fLow; f <= fMax; f += step) { const e = fit(f).energy; if (e > best.e) best = { e, f }; }
  const refine = (fc) => {
    let a = fc - step, b = fc + step; const g = (Math.sqrt(5) - 1) / 2;
    let x1 = b - g * (b - a), x2 = a + g * (b - a), e1 = fit(x1).energy, e2 = fit(x2).energy;
    for (let i = 0; i < 40; i++) {
      if (e1 > e2) { b = x2; x2 = x1; e2 = e1; x1 = b - g * (b - a); e1 = fit(x1).energy; }
      else { a = x1; x1 = x2; e1 = e2; x2 = a + g * (b - a); e2 = fit(x2).energy; }
    }
    return (a + b) / 2;
  };
  // F statistic (dB) of the terms added in `ext` over `base`
  const fStat = (base, ext) => 10 * Math.log10(Math.max(1e-12, ((ext.energy - base.energy) / (ext.m - base.m)) / (ext.rss / Math.max(1, n - ext.m))));
  let f0 = refine(best.f);
  // 7. octave guards (cf. tools/real/transit-f0.js). The scan cannot tell f from
  //    f/2 when only even harmonics are present, so:
  //    DOWN f → f/2 when the odd multiples of f/2 add significant energy
  //         (≥ minSnr and ≥ 10 % of the energy at f);
  //    UP   f → 2f when the odd harmonics of f add nothing (F < 0 dB) to its even ones.
  const flags = [];
  const base = fit(f0, [1, 2, 3]);
  if (f0 / 2 >= fLow) {
    const ext = fit(f0, [0.5, 1, 1.5, 2, 2.5, 3]);
    if (fStat(base, ext) >= minSnr && ext.energy - base.energy >= 0.1 * base.energy) { f0 = refine(f0 / 2); flags.push('down'); }
  }
  if (!flags.length && 2 * f0 <= fMax) {
    const even = fit(f0, [2, 4, 6]), all = fit(f0, [1, 2, 3, 4, 6]);
    if (fStat(even, all) < 0) { f0 = refine(2 * f0); flags.push('up'); }
  }
  const F = fit(f0);
  const snrDb = 10 * Math.log10(Math.max(1e-12, (F.energy / (F.m - 3)) / (F.rss / Math.max(1, n - F.m))));
  if (snrDb < minSnr) return null;
  return { f0, snrDb, rows: n, cycles: n * tLine * f0, depth: envMax, fLow, flags };
}

// Local quadratic (Savitzky–Golay degree 2) smoothing over a window of w rows, O(n).
function localQuadratic(x, w) {
  const n = x.length, h = Math.max(2, Math.floor(w / 2)), out = new Float64Array(n);
  const P = Array.from({ length: 8 }, () => new Float64Array(n + 1));   // prefix sums of j^k (k ≤ 4) and j^k·x (k ≤ 2)
  for (let j = 0; j < n; j++) {
    const j2 = j * j;
    P[0][j + 1] = P[0][j] + 1; P[1][j + 1] = P[1][j] + j; P[2][j + 1] = P[2][j] + j2;
    P[3][j + 1] = P[3][j] + j2 * j; P[4][j + 1] = P[4][j] + j2 * j2;
    P[5][j + 1] = P[5][j] + x[j]; P[6][j + 1] = P[6][j] + j * x[j]; P[7][j + 1] = P[7][j] + j2 * x[j];
  }
  for (let r = 0; r < n; r++) {
    const a = Math.max(0, r - h), b = Math.min(n, r + h + 1), S = (k) => P[k][b] - P[k][a];
    // moments about r: shift polynomial basis (j − r)
    const s0 = S(0), s1 = S(1) - r * s0, s2 = S(2) - 2 * r * S(1) + r * r * s0;
    const s3 = S(3) - 3 * r * S(2) + 3 * r * r * S(1) - r ** 3 * s0;
    const s4 = S(4) - 4 * r * S(3) + 6 * r * r * S(2) - 4 * r ** 3 * S(1) + r ** 4 * s0;
    const t0 = S(5), t1 = S(6) - r * t0, t2 = S(7) - 2 * r * S(6) + r * r * t0;
    const A = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]], B = [t0, t1, t2];
    const sol = solveSym(A, B);
    out[r] = sol ? sol[0] : t0 / s0;
  }
  return out;
}

// Gaussian elimination with partial pivoting (small systems).
function solveSym(A0, b0) {
  const n = b0.length, A = A0.map(r => r.slice()), b = b0.slice();
  for (let c = 0; c < n; c++) {
    let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
    if (Math.abs(A[piv][c]) < 1e-300) return null;
    [A[c], A[piv]] = [A[piv], A[c]]; [b[c], b[piv]] = [b[piv], b[c]];
    for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; if (!f) continue; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k]; x[r] = s / A[r][r]; }
  return x;
}

// Weighted least squares of y on [1, u, u²] and the harmonic terms
// u^k·cos/sin(2π h ν i), k = 0..am (u = centred row index in [−1, 1]; h = 1..H,
// or the multipliers listed when H is an array). am > 0 lets each harmonic's
// amplitude and phase drift across the shadow: the image of a flapping wing
// MOVES as well as changing area, and the displacement term ∝ Δy·∂S/∂r changes
// sign across the shadow, which a constant-amplitude sinusoid mistakes for a
// frequency shift. Returns the energy explained by the harmonic terms (beyond
// the quadratic), the residual sum of squares and the number of parameters.
// ν in cycles per row.
function harmonicEnergy(y, wt, nu, H, am = 0) {
  const hs = Array.isArray(H) ? H : Array.from({ length: H }, (_, i) => i + 1);
  const basis = Array.isArray(am) ? am : null;            // explicit amplitude basis g_k(i)
  const K = basis ? basis.length : am + 1;
  const n = y.length, m = 3 + 2 * K * hs.length, A = Array.from({ length: m }, () => new Float64Array(m)), b = new Float64Array(m);
  const v = new Float64Array(m), c = n / 2;
  let yy = 0;
  for (let i = 0; i < n; i++) {
    const u = (i - c) / c;
    v[0] = 1; v[1] = u; v[2] = u * u;
    for (let j = 0; j < hs.length; j++) {
      const ph = 2 * Math.PI * hs[j] * nu * i, co = Math.cos(ph), si = Math.sin(ph);
      let uk = 1;
      for (let k = 0; k < K; k++) { const g = basis ? basis[k][i] : uk; v[3 + 2 * (j * K + k)] = g * co; v[4 + 2 * (j * K + k)] = g * si; uk *= u; }
    }
    const w = wt[i], wy = w * y[i];
    yy += wy * y[i];
    for (let a = 0; a < m; a++) { const wa = w * v[a]; b[a] += v[a] * wy; for (let q = a; q < m; q++) A[a][q] += wa * v[q]; }
  }
  for (let a = 0; a < m; a++) for (let q = 0; q < a; q++) A[a][q] = A[q][a];
  const full = solveSym(A.map(r => Array.from(r)), Array.from(b));
  const A3 = [0, 1, 2].map(a => [0, 1, 2].map(q => A[a][q])), poly = solveSym(A3, [b[0], b[1], b[2]]);
  if (!full || !poly) return { energy: 0, rss: yy, m };
  const rssFull = yy - full.reduce((s, x, a) => s + x * b[a], 0);
  const rssPoly = yy - poly.reduce((s, x, a) => s + x * b[a], 0);
  return { energy: Math.max(0, rssPoly - rssFull), rss: Math.max(1e-300, rssFull), m };
}

// Per-pixel SD of the relative obscuration on an insect-free frame.
function pixelNoise(frame, bgImg) {
  let s = 0, n = 0;
  for (let i = 0; i < frame.img.length; i += 7) { const d = 1 - frame.img[i] / (bgImg[i] || 1); s += d * d; n++; }
  return Math.sqrt(s / n);
}

// Highest spatial frequency (cycles/pixel) of the shadow, from its column
// profile q(c) = Σ_r w_r D(r, c) / Σ w_r (w_r = the row's mean depth): the
// highest frequency whose Hann-windowed power is above both cutDb below the
// zero-frequency power and 4× the noise power.
function spatialCutoff(D, W, H, noise, cutDb = 30) {
  const wr = new Float64Array(H);
  for (let r = 0; r < H; r++) { let s = 0; for (let c = 0; c < W; c++) s += D[r * W + c]; wr[r] = Math.max(0, s / W); }
  const ws = wr.reduce((a, b) => a + b, 0);
  if (!(ws > 0)) return 0;
  const q = new Float64Array(W);
  for (let r = 0; r < H; r++) if (wr[r]) for (let c = 0; c < W; c++) q[c] += wr[r] * D[r * W + c];
  let NF = 1; while (NF < 4 * W) NF <<= 1;
  const re = new Float64Array(NF), im = new Float64Array(NF);
  let w2 = 0;
  for (let c = 0; c < W; c++) { const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * (c + 0.5) / W); re[c] = w * q[c] / ws; w2 += w * w; }
  fftComplex(re, im);
  const qNoise2 = noise * noise * wr.reduce((a, b) => a + b * b, 0) / (ws * ws);
  const thr = Math.max((re[0] ** 2 + im[0] ** 2) * 10 ** (-cutDb / 10), 4 * qNoise2 * w2);
  let kc = 0;
  for (let k = 1; k < NF / 2; k++) if (re[k] ** 2 + im[k] ** 2 > thr) kc = k;
  return kc / NF;
}

// Line-time calibration from mains-flicker banding (insect-free frames): fit
// the stripe frequency ν (cycles/row) of the whole-frame row profile; t_line =
// ν / f_flicker. Returns { tLine, cyclesPerFrame }.
function calibrateLineTime(frames, fFlicker = 100) {
  const est = [];
  for (const fr of frames) {
    const { img, W, H } = fr, p = new Float64Array(H);
    for (let r = 0; r < H; r++) { let s = 0; for (let c = 0; c < W; c++) s += img[r * W + c]; p[r] = s / W; }
    const m = p.reduce((a, b) => a + b, 0) / H;
    // coarse: zero-padded FFT peak
    let NF = 1 << 16; const re = new Float64Array(NF), im = new Float64Array(NF);
    for (let r = 0; r < H; r++) re[r] = p[r] - m;
    fftComplex(re, im);
    let kb = 1, pb = 0; for (let k = 1; k < NF / 8; k++) { const v = re[k] * re[k] + im[k] * im[k]; if (v > pb) { pb = v; kb = k; } }
    // fine: energy explained by a sinusoid on top of a quadratic (lens shading)
    // — fitted jointly, so a non-integer number of cycles does not bias ν
    const ones = new Float64Array(H).fill(1);
    const per = (nu) => harmonicEnergy(p, ones, nu, 1).energy;
    let lo = 0.95 * kb / NF, hi = 1.05 * kb / NF; const gr = (Math.sqrt(5) - 1) / 2;
    let x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
    for (let i = 0; i < 60; i++) { if (per(x1) > per(x2)) hi = x2; else lo = x1; x1 = hi - gr * (hi - lo); x2 = lo + gr * (hi - lo); }
    est.push((lo + hi) / 2);
  }
  const nu = est.reduce((a, b) => a + b, 0) / est.length;
  return { tLine: nu / fFlicker, cyclesPerFrame: nu * frames[0].H, perFrame: est.map(v => v / fFlicker) };
}

// Mean of n insect-free frames (the running background a real implementation keeps).
function backgroundFrame(p, R, n = 4, colWindow) {
  let acc = null;
  for (let i = 0; i < n; i++) {
    const f = simulateFrame(p, R, { noInsect: true, colWindow });
    if (!acc) acc = new Float64Array(f.img.length);
    for (let j = 0; j < f.img.length; j++) acc[j] += f.img[j] / n;
  }
  return Float32Array.from(acc);
}

// Success statistics for one parameter set: frames with a fresh insect each.
function trial(p, nFrames, seed, o = {}) {
  const R = rng(seed);
  const W = o.colWindow || autoWindow(p);
  const bg = backgroundFrame(p, R, 4, W);
  const noise = pixelNoise(simulateFrame(p, R, { noInsect: true, colWindow: W }), bg);
  let ok = 0, found = 0; const errs = [], ests = []; let meta = null;
  const f0 = p.f0 ?? DEFAULTS.f0;
  for (let i = 0; i < nFrames; i++) {
    const fr = simulateFrame(p, R, { colWindow: W });
    meta = fr.meta;
    const e = estimateF0Frame(fr, bg, Object.assign({ tLine: o.tLineAssumed ?? p.tLine ?? DEFAULTS.tLine, noise }, o.est));
    ests.push(e ? e.f0 : null);
    if (!e) continue;
    found++;
    const rel = Math.abs(e.f0 / f0 - 1);
    errs.push(rel);
    if (rel < 0.02) ok++;
  }
  errs.sort((a, b) => a - b);
  // groups of 3 consecutive frames (≈ one transit near the lens): median of the
  // frames that returned an estimate (≥ 2 needed)
  let g3 = 0, g3ok = 0;
  for (let i = 0; i + 3 <= nFrames; i += 3) {
    const v = ests.slice(i, i + 3).filter(x => x !== null).sort((a, b) => a - b);
    g3++;
    if (v.length >= 2) { const m = v.length === 3 ? v[1] : (v[0] + v[1]) / 2; if (Math.abs(m / f0 - 1) < 0.02) g3ok++; }
  }
  return { pOk: ok / nFrames, pFound: found / nFrames, precision: found ? ok / found : NaN, pOk3: g3 ? g3ok / g3 : NaN, medErr: errs.length ? errs[Math.floor(errs.length / 2)] : NaN, meta };
}

// ── feasibility sweeps (CLI) ────────────────────────────────────────────────
// Relative width of the wingbeat line in one frame from the shadow's spatial
// structure: the stripe period in OBJECT space is z·θ_px / (f0·t_line); the
// shadow's finest structure is ≈ the pupil disk (σ ≈ D/4, focus at infinity),
// so the line is broadened by ≈ period / (2π σ) relative to f0.
function lineWidth(p) {
  const g = geometry(p), periodObj = p.z * g.radPerPx / (p.f0 * p.tLine);
  return periodObj / (2 * Math.PI * p.pupil / 4);
}

function main() {
  const a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf(k); return i >= 0 ? +a[i + 1] : d; };
  const nF = opt('--frames', 18), say = (...x) => console.log(x.join(' '));
  const pc = (v) => (Number.isFinite(v) ? `${Math.round(100 * v)} %` : '—');
  const base = Object.assign({}, DEFAULTS, { focus: 1e9, z: 0.005 });
  const head = () => { say('| Setting | Blur ⌀ (px) | Stripe period (rows) | Line width (≈) | e⁻/px/exposure | Frames with an estimate | Within 2 % (of all frames) | Within 2 % (of estimates) | 3-frame median within 2 % | Median error |'); say('|---|---|---|---|---|---|---|---|---|---|'); };
  const row = (label, p, o = {}) => {
    const t = Date.now(), r = trial(p, nF, 20261206, o), g = geometry(p);
    say(`| ${label} | ${g.blurPx.toFixed(0)} | ${(1 / (p.f0 * p.tLine)).toFixed(0)} | ${(100 * lineWidth(p)).toFixed(1)} % | ${(electronsPerSecond(p) * p.exposure).toFixed(0)} | ${pc(r.pFound)} | ${pc(r.pOk)} | ${pc(r.precision)} | ${pc(r.pOk3)} | ${Number.isFinite(r.medErr) ? (100 * r.medErr).toFixed(1) + ' %' : '—'} |`);
    console.error(`  ${label}: ${((Date.now() - t) / 1000).toFixed(1)} s`);
  };
  say(`\n## Rolling-shutter wingbeat: feasibility (${nF} frames per row, a fresh insect each; focus at infinity unless stated)\n`);
  say(`Defaults: 1080p, ${DEFAULTS.hfovDeg}° HFOV, t_line ${DEFAULTS.tLine * 1e6} µs, exposure 1/${Math.round(1 / DEFAULTS.exposure)} s, pupil ${DEFAULTS.pupil * 1e3} mm f/${DEFAULTS.fNumber}, background ${DEFAULTS.luminance} cd/m², insect at ${DEFAULTS.speed} m/s, wing tilt ${DEFAULTS.tiltDeg}°. "Line width" = the analytic broadening of the wingbeat line by the shadow's own structure (see lineWidth()).\n`);
  say('### Distance from the lens × wingbeat frequency\n'); head();
  for (const z of [0.003, 0.005, 0.008, 0.015, 0.03]) for (const f0 of [400, 600, 900]) row(`z ${z * 1000} mm, f0 ${f0} Hz`, Object.assign({}, base, { z, f0 }));
  row('z 30 mm, focus 15 cm', Object.assign({}, base, { z: 0.03, focus: 0.15 }));
  row('z 5 mm, hovering (0 m/s)', Object.assign({}, base, { speed: 0 }));
  row('z 5 mm, wing tilt 0° (octave trap)', Object.assign({}, base, { tiltDeg: 0 }));
  say('\n### Exposure (z 5 mm, f0 600 Hz); stripe contrast of the fundamental = |sinc(f0·T_e)|\n'); head();
  for (const d of [20000, 8000, 4000, 2000, 1000, 600, 250]) row(`1/${d} s (sinc ${Math.abs(Math.sin(Math.PI * 600 / d) / (Math.PI * 600 / d)).toFixed(2)})`, Object.assign({}, base, { exposure: 1 / d }));
  say('\n### Background luminance (z 5 mm, f0 600 Hz, 1/4000 s; gain capped at 64 DN/e⁻)\n'); head();
  for (const L of [10, 30, 100, 300, 1000, 3000]) row(`${L} cd/m²`, Object.assign({}, base, { luminance: L }));
  say('\n### Line time (z 5 mm, f0 600 Hz)\n'); head();
  for (const tl of [5e-6, 10e-6, 20e-6, 40e-6]) row(`t_line ${tl * 1e6} µs`, Object.assign({}, base, { tLine: tl }));
  // line-time calibration from mains flicker
  say('\n### Line-time calibration from 100 Hz mains flicker (insect-free frames; true t_line 20 µs)\n');
  say('| Flicker depth | Frames | Estimated t_line (µs) | Error | f0 error it causes |'); say('|---|---|---|---|---|');
  for (const fl of [0.02, 0.1]) for (const n of [1, 8]) {
    const R = rng(seedOf(fl, n)), p = Object.assign({}, DEFAULTS, { flicker: fl, cols: 64 });
    const frames = Array.from({ length: n }, () => simulateFrame(p, R, { noInsect: true, colWindow: 64 }));
    const c = calibrateLineTime(frames, 100), err = c.tLine / p.tLine - 1;
    say(`| ${fl} | ${n} | ${(c.tLine * 1e6).toFixed(3)} | ${(100 * err).toFixed(2)} % | ${(100 * Math.abs(err)).toFixed(2)} % |`);
  }
  say('');
}
function seedOf(...v) { let h = 2166136261; for (const c of v.join('|')) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }

if (require.main === module) main();

module.exports = { DEFAULTS, geometry, electronsPerSecond, autoWindow, simulateFrame, estimateF0Frame, pixelNoise, calibrateLineTime, backgroundFrame, trial, lineWidth, localQuadratic, harmonicEnergy, spatialCutoff, PHOTONS_PER_LUX };
