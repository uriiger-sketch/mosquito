'use strict';
// Proximity guidance and station mode (index.html): the pure helpers the page
// uses, run in a vm exactly as the page defines them.
//  • listeningConditions reads only the engine's own signals (EngineState
//    phase + noiseMarginDb, i.e. its `noisy` flag), with hysteresis;
//  • wakeLockStatus: what station mode says about keeping the screen on;
//  • stationSummary: detections per clock hour, times, time listened;
//  • batteryUse, conditionShares, stationSummaryText: what the summary says
//    about battery and listening conditions, and the text it copies (no
//    detection times, no place);
//  • the range the page states ("within about 30 cm, about 10 cm to 1 m") is
//    the one its sources give, and every text says the same;
//  • station mode adds no network call.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const H = require('./helpers');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const grab = (re, what) => { const m = html.match(re); assert.ok(m, `index.html defines ${what}`); return m[0]; };
const fn = (name) => grab(new RegExp(`^function ${name}\\([\\s\\S]*?\\n\\}\\n`, 'm'), name);
const konst = (name) => grab(new RegExp(`^const ${name}\\s*=[\\s\\S]*?;[ \\t]*(?:\\/\\/[^\\n]*)?\\n`, 'm'), name);

const SRC = ['PLACE_RANGE', 'STATION_GAP_MS', 'COND_HYST_DB', 'CONDITIONS_TEXT', 'WAKE_TEXT', 'COND_ORDER', 'COND_SHORT', 'fmtTime']
              .map(konst).join('\n') + '\n' +
            ['listeningConditions', 'wakeLockStatus', 'stationSummary', 'batteryUse', 'conditionShares', 'conditionLine',
             'batteryLine', 'stationSummaryText', 'fmtDuration'].map(fn).join('\n');
function load() {
  const ctx = { Date, Math, Number, Array };
  vm.createContext(ctx);
  vm.runInContext(`${SRC}\nObject.assign(this, { PLACE_RANGE, STATION_GAP_MS, COND_HYST_DB, CONDITIONS_TEXT, WAKE_TEXT, listeningConditions, wakeLockStatus, stationSummary, batteryUse, conditionShares, conditionLine, batteryLine, stationSummaryText });`, ctx);
  return ctx;
}
const P = load();
const plain = (x) => JSON.parse(JSON.stringify(x));     // vm-realm arrays → this realm's

test('listening conditions: measuring, paused (the loud-room gate), noisy and good', () => {
  const c = P.listeningConditions;
  assert.equal(c(null), 'measuring');
  assert.equal(c({ phase: 'calibrating', noiseMarginDb: 20 }), 'measuring');
  assert.equal(c({ phase: 'idle', noiseMarginDb: 20 }), 'measuring');
  assert.equal(c({ phase: 'listening', noiseMarginDb: null }), 'measuring', 'no frame yet: no verdict');
  assert.equal(c({ phase: 'gated', noiseMarginDb: 20 }), 'paused');
  assert.equal(c({ phase: 'listening', noiseMarginDb: 0.1 }), 'good');
  assert.equal(c({ phase: 'detected', noiseMarginDb: 12 }), 'good');
  assert.equal(c({ phase: 'candidate', noiseMarginDb: -0.1 }), 'noisy');
  for (const k of ['measuring', 'good', 'noisy', 'paused']) assert.equal(P.CONDITIONS_TEXT[k].length, 2, k);
});

test('listening conditions: entering "noisy" is the engine\'s own flag; leaving it needs COND_HYST_DB more', () => {
  const c = P.listeningConditions;
  assert.equal(P.COND_HYST_DB, 2);
  // From good (or nothing), noisy exactly when the engine says noisy (margin < 0).
  for (let m = -10; m <= 10; m += 0.25) {
    for (const prev of [null, 'good', 'measuring', 'paused']) {
      assert.equal(c({ phase: 'listening', noiseMarginDb: m }, prev) === 'noisy', m < 0, `margin ${m}, prev ${prev}`);
    }
  }
  // From noisy, a margin just above 0 keeps it noisy (no flicker) …
  assert.equal(c({ phase: 'listening', noiseMarginDb: 0.5 }, 'noisy'), 'noisy');
  assert.equal(c({ phase: 'listening', noiseMarginDb: 1.99 }, 'noisy'), 'noisy');
  // … and it clears at +2 dB.
  assert.equal(c({ phase: 'listening', noiseMarginDb: 2 }, 'noisy'), 'good');
  // A margin that wobbles around 0 by ±1 dB flips at most once.
  let prev = null, flips = 0;
  for (let i = 0; i < 200; i++) {
    const now = c({ phase: 'listening', noiseMarginDb: Math.sin(i) }, prev);
    if (prev && now !== prev) flips++;
    prev = now;
  }
  assert.ok(flips <= 1, `${flips} flips`);
});

test('listening conditions from the real engine: a quiet room is good, a loud one noisy', () => {
  const at = (rms) => {
    const { clf } = H.runClassifier(H.whiteNoise(6 * H.SR, rms, H.rng(7)));
    const st = clf.getState();
    return { st, cond: P.listeningConditions(st) };
  };
  const quiet = at(1e-5), loud = at(1e-3);
  assert.equal(quiet.st.noisy, false);
  assert.equal(quiet.cond, 'good', `margin ${quiet.st.noiseMarginDb}`);
  assert.equal(loud.st.noisy, true);
  assert.equal(loud.cond, 'noisy', `margin ${loud.st.noiseMarginDb}`);
});

test('wake lock status: unsupported, held, pending, refused or released', () => {
  const w = P.wakeLockStatus;
  assert.equal(w(false, null, 0), 'unsupported');
  assert.equal(w(false, { released: false }, 0), 'unsupported');
  assert.equal(w(true, { released: false }, 60000), 'on');
  assert.equal(w(true, null, 1000), 'pending');
  assert.equal(w(true, null, 6000), 'off');
  assert.equal(w(true, { released: true }, 6000), 'off');
  for (const k of ['on', 'pending', 'off', 'unsupported']) assert.ok(P.WAKE_TEXT[k], k);
  // Without a lock the page says what to do instead.
  assert.match(P.WAKE_TEXT.unsupported, /can’t keep the screen on/);
  assert.match(P.WAKE_TEXT.unsupported, /auto-lock/);
  assert.match(P.WAKE_TEXT.off, /auto-lock/);
});

test('station summary: detections per clock hour, times, time listened, rate from one hour', () => {
  const S = P.stationSummary;
  const t0 = new Date(2026, 11, 6, 22, 10).getTime();        // 22:10 local
  const end = new Date(2026, 11, 7, 6, 5).getTime();         // 06:05 next day
  const at = (h, m) => new Date(2026, 11, h >= 12 ? 6 : 7, h, m).getTime();
  const times = [at(23, 14), at(22, 30), at(2, 1), at(2, 59), at(5, 30), t0 - 1000, end + 1000, NaN];
  const s = S(times, t0, end, 0);
  assert.equal(s.total, 5, 'outside the station or not a time: not counted');
  assert.deepEqual(plain(s.times), [at(22, 30), at(23, 14), at(2, 1), at(2, 59), at(5, 30)], 'sorted');
  assert.equal(s.hours.length, 9, '22:00 … 06:00');
  assert.equal(new Date(s.hours[0].from).getHours(), 22);
  assert.equal(new Date(s.hours[8].from).getHours(), 6);
  assert.deepEqual(plain(s.hours.map(h => h.n)), [1, 1, 0, 0, 2, 0, 0, 1, 0]);
  assert.equal(s.hours.reduce((a, h) => a + h.n, 0), s.total);
  for (let i = 1; i < s.hours.length; i++) assert.equal(s.hours[i].from, s.hours[i - 1].to, 'contiguous');
  assert.equal(s.listenedMs, end - t0);
  assert.ok(Math.abs(s.perHour - 5 / ((end - t0) / 3600e3)) < 1e-9);

  // Time not listened is not time listened: the rate is per hour actually heard.
  const p = S(times, t0, end, 2 * 3600e3);
  assert.equal(p.listenedMs, end - t0 - 2 * 3600e3);
  assert.equal(p.pausedMs, 2 * 3600e3);
  assert.ok(p.perHour > s.perHour);

  // Under an hour: no extrapolated rate.
  const short = S([t0 + 60e3], t0, t0 + 20 * 60e3);
  assert.equal(short.total, 1);
  assert.equal(short.perHour, null);
  assert.equal(short.hours.length, 1);
  // Nothing heard, ending on the hour: no empty extra hour, no NaN.
  const none = S([], new Date(2026, 0, 1, 22, 0).getTime(), new Date(2026, 0, 1, 23, 0).getTime());
  assert.deepEqual([none.total, none.hours.length, none.perHour], [0, 1, 0]);
  assert.equal(S(null, t0, t0).total, 0);
});

test('battery use: unplugged level drop and rate, charging unmeasured, none without the API', () => {
  const B = P.batteryUse, t0 = Date.UTC(2026, 11, 6, 21, 0);
  assert.equal(B(null), null, 'no readings (Safari, Firefox): null');
  assert.equal(B([]), null);
  assert.equal(B([{ t: NaN, level: 0.5 }, { t: t0, level: 2 }]), null, 'junk readings are ignored');
  const night = B([{ t: t0 + 8 * 3600e3, level: 0.58, charging: false }, { t: t0, level: 0.82, charging: false },
                   { t: t0 + 4 * 3600e3, level: 0.70, charging: false }]);
  assert.deepEqual([night.fromPct, night.toPct, night.usedPct, night.perHour, night.charging], [82, 58, 24, 3, false]);
  assert.equal(night.hours, 8);
  const short = B([{ t: t0, level: 0.9, charging: false }, { t: t0 + 30 * 60e3, level: 0.88, charging: false }]);
  assert.equal(short.perHour, null, 'under an hour: no rate');
  assert.equal(short.usedPct, 2);
  const plugged = B([{ t: t0, level: 0.4, charging: false }, { t: t0 + 3600e3, level: 0.6, charging: true }]);
  assert.deepEqual([plugged.charging, plugged.usedPct, plugged.perHour, plugged.fromPct, plugged.toPct], [true, null, null, 40, 60]);
  assert.match(P.batteryLine(null), /not available/);
  assert.match(P.batteryLine(plugged), /on the charger.*not measured/);
  assert.match(P.batteryLine(night), /^82% → 58% unplugged over 8 h, 3% per hour$/);
  assert.match(P.batteryLine(short), /under an hour: no rate/);
});

test('listening conditions over a station: shares of the time listened', () => {
  const C = P.conditionShares;
  assert.equal(C(null), null);
  assert.equal(C({}), null, 'nothing judged yet');
  const c = C({ good: 9 * 60e3, noisy: 60e3, bogus: 5e9, paused: -3, measuring: NaN });
  assert.equal(c.total, 10 * 60e3, 'only known conditions, positive times');
  assert.ok(Math.abs(c.share.good - 0.9) < 1e-12 && Math.abs(c.share.noisy - 0.1) < 1e-12);
  assert.equal(P.conditionLine(c), 'Quiet 90% · Noisy 10%', 'conditions never met are left out');
});

test('summary text to copy: counts per hour, conditions, battery; no detection times, no place', () => {
  const t0 = new Date(2026, 11, 6, 22, 10).getTime(), end = new Date(2026, 11, 7, 1, 40).getTime();
  const times = [t0 + 5 * 60e3, t0 + 70 * 60e3, t0 + 75 * 60e3];
  const sum = P.stationSummary(times, t0, end, 0);
  const text = P.stationSummaryText(sum, {
    battery: P.batteryUse([{ t: t0, level: 0.8, charging: false }, { t: end, level: 0.7, charging: false }]),
    cond: P.conditionShares({ good: 3 * 3600e3, paused: 30 * 60e3 }), version: '3.4.0', sens: 3, browser: 'TestBrowser/1' });
  const lines = text.split('\n');
  assert.equal(lines[0], 'MosquitoNet station summary (app 3.4.0, sensitivity 3 of 5)');
  // Level 0 ("Max") is a level, not "no sensitivity given".
  const first = (sens) => P.stationSummaryText(sum, { version: '3.4.0', sens }).split('\n')[0];
  assert.equal(first(0), 'MosquitoNet station summary (app 3.4.0, sensitivity Max (level 0; levels 1 to 5 are stricter))');
  assert.equal(first(1), 'MosquitoNet station summary (app 3.4.0, sensitivity 1 of 5)');
  assert.equal(first(null), 'MosquitoNet station summary (app 3.4.0)');
  assert.match(text, /Detections: 3 \(0\.9 per hour listened\)/);
  assert.match(text, /Per hour: .* 1 · .* 2 · .* 0 · .* 0$/m);
  assert.match(text, /Listening conditions: Quiet 86% · Too loud, paused 14%/);
  assert.match(text, /Battery: 80% → 70% unplugged over 3 h 30 min, 2\.9% per hour/);
  assert.match(text, /Browser: TestBrowser\/1/);
  for (const t of times) assert.ok(!text.includes(new Date(t).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })),
                                   'no detection time is in the text');
  assert.ok(!/lat|lng|°/.test(text), 'no place');
  const bare = P.stationSummaryText(P.stationSummary([], t0, t0 + 20 * 60e3, 0));
  assert.match(bare, /Battery: not available in this browser/);
  assert.ok(!/Listening conditions/.test(bare) && !/Browser:/.test(bare));
});

test('station summary: a clock change never stalls the hours, and keeps every detection', () => {
  const tz = process.env.TZ;
  try {
    process.env.TZ = 'Europe/Berlin';                         // clocks go back at 03:00 on 25 Oct 2026
    const P2 = load();
    const t0 = Date.UTC(2026, 9, 24, 22, 30);                 // 00:30 CEST
    const end = Date.UTC(2026, 9, 25, 4, 30);                 // 05:30 CET
    const times = [];
    for (let t = t0 + 60e3; t < end; t += 20 * 60e3) times.push(t);
    const s = P2.stationSummary(times, t0, end);
    assert.equal(s.total, times.length);
    assert.equal(s.hours.reduce((a, h) => a + h.n, 0), times.length);
    for (const h of s.hours) assert.ok(h.to > h.from, 'every hour moves forward');
    assert.ok(s.hours.length >= 6 && s.hours.length <= 8, `${s.hours.length} hours`);
  } finally {
    if (tz === undefined) delete process.env.TZ; else process.env.TZ = tz;
  }
});

test('the stated range is the documented one, and every text says the same', () => {
  const { cm, lowCm, highCm } = P.PLACE_RANGE;
  assert.equal(cm, 30);
  // ±10 dB on the assumed level (docs/EVALUATION.md, Limitations) with a 1/r
  // fall-off: 30 cm × 10^(±0.5) ≈ 9.5 … 95 cm, stated as "about 10 cm to 1 m".
  assert.ok(Math.abs(cm * 10 ** -0.5 - lowCm) <= 1, `low ${lowCm}`);
  assert.ok(Math.abs(cm * 10 ** 0.5 - highCm) <= 10, `high ${highCm}`);
  // The engine's "too noisy" reference is a mosquito at 30 cm.
  const det = fs.readFileSync(path.join(ROOT, 'js', 'detector.js'), 'utf8');
  assert.match(det, /noisy:\s+noiseMarginDb < 0 — "too noisy to hear a mosquito at ~30 cm"/);
  assert.match(det, /a typical female mosquito's\n\s*\/\/ fundamental at 30 cm/);
  // The sources the comment cites say what it quotes.
  const inno = fs.readFileSync(path.join(ROOT, 'docs', 'INNOVATION.md'), 'utf8');
  assert.match(inno, /\| \*\*5 dB\*\* \(the field level of §1\) \| \*\*22 %\*\* \| 63 % \| 89 % \| 97 % \| \*\*99 %\*\* \|/);
  const evalDoc = fs.readFileSync(path.join(ROOT, 'docs', 'EVALUATION.md'), 'utf8');
  assert.match(evalDoc, /both vary by ±10 dB/);
  // The guide, About and the conditions card: 30 cm, and the 10 cm – 1 m spread.
  const text = html.replace(/&nbsp;/g, ' ');
  assert.match(text, /<p class="place-range" id="place-range">In a quiet room it hears a mosquito within about 30 cm\. That is an estimate, not yet measured on real phones: anywhere from about 10 cm to 1 m/);
  assert.match(text, /<strong>How far it hears<\/strong> — in a quiet room, a mosquito within about 30 cm of the phone\. That is an estimate from models, not yet measured on real phones: [^<]*about 10 cm to 1 m\./);
  assert.match(P.CONDITIONS_TEXT.good[1], /within about 30 cm/);
  // No old placement advice left behind.
  assert.doesNotMatch(text, /20–(\\u2060)?40/);
});

test('station mode and the placement guide add no network call', () => {
  // The App's station and placement methods, and the helpers above.
  const app = grab(/\/\/ ═══ Placement guide[\s\S]*?\/\/ ═══ Server:/, 'the placement and station methods');
  for (const api of ['fetch(', 'fetchWithTimeout', 'XMLHttpRequest', 'sendBeacon', 'WebSocket', 'EventSource', 'reportDetection',
                     'flushDetectionQueue', '_enqueueDetection', 'publicRow', 'SERVER_URL']) {
    assert.ok(!app.includes(api), `station/placement code uses ${api}`);
    assert.ok(!SRC.includes(api), `station helpers use ${api}`);
  }
});
