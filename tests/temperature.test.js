'use strict';
// Room temperature in the identifier (docs/TEMPERATURE.md):
//  • SpeciesModel.posterior(f0, ctx) conditions on ctx.tempC ± ctx.tempSD, and
//    is bit-for-bit unchanged without them;
//  • MosquitoClassifier.setTemperature() reaches every Detection;
//  • js/climate.js: the bundled climatology, the indoor model, the priority
//    manual > climate > default, and the data file's packaging.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const H = require('./helpers');
const C = require('../js/climate.js');

const ROOT = path.join(__dirname, '..');
const eng = H.loadEngine();
const DATA = path.join(ROOT, 'assets', 'climate-normals.json');
const climate = C.ClimateNormals.fromJSON(JSON.parse(fs.readFileSync(DATA, 'utf8')));
const utc = (y, m, d) => new Date(Date.UTC(y, m - 1, d, 12));

// The posterior as it was before temperature conditioning, verbatim (the
// constructor's per-species parameters and the loop of posterior()).
function referencePosterior(model, f0, ctx) {
  const M = eng.WINGBEAT_MODEL;
  const species = eng.SPECIES_DB.map(sp => {
    const beta = sp.freqTempCoef ?? M.TEMP_COEF;
    const cv = (sp.freqSigma ?? sp.freq * M.CV) / sp.freq;
    const sd = Math.sqrt(cv * cv + (beta * M.T_SD) ** 2 + model.MEAS ** 2);
    const mu = Math.log(sp.freq * (1 + beta * (M.T_MEAN - M.T_REF)));
    return { sp, mu, sd, muM: mu + Math.log(sp.maleRatio ?? model.MALE_RATIO), sdM: Math.sqrt(sd * sd + model.MALE_RATIO_SD ** 2) };
  });
  const lf = Math.log(f0), nat = model._natives(ctx.lat, ctx.lng);
  let z = 0, zMin = Infinity, zMale = 0;
  const out = [];
  for (const m of species) {
    const id = m.sp.id;
    if (ctx.disabled && ctx.disabled.has(id)) continue;
    const d = (lf - m.mu) / m.sd, dM = (lf - m.muM) / m.sdM;
    zMin = Math.min(zMin, Math.abs(d), Math.abs(dM));
    let prior = 1;
    if (nat && nat.size && !nat.has(id)) prior *= model.NON_NATIVE;
    if (ctx.tod) prior *= eng.SpeciesModel.activityPrior(m.sp.activity, ctx.tod);
    const lF = prior * Math.exp(-0.5 * d * d) / m.sd;
    const lM = prior * model.MALE_PRIOR * Math.exp(-0.5 * dM * dM) / m.sdM;
    out.push({ id, p: lF + lM, sp: m.sp, pMale: lF + lM > 0 ? lM / (lF + lM) : 0 }); z += lF + lM; zMale += lM;
  }
  if (!out.length || z <= 0) return { post: [], genus: [], zMin, maleP: 0 };
  const g = {};
  for (const o of out) { o.p /= z; g[o.sp.genus] = (g[o.sp.genus] || 0) + o.p; }
  out.sort((a, b) => b.p - a.p);
  const genus = Object.entries(g).map(([genus, p]) => ({ genus, p })).sort((a, b) => b.p - a.p);
  return { post: out, genus, zMin, maleP: zMale / z };
}

// Rebuilt as plain objects of this realm (the engine runs in its own vm context),
// keeping every number exactly.
const plain = (r) => r && { zMin: r.zMin, maleP: r.maleP, post: Array.from(r.post, ({ id, p, pMale }) => ({ id, p, pMale })),
  genus: Array.from(r.genus, ({ genus, p }) => ({ genus, p })) };
// Detections from separate runs (each a new vm context): compared as JSON, which
// writes every double in its exact round-trip form.
const same = (a, b, msg) => assert.equal(JSON.stringify(a), JSON.stringify(b), msg);
const CONTEXTS = [
  { lat: null, lng: null },
  { lat: -6.8, lng: 39.28, tod: 'night' },                          // Dar es Salaam
  { lat: 51.5, lng: -0.12, tod: 'day', disabled: new Set(['culex', 'aedes_aegypti']) },
  { lat: 32.08, lng: 34.78, tod: 'dusk' },
];

test('without a temperature the posterior is bit-for-bit what it was', () => {
  const model = new eng.SpeciesModel();
  let n = 0;
  for (const ctx of CONTEXTS) {
    for (let f = 240; f <= 960; f += 3.7) {
      assert.deepEqual(plain(model.posterior(f, ctx)), plain(referencePosterior(model, f, ctx)), `f0 ${f}`);
      // tempC without tempSD (or a non-positive SD) is no temperature at all
      assert.deepEqual(plain(model.posterior(f, { ...ctx, tempC: 31 })), plain(referencePosterior(model, f, ctx)));
      assert.deepEqual(plain(model.posterior(f, { ...ctx, tempC: 31, tempSD: 0 })), plain(referencePosterior(model, f, ctx)));
      n++;
    }
  }
  assert.ok(n > 700);
  // …and the default IS the temperature model at T_MEAN ± T_SD, exactly.
  const M = eng.WINGBEAT_MODEL;
  for (let f = 260; f <= 900; f += 11.3) {
    assert.deepEqual(plain(model.posterior(f, { lat: null, lng: null, tempC: M.T_MEAN, tempSD: M.T_SD })),
                     plain(model.posterior(f, { lat: null, lng: null })));
  }
});

test('a hot room shifts the identification down the catalogue, a cold room up — by β per °C', () => {
  const model = new eng.SpeciesModel(), M = eng.WINGBEAT_MODEL;
  const ctx = (T) => ({ lat: null, lng: null, tempC: T, tempSD: 1 });
  // Expected catalogue frequency under the posterior, for the same measured f0.
  const eFreq = (f, T) => model.posterior(f, ctx(T)).post.reduce((s, o) => s + o.p * o.sp.freq, 0);
  for (const f of [350, 430, 480, 530, 600, 680]) {
    assert.ok(eFreq(f, 32) < eFreq(f, 26) && eFreq(f, 26) < eFreq(f, 20), `f0 ${f}: not monotone in temperature`);
  }
  // Magnitude: a tone k(T) = 1 + β(T − T_REF) times higher, heard at T, gives
  // exactly the posterior of the original tone at T_REF.
  for (const T of [18, 21, 31, 34]) {
    const k = 1 + M.TEMP_COEF * (T - M.T_REF);
    for (const f of [300, 410, 455, 560, 620, 700]) {
      const a = model.posterior(f * k, ctx(T)), b = model.posterior(f, ctx(M.T_REF));
      assert.deepEqual(a.post.map(o => o.id), b.post.map(o => o.id));
      a.post.forEach((o, i) => assert.ok(Math.abs(o.p - b.post[i].p) < 1e-9, `T ${T} f ${f}`));
      assert.ok(Math.abs(a.maleP - b.maleP) < 1e-9);
    }
  }
  // Concretely (refit catalogue, docs/CATALOGUE.md): Cx. quinquefasciatus
  // (400 Hz at 26 °C) beats at ≈ 364 Hz in a 20 °C room, An. gambiae (528 Hz)
  // at ≈ 576 Hz at 32 °C; a known temperature makes each the best match, the
  // marginal model does not (Culiseta, Ae. albopictus).
  const cx = eng.SPECIES_DB.find(s => s.id === 'culex');
  for (const [id, T] of [['culex', 20], ['anopheles', 32]]) {
    const f = eng.SPECIES_DB.find(s => s.id === id).freq * (1 + M.TEMP_COEF * (T - M.T_REF));
    assert.equal(model.posterior(f, ctx(T)).post[0].id, id, `${id} at ${T} °C`);
    assert.notEqual(model.posterior(f, { lat: null, lng: null }).post[0].id, id, `${id} at ${T} °C, temperature unknown`);
  }
  // A known temperature narrows the population (σ from tempSD, not T_SD).
  const p1 = model.posterior(cx.freq, ctx(26)).post[0], p0 = model.posterior(cx.freq, { lat: null, lng: null }).post[0];
  assert.equal(p1.id, 'culex');
  assert.ok(p1.p > p0.p, 'a known 26 °C room should sharpen the 26 °C Culex tone');
});

test('setTemperature: validation, and every Detection reports the temperature and its source', () => {
  const clf = new eng.MosquitoClassifier({ binHz: H.BIN_HZ, freqToBin: hz => Math.round(hz / H.BIN_HZ) });
  assert.equal(typeof clf.setTemperature, 'function');
  assert.equal(clf.setTemperature(30, 1, 'manual'), true);
  same(clf._temp, { tempC: 30, tempSD: 1, source: 'manual' });
  assert.equal(clf.setTemperature(22.5, 3, 'climate'), true);
  assert.equal(clf._temp.source, 'climate');
  for (const bad of [[null], [NaN, 1], [30, NaN], [30, 0], [30, -1], [30, 11], [9.9, 1], [40.1, 1], ['30', 1], [30, '1']]) {
    clf.setTemperature(30, 1, 'manual');
    assert.equal(clf.setTemperature(...bad), false, JSON.stringify(bad));
    assert.equal(clf._temp, null, 'a refused value restores the default');
  }

  const R = H.rng(7), len = 9 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, 617, 0.05, R, 3 * H.SR));
  const dets = (opts) => H.runClassifier(sig, opts).frames.flat();
  const none = dets({});
  assert.ok(none.length > 0);
  for (const d of none) assert.deepEqual([d.tempC, d.tempSD, d.tempSource], [26, 3.5, 'default']);
  // Set and cleared again = never set: identical detections.
  const cleared = H.runClassifier(sig, { onFrame: (i, t, f, c) => { if (i === 0) { c.setTemperature(31, 1, 'manual'); c.setTemperature(null); } } });
  same(cleared.frames.flat(), none, 'set then cleared ≠ never set');
  const manual = dets({ temp: [30, 1, 'manual'] });
  assert.ok(manual.length > 0);
  for (const d of manual) assert.deepEqual([d.tempC, d.tempSD, d.tempSource], [30, 1, 'manual']);
  const clim = dets({ temp: [24.3, 2.8, 'climate'] });
  for (const d of clim) assert.deepEqual([d.tempC, d.tempSD, d.tempSource], [24.3, 2.8, 'climate']);
  // Same audio, different room: the species probabilities follow the
  // temperature — in the cold the higher-pitched Ae. japonicus (730 Hz at
  // 26 °C) gains, in the heat the lower-pitched An. gambiae (528 Hz).
  const pOf = (ds, id) => (ds[ds.length - 1].posterior.find(p => p.id === id) || { p: 0 }).p;
  const hot = dets({ temp: [34, 1, 'manual'] }), cold = dets({ temp: [18, 1, 'manual'] });
  assert.ok(pOf(cold, 'aedes_japonicus') > pOf(hot, 'aedes_japonicus'), 'cold room: the higher-pitched species gains');
  assert.ok(pOf(hot, 'anopheles') > pOf(cold, 'anopheles'), 'hot room: the lower-pitched species gains');
});

test('identify(f0, context()) reproduces a Detection\'s identification; context({ temperature: false }) omits the temperature', () => {
  const R = H.rng(11), len = 9 * H.SR;
  const sig = H.mix(H.whiteNoise(len, 0.003, R), H.mosquitoTone(len, 600, 0.05, R, 3 * H.SR));
  let n = 0;
  const run = H.runClassifier(sig, { lat: -6.8, lng: 39.28, temp: [31, 1, 'manual'], onFrame: (i, t, dets, clf) => {
    for (const d of dets) {
      const id = clf.identify(d.f0, clf.context());
      for (const k of ['taxonLevel', 'genus', 'genusP', 'maleP']) assert.equal(id[k], d[k], k);
      assert.equal(id.species.id, d.species.id);
      same(id.posterior, d.posterior);
      same(id.genusPosterior, d.genusPosterior);
      n++;
    }
  } });
  assert.ok(n > 0, 'no detection to compare');
  const clf = run.clf;
  same(Object.keys(clf.context()).sort(), ['disabled', 'lat', 'lng', 'tempC', 'tempSD', 'tod']);
  const bare = clf.context({ temperature: false });
  assert.ok(!('tempC' in bare) && !('tempSD' in bare));
  same(plain(clf.model.posterior(600, bare)), plain(clf.model.posterior(600, { ...bare, tempC: undefined })));
  assert.equal(clf.identify(600, { disabled: new Set(eng.SPECIES_DB.map(s => s.id)), lat: null, lng: null }), null, 'nothing enabled');
});

// ── Climatology (assets/climate-normals.json, js/climate.js) ──────────────────
test('the climatology gives plausible monthly means for known places', () => {
  assert.ok(climate, 'assets/climate-normals.json did not decode');
  const at = (lat, lng) => climate.monthly(lat, lng);
  const jer = at(31.77, 35.21);                      // Jerusalem: mild wet winter, hot dry summer
  assert.ok(jer[0] > 6 && jer[0] < 15, `Jerusalem January ${jer[0]}`);
  assert.ok(jer[6] > 22 && jer[6] < 30, `Jerusalem July ${jer[6]}`);
  assert.ok(jer[6] - jer[0] > 10);
  const kin = at(-4.32, 15.32);                      // Kinshasa: hot all year, coolest in the dry season (Jun–Aug)
  for (const t of kin) assert.ok(t > 21 && t < 29, `Kinshasa ${t}`);
  assert.ok(Math.max(...kin) - Math.min(...kin) < 6);
  assert.ok(kin[6] < kin[2]);
  const oslo = at(59.91, 10.75);                     // Oslo: below freezing in January
  assert.ok(oslo[0] < 2 && oslo[0] > -10, `Oslo January ${oslo[0]}`);
  assert.ok(oslo[6] > 13 && oslo[6] < 21, `Oslo July ${oslo[6]}`);
  const syd = at(-33.87, 151.21);                    // southern hemisphere: January is summer
  assert.ok(syd[0] > syd[6] + 6);
  const yak = at(62.03, 129.73);                     // Yakutsk: the coldest winters of any city
  assert.ok(yak[0] < -30, `Yakutsk January ${yak[0]}`);
});

test('the climatology handles sea, coasts, poles, wrap-around and bad input', () => {
  assert.equal(climate.monthly(0, -30), null, 'mid-Atlantic');
  assert.equal(climate.monthly(-40, -120), null, 'South Pacific');
  assert.equal(climate.monthly(90, 0), null, 'North Pole (sea ice)');
  assert.equal(climate.monthly(-90, 0), null, 'South Pole (Antarctica is not in the source data)');
  assert.equal(climate.monthly(-77.85, 166.67), null, 'McMurdo');
  for (const [lat, lng] of [[NaN, 0], [0, NaN], [null, 10], [91, 0], [-91, 0], [Infinity, 0], ['32', '35']]) {
    assert.equal(climate.monthly(lat, lng), null, `${lat},${lng}`);
  }
  // A coastal city whose own grid cell is sea uses the nearest land cell.
  const sg = climate.monthly(1.35, 103.82);
  assert.ok(sg && sg.every(t => t > 24 && t < 31), `Singapore ${sg}`);
  // Longitude wraps; ±180 is one meridian.
  assert.deepEqual(climate.monthly(31.77, 35.21 + 360), climate.monthly(31.77, 35.21));
  assert.deepEqual(climate.monthly(31.77, 35.21 - 360), climate.monthly(31.77, 35.21));
  assert.deepEqual(climate.monthly(65, 180), climate.monthly(65, -180));        // Chukotka
  assert.equal(climate.roomTemp(0, -30, utc(2026, 1, 15)), null);
});

test('indoor model: heated in a cold winter, close to the outdoor mean in the tropics, wide SD', () => {
  const R = C.ROOM_TEMP;
  const oslo = climate.roomTemp(59.91, 10.75, utc(2026, 1, 15));
  assert.ok(oslo.outdoorC < 2);
  assert.ok(oslo.tempC > 16 && oslo.tempC < 21, `Oslo January room ${oslo.tempC}`);
  const kin = climate.roomTemp(-4.32, 15.32, utc(2026, 3, 15));
  assert.ok(kin.tempC > 25 && kin.tempC < 30, `Kinshasa March room ${kin.tempC}`);
  assert.ok(Math.abs(kin.tempC - kin.outdoorC - R.NIGHT_OFFSET) < 0.3);
  const jer = [climate.roomTemp(31.77, 35.21, utc(2026, 1, 15)), climate.roomTemp(31.77, 35.21, utc(2026, 7, 15))];
  assert.ok(jer[1].tempC - jer[0].tempC > 8, 'Jerusalem: rooms warmer in July than in January');
  for (const r of [oslo, kin, ...jer]) assert.ok(r.tempSD >= R.SD_BASE && r.tempSD <= R.SD_MAX, `SD ${r.tempSD}`);
  // Not knowing whether the home is heated widens the SD.
  assert.ok(jer[0].tempSD > kin.tempSD);
  // Within one climate, a warmer day means a warmer room; any climate stays in range.
  for (const normals of [[-15, -12, -5, 3, 10, 15, 18, 16, 10, 4, -4, -11], [12, 14, 17, 21, 26, 31, 34, 33, 29, 23, 17, 12],
                         [24, 25, 26, 27, 29, 33, 37, 38, 35, 30, 27, 25]]) {
    const rooms = [];
    for (let d = 0; d < 365; d += 5) rooms.push(C.roomTempFromMonthly(normals, new Date(Date.UTC(2026, 0, 1 + d))));
    rooms.sort((a, b) => a.outdoorC - b.outdoorC);
    rooms.forEach((r, k) => {
      assert.ok(r.tempC >= R.T_MIN && r.tempC <= R.T_MAX);
      if (k) assert.ok(r.tempC >= rooms[k - 1].tempC - 1e-9, `${r.outdoorC} °C outside`);
    });
  }
  const base = Array.from({ length: 12 }, () => 0);
  for (let t = -40; t <= 50; t += 5) {
    const r = C.roomTempFromMonthly(base.map(() => t), utc(2026, 4, 15));
    assert.ok(r.tempC >= R.T_MIN && r.tempC <= R.T_MAX && r.tempSD <= R.SD_MAX, `${t}: ${r.tempC}`);
  }
  assert.equal(C.roomTempFromMonthly([1, 2, 3], utc(2026, 4, 15)), null);
  assert.equal(C.roomTempFromMonthly(base.map(() => NaN), utc(2026, 4, 15)), null);
});

test('outdoor temperature is interpolated by day, smoothly across the year end', () => {
  const m = [0, 10, 20, 30, 40, 50, 60, 50, 40, 30, 20, 10];
  assert.ok(Math.abs(C.outdoorTempForDate(m, utc(2026, 7, 16)) - 60) < 0.5, 'mid-July = July mean');
  const feb1 = C.outdoorTempForDate(m, utc(2026, 2, 1));
  assert.ok(feb1 > 0 && feb1 < 10);
  const dec31 = C.outdoorTempForDate(m, utc(2026, 12, 31)), jan1 = C.outdoorTempForDate(m, utc(2027, 1, 1));
  assert.ok(Math.abs(dec31 - jan1) < 1, `${dec31} → ${jan1}`);
  assert.ok(Number.isFinite(C.outdoorTempForDate(m, new Date(NaN))), 'an invalid date falls back to now');
});

test('priority: the manual setting overrides the climate, which overrides the default', () => {
  const where = { climate, lat: 59.91, lng: 10.75, date: utc(2026, 1, 15) };
  assert.deepEqual(C.pickRoomTemperature({ ...where, manualC: 23.5 }), { tempC: 23.5, tempSD: C.ROOM_TEMP.MANUAL_SD, source: 'manual' });
  const auto = C.pickRoomTemperature({ ...where, manualC: null });
  assert.equal(auto.source, 'climate');
  assert.ok(auto.tempC > 16 && auto.tempC < 21);
  for (const bad of [9.5, 40.5, NaN, '23', undefined]) assert.equal(C.pickRoomTemperature({ ...where, manualC: bad }).source, 'climate');
  assert.equal(C.pickRoomTemperature({ ...where, lat: null, lng: null }), null, 'no location: the engine default');
  assert.equal(C.pickRoomTemperature({ ...where, climate: null }), null, 'climate data not loaded: the engine default');
  assert.equal(C.pickRoomTemperature({ ...where, lat: 0, lng: -30 }), null, 'at sea: the engine default');
  assert.equal(C.pickRoomTemperature({ manualC: 21 }).source, 'manual', 'manual needs neither location nor data');
  // The accepted manual range is the engine's.
  assert.equal(C.ROOM_TEMP.T_MIN, eng.WINGBEAT_MODEL.T_MIN);
  assert.equal(C.ROOM_TEMP.T_MAX, eng.WINGBEAT_MODEL.T_MAX);
});

test('a damaged climatology file is refused, or gives no estimate — it never throws', () => {
  // What a bad regeneration or a corrupted cache entry could deliver. Each of
  // these used to pass the header checks and then throw on every lookup, which
  // stopped listening ("Mic unavailable").
  const real = JSON.parse(fs.readFileSync(DATA, 'utf8'));
  const damaged = {
    'mean.lat0 missing': d => { delete d.mean.lat0; },
    'mean.lng0 not a number': d => { d.mean.lng0 = '-180'; },
    'anom.lat0 missing': d => { delete d.anom.lat0; },
    'a mean row null': d => { d.mean.data[152] = null; },
    'every mean row null': d => { d.mean.data = d.mean.data.map(() => null); },
    'an anomaly month of null rows': d => { d.anom.data[11] = d.anom.data[11].map(() => null); },
    'anomaly rows numbers': d => { d.anom.data = d.anom.data.map(m => m.map(() => 5)); },
    'step not finite': d => { d.step = Infinity; },
    'step huge': d => { d.step = 1e308; },
    'zero huge': d => { d.zero = 1e9; },
  };
  const where = [13.75, 100.5, utc(2026, 12, 6)];             // Bangkok: real data there
  for (const [name, damage] of Object.entries(damaged)) {
    const d = JSON.parse(JSON.stringify(real));
    damage(d);
    let c, r;
    assert.doesNotThrow(() => { c = C.ClimateNormals.fromJSON(d); r = c && c.roomTemp(...where); }, name);
    assert.ok(c === null || r === null, `${name}: ${JSON.stringify(r)}`);
    assert.doesNotThrow(() => C.pickRoomTemperature({ climate: c, lat: 13.75, lng: 100.5, date: where[2] }), name);
    assert.equal(C.pickRoomTemperature({ climate: c, lat: 13.75, lng: 100.5, date: where[2] }), null, `${name}: the default`);
  }
  // Damage after loading (rows are decoded lazily) is caught at lookup time.
  const c = C.ClimateNormals.fromJSON(JSON.parse(fs.readFileSync(DATA, 'utf8')));
  c.mean.data[152] = null; c.mean.lat0 = undefined;
  assert.equal(c.roomTemp(...where), null);
  assert.equal(c.monthly(13.75, 100.5), null);
  // The intact file is still read (Bangkok row 152 is decoded above).
  assert.ok(climate.roomTemp(...where).tempC > 25);
});

test('the climatology file: compact, documented source and licence, cached offline, fetched lazily', () => {
  const raw = fs.readFileSync(DATA);
  const doc = JSON.parse(raw);
  assert.ok(zlib.gzipSync(raw, { level: 9 }).length <= 60 * 1024, 'over ~60 KB gzipped');
  assert.equal(doc.format, 'mosquitonet-climate-1');
  assert.match(doc.source.file, /^https:\/\/downloads\.psl\.noaa\.gov\//);
  assert.match(doc.source.licence, /US Government/);
  assert.match(doc.source.citation, /doi:/);
  assert.equal(doc.source.period, '1991-2020');
  assert.equal(C.ClimateNormals.fromJSON({ ...doc, format: 'other' }), null);
  assert.equal(C.ClimateNormals.fromJSON({ ...doc, mean: { ...doc.mean, data: doc.mean.data.slice(1) } }), null);
  assert.equal(C.ClimateNormals.fromJSON(null), null);
  // The service worker precaches the data and the code (offline use).
  const sw = fs.readFileSync(path.join(ROOT, 'sw.js'), 'utf8');
  assert.match(sw, /'\.\/assets\/climate-normals\.json'/);
  assert.match(sw, /'\.\/js\/climate\.js'/);
  // The page loads the code like the engine, and the data only by a same-origin
  // fetch — never preloaded at startup, never from another host.
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.match(html, /<script src="js\/climate\.js\?v=[^"]+"><\/script>/);
  assert.match(html, /fetch\('assets\/climate-normals\.json'/);
  assert.doesNotMatch(html, /<link[^>]+climate-normals/);
});
