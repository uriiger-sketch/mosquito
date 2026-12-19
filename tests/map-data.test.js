'use strict';
// map-data.json: the vector-occurrence layer of the map (tools/build_map_data.py).
//  • every record is drawable and names a species the app knows;
//  • a GBIF record (observations of 2025-2026) is coarse (0.01°, about 1 km),
//    names no person and no locality, and credits a dataset with a licence;
//  • the page can show what the file holds: a slider step for 2025, a label for
//    every status, a credit line for GBIF records.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.join(__dirname, '..');
const data = JSON.parse(fs.readFileSync(path.join(ROOT, 'map-data.json'), 'utf8'));
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const SPECIES = new Set([...fs.readFileSync(path.join(ROOT, 'js', 'species.js'), 'utf8').matchAll(/^\s+id: '([a-z_]+)',/gm)].map(m => m[1]));
const STATUS = ['established', 'invasive', 'detected', 'introduced', 'occurrence', 'present'];
const LICENCES = ['CC0_1_0', 'CC_BY_4_0', 'CC_BY_NC_4_0'];
const R = data.records;
const gbif = R.filter(r => r.src === 'gbif');

test('every record is drawable: place, coordinates, known species, year, status, source', () => {
  assert.ok(SPECIES.size >= 12, 'species ids read from js/species.js');
  assert.ok(Array.isArray(R) && R.length >= 250);
  const thisYear = new Date().getFullYear();
  for (const r of R) {
    const where = JSON.stringify(r);
    assert.deepEqual(Object.keys(r).filter(k => !['place', 'lat', 'lng', 'sp', 'yr', 'status', 'taxon', 'src', 'ds', 'cc', 'tx', 'focal'].includes(k)), [], where);
    assert.equal(typeof r.place, 'string', where);
    assert.ok(r.place.length <= 90, where);
    assert.ok(Number.isFinite(r.lat) && Math.abs(r.lat) <= 90 && Number.isFinite(r.lng) && Math.abs(r.lng) <= 180, where);
    assert.ok(!(r.lat === 0 && r.lng === 0), where);
    assert.ok(SPECIES.has(r.sp), where);
    assert.ok(Number.isInteger(r.yr) && r.yr >= 1900 && r.yr <= thisYear, where);
    assert.ok(STATUS.includes(r.status), where);
    assert.ok(r.src === 'curated' || r.src === 'gbif', where);
    assert.ok(r.taxon === null || typeof r.taxon === 'string', where);
  }
});

test('one record per species and place (about 1 km)', () => {
  const seen = new Set();
  for (const r of R) {
    const k = `${r.sp}|${r.lat.toFixed(2)}|${r.lng.toFixed(2)}`;
    assert.ok(!seen.has(k), k);
    seen.add(k);
  }
});

test('the file holds records of 2025 and of 2026, curated and observed', () => {
  for (const yr of [2025, 2026]) {
    assert.ok(R.some(r => r.yr === yr && r.src === 'curated'), `a curated record of ${yr}`);
    assert.ok(gbif.some(r => r.yr === yr), `a GBIF record of ${yr}`);
  }
  // The first detections that were added by name.
  for (const [place, sp, yr] of [['Kjós (Kiðafell)', 'culiseta_annulata', 2025], ['Soyo', 'aedes_albopictus', 2025],
    ['East London', 'aedes_aegypti', 2026], ['Hayward, California', 'aedes_aegypti', 2026]]) {
    assert.ok(R.some(r => r.place === place && r.sp === sp && r.yr === yr), place);
  }
});

test('GBIF records: 2025-2026 only, coarse, no locality, each credits a dataset with a licence', () => {
  assert.ok(gbif.length > 0);
  assert.ok(Array.isArray(data.datasets) && data.datasets.length > 0);
  const used = new Array(data.datasets.length).fill(0);
  for (const r of gbif) {
    const where = JSON.stringify(r);
    assert.ok(r.yr === 2025 || r.yr === 2026, where);
    // An observation, or the status ECDC/EFSA VectorNet gave a region (placed at its centre and named "(region)").
    const region = / \(region\)$/.test(r.place);
    assert.ok(region ? ['established', 'introduced', 'present'].includes(r.status) : r.status === 'occurrence', where);
    assert.ok(Number.isInteger(r.ds) && r.ds >= 0 && r.ds < data.datasets.length, where);
    used[r.ds]++;
    assert.ok(typeof r.taxon === 'string' && /^[A-Z][a-z]+ [a-z]+$/.test(r.taxon), where);
    // An observation's place is province and country: no street number, postcode or coordinates.
    if (!region) assert.ok(!/\d/.test(r.place), where);
  }
  for (const [i, d] of data.datasets.entries()) {
    assert.ok(typeof d.title === 'string' && d.title.length > 3, JSON.stringify(d));
    assert.ok(LICENCES.includes(d.license), JSON.stringify(d));
    assert.match(d.key, /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
    assert.equal(d.n, used[i], `datasets[${i}].n counts its records`);
  }
  assert.ok(typeof data.sources.gbif_recent === 'string' && /GBIF\.org/.test(data.sources.gbif_recent));
});

test('the file stays small enough to draw on a phone and to cache offline', () => {
  assert.ok(R.length <= 4000, `${R.length} records`);
  assert.ok(fs.statSync(path.join(ROOT, 'map-data.json')).size <= 600 * 1024);
});

test('the page shows what the file holds', () => {
  const steps = html.match(/const YEAR_STEPS = \[([^\]]+)\];/);
  assert.ok(steps);
  const S = steps[1].split(',').map(x => x.trim());
  assert.deepEqual(S.slice(-2), ['2025', 'null'], '2025 is a step; "All years" adds 2026');
  assert.match(html, new RegExp(`<input type="range" id="year-slider" min="0" max="${S.length - 1}" value="${S.length - 1}" step="1"`));
  const labels = html.match(/const STATUS = \{([\s\S]*?)\};/);
  assert.ok(labels);
  for (const s of new Set(R.map(r => r.status))) assert.ok(new RegExp(`\\b${s}:`).test(labels[1]), s);
  // A GBIF record's popup credits its dataset and licence, escaped.
  assert.match(html, /if \(r\.src !== 'gbif'\) return '';/);
  assert.match(html, /GBIF\$\{d && d\.title \? ' · ' \+ esc\(d\.title\) : ''\}\$\{d && d\.license \? ' · ' \+ esc\(d\.license\) : ''\}/);
  for (const l of new Set(data.datasets.map(d => d.license))) assert.ok(new RegExp(`\\b${l}: '`).test(html), `licence label for ${l}`);
});

// ── Transmission: a vector only where the disease is caught ──────────────────
// tools/transmission.py; set by tools/build_map_data.py (--annotate re-marks).
const TX = data.transmission;
const inEurope = (r) => r.lat > 35 && r.lat < 72 && r.lng > -11 && r.lng < 41;

test('a record is a vector (tx) only for a disease its species transmits, and names its country', () => {
  assert.deepEqual(Object.keys(TX).sort(), ['dengue', 'malaria', 'westnile']);
  for (const r of R) {
    const where = JSON.stringify(r);
    if (r.cc !== undefined) assert.match(r.cc, /^[A-Z]{2}$/, where);
    if (r.tx === undefined) { assert.ok(!('focal' in r), where); continue; }
    assert.ok(TX[r.tx], where);
    assert.ok(TX[r.tx].species.includes(r.sp), where);
    assert.ok(r.cc, where);
    assert.ok(r.focal === undefined || r.focal === true, where);
  }
  for (const t of Object.values(TX)) assert.ok(t.name && t.source && t.species.length);
});

test('no dengue vector is drawn in mainland Europe, and no species without field transmission is ever a vector', () => {
  const dengueEU = R.filter(r => r.tx === 'dengue' && inEurope(r));
  assert.deepEqual(dengueEU.map(r => r.place), []);
  const albEU = R.filter(r => r.sp === 'aedes_albopictus' && inEurope(r));
  assert.ok(albEU.length > 50, 'Ae. albopictus is recorded across Europe (else this proves nothing)');
  for (const sp of ['aedes_japonicus', 'aedes_vexans', 'mansonia_uniformis', 'culiseta_annulata', 'ochlerotatus_caspius', 'toxorhynchites']) {
    assert.deepEqual(R.filter(r => r.sp === sp && r.tx).map(r => r.place), [], sp);
  }
  // Where the disease does circulate, the vector is marked.
  const marked = (sp, cc) => R.filter(r => r.sp === sp && r.cc === cc);
  assert.ok(marked('anopheles', 'NG').length && marked('anopheles', 'NG').every(r => r.tx === 'malaria'));
  assert.ok(marked('aedes_aegypti', 'BR').length && marked('aedes_aegypti', 'BR').every(r => r.tx === 'dengue'));
  assert.ok(marked('culex_pipiens', 'IT').length && marked('culex_pipiens', 'IT').every(r => r.tx === 'westnile'));
  assert.ok(marked('culex_pipiens', 'GB').length && marked('culex_pipiens', 'GB').every(r => !r.tx), 'no West Nile transmission in the UK');
  assert.ok(R.filter(r => r.sp === 'aedes_aegypti' && r.cc === 'US' && !r.tx).length > 10, 'Ae. aegypti across the US is not marked');
});

test('the page draws only vectors where the disease is transmitted, the rest on request in grey', () => {
  assert.match(html, /\.filter\(r => r\.tx \|\| this\._showAll\)/);
  assert.match(html, /const col = r\.tx \? sp\.color : MapController\.NO_TX_COLOR;/);
  assert.match(html, /<input type="checkbox" id="map-show-all">/);
  assert.match(html, /if \(e\.target && e\.target\.id === 'map-show-all'\) this\.mapCtrl\.setShowAll\(e\.target\.checked\);/);
  // The legend's disease rows are the same pairs as the data's.
  const vo = html.match(/static VECTOR_OF = (\[[\s\S]*?\]\]\]);/);
  assert.ok(vo);
  const pairs = JSON.parse(vo[1].replace(/'/g, '"'));
  assert.deepEqual(pairs.map(([, ids]) => ids.slice().sort()),
                   ['malaria', 'dengue', 'westnile'].map(k => TX[k].species.slice().sort()));
});
