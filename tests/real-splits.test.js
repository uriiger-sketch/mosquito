'use strict';
// tools/real/splits.js: no recording and no site may sit on both sides of any
// split, and every real-data tool must take its groups from splits.js rather
// than cutting recordings in time. No real audio is needed.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const S = require('../tools/real/splits');

const REAL = path.join(__dirname, '..', 'tools', 'real');
const src = (f) => fs.readFileSync(path.join(REAL, f), 'utf8');

test('every scheme: no recording and no site on both sides, nothing left out', () => {
  for (const scheme of Object.keys(S.SCHEMES)) {
    const folds = S.folds(scheme);
    assert.ok(folds.length > 0, scheme);
    for (const f of folds) {
      const id = `${scheme}/${f.name}`;
      assert.deepEqual(f.dev.filter(r => f.test.includes(r)), [], `${id}: recording on both sides`);
      assert.deepEqual(f.devSites.filter(s => f.testSites.includes(s)), [], `${id}: site on both sides`);
      // Sites derived from the recordings themselves, not just the fold's lists.
      const site = (ids) => new Set(ids.map(r => S.recording(r).site));
      const ds = site(f.dev), ts = site(f.test);
      assert.deepEqual([...ds].filter(s => ts.has(s)), [], `${id}: a site's recordings are split`);
      assert.deepEqual([...f.dev, ...f.test].sort(), S.RECORDINGS.map(r => r.id).sort(), `${id}: every recording on exactly one side`);
      assert.ok(f.test.length > 0 && f.dev.length > 0, `${id}: empty side`);
      assert.deepEqual(S.recordingsFor(f, 'test').map(r => r.id), f.test);
      assert.deepEqual(S.recordingsFor(f, 'dev').map(r => r.id), f.dev);
    }
  }
});

test('LOSO holds every site out exactly once; dev-test has both kinds on both sides', () => {
  const loso = S.folds('loso');
  assert.deepEqual(loso.map(f => f.testSites).flat().sort(), Object.keys(S.SITES).sort());
  for (const f of loso) assert.equal(f.name, f.testSites[0]);
  const dt = S.fold('dev-test');
  const kinds = (sites) => new Set(sites.map(s => (S.SITES[s].kind === 'background' ? 'background' : 'mosquito')));
  assert.deepEqual([...kinds(dt.testSites)].sort(), ['background', 'mosquito']);
  assert.deepEqual([...kinds(dt.devSites)].sort(), ['background', 'mosquito']);
});

test('recordings that share a room, phone and day share a site', () => {
  // HumBugDB metadata: the three CDC culture files are one phone, one day, one room.
  const cdc = S.RECORDINGS.filter(r => r.file.startsWith('cdc-'));
  assert.equal(cdc.length, 3);
  assert.deepEqual([...new Set(cdc.map(r => r.site))], ['cdc']);
  // Ifakara sessions reuse cup numbers: one site.
  assert.deepEqual([...new Set(S.RECORDINGS.filter(r => r.file === 'ifakara-field').map(r => r.site))], ['ifakara']);
  for (const r of S.RECORDINGS) assert.ok(S.SITES[r.site], `${r.id}: unknown site ${r.site}`);
});

test('recordings cut from one file tile it without overlapping frames', () => {
  const nFrames = 7430;                                   // any length will do
  for (const file of new Set(S.RECORDINGS.map(r => r.file))) {
    const recs = S.RECORDINGS.filter(r => r.file === file).sort((a, b) => a.span[0] - b.span[0]);
    assert.equal(recs[0].span[0], 0, file);
    assert.equal(recs[recs.length - 1].span[1], null, file);
    for (let i = 1; i < recs.length; i++) assert.equal(recs[i].span[0], recs[i - 1].span[1], file);
    const ranges = recs.map(r => S.frameRange(r, nFrames));
    for (let i = 1; i < ranges.length; i++) assert.ok(ranges[i][0] >= ranges[i - 1][1], `${file}: frames of two recordings overlap`);
  }
  assert.ok(S.FILES.every(f => S.RECORDINGS.some(r => r.file === f.name)), 'a file with no recording');
});

test('a leaky fold is refused', () => {
  assert.throws(() => S.assertDisjoint({ scheme: 'x', name: 'y', dev: ['cdc-ae-aegypti'], test: ['cdc-ae-albopictus'] }), /leaks/);
  assert.throws(() => S.assertDisjoint({ scheme: 'x', name: 'y', dev: ['drc'], test: ['drc'] }), /leaks/);
  assert.throws(() => S.folds('time-halves'), /unknown split scheme/);
});

// Rows like collect.js writes: two tracks per recording, plus synthetic classes.
function fakeRows() {
  const rows = [];
  for (const r of S.RECORDINGS) for (let t = 0; t < 2; t++) for (let k = 0; k < 3; k++) {
    rows.push({ key: `${r.id}#${t}`, rec: r.id, site: r.site, src: r.id, kind: r.kind, y: r.kind === 'background' ? 0 : 1 });
  }
  for (const c of ['speech', 'singing', 'fan', 'violin', 'bee', 'whistle', 'tv', 'piano']) {
    for (let k = 0; k < 3; k++) rows.push({ key: `synth:${c}#0`, src: `synth:${c}`, kind: 'synthetic', y: 0 });
  }
  return rows;
}

test('grouped CV folds never split a site, a recording or a synthetic class', () => {
  const rows = fakeRows();
  const straddles = (cv, unit) => {
    const m = new Map();
    for (const r of rows) { const g = unit(r); if (!m.has(g)) m.set(g, new Set()); m.get(g).add(cv.of(r)); }
    return [...m].filter(([, f]) => f.size > 1).map(([g]) => g);
  };
  const recOrClass = (r) => r.rec || r.src, siteOrClass = (r) => r.site || r.src;
  for (const by of ['site', 'recording']) {
    const cv = S.cvFolds(rows, by);
    assert.ok(rows.every(r => Number.isInteger(cv.of(r)) && cv.of(r) >= 0 && cv.of(r) < cv.K), by);
    assert.deepEqual(straddles(cv, recOrClass), [], `${by}: a recording or synthetic class straddles folds`);
    if (by === 'site') {
      assert.deepEqual(straddles(cv, siteOrClass), [], 'site: a site straddles folds');
      assert.deepEqual(cv.names, Object.keys(S.SITES).sort());   // = the LOSO fold names
      for (let k = 0; k < cv.K; k++) {
        const held = new Set(rows.filter(r => cv.of(r) === k && r.kind !== 'synthetic').map(r => r.site));
        assert.deepEqual([...held], [cv.names[k]]);
      }
    }
  }
});

test('train.js scores every row with the model fitted without its group', () => {
  const Tr = require('../tools/real/train');
  const R = (() => { let s = 7; return () => { s = (s * 1103515245 + 12345) >>> 0; return s / 4294967296; }; })();
  const rows = fakeRows().map(r => ({ ...r, w0: 1, x: Array.from({ length: 13 }, () => R() + (r.y ? 0.3 : 0)) }));
  const cv = S.cvFolds(rows, 'site');
  const { oof, models } = Tr.crossValidate(rows, cv, 0.1);
  assert.deepEqual(Object.keys(models).sort(), cv.names);
  for (const name of cv.names) {
    const k = cv.names.indexOf(name);
    const refit = Tr.fitModel(rows.filter(r => cv.of(r) !== k), 0.1);
    assert.deepEqual(models[name].w.map(v => +v.toFixed(9)), refit.w.map(v => +v.toFixed(9)), `fold ${name} saw its own rows`);
    rows.forEach((r, i) => { if (cv.of(r) === k) assert.equal(oof[i], Tr.predict(models[name], r.x)); });
  }
});

test('every real-data tool takes its groups from splits.js; no time-halving is left', () => {
  // Tools that evaluate or fit on MozzBNN must use splits.js. Exempt, with the
  // reason: labelled.js evaluates a separate source (HumBug Culex) and makes no
  // choice; splits.js is the source of truth itself.
  const exempt = { 'labelled.js': 'separate held-out source, no choices', 'splits.js': 'source of truth' };
  const tools = fs.readdirSync(REAL).filter(f => f.endsWith('.js') && !/^(transit-f0|lab(?!elled))/.test(f));
  for (const f of ['tune.js', 'collect.js', 'accumulate-sim.js', 'train.js', 'realdata.js']) assert.ok(tools.includes(f), f);
  for (const f of tools) {
    const s = src(f);
    if (!exempt[f]) assert.match(s, /require\('\.\/splits'\)/, `${f} does not use splits.js`);
    assert.doesNotMatch(s, /frames\s*\/\s*2|split === 'dev'|\[0, mid\]|firstHalf|secondHalf/, `${f}: time split`);
  }
  // Choosing on dev and reporting on test, by fold.
  assert.match(src('tune.js'), /S\.recordingsFor\(fold, side\)/);
  assert.match(src('accumulate-sim.js'), /recordingsFor\(f, 'dev'\)[\s\S]*recordingsFor\(f, 'test'\)/);
  assert.match(src('train.js'), /S\.cvFolds\(rows, by\)/);
  assert.match(src('collect.js'), /S\.RECORDINGS/);
  const py = src('wingbeat_f0.py');
  assert.doesNotMatch(py, /firstHalf|secondHalf|dur \/ 2/, 'wingbeat_f0.py: time split');
});
