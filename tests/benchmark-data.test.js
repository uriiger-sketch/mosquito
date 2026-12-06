'use strict';
// tools/real/benchmark-data.js manifest adapter on a SYNTHETIC Abuzz-like
// layout (temporary directory, generated WAVs): long recordings are cut into
// windows that keep their recording as the group, so leave-one-recording-out
// and leave-one-site-out folds never put two windows of one recording, or two
// colonies of one lab, on opposite sides.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const E = require('../tools/real/benchmark-eval');

function writeWav(file, seconds, sr = 8000, f0 = 600) {
  const n = Math.round(seconds * sr), b = Buffer.alloc(44 + 2 * n);
  b.write('RIFF', 0); b.writeUInt32LE(36 + 2 * n, 4); b.write('WAVE', 8);
  b.write('fmt ', 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
  b.writeUInt32LE(sr, 24); b.writeUInt32LE(2 * sr, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write('data', 36); b.writeUInt32LE(2 * n, 40);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(8000 * Math.sin(2 * Math.PI * f0 * i / sr)), 44 + 2 * i);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, b);
}

test('windowed manifest items keep their recording and lab as groups', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mn-bench-data-'));
  try {
    const rows = [
      ['Aedes aegypti/UCD_LA_T209/a1.wav', 'aedes aegypti', 'UCD_LA', 'T209', 23],
      ['Aedes aegypti/UCD_PR_T209/b1.wav', 'aedes aegypti', 'UCD_PR', 'T209', 12],
      ['Aedes aegypti/CDC_Xperia/c1.wav', 'aedes aegypti', 'CDC', 'Xperia', 7],
      ['Anopheles gambiae/CDC_T209/d1.wav', 'anopheles gambiae', 'CDC', 'T209', 2.4],
      ['Culex pipiens/Auburn_T209/e1.wav', 'culex pipiens', 'Auburn', 'T209', 2.0],
    ];
    const lines = ['file,species,sex,site,device,country,recording'];
    for (const [rel, sp, site, dev, s] of rows) {
      writeWav(path.join(dir, 'audio', rel), s);
      lines.push(`audio/${rel},${sp},,${site},${dev},,${rel}`);
    }
    fs.writeFileSync(path.join(dir, 'manifest.csv'), lines.join('\n') + '\n');
    process.env.ABUZZ_DIR = dir;
    const D = require('../tools/real/benchmark-data');
    const { items } = D.loadItems(['abuzz']);
    // 5-s windows; a last partial window is kept only if ≥ half a window:
    // 23 s → 5 (last 3 s), 12 → 2 (2 s dropped), 7 → 1 (2 s dropped), 2.4 and 2.0 → none.
    const per = {};
    for (const it of items) per[it.recording] = (per[it.recording] || 0) + 1;
    assert.deepEqual(per, { 'Aedes aegypti/UCD_LA_T209/a1.wav': 5, 'Aedes aegypti/UCD_PR_T209/b1.wav': 2, 'Aedes aegypti/CDC_Xperia/c1.wav': 1 });
    assert.ok(items.every(it => it.durationS > 2.5 - 1e-9 && it.durationS <= 5 + 1e-9));
    // Two colonies of one lab are one site; the CDC lab is HumBugDB's CDC site.
    assert.deepEqual([...new Set(items.map(it => it.site))].sort(), ['CDC insect cultures, Atlanta', 'UC Davis']);
    // Windows load their own span of the recording.
    const w = items.find(it => it.recording.endsWith('a1.wav') && it.id.endsWith(':4')).load();
    assert.equal(w.sr, 8000); assert.equal(w.x.length, 3 * 8000);
    // Grouped folds never split a recording or a lab.
    for (const key of [it => it.recording, it => it.site]) {
      const folds = E.groupFolds(items, key);
      assert.ok(E.foldsRespectGroups(items, key, folds));
      for (const f of folds) {
        const testRecs = new Set(f.test.map(i => items[i].recording));
        assert.ok(f.train.every(i => !testRecs.has(items[i].recording)));
      }
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
    delete process.env.ABUZZ_DIR;
  }
});
