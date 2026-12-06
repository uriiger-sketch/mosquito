'use strict';
// tools/real/mv_eval.py (Part F evaluator): it reads every fold from the table
// that tools/real/mv-benchmark.js builds with splits.js and never builds a
// split of its own; its self-test (synthetic table: balanced accuracy, the
// cluster bootstrap, calibration, nested selection by site, the comparator
// twin, the within-site permutation) passes. Skipped where the Python venv
// with scikit-learn is absent.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const SRC = path.join(__dirname, '..', 'tools', 'real', 'mv_eval.py');
const PY = process.env.MN_PYTHON || '/home/user/.mn-venv/bin/python';

test('the evaluator takes its folds from the table, never from a splitter of its own', () => {
  const s = fs.readFileSync(SRC, 'utf8');
  assert.doesNotMatch(s, /GroupKFold|LeaveOneGroupOut|StratifiedKFold|\bKFold\b|train_test_split|ShuffleSplit|cross_val/, 'builds its own split');
  assert.doesNotMatch(s, /firstHalf|secondHalf|dur \/ 2|frames\s*\/\s*2/, 'time split');
  assert.match(s, /sc\["outer"\]/); assert.match(s, /sc\["inner"\]\[k\]/);
});

const hasPy = fs.existsSync(PY) && spawnSync(PY, ['-I', '-c', 'import sklearn, joblib, numpy'], { encoding: 'utf8' }).status === 0;
test('evaluator self-test on a synthetic table', { skip: hasPy ? false : `no ${PY} with scikit-learn` }, () => {
  const r = spawnSync(PY, ['-I', SRC, '--selftest'], { encoding: 'utf8', timeout: 300000 });
  assert.equal(r.status, 0, r.stderr || r.stdout);
  assert.match(r.stdout, /selftest ok/);
});
