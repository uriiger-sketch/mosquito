'use strict';
// The strictness-order gate (a stricter sensitivity level never raises more
// false alarms on tonal sounds) runs in `npm run eval:quick` (56 audio-minutes,
// ≈ 110 s of CPU: too slow here). These fast tests keep that gate from being
// removed or weakened silently, and check its arithmetic.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const J = require('../tools/eval/jobs');
const M = require('../tools/eval/metrics');
const { seedFrom } = require('../tools/lib/dsp');

test('eval:quick runs the strictness order on tonal classes, both splits, levels 0–5', () => {
  assert.deepEqual(J.TONAL_FA, ['humming', 'singing', 'whistling', 'music_violin', 'music_flute', 'speech_child', 'tv']);
  for (const c of J.TONAL_FA) assert.ok(J.HARD_FA.includes(c), c);
  for (const split of ['test', 'dev']) {          // whatever --split says, both seed sets run
    const jobs = J.buildJobs('quick', split, { only: ['order'] });
    assert.equal(jobs.length, 2 * 6 * J.TONAL_FA.length);
    for (const j of jobs) {
      assert.equal(j.kind, 'fa');
      assert.equal(j.minutes, 1);
      assert.equal(j.seed, seedFrom(j.split, 'fa', j.cls, 0));
    }
    assert.deepEqual([...new Set(jobs.map(j => j.split))].sort(), ['dev', 'test']);
    assert.deepEqual([...new Set(jobs.map(j => j.level))].sort(), [0, 1, 2, 3, 4, 5]);
  }
  const T = require(path.join(__dirname, '..', 'tools', 'eval', 'thresholds.json')).quick;
  for (const k of ['levelOrder.rise01', 'levelOrder.rise12', 'levelOrder.rise23', 'levelOrder.rise34', 'levelOrder.rise45']) assert.deepEqual(T[k], { max: 0 }, k);
});

test('levelOrder catches a rise in either split, even if the other falls', () => {
  const run = (split, level, cls, n) => ({ exp: 'order', split, level, cls, seconds: 60, events: Array.from({ length: n }, () => ({})) });
  const runs = [
    run('dev', 3, 'humming', 2), run('dev', 4, 'humming', 0), run('dev', 4, 'tv', 1), run('dev', 5, 'tv', 0),
    run('test', 3, 'singing', 3), run('test', 4, 'singing', 1), run('test', 4, 'tv', 3), run('test', 5, 'tv', 1),
  ];
  const o = M.levelOrder(runs);
  assert.deepEqual(o.events, { dev: { 3: 2, 4: 1, 5: 0 }, test: { 3: 3, 4: 4, 5: 1 } });
  assert.equal(o.rise34, 1);                      // test 3 → 4 rises, though dev falls
  assert.equal(o.rise45, -1);
  assert.equal(o.minutes, 1);
});
