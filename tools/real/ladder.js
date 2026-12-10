#!/usr/bin/env node
'use strict';
/*
 * The sensitivity LADDER on real recordings: which operating point each level
 * takes (docs/REAL_DATA.md, "Fifth round: the sensitivity ladder"; the rule
 * was written before any number).
 *
 *   node tools/real/ladder.js <dir> [--families B0,E,ET] [--skip 3:2,2:today] [--assign 0:E,1:E,2:E,3:E] [--json out.json]
 *
 * <dir> holds the scores of tools/real/frontier.js (`record`, `score`): every
 * operating point of every family on every recording under every fold model.
 * Nothing here runs the engine; frontier.js `validate` shows replay = engine.
 *
 * Levels 4 and 5 are fixed (TODAY). Level N in {1, 2, 3} has the budget of
 * the level N it replaces (TODAY: the levels before the fifth round) on the
 * three real backgrounds pooled: events ≤ that level's AND 10-s windows with
 * a detection ≤ 1.1 × that level's. Level 0 has B60 of frontier.js (≤ 60
 * events/h and ≤ 2.5 windows per budgeted event). On a subset of the
 * backgrounds both clauses scale with its hours.
 *
 * Per level and family:
 *   IS     the point chosen on all sites, every recording scored by the fold
 *          model that never saw its site: most pitch-matched windows within
 *          the budget, with background events, background windows and
 *          pitch-matched windows each ≥ those of the next stricter level, and
 *          a lock path (sensitivity label: τ, vote quorum) no stricter than
 *          that level's (levels are fixed from 3 down to 0); ties → fewer
 *          background events, fewer background windows, the more conservative
 *          point.
 *   HO     nested leave-one-site-out: the point chosen per fold on the five
 *          dev sites at the scaled budget, scored on the held-out site, pooled.
 *   HOmed  median of the nested value at 0.8, 1.0 and 1.2 × the budget (one
 *          nested value scatters by ≥ 15 windows from the choice alone).
 * A level is re-chosen with a family only if HOmed − before > 6 windows, HO >
 * before, IS − before > 6, the held-out chance rate rises by no more points
 * than recall, and the held-out events ≤ before + √before; else it stays.
 * Level 0 is added only if its IS and HO exceed level 1's. One family serves
 * levels 0-3: the simplest (in the order given) accepted wherever any is,
 * with HOmed within 15 windows of the best accepted one at every level.
 *
 * What this tool cannot see are the two other hard constraints, the synthetic
 * gate (npm run eval:quick) and the unit tests, which need the engine:
 * --skip L:n passes over the n best eligible points of level L (they failed
 * one), --skip L:today leaves level L as it was. The shipped ladder is
 * `--skip 3:2,2:today` (docs/REAL_DATA.md says which points failed what).
 */
const fs = require('fs');
const S = require('./splits');
const F = require('./frontier');

// The levels before the fifth round (commit 3847060), held out by site with the
// fold models (tune.js sweep --scheme loso --side test, pooled): pitch-matched
// k of 304, CDC, field, background events and windows. Level L was sensitivity
// label L of frontier.js. Levels 2, 4 and 5 are these levels still.
const TODAY = {
  1: { k: 45, cdc: 8, field: 37, bgEv: 31, bgWin: 75 },
  2: { k: 37, cdc: 9, field: 28, bgEv: 20, bgWin: 35 },
  3: { k: 17, cdc: 0, field: 17, bgEv: 10, bgWin: 14 },
  4: { k: 6, cdc: 0, field: 6, bgEv: 6, bgWin: 7 },
  5: { k: 3, cdc: 0, field: 3, bgEv: 2, bgWin: 2 },
};
const BG_H = 1.1019, BG_WIN = 394, N_AUD = 304, WIN_SLACK = 1.1, NOISE = 15, MULTS = [0.8, 1, 1.2];
// Budget of a level on the pooled backgrounds: { ev, win }.
const budgetOf = (L) => L === 0 ? { ev: 60 * BG_H, win: F.WIN_PER_EVENT * 60 * BG_H } : { ev: TODAY[L].bgEv, win: WIN_SLACK * TODAY[L].bgWin };
const within = (a, b, m = 1) => a.bgEv <= m * b.ev * a.bgH / BG_H + 1e-9 && a.bgWin <= m * b.win * a.bgH / BG_H + 1e-9;
const ord = (pts) => (p, q) => (q.a.k - p.a.k) || (p.a.bgEv - q.a.bgEv) || (p.a.bgWin - q.a.bgWin) || F.cmpCons(pts[p.pi], pts[q.pi]);
const median = (v) => v.slice().sort((a, b) => a - b)[v.length >> 1];
const slim = (a) => ({ k: a.k, cdc: a.cdc, field: a.field, bgEv: a.bgEv, bgWin: a.bgWin });

function family(dir, name) {
  const m = F.loadScores(dir, name), folds = S.folds('loso');
  const idx = (ids) => ids.map(id => S.RECORDINGS.findIndex(r => r.id === id));
  const rowsOn = (recIdx) => m.pts.map((pt, pi) => ({ pi, a: F.agg(m.fam, m.sc, pi, recIdx) }));
  const own = rowsOn(S.RECORDINGS.map((r, ri) => [ri, r.site]));
  const dev = folds.map(f => rowsOn(idx(f.dev).map(ri => [ri, f.name])));
  const desc = (pi) => ({ key: F.keyOf(m.pts[pi]), cfg: F.cfgOf(m.fam, m.pts[pi]) });
  // Nested value of a budget (× mult).
  function nested(b, mult) {
    const h = { k: 0, cdc: 0, field: 0, bgEv: 0, bgWin: 0, met: 0, folds: [] };
    folds.forEach((f, fi) => {
      const ok = dev[fi].filter(r => within(r.a, b, mult));
      const c = ok.length ? ok.sort(ord(m.pts))[0]
        : dev[fi].slice().sort((p, q) => (p.a.bgWin - q.a.bgWin) || (p.a.bgEv - q.a.bgEv) || (q.a.k - p.a.k) || F.cmpCons(m.pts[p.pi], m.pts[q.pi]))[0];
      const t = F.agg(m.fam, m.sc, c.pi, idx(f.test).map(ri => [ri, f.name]));
      for (const k of ['k', 'cdc', 'field', 'bgEv', 'bgWin']) h[k] += t[k];
      if (ok.length) h.met++;
      h.folds.push({ fold: f.name, ...desc(c.pi), met: !!ok.length, dev: slim(c.a), test: t.per });
    });
    return h;
  }
  // Eligible in-sample points of a level, best first: within budget and ≥ `floor` (the next stricter level) in all three.
  // `floor.s`: the sensitivity label (lock path) of that level; a more sensitive level may not have a higher one.
  const ranked = (b, floor) => own.filter(r => within(r.a, b) && r.a.bgEv >= floor.bgEv && r.a.bgWin >= floor.bgWin && r.a.k >= floor.k && m.pts[r.pi].s <= (floor.s ?? 3))
    .sort(ord(m.pts)).map(r => ({ ...desc(r.pi), s: m.pts[r.pi].s, ...slim(r.a), per: r.a.per }));
  return { name, fam: m.fam, nested, ranked, npts: m.pts.length };
}

// One level with one family, given the next stricter level's shipped triple.
// `skip` = how many of the best eligible points to pass over (hard constraint H3).
function level(fm, L, floor, skip = 0) {
  const b = budgetOf(L), ho = MULTS.map(x => fm.nested(b, x)), h1 = ho[1], is = fm.ranked(b, floor)[skip] || null;
  const out = { level: L, family: fm.name, budget: { ev: Math.floor(b.ev + 1e-9), win: Math.floor(b.win + 1e-9) }, HO: h1, HOk: ho.map(h => h.k), HOmed: median(ho.map(h => h.k)), IS: is };
  if (L === 0) return out;
  const t = TODAY[L];
  out.clauses = {
    c1: out.HOmed - t.k > 6 && h1.k > t.k,
    c2: !!is && is.k - t.k > 6,
    c3: 100 * (h1.bgWin - t.bgWin) / BG_WIN <= 100 * (h1.k - t.k) / N_AUD + 1e-9,
    c4: h1.bgEv <= t.bgEv + Math.sqrt(t.bgEv) + 1e-9,
  };
  out.accepted = Object.values(out.clauses).every(Boolean);
  return out;
}

// The chain 3 → 0 with one family per level (assign[L]); skips[L] as in level().
// skips[L] = 'today': the level stays as it is (its points failed a hard constraint).
function chain(fams, assign, skips = {}) {
  const res = {}; let floor = { ...TODAY[4], s: 3 };
  for (const L of [3, 2, 1, 0]) {
    const r = level(fams[assign[L]], L, floor, skips[L] === 'today' ? 0 : skips[L] || 0);
    if (skips[L] === 'today') { r.accepted = false; r.kept = true; }
    if (L === 0) {
      const one = res[1].accepted ? { is: res[1].IS.k, ho: res[1].HO.k } : { is: TODAY[1].k, ho: TODAY[1].k };
      r.accepted = !!r.IS && r.IS.k > one.is && r.HO.k > one.ho;
    }
    res[L] = r;
    if (L > 0) floor = r.accepted ? { ...slim(r.IS), s: r.IS.s } : { ...TODAY[L], s: L };    // today's level L is label L
  }
  return res;
}

const pc = (k, n) => (100 * k / n).toFixed(1) + ' %';
function line(r) {
  const h = r.HO, i = r.IS, c = r.clauses;
  return `| ${r.level} | ${r.family} | ≤ ${r.budget.ev} ev, ≤ ${r.budget.win} w | ${h.k}/${N_AUD} (${h.cdc} + ${h.field}), ${h.bgEv} ev, ${h.bgWin}/${BG_WIN} = ${pc(h.bgWin, BG_WIN)}; budget met ${h.met}/6 | ${r.HOk.join(' / ')} → ${r.HOmed} | ` +
    (i ? `${i.key}: ${i.k}/${N_AUD} (${i.cdc} + ${i.field}), ${i.bgEv} ev, ${i.bgWin} w` : 'none eligible') + ' | ' +
    (c ? Object.entries(c).map(([k, v]) => `${k} ${v ? 'ok' : 'FAIL'}`).join(', ') + ' | ' : '— | ') + (r.accepted ? 'yes' : r.kept ? 'NO: stays as today (hard constraint)' : 'NO') + ' |';
}

function main() {
  const [dir, ...rest] = process.argv.slice(2);
  const opt = (k, d) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : d; };
  if (!dir) { console.error('usage: ladder.js <dir> [--families B0,E,ET] [--assign 0:E,1:E,2:E,3:E] [--skip 3:2,2:today] [--json out.json]'); process.exit(2); }
  const names = opt('--families', 'B0,E,ET').split(','), fams = {};
  for (const n of names) fams[n] = family(dir, n);
  const L = [];
  L.push('Today (held out, fold models): ' + [1, 2, 3, 4, 5].map(l => `L${l} ${TODAY[l].k}/${N_AUD} (${TODAY[l].cdc} + ${TODAY[l].field}), ${TODAY[l].bgEv} ev, ${TODAY[l].bgWin} w`).join('; '));
  const head = '| Level | Family | Budget | HO at 1.0× (nested, held out) | HO k at 0.8 / 1.0 / 1.2× → median | IS (shipped-point candidate) | Clauses | Accepted |\n|---|---|---|---|---|---|---|---|';
  // 1. One chain per family.
  const single = {};
  for (const n of names) {
    single[n] = chain(fams, { 0: n, 1: n, 2: n, 3: n });
    L.push(`\n### Family ${n} alone (${fams[n].npts} points)\n`, head, ...[0, 1, 2, 3].map(l => line(single[n][l])));
  }
  // 2. The common family F*: the simplest that is accepted wherever any is, and within NOISE of the best HOmed at every level.
  const acc = (l) => names.filter(n => single[n][l].accepted);
  const bestMed = (l) => Math.max(...(l === 0 ? names : acc(l)).map(n => single[n][l].HOmed));
  const okFam = names.filter(n => [1, 2, 3].every(l => !acc(l).length || single[n][l].accepted) &&
    [0, 1, 2, 3].every(l => (l > 0 && !acc(l).length) || single[n][l].HOmed >= bestMed(l) - NOISE));
  let assign;
  if (opt('--assign', null)) assign = Object.fromEntries(opt('--assign').split(',').map(s => { const [l, n] = s.split(':'); return [+l, n]; }));
  else if (okFam.length) assign = { 0: okFam[0], 1: okFam[0], 2: okFam[0], 3: okFam[0] };
  else {
    assign = {};
    for (const l of [1, 2, 3]) { const a = acc(l); assign[l] = a.length ? a.find(n => single[n][l].HOmed >= bestMed(l) - NOISE) : names[0]; }
    assign[0] = assign[1];
  }
  const skips = opt('--skip', null) ? Object.fromEntries(opt('--skip').split(',').map(s => { const [l, n] = s.split(':'); return [+l, n === 'today' ? n : +n]; })) : {};
  L.push(`\nAccepted per level: ${[1, 2, 3].map(l => `L${l}: ${acc(l).join(', ') || 'none'}`).join('; ')}. Best HOmed among them (level 0: all): ${[0, 1, 2, 3].map(l => `L${l} ${isFinite(bestMed(l)) ? bestMed(l) : '—'}`).join(', ')}.`);
  L.push(`Families that qualify as the one structure (simplest first): ${okFam.join(', ') || 'none'}.`);
  const fin = chain(fams, assign, skips);
  L.push(`\n### The ladder (${[0, 1, 2, 3].map(l => `L${l} ${assign[l]}`).join(', ')}${Object.keys(skips).length ? '; passed over: ' + JSON.stringify(skips) : ''})\n`, head, ...[0, 1, 2, 3].map(l => line(fin[l])));
  const levels = {};
  for (const l of [0, 1, 2, 3]) {
    const r = fin[l];
    levels[l] = r.accepted ? { ...r.IS, family: r.family, HO: slim(r.HO), HOmed: r.HOmed, hoBgWin: r.HO.bgWin } : l === 0 ? null : { key: 'today', cfg: { level: l }, ...TODAY[l], family: 'today' };
    L.push(`- level ${l}: ` + (levels[l] ? `${levels[l].family} ${levels[l].key} ${JSON.stringify(levels[l].cfg)} → ${levels[l].k}/${N_AUD}, ${levels[l].bgEv} ev, ${levels[l].bgWin} w` : 'not added'));
  }
  for (const l of [0, 1, 2, 3]) if (fin[l].accepted) {
    L.push(`\nNested choices, level ${l} (${fin[l].family}), 1.0×:`);
    for (const p of fin[l].HO.folds) L.push(`- ${p.fold} held out: ${p.key} (dev ${p.dev.k}, ${p.dev.bgEv} ev, ${p.dev.bgWin} w${p.met ? '' : ', BUDGET NOT MET'}) → ${Object.entries(p.test).map(([k, v]) => `${k} ${v}`).join('; ')}`);
    L.push(`In sample, per recording: ${Object.entries(fin[l].IS.per).map(([k, v]) => `${k} ${v}`).join('; ')}`);
  }
  if (opt('--json', null)) fs.writeFileSync(opt('--json'), JSON.stringify({ today: TODAY, single, assign, skips, ladder: fin, levels }, null, 1));
  console.log(L.join('\n'));
}

if (require.main === module) main();
module.exports = { TODAY, budgetOf, within, family, level, chain };
