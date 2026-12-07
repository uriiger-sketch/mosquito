#!/usr/bin/env node
'use strict';
/*
 * Identifier benchmark on labelled real recordings, grouped by recording and
 * site (docs/BENCHMARK.md). Answers Prof. Albert's challenge — is an f0-only
 * identifier more than marginally better than chance across vector species of
 * three genera? — with Prof. Roberts' rule: no split ever falls within a
 * recording, and confidence intervals resample whole recordings or sites.
 *
 *   node tools/real/benchmark.js [--datasets a,b,…] [--jobs 2] [--cache <dir>]
 *        [--json <summary.json>] [--distributions <f0-distributions.json>]
 *        [--max-per-stratum N [--cap-datasets biodcase]] [--boot 2000]
 *
 * Datasets (tools/real/benchmark-data.js): humbugdb (Zenodo 4904800 audio),
 * humbugdb-github (the four HumBugDB recordings copied in MozzBNN), humbug-platform,
 * humbug-culex, biodcase, abuzz. Missing ones are skipped with a note.
 *
 * Per clip: f0 from confidently tonal frames only (tools/real/benchmark-f0.js).
 * Then the REAL SpeciesModel.posterior(f0, ctx) from js/detector.js, all 12 catalogue
 * species enabled, tod = null, temperature unknown (the default N(26, 3.5²) °C
 * marginalisation), with the recording site as location where known and with
 * no location. Scores: top-1 genus, top-1 catalogue species (where the label has
 * a catalogue entry), sex (maleP > 0.5). Comparator: a log-normal-per-class
 * f0 classifier FITTED on the other recordings / sites (leave-one-group-out).
 * Chance: uniform over the classes present, prior-matched random guess and
 * majority class. The f0 cache lives outside the repository.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const { spawn } = require('child_process');
const D = require('./benchmark-data');
const F = require('./benchmark-f0');
const E = require('./benchmark-eval');
const T = require('./transit-f0');
const Splits = require('./splits');

const DEFAULT_SETS = ['humbugdb', 'humbugdb-github', 'humbug-platform', 'humbug-culex', 'biodcase', 'abuzz'];
const VERSION = crypto.createHash('sha1').update(JSON.stringify([F.TONAL, T.F0, 3])).digest('hex').slice(0, 10);

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };

// ── f0 per item ──────────────────────────────────────────────────────────
function measure(it) {
  const t = it.load();
  if (!t.x || !t.x.length) return { f0: null, reason: 'empty' };
  const r = F.clipF0(t.x, t.sr, { lineMask: t.lineMask });
  return { f0: r.f0, nFrames: r.nFrames, nTonal: r.nTonal, nConfident: r.nConfident, iqr: r.iqr || null, reason: r.reason };
}

// Partition by audio file (so a long recording is read by one worker only).
// Items that are files of their own (it.file) are spread freely.
function buckets(items, jobs) {
  const byRec = new Map();
  items.forEach((it, i) => { const k = it.file ? 'file|' + it.file : it.dataset + '|' + it.recording; if (!byRec.has(k)) byRec.set(k, []); byRec.get(k).push(i); });
  const recs = [...byRec.values()].sort((a, b) => b.length - a.length), load = new Array(jobs).fill(0), out = Array.from({ length: jobs }, () => []);
  for (const r of recs) { let j = 0; for (let k = 1; k < jobs; k++) if (load[k] < load[j]) j = k; for (const i of r) out[j].push(i); load[j] += r.length; }
  return out.map(b => b.sort((p, q) => p - q));
}

function cachePath() {
  const dir = opt('--cache', process.env.BENCH_CACHE || path.join(os.tmpdir(), 'mn-benchmark-cache'));
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, `f0-${VERSION}.jsonl`);
}
function readCache(file) {
  const m = new Map();
  if (fs.existsSync(file)) for (const l of fs.readFileSync(file, 'utf8').split('\n')) if (l.trim()) { const r = JSON.parse(l); m.set(r.id, r); }
  return m;
}

async function measureAll(items, names, jobs) {
  const file = cachePath(), cache = readCache(file);
  const todo = items.map((it, i) => i).filter(i => !cache.has(items[i].id));
  if (todo.length) {
    process.stderr.write(`f0: ${todo.length} of ${items.length} clips to measure (${jobs} job(s)); cache ${file}\n`);
    const parts = buckets(todo.map(i => items[i]), jobs).map(b => b.map(j => todo[j]));
    await Promise.all(parts.map((part, p) => new Promise((res, rej) => {
      if (!part.length) return res();
      const listFile = path.join(path.dirname(file), `todo-${process.pid}-${p}.json`);
      fs.writeFileSync(listFile, JSON.stringify(part.map(i => items[i].id)));
      const c = spawn(process.execPath, [__filename, '--worker', listFile, '--datasets', names.join(',')], { stdio: ['ignore', 'pipe', 'inherit'] });
      let buf = '', n = 0;
      c.stdout.on('data', d => {
        buf += d; let k;
        while ((k = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, k); buf = buf.slice(k + 1);
          if (!line.trim()) continue;
          fs.appendFileSync(file, line + '\n'); const r = JSON.parse(line); cache.set(r.id, r);
          if (++n % 200 === 0) process.stderr.write(`  worker ${p}: ${n}/${part.length}\n`);
        }
      });
      c.on('close', code => { fs.rmSync(listFile, { force: true }); code ? rej(new Error(`worker ${p} exited ${code}`)) : res(); });
    })));
  }
  for (const it of items) Object.assign(it, { m: cache.get(it.id) || { f0: null, reason: 'not measured' } }, { f0: (cache.get(it.id) || {}).f0 || null });
}

function worker(listFile, names) {
  const want = new Set(JSON.parse(fs.readFileSync(listFile, 'utf8')));
  const { items } = D.loadItems(names);
  for (const it of items) {
    if (!want.has(it.id)) continue;
    let r;
    try { r = measure(it); } catch (e) { r = { f0: null, reason: 'error: ' + e.message.replace(/ in \/.*$/, '') }; }
    process.stdout.write(JSON.stringify({ id: it.id, ...r }) + '\n');
  }
}

// ── identification ───────────────────────────────────────────────────────
function identifier() {
  const eng = require('../lib/load-engine')();
  const model = new eng.SpeciesModel();
  const cfg = new eng.MosquitoClassifier({ sampleRate: 44100, fftSize: 8192 }).cfg;
  const id = (f0, lat, lng) => {
    const p = model.posterior(f0, { disabled: new Set(), lat, lng, tod: null });
    return { sp: p.post[0].id, spP: p.post[0].p, genus: p.genus[0].genus, genusP: p.genus[0].p, maleP: p.maleP, zMin: p.zMin,
      reportable: f0 >= cfg.F_LO && f0 <= cfg.F_HI && p.zMin <= 3.5,
      named: eng.MosquitoClassifier.claimLevel(p.post[0].p, p.genus[0].p, cfg) === 'species' };
  };
  return { eng, model, cfg, id };
}

// ── evaluation helpers ───────────────────────────────────────────────────
const pct = (v) => Number.isFinite(v) ? (100 * v).toFixed(1) : '—';
const ci = (c) => c ? `${pct(c.lo)}–${pct(c.hi)}` : 'n/a (1 group)';
const recKey = (it) => it.dataset + '|' + it.recording;
const siteKey = (it) => it.site;

// One task under the catalogue model. rows: [{ it, truth, pred }].
function catalogueScore(rows, B) {
  const truth = rows.map(r => r.truth), pred = rows.map(r => r.pred);
  const s = E.scoreLabels(truth, pred), ok = rows.map(r => (r.truth === r.pred ? 1 : 0));
  const items = rows.map(r => r.it);
  const accStat = (idx) => idx.reduce((a, i) => a + ok[i], 0) / idx.length;
  const baccStat = (idx) => E.scoreLabels(idx.map(i => truth[i]), idx.map(i => pred[i])).bacc;
  const ch = E.chance(truth, truth);
  return {
    n: s.n, k: s.k, acc: s.acc, bacc: s.bacc, recall: s.recall, confusion: s.confusion,
    recordings: new Set(items.map(recKey)).size, sites: new Set(items.map(siteKey)).size,
    accCiRecording: E.clusterBootstrap(items, recKey, accStat, { B }), accCiSite: E.clusterBootstrap(items, siteKey, accStat, { B }),
    baccCiRecording: E.clusterBootstrap(items, recKey, baccStat, { B: Math.min(B, 500) }),
    chance: { uniform: ch.uniform, prior: ch.prior, majority: ch.majority, majorityAcc: ch.majorityAcc },
  };
}

// The fitted comparator, leave-one-group-out.
function fittedScore(items, labelFn, keyFn) {
  const r = E.logoFitted(items, labelFn, keyFn);
  const truth = items.map(labelFn), pred = r.pred.map(p => (p === null ? '(none)' : p));
  const all = E.scoreLabels(truth, pred);
  const seenIdx = items.map((_, i) => i).filter(i => r.seen[i]);
  const seen = seenIdx.length ? E.scoreLabels(seenIdx.map(i => truth[i]), seenIdx.map(i => pred[i])) : null;
  const ch = E.logoChance(items, labelFn, r.folds);
  return { groups: r.folds.length, n: all.n, k: all.k, acc: all.acc, bacc: all.bacc, nSeen: seenIdx.length,
    accSeen: seen ? seen.acc : NaN, baccSeen: seen ? seen.bacc : NaN, chance: ch, confusion: all.confusion };
}

function confusionMd(cm, title) {
  const rows = Object.keys(cm), cols = [...new Set(rows.flatMap(r => Object.keys(cm[r])))].filter(c => rows.some(r => cm[r][c] > 0)).sort();
  const out = [`${title}`, '', `| true \\ predicted | ${cols.join(' | ')} |`, `|---|${cols.map(() => '---:').join('|')}|`];
  for (const r of rows) out.push(`| ${r} | ${cols.map(c => cm[r][c] || 0).join(' | ')} |`);
  return out.join('\n');
}

// ── report ───────────────────────────────────────────────────────────────

// The claims rule as text. A null threshold is never reached (claims disabled).
const claimRule = (th) => (typeof th === 'number' && Number.isFinite(th)
  ? `species posterior ≥ ${th}` : 'no threshold, species claims disabled');

function evaluateSet(set, items, idf, B, say) {
  const S = items.filter(set.filter);
  const withF0 = S.filter(it => it.f0);
  const res = { key: set.key, label: set.label, clips: S.length, clipsWithF0: withF0.length,
    recordings: new Set(withF0.map(recKey)).size, sites: [...new Set(withF0.map(siteKey))], tasks: {} };
  say(`\n## ${set.label}\n`);
  say(`${S.length} labelled clips; f0 measured on ${withF0.length} (${pct(withF0.length / Math.max(1, S.length))} %) in ${res.recordings} recordings at ${res.sites.length} site(s): ${res.sites.join('; ')}.`);
  if (!withF0.length) return res;
  const reasons = E.counts(S.filter(it => !it.f0).map(it => it.m.reason || '?'));
  if (reasons.size) say(`Clips without f0: ${[...reasons].map(([k, v]) => `${k} ${v}`).join(', ')}.`);
  for (const it of withF0) {
    it.idLoc = idf.id(it.f0, it.lat ?? null, it.lng ?? null);
    it.idNone = idf.id(it.f0, null, null);
  }
  const anyLoc = withF0.some(it => it.lat !== null && it.lat !== undefined);
  const variants = anyLoc ? [['loc', 'site location'], ['none', 'no location']] : [['none', 'no location']];
  const tasks = [
    { key: 'genus', label: 'genus', sel: it => !!it.genus, truth: it => it.genus, pred: (it, v) => it[v].genus },
    { key: 'species', label: 'catalogue species', sel: it => !!D.catalogueFor(it.label),
      truth: it => D.catalogueFor(it.label)[0], pred: (it, v) => (D.catalogueFor(it.label).includes(it[v].sp) ? D.catalogueFor(it.label)[0] : it[v].sp) },
    { key: 'sex', label: 'sex (maleP > 0.5)', sel: it => !!it.sex, truth: it => it.sex, pred: (it, v) => (it[v].maleP > 0.5 ? 'male' : 'female') },
  ];
  say('\n### Catalogue identifier (SpeciesModel.posterior, unfitted), clip level\n');
  say('| task | location | n clips | recordings | sites | K | top-1 accuracy [95 % CI: recordings; sites] | balanced acc. [CI: recordings] | chance: uniform 1/K | prior-matched | majority |');
  say('|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|');
  for (const t of tasks) {
    const T = withF0.filter(t.sel);
    if (!T.length) continue;
    res.tasks[t.key] = {};
    for (const [v, vl] of variants) {
      const key = v === 'loc' ? 'idLoc' : 'idNone';
      const rows = T.map(it => ({ it, truth: t.truth(it), pred: t.pred(it, key) }));
      const s = catalogueScore(rows, B);
      res.tasks[t.key][v] = s;
      say(`| ${t.label} | ${vl} | ${s.n} | ${s.recordings} | ${s.sites} | ${s.k} | **${pct(s.acc)}** [${ci(s.accCiRecording)}; ${ci(s.accCiSite)}] | ${pct(s.bacc)} [${ci(s.baccCiRecording)}] | ${pct(s.chance.uniform)} | ${pct(s.chance.prior)} | ${pct(s.chance.majorityAcc)} |`);
    }
  }
  // Recording level (≈ one individual per cup recording): median clip f0 per recording × label × sex.
  const recs = new Map();
  for (const it of withF0) { const k = `${recKey(it)}|${it.label}|${it.sex}`; if (!recs.has(k)) recs.set(k, []); recs.get(k).push(it); }
  const recItems = [...recs.values()].map(v => {
    const f0 = E.quantile(v.map(it => it.f0), 0.5), a = v[0];
    return { ...a, id: 'rec:' + recKey(a), f0, idLoc: idf.id(f0, a.lat ?? null, a.lng ?? null), idNone: idf.id(f0, null, null), clips: v.length };
  });
  say('\n### Catalogue identifier, recording level (median clip f0 per recording; one individual per cup recording)\n');
  say('| task | location | n recordings | sites | K | top-1 accuracy [95 % CI: sites] | balanced acc. | chance: uniform | prior-matched | majority |');
  say('|---|---|---:|---:|---:|---|---:|---:|---:|---:|');
  res.recordingLevel = {};
  for (const t of tasks) {
    const T = recItems.filter(t.sel);
    if (!T.length) continue;
    res.recordingLevel[t.key] = {};
    for (const [v, vl] of variants) {
      const key = v === 'loc' ? 'idLoc' : 'idNone';
      const rows = T.map(it => ({ it, truth: t.truth(it), pred: t.pred(it, key) }));
      const s = catalogueScore(rows, B);
      res.recordingLevel[t.key][v] = { n: s.n, k: s.k, acc: s.acc, bacc: s.bacc, accCiSite: s.accCiSite, chance: s.chance, sites: s.sites };
      say(`| ${t.label} | ${vl} | ${s.n} | ${s.sites} | ${s.k} | ${pct(s.acc)} [${ci(s.accCiSite)}] | ${pct(s.bacc)} | ${pct(s.chance.uniform)} | ${pct(s.chance.prior)} | ${pct(s.chance.majorityAcc)} |`);
    }
  }
  // Confusion matrices (catalogue, first variant).
  const v0 = variants[0][0];
  for (const t of tasks) if (res.tasks[t.key] && res.tasks[t.key][v0]) say('\n' + confusionMd(res.tasks[t.key][v0].confusion, `Confusion, ${t.label} (${variants[0][1]}), clips:`));
  // Display rule and reportability.
  const rep = withF0.filter(it => it.idNone.reportable), named = withF0.filter(it => it.idNone.named);
  res.reportable = rep.length / withF0.length; res.named = named.length / withF0.length;
  const g = withF0.filter(it => it.genus), gRep = g.filter(it => it.idNone.reportable);
  res.genusAccReportable = gRep.length ? gRep.filter(it => it.idNone.genus === it.genus).length / gRep.length : NaN;
  say(`\nReportable by the app (f0 in ${idf.cfg.F_LO}–${idf.cfg.F_HI} Hz and zMin ≤ 3.5): ${pct(res.reportable)} % of clips; genus accuracy among them (no location) ${pct(res.genusAccReportable)} %. A species would be NAMED (the claims rule, MosquitoClassifier.claimLevel: ${claimRule(idf.cfg.SPECIES_P)}) for ${pct(res.named)} % of clips.`);
  // Per-site table.
  say('\n| site | clips | recordings | genus acc. (location) | genus acc. (none) | genera present | catalogue-species acc. (none) | f0 median [IQR] Hz |');
  say('|---|---:|---:|---:|---:|---|---:|---|');
  res.perSite = [];
  for (const site of res.sites) {
    const T = withF0.filter(it => it.site === site), G = T.filter(it => it.genus), Sp = T.filter(it => D.catalogueFor(it.label));
    const r = { site, clips: T.length, recordings: new Set(T.map(recKey)).size,
      genusLoc: G.length ? G.filter(it => it.idLoc.genus === it.genus).length / G.length : NaN,
      genusNone: G.length ? G.filter(it => it.idNone.genus === it.genus).length / G.length : NaN,
      genera: [...new Set(G.map(it => it.genus))], species: Sp.length ? Sp.filter(it => D.catalogueFor(it.label).includes(it.idNone.sp)).length / Sp.length : NaN,
      f0: E.robustLogStats(T.map(it => it.f0)) };
    res.perSite.push(r);
    say(`| ${site} | ${r.clips} | ${r.recordings} | ${pct(r.genusLoc)} | ${pct(r.genusNone)} | ${r.genera.join(', ')} | ${pct(r.species)} | ${r.f0.median.toFixed(0)} [${r.f0.q25.toFixed(0)}–${r.f0.q75.toFixed(0)}] |`);
  }
  // Fitted comparator, leave-one-group-out.
  say('\n### Fitted f0-only comparator (one log-normal per class, equal priors), leave-one-group-out\n');
  say('| task | held-out group | groups | n | K | accuracy | balanced acc. | n with class seen in training | balanced acc. (seen) | chance: uniform | prior-matched (train folds) | majority (train folds) |');
  say('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
  res.fitted = {};
  const ftasks = [
    { key: 'genus', label: 'genus', sel: it => !!it.genus, lab: it => it.genus },
    { key: 'species', label: 'species (dataset label)', sel: it => !!it.label && !/ sp\.$/.test(it.label), lab: it => D.albert9(it.label) || it.label },
    { key: 'sex', label: 'sex', sel: it => !!it.sex, lab: it => it.sex },
  ];
  for (const t of ftasks) {
    const T = withF0.filter(t.sel);
    if (new Set(T.map(t.lab)).size < 2) continue;
    res.fitted[t.key] = {};
    for (const [gk, gl, fn] of [['recording', 'recording', recKey], ['site', 'site', siteKey], ['device', 'device', (it) => it.device]]) {
      if (new Set(T.map(fn)).size < 2) continue;
      const s = fittedScore(T, t.lab, fn);
      res.fitted[t.key][gk] = s;
      say(`| ${t.label} | ${gl} | ${s.groups} | ${s.n} | ${s.k} | ${pct(s.acc)} | **${pct(s.bacc)}** | ${s.nSeen}${s.nSeen ? '' : ' (no test class occurs in another group)'} | ${pct(s.baccSeen)} | ${pct(s.chance.uniform)} | ${pct(s.chance.prior)} | ${pct(s.chance.majority)} |`);
    }
  }
  return res;
}

// ── distributions (derived statistics only) ──────────────────────────────
const LICENCES = {
  humbugdb: 'HumBugDB (Kiskin et al. 2021), Zenodo 4904800: CC BY 4.0 (data); metadata MIT (GitHub HumBug-Mosquito/HumBugDB)',
  'humbugdb-github': 'HumBugDB recordings as copied in HumBug-Mosquito/MozzBNN (MIT repository; HumBugDB data CC BY 4.0); labels/metadata HumBugDB',
  'humbug-platform': 'HumBug-Mosquito/classification-platform: no licence stated; evaluation only, audio not redistributed',
  'humbug-culex': 'HumBug-Mosquito/MFCC_features: no licence stated; evaluation only, audio not redistributed',
  biodcase: 'BioDCASE 2026 Task 5 development set (Hou et al. 2026, CD-MSC baseline), Zenodo 19095788 (doi:10.5281/zenodo.19095788): CC BY 4.0',
  abuzz: 'Abuzz (Mukundarajan et al. 2017, eLife 6:e27854), Zenodo 4964774 (data from Dryad doi:10.5061/dryad.98d7s): CC0 1.0',
};
function distributions(items, idf, generatedBy) {
  const ok = items.filter(it => it.f0);
  const species = (it) => D.albert9(it.label) || String(it.label);
  const group = (keyFn, keep = () => true) => {
    const m = new Map();
    for (const it of ok) { if (!keep(it)) continue; const k = keyFn(it); if (!m.has(k)) m.set(k, []); m.get(k).push(it); }
    return [...m.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([k, v]) => {
      const byRec = new Map();
      for (const it of v) { const r = recKey(it); if (!byRec.has(r)) byRec.set(r, []); byRec.get(r).push(it.f0); }
      const recMed = [...byRec.values()].map(f => E.quantile(f, 0.5));
      const a = v[0], cat = D.catalogueFor(a.label);
      return {
        species: k.split('||')[0], labels: [...new Set(v.map(it => it.label))], genus: a.genus, sex: a.sex || 'unknown', site: k.split('||')[2] || undefined, dataset: k.split('||')[3] || undefined,
        datasets: [...new Set(v.map(it => it.dataset))], sensor: [...new Set(v.map(it => it.sensor))],
        sites: [...new Set(v.map(it => it.site))], recordings: byRec.size,
        clips: E.robustLogStats(v.map(it => it.f0)),
        recordingMedians: byRec.size >= 2 ? E.robustLogStats(recMed) : null,
        catalogue: cat ? cat.map(id => { const sp = idf.eng.SPECIES_DB.find(s => s.id === id); return { id, femaleHzAtTref: sp.freq, cv: sp.freqSigma / sp.freq }; }) : null,
      };
    });
  };
  const round = (o) => JSON.parse(JSON.stringify(o, (k, v) => (typeof v === 'number' ? +v.toPrecision(5) : v)));
  return round({
    description: 'Empirical wingbeat f0 per species × sex (× site) from labelled real recordings, measured on confidently tonal frames only (tools/real/benchmark-f0.js). Derived statistics only — no audio. Temperature unknown for every source. clips: one f0 per labelled clip (median over its confident frames); recordingMedians: one value per recording (≈ between-individual spread in single-insect cup recordings, between-session spread in cultures). lnRobustSD = 1.4826 × MAD of ln f0; lnIqrSD = IQR(ln f0)/1.349.',
    generatedBy,
    method: { tonal: F.TONAL, refineEstimator: T.F0, cacheVersion: VERSION, abuzzWindowS: +(process.env.ABUZZ_WINDOW_S || 5) },
    licences: Object.fromEntries([...new Set(ok.map(it => it.dataset))].map(d => [d, LICENCES[d] || 'see tools/real/SOURCES.md'])),
    catalogueModel: { ...idf.eng.WINGBEAT_MODEL, MALE_RATIO: idf.model.MALE_RATIO, MALE_RATIO_SD: idf.model.MALE_RATIO_SD },
    // Pooled over HumBug and Abuzz recordings; BioDCASE (which may contain the
    // same recordings) only in the per-site/domain entries.
    // Keyed by the canonical species name (dataset spellings such as "ae
    // aegypti" and "Aedes aegypti" merged; the raw labels are listed).
    bySpeciesSex: group(it => `${species(it)}||${it.sex || 'unknown'}`, it => it.dataset !== 'biodcase'),
    bySpeciesSexSite: group(it => `${species(it)}||${it.sex || 'unknown'}||${it.site}||${it.dataset}`),
  });
}

// What HumBugDB holds for Albert's nine species, from its metadata alone
// (GitHub; no audio needed): the grouped test its Zenodo audio would allow.
function humbugdbPlan(say) {
  const meta = D.humbugMeta();
  if (!meta) return null;
  const rows = meta.filter(m => m.sound_type === 'mosquito' && D.albert9(m.species));
  const by = new Map();
  for (const m of rows) {
    const k = D.albert9(m.species);
    if (!by.has(k)) by.set(k, { clips: 0, seconds: 0, recs: new Set(), sites: new Set(), devices: new Set(), female: 0, male: 0 });
    const v = by.get(k);
    v.clips++; v.seconds += +m.length; v.recs.add(m.place + '|' + m.name); v.sites.add(`${m.place} (${m.location_type})`); v.devices.add(m.device_type || m.mic_type);
    if (D.normSex(m.gender) === 'female') v.female++; else if (D.normSex(m.gender) === 'male') v.male++;
  }
  say('\n## HumBugDB metadata: what its audio would give for the nine species (no audio used)\n');
  say('| species | clips | minutes | recordings | ♀ / ♂ labelled clips | sites (location type) | devices |');
  say('|---|---:|---:|---:|---|---|---|');
  const out = {};
  for (const [k, v] of [...by.entries()].sort((a, b) => b[1].clips - a[1].clips)) {
    out[k] = { clips: v.clips, minutes: v.seconds / 60, recordings: v.recs.size, sites: [...v.sites], devices: [...v.devices], female: v.female, male: v.male };
    say(`| ${k} | ${v.clips} | ${(v.seconds / 60).toFixed(1)} | ${v.recs.size} | ${v.female} / ${v.male} | ${[...v.sites].join('; ')} | ${[...v.devices].join('; ')} |`);
  }
  const allSites = new Set(rows.map(m => m.place)), multi = [...by.values()].filter(v => new Set([...v.sites].map(s => s.split(' (')[0])).size > 1).length;
  say(`\n${rows.length} clips of ${by.size} of the nine species at ${allSites.size} sites; ${multi} species occur at more than one site, so a leave-one-site-out species test can only score those.`);
  return out;
}

// ── main ─────────────────────────────────────────────────────────────────
// Clips from recordings that tools/real/splits.js knows (the MozzBNN CDC
// culture files) must be grouped as it groups them: one splits.js site never
// becomes two benchmark sites (that would let a leave-one-site-out fold leak
// the room, phone and day), and every recording id is one splits.js knows.
function checkSplits(items) {
  const site = new Map();
  for (const it of items) {
    if (!it.splitsSite) continue;
    if (Splits.recording(it.recording).site !== it.splitsSite) throw new Error(`${it.id}: recording ${it.recording} is not at splits.js site ${it.splitsSite}`);
    if (site.has(it.splitsSite) && site.get(it.splitsSite) !== it.site) throw new Error(`splits.js site ${it.splitsSite} split across benchmark sites ${site.get(it.splitsSite)} and ${it.site}`);
    site.set(it.splitsSite, it.site);
  }
}

// The benchmark's items with their f0: the datasets named, grouped as
// splits.js groups them, optionally capped per dataset × label × sex × site
// (seeded, for very large sets such as BioDCASE: 265,652 clips in one domain;
// cap 0 = every clip; `capped` limits the cap to the named datasets), and
// measured once (the f0 cache, --cache). Also used by tools/real/catalogue-fit.js,
// so both tools score exactly the same clips.
async function prepareItems({ names = DEFAULT_SETS, cap = 0, capped = null, jobs = 2 } = {}) {
  const loaded = D.loadItems(names), notes = loaded.notes;
  checkSplits(loaded.items);
  const capSet = new Set(capped || names);
  let items = loaded.items;
  if (cap > 0) {
    const R = require('../lib/dsp').rng(20261206), by = new Map();
    for (const it of items) { const k = capSet.has(it.dataset) ? `${it.dataset}|${it.label}|${it.sex}|${it.site}` : `all:${it.id}`; if (!by.has(k)) by.set(k, []); by.get(k).push(it); }
    const keep = new Set();
    for (const v of by.values()) {
      const a = v.slice();
      for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(R.u() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
      a.slice(0, cap).forEach(it => keep.add(it));
    }
    const before = items.length;
    items = items.filter(it => keep.has(it));
    notes.push(`--max-per-stratum ${cap} (${[...capSet].join(', ')}): ${items.length} of ${before} clips kept (seeded random subset per dataset × species × sex × site)`);
  }
  await measureAll(items, names, jobs);
  return { items, notes };
}

async function main() {
  if (args[0] === '--worker') return worker(args[1], opt('--datasets', DEFAULT_SETS.join(',')).split(','));
  const names = opt('--datasets', DEFAULT_SETS.join(',')).split(',');
  const jobs = Math.max(1, Math.min(2, +opt('--jobs', 2)));
  const B = +opt('--boot', 2000);
  const { items, notes } = await prepareItems({ names, jobs, cap: +opt('--max-per-stratum', 0),
    capped: opt('--cap-datasets', names.join(',')).split(',') });
  const say = (...a) => console.log(a.join(' '));
  say('# Identifier benchmark — tools/real/benchmark.js\n');
  say(`f0 method version ${VERSION}; tonal-frame thresholds: ${JSON.stringify(F.TONAL)}\n`);
  for (const n of notes) say(`- ${n}`);
  const idf = identifier();
  const has = (d) => items.some(it => it.dataset === d);
  // BioDCASE is built from recordings that may also be in HumBugDB/Abuzz and its
  // source recordings are not identified, so it is never pooled with them: the
  // pooled sets exclude it and it is scored on its own (grouped by domain).
  const pooled = (it) => it.sensor !== 'optical' && it.dataset !== 'biodcase';
  const sets = [
    { key: 'acoustic', label: 'All acoustic labelled clips (microphone/phone; BioDCASE separately)', filter: pooled },
    { key: 'albert9', label: "Albert's challenge: the nine BioDCASE vector species (Aedes, Anopheles, Culex), HumBug + Abuzz recordings", filter: it => pooled(it) && !!D.albert9(it.label) },
  ];
  if (has('abuzz')) sets.push({ key: 'abuzz', label: 'Abuzz (Mukundarajan et al. 2017): every species, lab colonies, phones', filter: it => it.dataset === 'abuzz' });
  if (has('biodcase')) sets.push({ key: 'biodcase', label: 'BioDCASE 2026 Task 5 development set (9 species, 5 domains)', filter: it => it.dataset === 'biodcase' });
  const summary = { version: VERSION, notes, sets: {} };
  summary.humbugdbPlan = humbugdbPlan(say);
  for (const s of sets) summary.sets[s.key] = evaluateSet(s, items, idf, B, say);
  // Albert's challenge, in one place: accuracy minus the best chance baseline.
  say('\n## Albert\'s challenge — margin over chance\n');
  say('| set | task | model | metric | value | best chance baseline | margin (points) | 95 % CI of value (group bootstrap) |');
  say('|---|---|---|---|---:|---:|---:|---|');
  for (const key of ['albert9', 'biodcase']) {
    const r = summary.sets[key];
    if (!r || !r.tasks) continue;
    for (const t of ['genus', 'species', 'sex']) {
      for (const v of ['loc', 'none']) {
        const s = r.tasks[t] && r.tasks[t][v];
        if (!s) continue;
        const best = Math.max(s.chance.uniform, s.chance.prior, s.chance.majorityAcc);
        say(`| ${key} | ${t} | catalogue (${v === 'loc' ? 'site location' : 'no location'}) | accuracy | ${pct(s.acc)} | ${pct(best)} | ${(100 * (s.acc - best)).toFixed(1)} | recordings ${ci(s.accCiRecording)}; sites ${ci(s.accCiSite)} |`);
        say(`| ${key} | ${t} | catalogue (${v === 'loc' ? 'site location' : 'no location'}) | balanced acc. | ${pct(s.bacc)} | ${pct(s.chance.uniform)} | ${(100 * (s.bacc - s.chance.uniform)).toFixed(1)} | recordings ${ci(s.baccCiRecording)} |`);
      }
      for (const gk of ['recording', 'site', 'device']) {
        const s = r.fitted && r.fitted[t] && r.fitted[t][gk];
        if (!s) continue;
        say(`| ${key} | ${t} | fitted f0, leave-one-${gk}-out | balanced acc. | ${pct(s.bacc)} | ${pct(s.chance.uniform)} | ${(100 * (s.bacc - s.chance.uniform)).toFixed(1)} | — |`);
      }
    }
  }
  const dj = opt('--distributions', null), sj = opt('--json', null);
  // The command as run, without the (machine-local) cache directory.
  const cmd = 'node tools/real/benchmark.js ' + args.filter((a, i) => a !== '--cache' && args[i - 1] !== '--cache').join(' ');
  summary.command = cmd;
  if (dj) { fs.mkdirSync(path.dirname(dj), { recursive: true }); fs.writeFileSync(dj, JSON.stringify(distributions(items, idf, cmd), null, 1) + '\n'); }
  if (sj) {
    fs.mkdirSync(path.dirname(sj), { recursive: true });
    const round = (k, v) => (typeof v === 'number' ? +v.toPrecision(5) : v);
    fs.writeFileSync(sj, JSON.stringify(summary, round, 1) + '\n');
  }
}

if (require.main === module) main().catch(e => { console.error(e); process.exit(1); });
module.exports = { measure, buckets, evaluateSet, distributions, catalogueScore, fittedScore, prepareItems, claimRule, DEFAULT_SETS, VERSION };
