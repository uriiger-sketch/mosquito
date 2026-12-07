'use strict';
/*
 * How the real recordings are grouped for every dev/test decision in
 * tools/real — the single source of truth. tune.js, collect.js,
 * accumulate-sim.js and train.js take their groups from here, and
 * tests/real-splits.test.js checks that no recording and no site is ever on
 * both sides of a split.
 *
 * Why not split in time. Until this file existed every MozzBNN recording was
 * cut in half (first half dev, second half test). That puts the same insects,
 * the same room and the same phone on both sides, so the "held-out" numbers
 * measured how well a tuned detector re-recognises a room it was tuned in, not
 * how it does in a new deployment (S. Roberts, HumBug/Oxford: splitting by
 * recording or by site gives worse but truer results).
 *
 * Units
 *   recording  audio made in one session on one device. Never split. A MozzBNN
 *              file is one recording unless it is a documented concatenation
 *              of sessions on different devices (Ifakara).
 *   site       recordings that may share a room, a phone, a day or insects.
 *              Every scheme below is grouped by SITE, so none of those is on
 *              both sides.
 *
 * What is known about each source (MozzBNN 8a808ea speech_labels; HumBugDB
 * 5065675 metadata, data/metadata/neurips_2021_zenodo_0_0_1.csv):
 *   CDC      The three culture files were recorded on one day (08-09-16) with
 *            one Alcatel 4009X phone in the CDC insect-culture facility,
 *            Atlanta; two of them carry the same 284.5 Hz room/recorder line.
 *            ONE site of three recordings: treating each species as a site
 *            would leak room, phone and day.
 *   Ifakara  A concatenation of 72 announced clips, named in its speech_labels
 *            file. Session 1: 41 clips, Tascam recorder, cups 1–40. Session 2
 *            from 431.6 s: 30 Alcatel-phone clips and 1 Tascam clip, cups
 *            11–40 (the 3.7–4 kHz noise floor steps from ≈ −142 to ≈ −118 dB
 *            there). Cup numbers recur across sessions, so they may share
 *            insects: ONE site, two recordings.
 *   DRC      71 announced clips of ≈ 9 s; no session or device metadata, so
 *            the clips cannot be shown to be independent: one site, one
 *            recording.
 *   bus stop, construction site, indoor speech
 *            one file each, no metadata: one site each.
 *
 * Schemes
 *   loso      Leave one site out: six folds, every site held out once. The
 *             primary estimate; per-fold values are the honest uncertainty.
 *   dev-test  One fixed whole-site split, fixed before any grouped result was
 *             computed. The test side needs one mosquito site and one 30-min
 *             background. Mosquito: DRC, the only mosquito site with no known
 *             device in common with the rest (CDC and Ifakara session 2 are
 *             both Alcatel phones). Background: of the two 30-min ones, the
 *             construction site (the first by name; no property of the audio
 *             was looked at). DEV = CDC, Ifakara, bus stop, indoor speech.
 *
 * Limits (state them whenever a number from these schemes is quoted)
 *   • Six sites, three with mosquitoes: a held-out mosquito metric is the
 *     value of ONE site per fold. The spread across folds is the honest
 *     uncertainty and it is wide; resampling windows or tracks inside a site
 *     understates it.
 *   • dev-test rests on one mosquito site and one background site.
 *   • No leave-one-device-out: the DRC and background devices are unknown,
 *     and CDC and Ifakara session 2 both used Alcatel phones (the Ifakara
 *     model is not recorded), so a phone model may still straddle a LOSO fold.
 *   • The SHIPPED engine has seen every site here. Its plausibility weights
 *     were fitted on the first half of every MozzBNN recording (refitting per
 *     fold removes that leak). The burst operating point of level 3 was
 *     chosen on all six sites by tools/real/burst-choose.js, whose nested
 *     leave-one-site-out figures are held out; those of levels 1, 2 and 4
 *     were chosen in an earlier round on the first half of every recording,
 *     so no MozzBNN figure for those levels is fully held out
 *     (docs/REAL_DATA.md).
 *   • ESC-50 and the HumBug Culex labelled set are separate sources, never
 *     used for any choice; they need no grouping here.
 */

const SR = 44100, N = 8192, HOP = 4096;    // the app's framing (tests/helpers.js)

const ATLANTA = [33.75, -84.39], IFAKARA = [-8.13, 36.68], KINSHASA = [-4.32, 15.31];

// Published MozzBNN files (Code/lib/VAD-Humbug/input) and their cache names.
const FILES = [
  { name: 'cdc-ae-aegypti', file: 'CDC_Ae-aegypti.wav', kind: 'mosquito', genus: 'Aedes', sp: 'aedes_aegypti', loc: ATLANTA },
  { name: 'cdc-ae-albopictus', file: 'CDC_Ae-albopictus.wav', kind: 'mosquito', genus: 'Aedes', sp: 'aedes_albopictus', loc: ATLANTA },
  { name: 'cdc-cx-quinquefasciatus', file: 'CDC_Cx-quinquefasciatus.wav', kind: 'mosquito', genus: 'Culex', sp: 'culex', loc: ATLANTA },
  { name: 'ifakara-field', file: 'IHI_tascam_1-2_concatenated.wav', kind: 'field', loc: IFAKARA },
  { name: 'drc-field', file: 'Humbug_DRC_cleaned_concatenated.wav', kind: 'field', loc: KINSHASA },
  { name: 'bus-stop', file: 'bus_stop.wav', kind: 'background' },
  { name: 'construction-site', file: 'construction_site.wav', kind: 'background' },
  { name: 'speech-background', file: 'background_with_speech.wav', kind: 'background' },
];

const SITES = {
  cdc: { kind: 'mosquito', place: 'CDC insect cultures, Atlanta, USA', device: 'Alcatel 4009X phone', date: '2016-09-08' },
  ifakara: { kind: 'field', place: 'Ifakara Health Institute, Tanzania (cups)', device: 'Tascam recorder; Alcatel phone' },
  drc: { kind: 'field', place: 'DR Congo', device: null },
  'bus-stop': { kind: 'background', place: 'bus stop', device: null },
  'construction-site': { kind: 'background', place: 'construction site', device: null },
  'speech-background': { kind: 'background', place: 'indoor speech', device: null },
};

// span: [start, end) seconds inside the file (end null = to the end).
const IFAKARA_S2 = 431.6;
const RECORDINGS = [
  { id: 'cdc-ae-aegypti', file: 'cdc-ae-aegypti', site: 'cdc', device: 'Alcatel 4009X' },
  { id: 'cdc-ae-albopictus', file: 'cdc-ae-albopictus', site: 'cdc', device: 'Alcatel 4009X' },
  { id: 'cdc-cx-quinquefasciatus', file: 'cdc-cx-quinquefasciatus', site: 'cdc', device: 'Alcatel 4009X' },
  { id: 'ifakara-s1', file: 'ifakara-field', site: 'ifakara', span: [0, IFAKARA_S2], device: 'Tascam' },
  { id: 'ifakara-s2', file: 'ifakara-field', site: 'ifakara', span: [IFAKARA_S2, null], device: 'Alcatel (1 of 31 clips Tascam)' },
  { id: 'drc', file: 'drc-field', site: 'drc', device: null },
  { id: 'bus-stop', file: 'bus-stop', site: 'bus-stop', device: null },
  { id: 'construction-site', file: 'construction-site', site: 'construction-site', device: null },
  { id: 'speech-background', file: 'speech-background', site: 'speech-background', device: null },
].map(r => {
  const f = FILES.find(q => q.name === r.file);
  return { ...f, ...r, kind: f.kind, span: r.span || [0, null] };
});

const SCHEMES = {
  loso: Object.keys(SITES).map(s => ({ name: s, test: [s] })),
  'dev-test': [{ name: 'test', test: ['drc', 'construction-site'] }],
};

const recording = (id) => {
  const r = RECORDINGS.find(q => q.id === id);
  if (!r) throw new Error(`unknown recording ${id}`);
  return r;
};

// A fold with both sides spelled out; throws if anything straddles.
function expand(scheme, f) {
  const testSites = [...f.test], devSites = Object.keys(SITES).filter(s => !testSites.includes(s));
  const out = { scheme, name: f.name, devSites, testSites,
                dev: RECORDINGS.filter(r => devSites.includes(r.site)).map(r => r.id),
                test: RECORDINGS.filter(r => testSites.includes(r.site)).map(r => r.id) };
  assertDisjoint(out);
  return out;
}

function folds(scheme) {
  if (!SCHEMES[scheme]) throw new Error(`unknown split scheme "${scheme}" (${Object.keys(SCHEMES).join(', ')})`);
  return SCHEMES[scheme].map(f => expand(scheme, f));
}

function fold(scheme, name) {
  const all = folds(scheme), f = name == null && all.length === 1 ? all[0] : all.find(q => q.name === name);
  if (!f) throw new Error(`scheme ${scheme} has no fold "${name}" (${all.map(q => q.name).join(', ')})`);
  return f;
}

function assertDisjoint(f) {
  const bad = f.dev.filter(r => f.test.includes(r));
  const siteOf = (ids) => new Set(ids.map(id => recording(id).site));
  const ds = siteOf(f.dev), ts = siteOf(f.test);
  const badSite = [...ds].filter(s => ts.has(s));
  if (bad.length || badSite.length) throw new Error(`split ${f.scheme}/${f.name} leaks: recordings [${bad}] sites [${badSite}]`);
}

// Recordings on one side of a fold. side: 'dev' | 'test' | 'all'.
function recordingsFor(f, side) {
  if (side === 'all') return RECORDINGS.slice();
  if (side !== 'dev' && side !== 'test') throw new Error(`side must be dev, test or all (got ${side})`);
  return f[side].map(recording);
}

// Frames [from, to) of a recording inside its cached file: only frames whose
// whole 8192-sample window lies inside the span, so no frame mixes two
// recordings. Frame i covers samples [i·HOP, i·HOP + N).
function frameRange(r, nFrames) {
  const [a, b] = r.span;
  const from = Math.ceil(a * SR / HOP);
  const to = b == null ? nFrames : Math.min(nFrames, Math.floor((b * SR - N) / HOP) + 1);
  return [from, Math.max(from, to)];
}

// CV grouping key of a training row (collect.js rows carry rec and site;
// synthetic rows carry src "synth:<class>").
function groupKey(row, by) {
  if (by === 'track') return row.key;
  if (row.kind === 'synthetic') return row.src;
  if (by === 'recording') return row.rec;
  if (by === 'site') return row.site;
  throw new Error(`group by track, recording or site (got ${by})`);
}

// Leave-one-group-out CV folds over rows. Real groups (recordings or sites)
// are each held out once; synthetic adversary classes, which have no site, are
// dealt round-robin (sorted, so deterministic) over the same folds, so one
// synthetic scene never straddles a fold either. by = 'track' reproduces the
// old leaky scheme for comparison only: K = 5 folds by track hash.
function cvFolds(rows, by) {
  if (by === 'track') {
    const h = (s) => { let x = 2166136261; for (let i = 0; i < s.length; i++) { x ^= s.charCodeAt(i); x = Math.imul(x, 16777619); } return x >>> 0; };
    return { K: 5, of: (r) => h(r.key) % 5, names: ['0', '1', '2', '3', '4'] };
  }
  const real = [...new Set(rows.filter(r => r.kind !== 'synthetic').map(r => groupKey(r, by)))].sort();
  const syn = [...new Set(rows.filter(r => r.kind === 'synthetic').map(r => r.src))].sort();
  const idx = new Map(real.map((g, i) => [g, i]));
  syn.forEach((g, i) => idx.set(g, i % real.length));
  return { K: real.length, of: (r) => idx.get(groupKey(r, by)), names: real };
}

module.exports = { SR, N, HOP, FILES, SITES, RECORDINGS, SCHEMES, folds, fold, recording, recordingsFor,
                   frameRange, groupKey, cvFolds, assertDisjoint };
