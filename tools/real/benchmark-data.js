'use strict';
/*
 * Labelled real recordings for the identifier benchmark (tools/real/benchmark.js):
 * one adapter per source, each yielding ITEMS — one labelled mosquito clip or
 * segment each — with the grouping keys the evaluation needs:
 *
 *   { id, dataset, recording, site, country, device, sensor, sr?,
 *     label (dataset species label, lower case), genus, sex ('female'|'male'|null),
 *     lat, lng (site, for the location prior; null if unknown),
 *     load() → { x: Float32Array, sr, lineMask? } }
 *
 * Audio is read from local copies only (tools/real/fetch.sh, fetch-zenodo.sh);
 * nothing is copied into the repository. Missing sources are skipped with a
 * note, so the benchmark runs on whatever subset is present.
 */
const fs = require('fs');
const path = require('path');
const R = require('./realdata');
const F = require('./benchmark-f0');
const S = require('./splits');

const DATA = process.env.MN_REAL_DATA || '/home/user/mosquito-real-data';
const HUMBUGDB_META = process.env.HUMBUGDB_META ||
  path.join(DATA, 'humbugdb/meta/data/metadata/neurips_2021_zenodo_0_0_1.csv');

// Site coordinates for the location prior (getNativeSpecies works on coarse
// boxes, so a point inside the right country/region is all that matters).
const SITES = {
  'Ifakara': { lat: -8.13, lng: 36.68 },
  'field site near Pu Teuy Village': { lat: 14.33, lng: 98.97 },   // Sai Yok, Kanchanaburi
  'USAMRU-K': { lat: -1.29, lng: 36.82 },                          // metadata province: Nairobi
  'Oxford Zoology': { lat: 51.76, lng: -1.25 },
  'LSTMH Culture cages, London': { lat: 51.52, lng: -0.13 },
  'CDC insect cultures, Atlanta': { lat: 33.75, lng: -84.39 },
  'UC Davis': { lat: 38.54, lng: -121.75 },                        // Abuzz lab colonies
  'Auburn University': { lat: 32.60, lng: -85.49 },
  'San Mateo County MVCD': { lat: 37.55, lng: -122.31 },
};

// ── taxonomy ─────────────────────────────────────────────────────────────
const GENUS_PREFIX = { an: 'Anopheles', ae: 'Aedes', culex: 'Culex', cx: 'Culex', ma: 'Mansonia', toxorhynchites: 'Toxorhynchites',
  coquillettidia: 'Coquillettidia', culiseta: 'Culiseta', cs: 'Culiseta', anopheles: 'Anopheles', aedes: 'Aedes', mansonia: 'Mansonia' };
function genusOf(label) {
  const t = String(label || '').trim().toLowerCase().split(/[\s_.]+/)[0];
  return GENUS_PREFIX[t] || null;
}
// Dataset species label → the catalogue entries (js/species.js ids) that count
// as a correct species call. The catalogue's 'anopheles' entry is a stand-in
// for the An. gambiae complex (getLocalTaxon: "An. gambiae s.l."), so complex
// members count as it; 'culex_pipiens' is the Cx. pipiens complex, which in the
// tropics is mostly Cx. quinquefasciatus ('culex'), so both count for
// "culex pipiens complex". Species with no catalogue entry are scored at genus
// level only.
const CATALOGUE = {
  'ae aegypti': ['aedes_aegypti'], 'aedes aegypti': ['aedes_aegypti'],
  'ae albopictus': ['aedes_albopictus'], 'aedes albopictus': ['aedes_albopictus'],
  'ae vexans': ['aedes_vexans'], 'ae japonicus': ['aedes_japonicus'], 'ae caspius': ['ochlerotatus_caspius'],
  'culex quinquefasciatus': ['culex'], 'culex pipiens complex': ['culex_pipiens', 'culex'], 'culex pipiens': ['culex_pipiens'],
  'an gambiae ss': ['anopheles'], 'an gambiae sl': ['anopheles'], 'an gambiae': ['anopheles'], 'an coluzzii': ['anopheles'],
  'an arabiensis': ['anopheles'], 'an quadriannulatus': ['anopheles'], 'an merus': ['anopheles'],
  'an stephensi': ['anopheles_stephensi'], 'ma uniformis': ['mansonia_uniformis'],
  'toxorhynchites brevipalpis': ['toxorhynchites'], 'culiseta annulata': ['culiseta_annulata'],
  'anopheles gambiae': ['anopheles'], 'anopheles arabiensis': ['anopheles'], 'anopheles stephensi': ['anopheles_stephensi'],
  'anopheles merus': ['anopheles'], 'anopheles quadriannulatus': ['anopheles'],
};
const catalogueFor = (label) => CATALOGUE[String(label || '').toLowerCase()] || null;

// Albert's challenge ("9 main vector species of three genera") uses the nine
// BioDCASE 2026 Task 5 species. Dataset labels → that canonical name (null if
// not one of the nine). HumBugDB's An. gambiae s.s./s.l. and An. coluzzii count
// as An. gambiae (s.l.), its "culex pipiens complex" as Culex pipiens.
const ALBERT9 = {
  'ae aegypti': 'Aedes aegypti', 'aedes aegypti': 'Aedes aegypti',
  'ae albopictus': 'Aedes albopictus', 'aedes albopictus': 'Aedes albopictus',
  'culex quinquefasciatus': 'Culex quinquefasciatus',
  'culex pipiens complex': 'Culex pipiens', 'culex pipiens': 'Culex pipiens',
  'an gambiae ss': 'Anopheles gambiae', 'an gambiae sl': 'Anopheles gambiae', 'an gambiae': 'Anopheles gambiae',
  'an coluzzii': 'Anopheles gambiae', 'anopheles gambiae': 'Anopheles gambiae',
  'an arabiensis': 'Anopheles arabiensis', 'anopheles arabiensis': 'Anopheles arabiensis',
  'an dirus': 'Anopheles dirus', 'anopheles dirus': 'Anopheles dirus',
  'an minimus': 'Anopheles minimus', 'anopheles minimus': 'Anopheles minimus',
  'an stephensi': 'Anopheles stephensi', 'anopheles stephensi': 'Anopheles stephensi',
};
const albert9 = (label) => ALBERT9[String(label || '').toLowerCase()] || null;
const normSex = (s) => { const v = String(s || '').trim().toLowerCase(); return v === 'female' || v === 'f' ? 'female' : v === 'male' || v === 'm' ? 'male' : null; };

// ── CSV ──────────────────────────────────────────────────────────────────
function parseCsv(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; continue; }
    if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cur); rows.push(row); row = []; cur = ''; }
    else cur += c;
  }
  if (cur.length || row.length) { row.push(cur); rows.push(row); }
  const head = rows.shift();
  return rows.filter(r => r.length === head.length).map(r => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
function humbugMeta() {
  if (!fs.existsSync(HUMBUGDB_META)) return null;
  return parseCsv(fs.readFileSync(HUMBUGDB_META, 'utf8'));
}
function metaItem(m, extra) {
  const site = m.place || 'unknown';
  return Object.assign({
    id: `humbugdb:${m.id}`, humbugId: m.id, recording: `${site}|${m.name}`, site, country: m.country || null,
    device: m.device_type || m.mic_type || 'unknown', sensor: m.mic_type === 'phone' ? 'phone' : 'microphone',
    locationType: m.location_type || null, label: (m.species || '').toLowerCase(), genus: genusOf(m.species),
    sex: normSex(m.gender), lat: SITES[site] ? SITES[site].lat : null, lng: SITES[site] ? SITES[site].lng : null,
    durationS: +m.length, sr: +m.sample_rate,
  }, extra);
}

// Long recordings shared by several segments: read once, with stationary lines.
const _rec = new Map();
function recording(file) {
  if (!_rec.has(file)) {
    _rec.clear();                                   // keep one long recording in memory at a time
    const { x, sr } = readAnyWav(file);
    _rec.set(file, { x, sr, lineMask: F.stationaryLines(x, sr) });
  }
  return _rec.get(file);
}
const segmentLoader = (file, a, b) => () => {
  const r = recording(file);
  return { x: r.x.subarray(Math.max(0, Math.round(a * r.sr)), Math.min(r.x.length, Math.round(b * r.sr))), sr: r.sr, lineMask: r.lineMask };
};

// ── adapters ─────────────────────────────────────────────────────────────
// 1. HumBugDB audio from Zenodo 4904800 (one WAV per metadata id).
function humbugdb(notes) {
  const dir = process.env.HUMBUGDB_AUDIO || path.join(DATA, 'humbugdb/audio');
  const meta = humbugMeta();
  if (!meta) { notes.push(`humbugdb: metadata missing (${HUMBUGDB_META})`); return []; }
  if (!fs.existsSync(dir)) { notes.push(`humbugdb: no audio directory ${dir} (Zenodo 4904800 not downloaded)`); return []; }
  const files = new Map();
  (function walk(d) { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (/\.wav$/i.test(e.name)) files.set(e.name.replace(/\.wav$/i, ''), p); } })(dir);
  const out = [];
  let missing = 0;
  for (const m of meta) {
    if (m.sound_type !== 'mosquito' || !m.species) continue;
    const f = files.get(m.id);
    if (!f) { missing++; continue; }
    out.push(metaItem(m, { dataset: 'humbugdb', load: () => readAnyWav(f) }));
  }
  notes.push(`humbugdb: ${out.length} species-labelled mosquito clips with audio, ${missing} without audio`);
  return out;
}

// The splits.js recording (tools/real/splits.js, the source of truth for the
// MozzBNN files) of a MozzBNN path, or null for files splits.js does not list.
function splitsRecording(rel) {
  const f = S.FILES.find(q => path.basename(rel) === q.file);
  return f ? S.RECORDINGS.find(r => r.file === f.name) || null : null;
}

// 2. MozzBNN copies of HumBugDB recordings (GitHub, fetch.sh) cut at the
//    HumBugDB segment times (SQLqueries/fine_path_species_label.csv: id,
//    recording, start, end, species, type, path); species, sex, device, site
//    from the HumBugDB metadata row with the same id.
function mozzbnnSegments(notes) {
  const root = process.env.MOZZBNN_ROOT || path.join(DATA, 'mozzbnn');
  const lab = path.join(root, 'SQLqueries/fine_path_species_label.csv');
  const meta = humbugMeta();
  if (!fs.existsSync(lab) || !meta) { notes.push('mozzbnn: labels or HumBugDB metadata missing'); return []; }
  const byId = new Map(meta.map(m => [m.id, m]));
  const local = {   // HumBugDB file name → local copy in the MozzBNN repository
    'CDC_Ae-aegypti_labelled_800.wav': 'Code/lib/VAD-Humbug/input/CDC_Ae-aegypti.wav',
    'CDC_Ae-albopictus_labelled_800.wav': 'Code/lib/VAD-Humbug/input/CDC_Ae-albopictus.wav',
    'CDC_Cx-quinquefasciatus_labelled_800.wav': 'Code/lib/VAD-Humbug/input/CDC_Cx-quinquefasciatus.wav',
    'R4_cleaned recording_17-10-17.wav': 'Code/data/R4_cleaned recording_17-10-17.wav',
  };
  const out = [];
  for (const line of fs.readFileSync(lab, 'utf8').trim().split(/\r?\n/)) {
    const p = line.split(/,\s*/);
    if (p.length < 7) continue;
    const id = p[0].trim(), a = +p[2], b = +p[3], file = path.basename(p.slice(6).join(',').replace(/'/g, '').trim());
    const m = byId.get(id);
    if (!local[file] || !m || m.sound_type !== 'mosquito' || !m.species) continue;
    const wav = path.join(root, local[file]);
    if (!fs.existsSync(wav)) continue;
    if (Math.abs((b - a) - +m.length) > 0.01) continue;           // segment must match the metadata row
    // The three CDC culture files are splits.js recordings (one site, phone
    // and day): group them under splits.js's recording ids and devices, as
    // every other real-data tool does.
    const srec = splitsRecording(local[file]);
    out.push(metaItem(m, Object.assign({ dataset: 'humbugdb-github', load: segmentLoader(wav, a, b) },
      srec ? { recording: srec.id, device: srec.device, splitsSite: srec.site } : {})));
  }
  notes.push(`humbugdb-github (MozzBNN copies of 4 HumBugDB recordings): ${out.length} segments`);
  return out;
}

// 3. HumBug classification-platform: one An. arabiensis recording (30.7 s).
function arabiensis(notes) {
  const f = path.join(process.env.HUMBUG_PLATFORM_DIR || path.join(DATA, 'classification-platform'), 'lib/storage/anoph_arabien.wav');
  if (!fs.existsSync(f)) { notes.push('classification-platform: missing'); return []; }
  // Cut into ≤ 5 s pieces (the HumBugDB median clip length) so the clip-level f0 is comparable; one recording = one group.
  const { x, sr } = R.readWav(f), dur = x.length / sr, out = [];
  for (let a = 0, i = 0; a < dur - 0.5; a += 5, i++) {
    const b = Math.min(dur, a + 5);
    out.push({ id: `platform:arabiensis:${i}`, dataset: 'humbug-platform', recording: 'anoph_arabien.wav', site: 'unknown (HumBug)',
      country: null, device: 'unknown', sensor: 'microphone', label: 'an arabiensis', genus: 'Anopheles', sex: null,
      lat: null, lng: null, durationS: b - a, sr, load: () => ({ x: x.subarray(Math.round(a * sr), Math.round(b * sr)), sr }) });
  }
  notes.push(`classification-platform: An. arabiensis, ${out.length} pieces of ≤ 5 s`);
  return out;
}

// 4. HumBug MFCC_features "mfcc_weak - Culex": 57 phone recordings with 1-s
//    crowd presence labels (the held-out set of tools/real/labelled.js).
//    Labelled seconds merged across gaps ≤ 2 s (labelled.js `episodes`) are the
//    clips. Genus Culex; the species is not stated, so genus-level only.
function humbugCulex(notes) {
  const dir = process.env.HUMBUG_CULEX_DIR || path.join(DATA, 'MFCC_features/mfcc_weak - Culex/inputs');
  if (!fs.existsSync(path.join(dir, 'label.csv'))) { notes.push('humbug-culex: missing'); return []; }
  const by = new Map();
  for (const line of fs.readFileSync(path.join(dir, 'label.csv'), 'utf8').trim().split(/\r?\n/)) {
    const [, id, a, b] = line.split(',').map(Number);
    if (!Number.isFinite(id)) continue;
    if (!by.has(id)) by.set(id, []);
    by.get(id).push([a, b]);
  }
  const out = [];
  for (const [id, segs] of [...by.entries()].sort((p, q) => p[0] - q[0])) {
    const wav = path.join(dir, 'audio', `${id}.wav`);
    if (!fs.existsSync(wav)) continue;
    const eps = [];
    for (const [a, b] of segs.sort((p, q) => p[0] - q[0])) {
      const last = eps[eps.length - 1];
      if (last && a - last[1] <= 2) last[1] = Math.max(last[1], b); else eps.push([a, b]);
    }
    eps.forEach(([a, b], i) => out.push({ id: `humbug-culex:${id}:${i}`, dataset: 'humbug-culex', recording: `${id}.wav`,
      site: 'HumBug Culex culture (MFCC_features)', country: null, device: 'phone (8 kHz)', sensor: 'phone',
      label: 'culex sp.', genus: 'Culex', sex: null, lat: null, lng: null, durationS: b - a, load: segmentLoader(wav, a, b) }));
  }
  notes.push(`humbug-culex: ${out.length} crowd-labelled episodes in ${new Set(out.map(i => i.recording)).size} recordings (genus only)`);
  return out;
}

// realdata.readWav (PCM 16/24-bit) with a fallback for the other WAV encodings
// found in the releases: IEEE float 32/64-bit and PCM 8/32-bit (channels averaged).
function readAnyWav(file) {
  try { return R.readWav(file); } catch (e) { if (!/unsupported WAV format/.test(e.message)) throw e; }
  const b = fs.readFileSync(file);
  let fmt = null;
  for (let off = 12; off + 8 <= b.length;) {
    const id = b.toString('ascii', off, off + 4), sz = b.readUInt32LE(off + 4), body = off + 8;
    if (id === 'fmt ') fmt = { format: b.readUInt16LE(body), ch: b.readUInt16LE(body + 2), sr: b.readUInt32LE(body + 4),
      bits: b.readUInt16LE(body + 14), sub: sz >= 40 ? b.readUInt16LE(body + 24) : null };   // EXTENSIBLE: sub-format tag
    if (id === 'data' && fmt) {
      const fmtTag = fmt.format === 0xFFFE ? fmt.sub : fmt.format;
      const bps = fmt.bits / 8, rd =
        fmtTag === 3 && fmt.bits === 32 ? (o) => b.readFloatLE(o) :
        fmtTag === 3 && fmt.bits === 64 ? (o) => b.readDoubleLE(o) :
        fmtTag === 1 && fmt.bits === 8 ? (o) => (b[o] - 128) / 128 :
        fmtTag === 1 && fmt.bits === 32 ? (o) => b.readInt32LE(o) / 2147483648 : null;
      if (!rd) throw new Error(`unsupported WAV format (tag ${fmt.format}, ${fmt.bits} bit)`);
      const n = Math.floor(Math.min(sz, b.length - body) / (bps * fmt.ch)), x = new Float32Array(n);
      for (let i = 0; i < n; i++) { let s = 0; for (let c = 0; c < fmt.ch; c++) s += rd(body + bps * (i * fmt.ch + c)); x[i] = s / fmt.ch; }
      return { x, sr: fmt.sr };
    }
    off = body + sz + (sz & 1);
  }
  throw new Error('no data chunk');
}

// Duration of a PCM WAV from its header alone (no audio read).
function wavSeconds(file) {
  const fd = fs.openSync(file, 'r'), b = Buffer.alloc(4096);
  const n = fs.readSync(fd, b, 0, b.length, 0), size = fs.fstatSync(fd).size;
  fs.closeSync(fd);
  if (n < 12 || b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') return null;
  let ch = 0, sr = 0, bits = 0;
  for (let p = 12; p + 8 <= n;) {
    const id = b.toString('ascii', p, p + 4), len = b.readUInt32LE(p + 4);
    if (id === 'fmt ') { ch = b.readUInt16LE(p + 10); sr = b.readUInt32LE(p + 12); bits = b.readUInt16LE(p + 22); }
    if (id === 'data') { const bytes = Math.min(len, size - p - 8); return sr && ch && bits ? bytes / (sr * ch * bits / 8) : null; }
    p += 8 + len + (len & 1);
  }
  return null;
}

// Abuzz folder prefix (<lab>[_<colony>], e.g. CDC, UCD_LA, UCD_PR) → site. The
// site is the lab (first token), so two colonies kept by one lab are one site
// and never on both sides of a leave-one-site-out split. The CDC insectary is
// HumBugDB's "CDC insect cultures, Atlanta" too, so both datasets' CDC
// recordings are held out together. The phone-comparison folders name only the
// phone, so their (single, unnamed) lab is one site with no location.
const ABUZZ_LABS = { CDC: 'CDC insect cultures, Atlanta', UCD: 'UC Davis', Auburn: 'Auburn University',
  SanMateoVCD: 'San Mateo County MVCD', unnamed: 'Abuzz phone-comparison lab (unnamed)' };
const abuzzSite = (prefix) => { const lab = String(prefix || 'unknown').split('_')[0]; return ABUZZ_LABS[lab] || lab; };
// The same phone model under the names the folders use (leave-one-device-out
// must hold every copy of a model out together).
const DEVICE_ALIASES = { SamsungT209: 'T209', GoogleNexus: 'Nexus', SonyXperia: 'Xperia' };

// 5. BioDCASE 2026 Task 5 and Abuzz: adapters read a manifest CSV written by
//    tools/real/fetch-zenodo.sh after extraction (file,species,sex,site,device,
//    country,recording). windowS > 0 cuts every file (one recording) into
//    consecutive windows of that length — the clips; the recording stays the
//    group, so windows of one recording are never split across folds.
function manifestAdapter(name, dirVar, sub, { windowS = 0, siteMap = (s) => s } = {}) {
  return (notes) => {
    const dir = process.env[dirVar] || path.join(DATA, sub);
    const man = path.join(dir, 'manifest.csv');
    if (!fs.existsSync(man)) { notes.push(`${name}: no ${man} (Zenodo download not available)`); return []; }
    const rows = parseCsv(fs.readFileSync(man, 'utf8')).filter(r => r.species);
    const out = [];
    let recs = 0, seconds = 0;
    for (const [i, r] of rows.entries()) {
      const site = siteMap(r.site || r.domain || 'unknown'), label = r.species.toLowerCase();
      const loc = SITES[site] || (r.lat && r.lng ? { lat: +r.lat, lng: +r.lng } : null);
      const file = path.join(dir, r.file);
      const base = { dataset: name, recording: r.recording || r.file, site, country: r.country || null,
        device: DEVICE_ALIASES[r.device] || r.device || 'unknown', strain: r.strain || null,
        sensor: r.sensor || 'phone', label, genus: genusOf(label), sex: normSex(r.sex),
        lat: loc ? loc.lat : null, lng: loc ? loc.lng : null };
      if (!(windowS > 0)) { out.push({ id: `${name}:${r.file || i}`, ...base, file, load: () => readAnyWav(file) }); continue; }
      const dur = fs.existsSync(file) ? wavSeconds(file) : null;
      if (!dur) continue;
      recs++; seconds += dur;
      for (let a = 0, k = 0; a + windowS / 2 <= dur; a += windowS, k++) {
        const b = Math.min(dur, a + windowS);
        out.push({ id: `${name}:${r.file}:${k}`, ...base, durationS: b - a, load: segmentLoader(file, a, b) });
      }
    }
    notes.push(windowS > 0
      ? `${name}: ${out.length} windows of ${windowS} s from ${recs} recordings (${(seconds / 3600).toFixed(2)} h)`
      : `${name}: ${out.length} labelled clips`);
    return out;
  };
}

const ADAPTERS = { humbugdb, 'humbugdb-github': mozzbnnSegments, 'humbug-platform': arabiensis, 'humbug-culex': humbugCulex,
  biodcase: manifestAdapter('biodcase', 'BIODCASE_DIR', 'biodcase'),
  abuzz: manifestAdapter('abuzz', 'ABUZZ_DIR', 'abuzz', { windowS: +(process.env.ABUZZ_WINDOW_S || 5), siteMap: abuzzSite }) };

// All items of the requested datasets. When the Zenodo HumBugDB audio is
// present, its copies of the MozzBNN segments are used and the GitHub copies
// dropped (same ids), so no clip is counted twice.
function loadItems(names = Object.keys(ADAPTERS)) {
  const notes = [], all = [];
  for (const n of names) {
    if (!ADAPTERS[n]) throw new Error(`unknown dataset ${n}`);
    for (const it of ADAPTERS[n](notes)) all.push(it);        // (spread overflows the stack at BioDCASE size)
  }
  const seen = new Set(), out = [];
  for (const it of all.sort((a, b) => (a.dataset === 'humbugdb' ? 0 : 1) - (b.dataset === 'humbugdb' ? 0 : 1))) {
    const key = it.humbugId ? `h${it.humbugId}` : it.id;
    if (seen.has(key)) continue; seen.add(key); out.push(it);
  }
  return { items: out, notes };
}

module.exports = { SITES, CATALOGUE, catalogueFor, ALBERT9, albert9, genusOf, normSex, parseCsv, humbugMeta, loadItems, ADAPTERS };
