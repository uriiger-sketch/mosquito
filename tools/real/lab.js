#!/usr/bin/env node
'use strict';
/*
 * Analysis of lab and field recordings made under docs/LAB_PROTOCOL.md.
 *
 *   node tools/real/lab.js <recordings-dir> [--meta <metadata.csv>] [--out <prefix>]
 *        [--levels 3] [--f0-band 250,1100] [--min-tonal 10] [--min-ref-tonal 10]
 *        [--f0-from colony] [--ref-colony <code>] [--boot 2000] [--seed 1]
 *        [--skip-missing] [--validate-only] [--quiet]
 *
 * Input: a folder of WAV recordings (made with a standard recorder app, NOT the
 * MosquitoNet app) and metadata.csv (schema: SCHEMA below = LAB_PROTOCOL.md §8;
 * template: tools/real/lab-metadata.template.csv). Output: <prefix>.md and
 * <prefix>.json (default <recordings-dir>/lab-report.*). Nothing leaves the
 * computer: no network access, no audio is copied anywhere.
 *
 * Per recording
 *   • The UNMODIFIED engine (js/species.js + js/detector.js, loaded as the page
 *     loads them) is driven exactly as tools/real/realdata.js drives it: audio
 *     resampled to 44.1 kHz by the same polyphase windowed-sinc resampler,
 *     8192-point frames every 4096 samples, AnalyserNode-equivalent spectra,
 *     the app's 2 s start-up calibration (realdata.analyse). Detection EVENTS
 *     are counted the way the app counts them (index.html handleDetections:
 *     one per tracked insect, a new track within REACQUIRE_TOL of the
 *     wingbeat of an insect heard within LOCAL_CD is that insect, a new event
 *     needs confidence ≥ CONF_MIN, where the app has one: since the sixth
 *     round of docs/REAL_DATA.md it has none and every detection is an event;
 *     the constants are read from index.html). Only the scoring window
 *     [score_from_s, score_to_s) counts.
 *   • An INDEPENDENT f0 from the project's detector-independent estimator
 *     (tools/real/tune.js audibleFrames / wingbeat_f0.py): per-bin whitening,
 *     harmonic sum H1 + 0.7 H2 + 0.5 H3, a frame is tonal if the fundamental
 *     is ≥ 12 dB above its ±150 Hz neighbourhood AND ≥ 12 dB above its own
 *     bin's reference, with nothing at f0/2; parabolic refinement as in
 *     wingbeat_f0.py. Two documented extensions: the search band (default
 *     250–1100 Hz, so males are inside it) and the whitening reference — the
 *     per-bin median of the recording's room-only lead (before the cage was
 *     put down) when it has ≥ 20 frames, else of the matched empty control
 *     (same session, phone and background), else of the scoring window as in
 *     tune.js. (A caged mosquito can fly for most of a trial; whitening by its
 *     own recording's median then removes the insect itself: a synthetic tone
 *     audible throughout gave 0–7 of 202 frames tonal when self-whitened and
 *     202 of 202, at the right f0, with a 20-s room-only lead.)
 *
 * Across recordings: detection probability vs distance per phone model ×
 * background (Wilson 95 % CIs; Firth logistic fit of detect ~ ln distance with
 * a profile-likelihood CI for d50); false alarms per hour on empty-cage / empty
 * room controls (exact Poisson CIs); free-flight and outdoor event rates; f0 by
 * colony × sex; ln f0 ~ colony + sex + temperature by OLS with a cluster
 * bootstrap over cages (stratified by colony × sex) and CR1 standard errors;
 * per-phone f0 bias; recorder-processing check (steady tone); data-quality
 * warnings. Deterministic: same inputs → byte-identical report.
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawnSync } = require('child_process');
const H = require('../../tests/helpers');
const R = require('./realdata');
const { Analyser } = require('../lib/dsp');
const S = require('./lab-stats');

const SR = 44100, N = H.N, HOP = H.HOP, BIN = SR / N;
const ROOT = path.join(__dirname, '..', '..');
const T_REF = 26;                                     // °C, the catalogue's reference (js/species.js WINGBEAT_MODEL)
const MIN_REF_FRAMES = 20;                            // room-only frames needed to whiten by the lead (≈ 1.9 s)

class LabError extends Error {
  constructor(message, errors = []) { super(message); this.errors = errors; }
}

// ══ Metadata schema (single source of truth; LAB_PROTOCOL.md §8 documents it) ══
const EXPERIMENTS = ['device_check', 'range', 'colony', 'free_flight', 'outdoor'];
const CAGED = new Set(['range', 'colony']);
const LAB_INSECTS = new Set(['range', 'colony', 'free_flight']);
const SOURCES = ['midges', 'crickets', 'cicadas', 'frogs', 'birds', 'bees_flies', 'traffic', 'water', 'voices', 'aircraft', 'wind', 'other'];
const has = (r) => LAB_INSECTS.has(r.experiment) && r.n_mosquitoes > 0;
const SCHEMA = [
  { name: 'file', type: 'string', req: 'always', desc: 'Recording file name inside the recordings folder: `<session_id>_<trial_id>_<phone_id>.wav`' },
  { name: 'original_file', type: 'string', desc: 'File name the recorder app gave it (traceability)' },
  { name: 'session_id', type: 'id', req: 'always', desc: 'Session code, e.g. S01' },
  { name: 'trial_id', type: 'id', req: 'always', desc: 'Trial code, unique within the session, shared by all phones recording that trial, e.g. T07' },
  { name: 'date', type: 'date', req: 'always', desc: 'Recording date (local)' },
  { name: 'start_time', type: 'time', req: 'always', desc: 'Local time at stopwatch zero of the trial' },
  { name: 'lights_on', type: 'time', rec: (r) => LAB_INSECTS.has(r.experiment), desc: 'Lights-on time of the colony photoperiod (gives zeitgeber time ZT)' },
  { name: 'experiment', type: 'enum', values: EXPERIMENTS, req: 'always', desc: 'Block of the protocol' },
  { name: 'role', type: 'enum', values: ['test', 'reference'], req: 'always', desc: 'test = phone under evaluation; reference = fixed close recorder (flight evidence)' },
  { name: 'phone_id', type: 'id', req: 'always', desc: 'Lab label of the physical phone, e.g. P3' },
  { name: 'phone_model', type: 'string', req: 'always', desc: 'Manufacturer and model as in the phone settings' },
  { name: 'os', type: 'string', req: 'always', desc: 'Operating system and version, e.g. Android 14' },
  { name: 'browser', type: 'string', desc: 'Browser the MosquitoNet app would run in on this phone (not used for recording)' },
  { name: 'recorder_app', type: 'string', req: 'always', desc: 'Recorder app name and version' },
  { name: 'recorded_format', type: 'enum', values: ['wav', 'm4a', 'other'], req: 'always', desc: 'Format the phone SAVED (a converted m4a stays m4a)' },
  { name: 'sample_rate_hz', type: 'int', min: 8000, max: 192000, req: 'always', desc: 'Sample rate set in the recorder app' },
  { name: 'voice_processing', type: 'enum', values: ['off', 'on', 'unknown'], req: 'always', desc: 'Noise suppression / AGC / voice enhancement in the recorder' },
  { name: 'mic_orientation', type: 'enum', values: ['flat_bottom_toward_cage', 'flat_screen_up', 'upright', 'other'], req: 'always', desc: 'Phone placement' },
  { name: 'position', type: 'string', desc: 'Position label on the layout (e.g. ray B)' },
  { name: 'distance_cm', type: 'number', min: 0.5, max: 2000, req: (r) => CAGED.has(r.experiment) || r.experiment === 'device_check', desc: 'Microphone port to cage centre (tone source for device_check), cm' },
  { name: 'background', type: 'enum', values: ['quiet', 'fan', 'speech_tv', 'hvac', 'outdoor', 'other'], req: 'always', desc: 'Background condition' },
  { name: 'background_dba', type: 'number', min: 0, max: 130, desc: 'A-weighted level at the cage centre (sound-level meter app), dB' },
  { name: 'room', type: 'string', desc: 'Room label' },
  { name: 'light', type: 'enum', values: ['light', 'dim', 'dark'], desc: 'Room light during the trial' },
  { name: 'species', type: 'string', req: has, desc: 'Binomial, e.g. Culex pipiens' },
  { name: 'colony', type: 'string', req: has, desc: 'Lab colony / strain code' },
  { name: 'sex', type: 'enum', values: ['female', 'male', 'mixed', 'none'], req: (r) => LAB_INSECTS.has(r.experiment), desc: 'none = no insects (empty-cage / empty-room control)' },
  { name: 'n_mosquitoes', type: 'int', min: 0, max: 100000, req: (r) => LAB_INSECTS.has(r.experiment), desc: 'Number in the cage / released; 0 = negative control' },
  { name: 'cage_id', type: 'string', req: (r) => CAGED.has(r.experiment), desc: 'Physical cage = biological replicate (empty control cages too)' },
  { name: 'age_days', type: 'number', min: 0, max: 120, rec: has, desc: 'Days since emergence (cohort median)' },
  { name: 'fed_status', type: 'enum', values: ['sugar', 'blood_fed', 'unfed', 'unknown'], rec: has, desc: 'Feeding status' },
  { name: 'wing_length_mm', type: 'number', min: 1, max: 10, desc: 'Mean wing length of the cage, mm' },
  { name: 'temp_c', type: 'number', min: -5, max: 50, rec: (r) => r.experiment !== 'device_check', desc: 'Air temperature at cage height during the trial, °C' },
  { name: 'rh_pct', type: 'number', min: 0, max: 100, rec: (r) => r.experiment !== 'device_check', desc: 'Relative humidity, %' },
  { name: 'pressure_hpa', type: 'number', min: 700, max: 1100, desc: 'STATION barometric pressure (not sea-level corrected), hPa' },
  { name: 'room_only_until_s', type: 'number', min: 0, max: 86400, desc: 'Seconds from file start with no cage present (blank = 0)' },
  { name: 'score_from_s', type: 'number', min: 2, max: 86400, req: 'always', desc: 'Scoring starts (s from file start; ≥ 2, the app calibrates for 2 s)' },
  { name: 'score_to_s', type: 'number', min: 2, max: 86400, desc: 'Scoring ends (blank = end of file)' },
  { name: 'flight_observed', type: 'enum', values: ['yes', 'no', 'unknown'], rec: (r) => CAGED.has(r.experiment) && r.n_mosquitoes > 0, desc: 'Observer saw flight during the scoring window' },
  { name: 'tone_hz', type: 'number', min: 100, max: 5000, rec: (r) => r.experiment === 'device_check', desc: 'device_check: frequency of the steady test tone, Hz' },
  { name: 'site_type', type: 'enum', values: ['breeding_site', 'control_site'], req: (r) => r.experiment === 'outdoor', desc: 'Outdoor only' },
  { name: 'wind_ms', type: 'number', min: 0, max: 40, rec: (r) => r.experiment === 'outdoor', desc: 'Mean wind speed at phone height, m/s' },
  { name: 'distance_to_water_m', type: 'number', min: 0, max: 100000, rec: (r) => r.experiment === 'outdoor', desc: 'Phone to nearest breeding water, m' },
  { name: 'other_sources', type: 'list', values: SOURCES, desc: 'Semicolon-separated other sound sources heard' },
  { name: 'lat', type: 'number', min: -90, max: 90, desc: 'Latitude (2 decimals), for the engine location prior' },
  { name: 'lng', type: 'number', min: -180, max: 180, desc: 'Longitude (2 decimals)' },
  { name: 'operator', type: 'string', desc: 'Initials' },
  { name: 'notes', type: 'string', desc: 'Free text' },
];
const COLUMNS = SCHEMA.map(c => c.name);
const COMPRESSED_EXT = new Set(['.m4a', '.aac', '.mp3', '.ogg', '.oga', '.opus', '.amr', '.3gp', '.3ga', '.wma', '.mp4', '.caf', '.webm', '.flac']);

// ══ CSV ═══════════════════════════════════════════════════════════════════
function parseCSV(text) {
  if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1);              // Excel BOM
  const first = text.split(/\r?\n/, 1)[0];
  const count = (ch) => { let n = 0, q = false; for (const c of first) { if (c === '"') q = !q; else if (!q && c === ch) n++; } return n; };
  const delim = [';', '\t'].reduce((best, c) => (count(c) > count(best) ? c : best), ',');
  const rows = [];
  let row = [], field = '', q = false, line = 1, rowLine = 1;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
      else { if (c === '\n') line++; field += c; }
    } else if (c === '"' && field === '') q = true;
    else if (c === delim) { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push({ line: rowLine, cells: row });
      row = []; field = ''; line++; rowLine = line;
    } else field += c;
  }
  if (q) throw new LabError(`metadata: a quoted field starting on line ${rowLine} is never closed`);
  if (field !== '' || row.length) { row.push(field); rows.push({ line: rowLine, cells: row }); }
  return { delim, rows: rows.filter(r => r.cells.some(c => c.trim() !== '')) };
}

const norm = (s) => s.trim().toLowerCase().replace(/[\s-]+/g, '_');
function parseValue(col, raw, delim) {
  const s = raw.trim();
  if (s === '') return { v: null };
  switch (col.type) {
    case 'string': return { v: s };
    case 'id': return /^[A-Za-z0-9][A-Za-z0-9-]*$/.test(s) ? { v: s } : { err: `'${s}' must be letters, digits or '-' (no spaces or '_')` };
    case 'int': case 'number': {
      let t = s;
      if (delim !== ',' && /^-?\d+,\d+$/.test(t)) t = t.replace(',', '.');   // decimal comma
      const v = Number(t);
      if (t === '' || !Number.isFinite(v) || !/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(t)) return { err: `'${s}' is not a number` };
      if (col.type === 'int' && !Number.isInteger(v)) return { err: `'${s}' must be a whole number` };
      if ((col.min !== undefined && v < col.min) || (col.max !== undefined && v > col.max)) return { err: `${v} is outside ${col.min}…${col.max}` };
      return { v };
    }
    case 'enum': {
      const v = norm(s);
      return col.values.includes(v) ? { v } : { err: `'${s}' is not one of: ${col.values.join(', ')}` };
    }
    case 'list': {
      const v = s.split(/[;|]/).map(norm).filter(Boolean), bad = v.filter(x => !col.values.includes(x));
      return bad.length ? { err: `'${bad.join("', '")}' not in: ${col.values.join(', ')}` } : { v };
    }
    case 'date': {
      const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
      const d = m && new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
      return d && d.getUTCMonth() === +m[2] - 1 && d.getUTCDate() === +m[3] ? { v: s } : { err: `'${s}' is not a date as YYYY-MM-DD` };
    }
    case 'time': {
      const m = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(s);
      if (!m || +m[1] > 23 || +m[2] > 59 || (m[3] && +m[3] > 59)) return { err: `'${s}' is not a time as HH:MM (24 h)` };
      return { v: s, min: +m[1] * 60 + +m[2] + (m[3] ? +m[3] / 60 : 0) };
    }
    default: return { v: s };
  }
}

// Read + validate metadata.csv. Returns { rows, warnings }; throws LabError
// listing EVERY problem found (so one run fixes the whole sheet).
function loadMetadata(metaFile, dir, { skipMissing = false } = {}) {
  if (!fs.existsSync(metaFile)) throw new LabError(`metadata file not found: ${metaFile} (copy tools/real/lab-metadata.template.csv)`);
  const { delim, rows } = parseCSV(fs.readFileSync(metaFile, 'utf8'));
  if (!rows.length) throw new LabError(`metadata: ${metaFile} is empty`);
  const header = rows[0].cells.map(h => h.trim().toLowerCase());
  const errors = [], warnings = [];
  const dup = header.filter((h, i) => h && header.indexOf(h) !== i);
  if (dup.length) errors.push(`header: duplicate column(s) ${[...new Set(dup)].join(', ')}`);
  const missingCols = SCHEMA.filter(c => c.req === 'always' && !header.includes(c.name)).map(c => c.name);
  if (missingCols.length) errors.push(`header: required column(s) missing: ${missingCols.join(', ')} (see LAB_PROTOCOL.md §8)`);
  const unknown = header.filter(h => h && !COLUMNS.includes(h));
  if (unknown.length) warnings.push({ code: 'unknown_column', message: `columns not in the schema are ignored: ${unknown.join(', ')}` });
  if (errors.length) throw new LabError(`metadata: ${errors.length} problem(s) in ${path.basename(metaFile)}`, errors);
  if (rows.length < 2) throw new LabError(`metadata: ${path.basename(metaFile)} has a header but no recordings`);

  const out = [];
  for (const { line, cells } of rows.slice(1)) {
    const r = { _line: line, _times: {} }, rowErr = [];
    const label = () => `line ${line}${r.file ? ` (${r.file})` : ''}`;
    if (cells.length > header.length && cells.slice(header.length).some(c => c.trim() !== '')) rowErr.push(`has ${cells.length} cells but the header has ${header.length}`);
    for (const col of SCHEMA) {
      const i = header.indexOf(col.name);
      const p = parseValue(col, i >= 0 && i < cells.length ? cells[i] : '', delim);
      if (p.err) rowErr.push(`column '${col.name}': ${p.err}`);
      r[col.name] = p.err ? undefined : p.v;
      if (p.min !== undefined) r._times[col.name] = p.min;
    }
    if (r.room_only_until_s === null) r.room_only_until_s = 0;
    for (const col of SCHEMA) {
      if (r[col.name] !== null || rowErr.some(e => e.startsWith(`column '${col.name}'`))) continue;
      const need = col.req === 'always' || (typeof col.req === 'function' && r.experiment && col.req(r));
      if (need) rowErr.push(`column '${col.name}' is required for experiment '${r.experiment || '?'}'`);
    }
    if (r.file !== null && r.file !== undefined) {
      if (path.basename(r.file) !== r.file || r.file.startsWith('.')) rowErr.push(`column 'file': '${r.file}' must be a plain file name inside the recordings folder`);
    }
    if (LAB_INSECTS.has(r.experiment) && Number.isInteger(r.n_mosquitoes) && r.sex) {
      if ((r.sex === 'none') !== (r.n_mosquitoes === 0)) rowErr.push(`sex '${r.sex}' with n_mosquitoes ${r.n_mosquitoes}: an empty-cage / empty-room control has sex 'none' and n_mosquitoes 0, and only it`);
    }
    if (Number.isFinite(r.score_to_s) && Number.isFinite(r.score_from_s) && r.score_to_s <= r.score_from_s) rowErr.push(`score_to_s (${r.score_to_s}) must be after score_from_s (${r.score_from_s})`);
    if (Number.isFinite(r.room_only_until_s) && Number.isFinite(r.score_from_s) && r.room_only_until_s > r.score_from_s) rowErr.push(`room_only_until_s (${r.room_only_until_s}) must not be after score_from_s (${r.score_from_s})`);
    for (const e of rowErr) errors.push(`${label()}: ${e}`);
    if (rowErr.length) continue;
    // Recommended covariates: warnings, aggregated per column below.
    for (const col of SCHEMA) if (r[col.name] === null && typeof col.rec === 'function' && col.rec(r)) r._missing = [...(r._missing || []), col.name];
    out.push(r);
  }

  // Cross-row checks.
  const seen = new Map(), seenKey = new Map();
  for (const r of out) {
    if (seen.has(r.file)) errors.push(`line ${r._line}: file '${r.file}' is also listed on line ${seen.get(r.file)}`);
    else seen.set(r.file, r._line);
    const k = `${r.session_id}|${r.trial_id}|${r.phone_id}`;
    if (seenKey.has(k)) errors.push(`line ${r._line}: phone ${r.phone_id} appears twice in session ${r.session_id}, trial ${r.trial_id} (also line ${seenKey.get(k)})`);
    else seenKey.set(k, r._line);
    const f = path.join(dir, r.file);
    if (!fs.existsSync(f)) {
      if (skipMissing) { r._skip = 'file not found'; warnings.push({ code: 'missing_file', file: r.file, message: `${r.file}: not in ${dir}; skipped (--skip-missing)` }); }
      else errors.push(`line ${r._line}: file '${r.file}' not found in ${dir}`);
    }
    const expect = `${r.session_id}_${r.trial_id}_${r.phone_id}`;
    if (path.basename(r.file, path.extname(r.file)) !== expect) warnings.push({ code: 'file_name', file: r.file, message: `${r.file}: the protocol name for this row is ${expect}${path.extname(r.file) || '.wav'}` });
  }
  if (errors.length) throw new LabError(`metadata: ${errors.length} problem(s) in ${path.basename(metaFile)}`, errors);

  // Consistency inside a trial and per phone (warnings: the analysis uses each row as given).
  const group = (key) => { const m = new Map(); for (const r of out) { const k = key(r); if (!m.has(k)) m.set(k, []); m.get(k).push(r); } return m; };
  for (const [k, rs] of group(r => `${r.session_id}|${r.trial_id}`)) {
    for (const c of ['experiment', 'background', 'colony', 'sex', 'n_mosquitoes', 'cage_id', 'date', 'start_time', 'flight_observed']) {
      const vals = new Set(rs.map(r => r[c]).filter(v => v !== null && v !== undefined));
      if (vals.size > 1) warnings.push({ code: 'trial_inconsistent', message: `trial ${k.replace('|', '/')}: '${c}' differs between its recordings (${[...vals].join(' / ')})` });
    }
    const T = rs.map(r => r.temp_c).filter(Number.isFinite);
    if (T.length && Math.max(...T) - Math.min(...T) > 0.5) warnings.push({ code: 'trial_inconsistent', message: `trial ${k.replace('|', '/')}: temp_c differs by more than 0.5 °C between its recordings` });
    if (rs.filter(r => r.role === 'reference').length > 1) warnings.push({ code: 'trial_inconsistent', message: `trial ${k.replace('|', '/')}: more than one reference recording` });
  }
  for (const [k, rs] of group(r => `${r.session_id}|${r.phone_id}`)) {
    for (const c of ['phone_model', 'os', 'recorder_app', 'sample_rate_hz']) {
      const vals = new Set(rs.map(r => r[c]));
      if (vals.size > 1) warnings.push({ code: 'phone_inconsistent', message: `session ${k.split('|')[0]}, phone ${k.split('|')[1]}: '${c}' changes between recordings (${[...vals].join(' / ')})` });
    }
  }
  const missing = new Map();
  for (const r of out) for (const c of r._missing || []) { if (!missing.has(c)) missing.set(c, []); missing.get(c).push(r.file); }
  for (const [c, files] of missing) {
    warnings.push({ code: 'missing_covariate', column: c, message: `'${c}' missing in ${files.length} recording(s) where the protocol asks for it: ${files.slice(0, 4).join(', ')}${files.length > 4 ? ', …' : ''}` });
  }
  const lossy = out.filter(r => r.recorded_format !== 'wav');
  if (lossy.length) warnings.push({ code: 'lossy', message: `${lossy.length} recording(s) were saved in a compressed format (recorded_format ≠ wav). Lossy coding (AAC in .m4a, MP3, Opus, AMR, …) can remove faint tones, so their detection results are not comparable with the app's uncompressed capture; f0 is usable: ${lossy.slice(0, 4).map(r => r.file).join(', ')}${lossy.length > 4 ? ', …' : ''}` });
  const vp = out.filter(r => r.voice_processing !== 'off');
  if (vp.length) warnings.push({ code: 'voice_processing', message: `${vp.length} recording(s) with voice processing 'on' or 'unknown': noise suppression and AGC attenuate steady tones and change levels; detection range from them is not representative: ${vp.slice(0, 4).map(r => r.file).join(', ')}${vp.length > 4 ? ', …' : ''}` });
  return { rows: out, warnings };
}

// ══ Audio ═════════════════════════════════════════════════════════════════
let _ffmpeg;
function ffmpegAvailable() {
  if (_ffmpeg === undefined) {
    try { _ffmpeg = spawnSync('ffmpeg', ['-version'], { stdio: 'ignore', timeout: 5000 }).status === 0; } catch (e) { _ffmpeg = false; }
  }
  return _ffmpeg;
}
function conversionHelp(file) {
  const base = file.replace(/\.[^.]+$/, ''), ext = path.extname(file) || '.m4a';
  const how = ffmpegAvailable()
    ? `ffmpeg is installed on this computer. Convert without changing the sample rate:\n      ffmpeg -n -i "${file}" -c:a pcm_s16le "${base}.wav"\n    or a whole folder (bash):  for f in *${ext}; do ffmpeg -n -i "$f" -c:a pcm_s16le "\${f%${ext}}.wav"; done`
    : 'ffmpeg was not found on this computer. Install it (https://ffmpeg.org/download.html) and run\n' +
      `      ffmpeg -n -i "${file}" -c:a pcm_s16le "${base}.wav"\n    or open the file in an audio editor and export it as WAV, 16-bit PCM, at its ORIGINAL sample rate.`;
  return `${file}: compressed audio cannot be read; it was skipped.\n    ${how}\n    Then put the .wav name in the 'file' column and keep recorded_format as the phone saved it (m4a or other): if that format was lossy, the conversion does not undo the coding loss.`;
}

// WAV reader: PCM 16/24/32-bit integer and 32/64-bit float, WAVE_FORMAT_EXTENSIBLE,
// any rate, channels averaged exactly as realdata.readWav does. Also returns
// level and clipping statistics over all channels.
function readWav(file) {
  const b = fs.readFileSync(file);
  if (b.length >= 12 && b.toString('ascii', 4, 8) === 'ftyp') throw new LabError(`${path.basename(file)} is an MP4/M4A file with a .wav name`);
  if (b.length < 12 || b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new LabError(`${path.basename(file)} is not a RIFF/WAVE file`);
  let off = 12, fmt = null;
  while (off + 8 <= b.length) {
    const id = b.toString('ascii', off, off + 4), sz = b.readUInt32LE(off + 4), body = off + 8;
    if (id === 'fmt ') {
      fmt = { format: b.readUInt16LE(body), ch: b.readUInt16LE(body + 2), sr: b.readUInt32LE(body + 4), bits: b.readUInt16LE(body + 14) };
      if (fmt.format === 0xFFFE && sz >= 26) fmt.format = b.readUInt16LE(body + 24);   // SubFormat GUID's first two bytes
    }
    if (id === 'data') {
      if (!fmt) throw new LabError(`${path.basename(file)}: data before fmt chunk`);
      const isFloat = fmt.format === 3, isPcm = fmt.format === 1;
      if (!(isPcm && [16, 24, 32].includes(fmt.bits)) && !(isFloat && [32, 64].includes(fmt.bits))) {
        throw new LabError(`${path.basename(file)}: unsupported WAV encoding (format ${fmt.format}, ${fmt.bits} bit); save as 16- or 24-bit PCM`);
      }
      const bps = fmt.bits / 8, ch = fmt.ch, full = isFloat ? 1 : 2 ** (fmt.bits - 1);
      const rd = isFloat ? (fmt.bits === 32 ? (o) => b.readFloatLE(o) : (o) => b.readDoubleLE(o))
        : fmt.bits === 16 ? (o) => b.readInt16LE(o) : fmt.bits === 24 ? (o) => b.readIntLE(o, 3) : (o) => b.readInt32LE(o);
      const avail = sz === 0 || sz === 0xFFFFFFFF ? b.length - body : Math.min(sz, b.length - body);
      const n = Math.floor(avail / (bps * ch)), x = new Float32Array(n);
      const clipAt = isFloat ? 0.9999 : full - 1;
      let clip = 0, peak = 0, ss = 0, dc = 0;
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < ch; c++) {
          const v = rd(body + bps * (i * ch + c));
          if (Math.abs(v) >= clipAt) clip++;
          s += v;
        }
        const m = s / ch / full;
        x[i] = m; const a = Math.abs(m); if (a > peak) peak = a; ss += m * m; dc += m;
      }
      const db = (v) => (v > 0 ? 20 * Math.log10(v) : -Infinity);
      return { x, sr: fmt.sr, ch, bits: fmt.bits, encoding: isFloat ? 'float' : 'pcm', seconds: n / fmt.sr,
               peakDbfs: db(peak), rmsDbfs: db(Math.sqrt(ss / (n || 1))), dc: dc / (n || 1),
               clipped: clip, clipFraction: clip / ((n * ch) || 1) };
    }
    off = body + sz + (sz & 1);
  }
  throw new LabError(`${path.basename(file)}: no data chunk`);
}

// AnalyserNode-equivalent dB spectra at the app's framing (frame i = samples
// [i·HOP, i·HOP + N), ending at (i·HOP + N)/SR), first B bins, −∞ → −300 dB
// (the tools/real/tune.js cache convention).
function spectra(y, B) {
  const nF = y.length >= N ? Math.floor((y.length - N) / HOP) + 1 : 0;
  const A = new Analyser(N), spec = new Float32Array(nF * B);
  for (let i = 0; i < nF; i++) {
    const db = A.db(y.subarray(i * HOP, i * HOP + N));
    for (let k = 0; k < B; k++) spec[i * B + k] = Number.isFinite(db[k]) ? db[k] : -300;
  }
  return { spec, nF, B };
}
const frameStart = (i) => i * HOP / SR;
const frameEnd = (i) => (i * HOP + N) / SR;

// The project's detector-independent tone estimator (tune.js audibleFrames,
// same criteria and constants), with the whitening reference and the band as
// parameters and wingbeat_f0.py's parabolic refinement.
//   idx: frames to test; ref: frames whose per-bin median whitens, or a
//   per-bin median array from binMedians() (e.g. of a matched empty control).
// With band [380, 900] and ref = idx = [from, to) the tonal flags equal
// audibleFrames(spec, from, to) (tests/lab-tool.test.js checks this).
const kMaxOf = (band) => 3 * Math.round(band[1] / BIN) + 2;
function binMedians({ spec, B }, refIdx, kMax) {
  if (kMax >= B) throw new Error(`spectra hold ${B} bins; the band needs ${kMax + 1}`);
  const n = refIdx.length, med = new Float64Array(kMax + 1), col = new Float64Array(n);
  for (let k = 1; k <= kMax; k++) {
    for (let i = 0; i < n; i++) col[i] = Math.pow(10, spec[refIdx[i] * B + k] / 10);
    med[k] = col.slice().sort()[n >> 1] + 1e-30;
  }
  return med;
}
function tonalF0(sp, idx, ref, band = [250, 1100]) {
  const { spec, B } = sp;
  const kLo = Math.round(band[0] / BIN), kHi = Math.round(band[1] / BIN), kMax = kMaxOf(band), nb = Math.round(150 / BIN);
  const med = ref instanceof Float64Array ? ref : binMedians(sp, ref, kMax);
  if (med.length < kMax + 1 || kMax >= B) throw new Error(`whitening reference / spectra too short for a band up to ${band[1]} Hz`);
  const out = [], W = new Float64Array(kMax + 2);
  const m3 = (k) => Math.max(W[k - 1], W[k], W[k + 1]);
  for (const i of idx) {
    for (let k = 1; k <= kMax; k++) W[k] = Math.pow(10, spec[i * B + k] / 10) / med[k];
    let best = -1, bs = 0;
    for (let k = kLo; k <= kHi; k++) { const s = W[k] + 0.7 * m3(2 * k) + 0.5 * m3(3 * k); if (s > bs) { bs = s; best = k; } }
    if (best < 0 || W[best] < 16) continue;
    const loc = []; for (let k = best - nb; k <= best + nb; k++) loc.push(W[k]);
    loc.sort((a, b) => a - b);
    if (W[best] < 15.85 * loc[loc.length >> 1]) continue;
    if (m3(Math.round(best / 2)) > 0.3 * W[best]) continue;
    let off = 0;
    if (W[best - 1] > 0 && W[best + 1] > 0) {
      const a = Math.log(W[best - 1]), bb = Math.log(W[best]), c = Math.log(W[best + 1]), d = a - 2 * bb + c;
      if (d < 0) off = Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / d));
    }
    out.push({ i, bin: best, f0: (best + off) * BIN });
  }
  return out;
}

// App constants read from index.html, so the counting cannot drift from the app.
function appConstants(root = ROOT) {
  // CONF_MIN: 0 when index.html defines none (every detection the engine
  // reports starts or joins an event; below CONF_UPLOAD it is "possible").
  const out = { CONF_MIN: 0, CONF_UPLOAD: 0.7, LOCAL_CD_S: 60, REACQUIRE_TOL: 0.1, source: 'built-in defaults (index.html not readable)' };
  try {
    const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
    const num = (name) => { const m = html.match(new RegExp(`const\\s+${name}\\s*=\\s*([0-9.]+)`)); return m ? +m[1] : null; };
    const a = num('CONF_MIN'), b = num('CONF_UPLOAD'), c = num('LOCAL_CD'), d = num('REACQUIRE_TOL');
    if (b !== null && c !== null && d !== null) {
      Object.assign(out, { CONF_MIN: a === null ? 0 : a, CONF_UPLOAD: b, LOCAL_CD_S: c / 1000, REACQUIRE_TOL: d, source: 'index.html' });
    }
  } catch (e) { /* defaults */ }
  return out;
}

// App-equivalent event counting (index.html App.handleDetections): one event
// per track; a new track within REACQUIRE_TOL of the wingbeat of an event heard
// within LOCAL_CD_S is that insect, re-acquired (the latest such event). An
// event is "shared" once its peak confidence reaches CONF_UPLOAD: the app then
// queues one row for it (a species row where the public identification names a
// species, else a presence row), given a shared location.
function appEvents(frames, app) {
  const evs = [], byTrack = new Map(), tol = Number.isFinite(app.REACQUIRE_TOL) ? app.REACQUIRE_TOL : 0.1;
  for (const f of frames) {
    if (f.excl || f.cal) continue;
    for (const d of f.dets) {
      const tk = d.track ?? null, conf = Number.isFinite(d.conf) ? d.conf : 0;
      let ev = tk !== null ? byTrack.get(tk) : null;
      if (!ev && Number.isFinite(d.f0)) {
        for (const e of evs) {
          if (f.t - e.last < app.LOCAL_CD_S && Number.isFinite(e.f0) && Math.abs(e.f0 - d.f0) <= tol * d.f0 &&
              (!ev || e.last > ev.last)) ev = e;
        }
      }
      if (!ev && conf < app.CONF_MIN) continue;                 // a candidate, not a detection
      if (!ev) { ev = { t: f.t, last: f.t, genus: d.genus, sp: d.sp, peak: conf, shared: false, f0: null, f0s: [] }; evs.push(ev); }
      ev.last = f.t; ev.peak = Math.max(ev.peak, conf);
      if (Number.isFinite(d.f0)) { ev.f0 = d.f0; ev.f0s.push(d.f0); }
      if (ev.peak >= app.CONF_UPLOAD) ev.shared = true;
      if (tk !== null) byTrack.set(tk, ev);
    }
  }
  return evs;
}

const rnd = (v, d = 3) => (v === null || v === undefined || !Number.isFinite(v) ? null : +v.toFixed(d));
// Empty-cage / empty-room recordings: negative controls and whitening references.
const isControl = (row) => LAB_INSECTS.has(row.experiment) && row.n_mosquitoes === 0;
const controlKey = (row) => `${row.session_id}|${row.phone_id}|${row.background}`;

// ══ One recording ═════════════════════════════════════════════════════════
function analyseRecording(row, ctx) {
  const { dir, eng, app, levels, band, warn, validateOnly } = ctx;
  const rec = { file: row.file, row };
  const ext = path.extname(row.file).toLowerCase();
  if (ext !== '.wav') {
    rec.skipped = COMPRESSED_EXT.has(ext) ? 'compressed audio' : `unsupported file type '${ext || 'none'}'`;
    warn({ code: 'not_wav', file: row.file, message: conversionHelp(row.file) });
    return rec;
  }
  let w;
  try { w = readWav(path.join(dir, row.file)); } catch (e) {
    rec.skipped = e.message;
    warn({ code: 'unreadable', file: row.file, message: `${e.message}; skipped` });
    return rec;
  }
  rec.wav = { sampleRate: w.sr, channels: w.ch, bits: w.bits, encoding: w.encoding, seconds: rnd(w.seconds, 2),
              peakDbfs: rnd(w.peakDbfs, 1), rmsDbfs: rnd(w.rmsDbfs, 1), clipped: w.clipped, clipFraction: rnd(w.clipFraction, 6) };
  if (w.sr !== row.sample_rate_hz) warn({ code: 'sample_rate_mismatch', file: row.file, message: `${row.file}: file is ${w.sr} Hz but metadata says ${row.sample_rate_hz} Hz (recorder setting not applied, or the file was converted)` });
  if (w.sr < 16000) warn({ code: 'low_sample_rate', file: row.file, message: `${row.file}: ${w.sr} Hz — telephone-band audio; harmonics above ${w.sr / 2} Hz are missing, unlike the app's 44.1/48 kHz capture` });
  else if (w.sr !== 44100 && w.sr !== 48000) warn({ code: 'sample_rate_unusual', file: row.file, message: `${row.file}: ${w.sr} Hz (expected 44100 or 48000); resampled to 44100 Hz` });
  if (w.clipFraction > 1e-5) warn({ code: 'clipping', file: row.file, message: `${row.file}: ${w.clipped} clipped samples (${(100 * w.clipFraction).toFixed(3)} %) — the phone was overloaded; lower the input gain or move it back` });
  if (!(w.peakDbfs > -90)) warn({ code: 'silent', file: row.file, message: `${row.file}: digital silence — microphone blocked or muted?` });
  else if (w.peakDbfs < -60) warn({ code: 'very_quiet', file: row.file, message: `${row.file}: peak ${w.peakDbfs.toFixed(1)} dBFS — very low input level` });
  if (Math.abs(w.dc) > 0.01) warn({ code: 'dc_offset', file: row.file, message: `${row.file}: DC offset ${w.dc.toFixed(3)} of full scale` });
  const scoreTo = Math.min(Number.isFinite(row.score_to_s) ? row.score_to_s : Infinity, w.seconds);
  if (scoreTo - row.score_from_s < 10) {
    if (scoreTo - row.score_from_s <= 1) {
      rec.skipped = 'recording ends before the scoring window';
      warn({ code: 'too_short', file: row.file, message: `${row.file}: ${w.seconds.toFixed(1)} s long, scoring starts at ${row.score_from_s} s; skipped` });
      return rec;
    }
    warn({ code: 'short_window', file: row.file, message: `${row.file}: scoring window only ${(scoreTo - row.score_from_s).toFixed(1)} s` });
  }
  rec.window = { from: row.score_from_s, to: rnd(scoreTo, 2), seconds: rnd(scoreTo - row.score_from_s, 2) };
  if (validateOnly) return rec;

  const y = w.sr === SR ? w.x : R.resample(w.x, w.sr, SR);
  const B = Math.max(3 * Math.round(band[1] / BIN) + 3, Math.ceil(2100 / BIN), Number.isFinite(row.tone_hz) ? Math.ceil((row.tone_hz + 100) / BIN) : 0);
  const sp = spectra(y, B);
  const score = [], ref = [];
  for (let i = 0; i < sp.nF; i++) {
    if (frameStart(i) >= row.score_from_s && frameEnd(i) < scoreTo) score.push(i);
    if (frameEnd(i) <= row.room_only_until_s) ref.push(i);
  }
  if (!score.length) { rec.skipped = 'no complete frame in the scoring window'; return rec; }
  // Whitening reference, best first: this recording's room-only lead; the
  // matched empty control (same session, phone and background); the scoring
  // window itself (tune.js — fails for an insect audible most of the time).
  const control = ctx.controls && ctx.controls.get(controlKey(row));
  const refIdx = ref.length >= MIN_REF_FRAMES ? ref : score;
  rec.whitening = ref.length >= MIN_REF_FRAMES ? 'room_only_lead' : control && control.file !== row.file ? 'matched_control' : 'scoring_window';
  const whiten = rec.whitening === 'matched_control' ? control.med : refIdx;
  if (rec.whitening === 'matched_control') rec.whiteningControl = control.file;
  if (isControl(row) && !validateOnly) rec._med = binMedians(sp, score, kMaxOf(band));
  // A short reference makes a noisy per-bin median: in pink noise the
  // estimator then marks ≈ 1 % of noise frames tonal (3-s lead) instead of
  // ≈ 0.2 % (20-s lead) — enough to fake flight evidence over a long window.
  if (row.experiment !== 'device_check' && row.room_only_until_s > 0 && row.room_only_until_s < 10) {
    warn({ code: 'short_lead', file: row.file, message: `${row.file}: room-only lead ${row.room_only_until_s} s (protocol: 20 s) — noisier whitening reference, more spurious tonal frames` });
  }
  // In-band noise (400–900 Hz, AnalyserNode dB per bin) in the room-only lead or, failing that, the window.
  const k4 = Math.round(400 / BIN), k9 = Math.round(900 / BIN);
  const bandDb = refIdx.map(i => { let s = 0; for (let k = k4; k <= k9; k++) s += Math.pow(10, sp.spec[i * B + k] / 10); return 10 * Math.log10(s / (k9 - k4 + 1)); });
  rec.bandNoiseDb = rnd(S.median(bandDb), 1);

  if (row.experiment === 'device_check') {
    rec.device = deviceCheck(sp, score, row);
    return rec;
  }

  // Independent f0 (all non-device recordings; on empty cages it counts false tonal frames).
  const tf = tonalF0(sp, score, whiten, band), f0s = tf.map(t => t.f0);
  rec.f0 = { tonalFrames: tf.length, tonalFraction: rnd(tf.length / score.length, 4),
             median: rnd(S.median(f0s), 2), p25: rnd(S.quantile(f0s, 0.25), 2), p75: rnd(S.quantile(f0s, 0.75), 2) };
  // One species and sex in a cage spreads f0 by a few %; an IQR spanning > 25 %
  // means insects of different pitch (sexes, species) or a harmonic picked
  // where the fundamental is weak.
  if (tf.length >= ctx.minTonal && rec.f0.p75 / rec.f0.p25 > 1.25) {
    warn({ code: 'f0_spread', file: row.file, message: `${row.file}: f0 IQR ${rec.f0.p25}–${rec.f0.p75} Hz — insects of different pitch (mixed sexes or species), or a harmonic picked where the fundamental is weak` });
  }
  if (rec.whitening === 'scoring_window' && LAB_INSECTS.has(row.experiment) && row.n_mosquitoes > 0) {
    warn({ code: 'self_whitened', file: row.file, message: `${row.file}: no room-only lead and no matched empty control — whitened by its own window, so an insect audible for most of it is whitened away (few tonal frames, biased f0)` });
  }

  // Engine, as tools/real drives it.
  const lat = Number.isFinite(row.lat) ? row.lat : null, lng = Number.isFinite(row.lng) ? row.lng : null;
  rec.levels = {};
  for (const level of levels) {
    const frames = R.analyse(y, { level, lat, lng, eng, exclude: [[0, row.score_from_s], [scoreTo, 1e12]] });
    const evs = appEvents(frames, app);
    const live = frames.filter(f => !f.excl && !f.cal);
    const detF0 = live.flatMap(f => f.dets.filter(d => d.conf >= app.CONF_MIN).map(d => d.f0)).filter(Number.isFinite);
    rec.levels[level] = { events: evs.length, shared: evs.filter(e => e.shared).length,
                          firstDetectionS: evs.length ? rnd(evs[0].t - row.score_from_s, 2) : null,
                          lockedFraction: rnd(live.filter(f => f.dets.some(d => d.conf >= app.CONF_MIN)).length / (live.length || 1), 4),
                          engineF0: rnd(S.median(detF0), 2), genera: countBy(evs.map(e => e.genus)) };
  }
  return rec;
}

function countBy(a) { const o = {}; for (const v of a) o[v] = (o[v] || 0) + 1; return Object.fromEntries(Object.entries(o).sort()); }

// Steady test tone: level of the tone (±2 bins summed) over the window. A
// recorder with noise suppression fades a steady tone; AGC moves its level.
function deviceCheck(sp, score, row) {
  const { spec, B } = sp;
  const kA = Math.max(3, Math.round(150 / BIN)), kB = B - 3;
  const medPow = (k) => S.median(score.map(i => Math.pow(10, spec[i * B + k] / 10)));
  let k0;
  if (Number.isFinite(row.tone_hz) && row.tone_hz / BIN < kB) {
    const c = Math.round(row.tone_hz / BIN); let bp = -1;
    for (let k = Math.max(kA, c - 3); k <= Math.min(kB, c + 3); k++) { const v = medPow(k); if (v > bp) { bp = v; k0 = k; } }
  } else {
    let bp = -1;
    for (let k = kA; k <= Math.min(kB, Math.round(2000 / BIN)); k++) { const v = medPow(k); if (v > bp) { bp = v; k0 = k; } }
  }
  const lvl = score.map(i => { let s = 0; for (let k = k0 - 2; k <= k0 + 2; k++) s += Math.pow(10, spec[i * B + k] / 10); return { t0: frameStart(i), t1: frameEnd(i), db: 10 * Math.log10(s) }; });
  const t0 = lvl[0].t0, t1 = lvl[lvl.length - 1].t1;
  const first = lvl.filter(l => l.t0 < t0 + 5).map(l => l.db), last = lvl.filter(l => l.t1 > t1 - 5).map(l => l.db);
  const all = lvl.map(l => l.db);
  const drift = S.median(last) - S.median(first), spread = S.quantile(all, 0.95) - S.quantile(all, 0.05);
  return { toneHz: rnd(k0 * BIN, 1), levelDb: rnd(S.median(all), 2), driftDb: rnd(drift, 2), spreadDb: rnd(spread, 2),
           steady: Math.abs(drift) <= 3 && spread <= 6 };
}

// ══ Across recordings ═════════════════════════════════════════════════════
const trialKey = (r) => `${r.session_id}/${r.trial_id}`;
function groupBy(a, key) { const m = new Map(); for (const v of a) { const k = key(v); if (!m.has(k)) m.set(k, []); m.get(k).push(v); } return m; }
const sortedKeys = (m) => [...m.keys()].sort();

// Was the insect flying during a range trial? Evidence: the observer saw flight,
// or the trial's reference recorder heard ≥ minRefTonal tonal frames.
function flightEvidence(recs, { minRefTonal }) {
  const byTrial = groupBy(recs.filter(r => r.row.experiment === 'range' && r.row.n_mosquitoes > 0), r => trialKey(r.row));
  const out = new Map(), conflicts = [];
  let any = false;
  for (const [k, rs] of byTrial) {
    const obs = rs.map(r => r.row.flight_observed).filter(Boolean);
    const observed = obs.includes('yes') ? 'yes' : obs.includes('no') ? 'no' : obs.length ? 'unknown' : null;
    const refs = rs.filter(r => r.row.role === 'reference' && r.f0);
    const refFlight = refs.length ? refs.some(r => r.f0.tonalFrames >= minRefTonal) : null;
    if (observed === 'yes' || observed === 'no' || refFlight !== null) any = true;
    if (observed === 'no' && refFlight === true) conflicts.push(k);
    out.set(k, { observed, refFlight, evaluable: observed === 'yes' || refFlight === true });
  }
  if (!any) for (const v of out.values()) v.evaluable = true;   // no evidence recorded anywhere: keep all, warn
  return { byTrial: out, noEvidence: !any && out.size > 0, conflicts };
}

function rangeAnalysis(recs, levels, evid) {
  const rows = recs.filter(r => r.levels && r.row.experiment === 'range' && r.row.role === 'test' && r.row.n_mosquitoes > 0);
  const out = [];
  for (const level of levels) {
    const groups = groupBy(rows, r => `${r.row.phone_model}|${r.row.background}`);
    for (const k of sortedKeys(groups)) {
      const rs = groups.get(k), [phoneModel, background] = k.split('|');
      const ev = rs.filter(r => evid.byTrial.get(trialKey(r.row)).evaluable);
      const byD = groupBy(ev, r => r.row.distance_cm);
      const byDistance = [...byD.keys()].sort((a, b) => a - b).map(d => {
        const g = byD.get(d), kk = g.filter(r => r.levels[level].events > 0).length, w = S.wilson(kk, g.length);
        return { distanceCm: d, trials: g.length, detected: kk, p: rnd(w.p, 4), lo: rnd(w.lo, 4), hi: rnd(w.hi, 4),
                 medianFirstDetectionS: rnd(S.median(g.map(r => r.levels[level].firstDetectionS).filter(Number.isFinite)), 1) };
      });
      const res = { level, phoneModel, background, phones: [...new Set(rs.map(r => r.row.phone_id))].sort(),
                    recordings: rs.length, evaluable: ev.length, excluded: rs.length - ev.length, byDistance, fit: null };
      if (byDistance.length >= 2) {
        const f = S.d50Profile(ev.map(r => Math.log(r.row.distance_cm)), ev.map(r => (r.levels[level].events > 0 ? 1 : 0)));
        const dmin = byDistance[0].distanceCm, dmax = byDistance[byDistance.length - 1].distanceCm;
        res.fit = { b0: rnd(f.b0, 4), b1PerLnCm: rnd(f.b1, 4), oddsRatioPerDoubling: rnd(Math.exp(f.b1 * Math.LN2), 4),
                    converged: f.converged, declines: f.declines,
                    d50Cm: f.x50 === null ? null : rnd(Math.exp(f.x50), 1),
                    d50Lo: f.lo === null ? null : rnd(Math.exp(f.lo), 1), d50Hi: f.hi === null ? null : rnd(Math.exp(f.hi), 1),
                    extrapolated: f.x50 !== null && (Math.exp(f.x50) < dmin || Math.exp(f.x50) > dmax) };
      }
      out.push(res);
    }
  }
  return out;
}

function rateRows(recs, levels, filter, keyOf, keyNames) {
  const rows = recs.filter(r => r.levels && filter(r));
  const out = [];
  for (const level of levels) {
    const groups = groupBy(rows, keyOf);
    for (const k of sortedKeys(groups)) {
      const rs = groups.get(k), ev = rs.reduce((s, r) => s + r.levels[level].events, 0);
      const hours = rs.reduce((s, r) => s + r.window.seconds, 0) / 3600, ci = S.poissonCI(ev);
      const anyW = S.wilson(rs.filter(r => r.levels[level].events > 0).length, rs.length);
      out.push({ level, ...Object.fromEntries(keyNames.map((n, i) => [n, k.split('|')[i]])), recordings: rs.length,
                 hours: rnd(hours, 4), events: ev, perHour: rnd(ev / hours, 3), perHourLo: rnd(ci.lo / hours, 3), perHourHi: rnd(ci.hi / hours, 3),
                 withEvent: rs.filter(r => r.levels[level].events > 0).length, pAny: rnd(anyW.p, 4), pAnyLo: rnd(anyW.lo, 4), pAnyHi: rnd(anyW.hi, 4) });
    }
  }
  return out;
}

const windClass = (w) => (!Number.isFinite(w) ? 'unknown' : w < 1 ? 'calm (<1 m/s)' : w <= 3 ? 'light (1–3 m/s)' : 'windy (>3 m/s)');
function ztHours(row) {
  const s = row._times.start_time, l = row._times.lights_on;
  return Number.isFinite(s) && Number.isFinite(l) ? ((s - l + 1440) % 1440) / 60 : null;
}

// Trial-level f0 units: mean of ln(median f0) over the trial's recordings with
// enough tonal frames (all phones of a trial heard the same insects).
function f0Trials(recs, { minTonal, f0From }) {
  const ok = recs.filter(r => r.f0 && r.f0.tonalFrames >= minTonal && LAB_INSECTS.has(r.row.experiment) && r.row.n_mosquitoes > 0);
  const byTrial = groupBy(ok.filter(r => f0From.includes(r.row.experiment)), r => trialKey(r.row));
  const trials = [];
  for (const k of sortedKeys(byTrial)) {
    const rs = byTrial.get(k), r0 = rs[0].row;
    const T = S.mean(rs.map(r => r.row.temp_c).filter(Number.isFinite));
    const rh = S.mean(rs.map(r => r.row.rh_pct).filter(Number.isFinite)), p = S.mean(rs.map(r => r.row.pressure_hpa).filter(Number.isFinite));
    trials.push({ key: k, session: r0.session_id, cage: r0.cage_id ? `${r0.session_id}/${r0.cage_id}` : k, colony: r0.colony, sex: r0.sex,
                  species: r0.species, T, rh, p, zt: ztHours(r0), age: r0.age_days, fed: r0.fed_status, recordings: rs.length,
                  lnf0: S.mean(rs.map(r => Math.log(r.f0.median))) });
  }
  return trials;
}

function coefTable(names, fit, bootVals, cr) {
  return names.map((name, j) => {
    const bv = bootVals.map(v => v[j]);
    return { term: name, estimate: fit.beta[j], seOls: fit.se[j], seCr1: cr ? cr.se[j] : null,
             lo: bv.length ? S.quantile(bv, 0.025) : null, hi: bv.length ? S.quantile(bv, 0.975) : null };
  });
}
const pct = (b) => (b === null || b === undefined ? null : 100 * (Math.exp(b) - 1));

function colonyModel(trials, { refColony, boot, seed, warn }) {
  const res = { trials: trials.length };
  const colonies = [...new Set(trials.map(t => t.colony))].sort();
  const sexes = [...new Set(trials.map(t => t.sex))].sort();
  if (!trials.length) return { ...res, note: 'no colony trials with enough tonal frames' };
  const ref = refColony && colonies.includes(refColony) ? refColony : colonies[0];
  const others = colonies.filter(c => c !== ref);
  const Ts = trials.map(t => t.T);
  const tRange = Math.max(...Ts) - Math.min(...Ts);
  const useSex = sexes.length > 1, useT = tRange >= 1;
  const design = (t) => [1, ...others.map(c => (t.colony === c ? 1 : 0)), ...(useSex ? [t.sex === 'male' ? 1 : 0] : []), ...(useT ? [t.T - T_REF] : [])];
  const names = ['intercept', ...others.map(c => `colony ${c} vs ${ref}`), ...(useSex ? ['male vs female'] : []), ...(useT ? ['temperature (per °C)'] : [])];
  Object.assign(res, { referenceColony: ref, colonies, sexes, temperatureRangeC: rnd(tRange, 2), terms: names,
                       clusters: new Set(trials.map(t => t.cage)).size, sessions: new Set(trials.map(t => t.session)).size });
  if (!useT) res.temperatureNote = `temperature spans only ${tRange.toFixed(1)} °C: its coefficient is not estimable (repeat sessions at other room temperatures)`;
  const fit = S.ols(trials.map(design), trials.map(t => t.lnf0));
  if (!fit) return { ...res, note: 'design is rank-deficient (too few trials for the terms, or a colony × sex cell drives a term alone)' };
  const cr = S.cr1(trials.map(design), fit.resid, fit.XtXinv, trials.map(t => t.cage));
  const bs = S.clusterBootstrap(trials, { clusterOf: t => t.cage, stratumOf: t => `${t.colony}|${t.sex}`, B: boot, seed,
    stat: (smp) => { const f = S.ols(smp.map(design), smp.map(t => t.lnf0)); return f ? f.beta : null; } });
  const coef = coefTable(names, fit, bs.values, cr);
  res.residualSd = rnd(Math.sqrt(fit.sigma2), 5);
  res.bootstrap = { B: boot, seed, kept: bs.values.length, failed: bs.failed, clusterUnit: 'cage (session/cage_id)', strata: 'colony × sex' };
  res.coefficients = coef.map(c => ({ term: c.term, estimate: rnd(c.estimate, 6), seOls: rnd(c.seOls, 6), seCr1Cage: rnd(c.seCr1, 6), bootLo: rnd(c.lo, 6), bootHi: rnd(c.hi, 6) }));
  res.colonyEffects = coef.filter(c => c.term.startsWith('colony ')).map(c => ({ term: c.term, percent: rnd(pct(c.estimate), 3), lo: rnd(pct(c.lo), 3), hi: rnd(pct(c.hi), 3) }));
  const tc = coef.find(c => c.term.startsWith('temperature'));
  if (tc) res.temperature = { percentPerC: rnd(pct(tc.estimate), 3), lo: rnd(pct(tc.lo), 3), hi: rnd(pct(tc.hi), 3), lnPerC: rnd(tc.estimate, 6) };
  const sx = coef.find(c => c.term === 'male vs female');
  if (sx) res.maleFemaleRatio = { ratio: rnd(Math.exp(sx.estimate), 4), lo: rnd(Math.exp(sx.lo), 4), hi: rnd(Math.exp(sx.hi), 4) };
  // Cluster counts: bootstrap and CR1 need clusters; with few, intervals are too narrow.
  const perStratum = [...groupBy(trials, t => `${t.colony} ${t.sex}`)].map(([k, ts]) => [k, new Set(ts.map(t => t.cage)).size]);
  const few = perStratum.filter(([, n]) => n < 5);
  if (few.length) warn({ code: 'few_clusters', message: `colony comparison: fewer than 5 cages in ${few.map(([k, n]) => `${k} (${n})`).join(', ')} — cluster-bootstrap and CR1 intervals are too narrow with so few cages; treat them as optimistic` });
  res.betaT = tc ? tc.estimate : null;

  // Sensitivity 1: session fixed effects (colony contrast within sessions).
  const sessions = [...new Set(trials.map(t => t.session))].sort();
  if (sessions.length > 1) {
    const dS = (t) => [...design(t), ...sessions.slice(1).map(s => (t.session === s ? 1 : 0))];
    const f2 = S.ols(trials.map(dS), trials.map(t => t.lnf0));
    if (f2) {
      const c2 = S.cr1(trials.map(dS), f2.resid, f2.XtXinv, trials.map(t => t.cage));
      res.withSessionEffects = names.slice(1).map((n, j) => {
        const b = f2.beta[j + 1], se = c2 ? c2.se[j + 1] : f2.se[j + 1];
        return { term: n, estimate: rnd(b, 6), se: rnd(se, 6), percent: rnd(pct(b), 3), approxLo: rnd(pct(b - S.Z975 * se), 3), approxHi: rnd(pct(b + S.Z975 * se), 3) };
      });
    }
  }
  // Sensitivity 2: air density instead of temperature (needs RH and station pressure on every trial).
  if (trials.every(t => Number.isFinite(t.rh) && Number.isFinite(t.p))) {
    const rho0 = S.airDensity(T_REF, 50, 1013.25);
    const lr = trials.map(t => Math.log(S.airDensity(t.T, t.rh, t.p) / rho0));
    const sdLr = Math.sqrt(S.mean(lr.map(v => (v - S.mean(lr)) ** 2)));
    const corr = pearson(Ts, lr);
    const dD = (t, i) => [1, ...others.map(c => (t.colony === c ? 1 : 0)), ...(useSex ? [t.sex === 'male' ? 1 : 0] : []), lr[i]];
    const f3 = sdLr > 0.002 ? S.ols(trials.map(dD), trials.map(t => t.lnf0)) : null;
    res.airDensity = { sdLnRho: rnd(sdLr, 5), corrWithTemperature: rnd(corr, 4) };
    if (f3) {
      const idx = new Map(trials.map((t, i) => [t, i]));
      const b3 = S.clusterBootstrap(trials, { clusterOf: t => t.cage, stratumOf: t => `${t.colony}|${t.sex}`, B: boot, seed,
        stat: (smp) => { const f = S.ols(smp.map(t => dD(t, idx.get(t))), smp.map(t => t.lnf0)); return f ? f.beta : null; } });
      const j = f3.beta.length - 1, bv = b3.values.map(v => v[j]);
      res.airDensity.elasticity = rnd(f3.beta[j], 4);
      res.airDensity.lo = rnd(S.quantile(bv, 0.025), 4);
      res.airDensity.hi = rnd(S.quantile(bv, 0.975), 4);
      res.airDensity.note = Math.abs(corr) > 0.9 ? 'temperature and air density are nearly collinear here: the data cannot tell them apart (vary pressure, e.g. sites at different altitudes)' : null;
    } else res.airDensity.note = 'air density barely varies: elasticity not estimable';
  }
  return res;
}

function pearson(a, b) {
  const ma = S.mean(a), mb = S.mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : null;
}

function f0Tables(trials, betaT, tempCoefApp) {
  const slope = Number.isFinite(betaT) ? betaT : Math.log(1 + tempCoefApp);
  const g = groupBy(trials, t => `${t.colony}|${t.sex}`);
  return sortedKeys(g).map(k => {
    const ts = g.get(k), f = ts.map(t => Math.exp(t.lnf0)), Tm = ts.map(t => t.T).filter(Number.isFinite);
    const std = ts.filter(t => Number.isFinite(t.T)).map(t => t.lnf0 - slope * (t.T - T_REF));
    return { colony: k.split('|')[0], sex: k.split('|')[1], trials: ts.length, cages: new Set(ts.map(t => t.cage)).size,
             medianHz: rnd(S.median(f), 1), p25Hz: rnd(S.quantile(f, 0.25), 1), p75Hz: rnd(S.quantile(f, 0.75), 1),
             meanTempC: rnd(S.mean(Tm), 2), f0At26Hz: std.length ? rnd(Math.exp(S.mean(std)), 1) : null,
             slopeSource: Number.isFinite(betaT) ? 'fitted' : 'app assumption' };
  });
}

function balance(trials) {
  const g = groupBy(trials, t => t.colony);
  return sortedKeys(g).map(c => {
    const ts = g.get(c), T = ts.map(t => t.T).filter(Number.isFinite), zt = ts.map(t => t.zt).filter(Number.isFinite), age = ts.map(t => t.age).filter(Number.isFinite);
    return { colony: c, trials: ts.length, sessions: new Set(ts.map(t => t.session)).size,
             meanTempC: rnd(S.mean(T), 2), sdTempC: T.length > 1 ? rnd(Math.sqrt(S.mean(T.map(v => (v - S.mean(T)) ** 2))), 2) : null,
             meanZtH: rnd(S.mean(zt), 2), meanAgeDays: rnd(S.mean(age), 2), fed: countBy(ts.map(t => t.fed || 'missing')) };
  });
}

// Each phone's f0 relative to the other phones that recorded the same trial.
function phoneBias(recs, minTonal) {
  const ok = recs.filter(r => r.f0 && r.f0.tonalFrames >= minTonal && LAB_INSECTS.has(r.row.experiment) && r.row.n_mosquitoes > 0);
  const dev = [];
  for (const rs of groupBy(ok, r => trialKey(r.row)).values()) {
    if (rs.length < 2) continue;
    const m = S.mean(rs.map(r => Math.log(r.f0.median)));
    for (const r of rs) dev.push({ phone: r.row.phone_id, model: r.row.phone_model, d: 100 * (Math.log(r.f0.median) - m) });
  }
  const g = groupBy(dev, d => `${d.phone}|${d.model}`);
  const bias = sortedKeys(g).map(k => {
    const v = g.get(k).map(d => d.d);
    return { phone: k.split('|')[0], phoneModel: k.split('|')[1], trials: v.length, medianPercent: rnd(S.median(v), 3),
             p25: rnd(S.quantile(v, 0.25), 3), p75: rnd(S.quantile(v, 0.75), 3) };
  });
  // Engine-reported f0 vs the independent estimate, same recording.
  const eg = groupBy(ok.filter(r => r.levels && Object.values(r.levels).some(l => Number.isFinite(l.engineF0))), r => r.row.phone_model);
  const engine = sortedKeys(eg).map(k => {
    const v = eg.get(k).map(r => { const l = Object.values(r.levels).find(q => Number.isFinite(q.engineF0)); return 100 * Math.log(l.engineF0 / r.f0.median); });
    return { phoneModel: k, recordings: v.length, medianPercent: rnd(S.median(v), 3), p25: rnd(S.quantile(v, 0.25), 3), p75: rnd(S.quantile(v, 0.75), 3) };
  });
  return { bias, engine };
}

// ══ Driver ════════════════════════════════════════════════════════════════
function sha256(file) { return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'); }

function runLab(opts) {
  const o = { levels: [3], band: [250, 1100], minTonal: 10, minRefTonal: 10, boot: 2000, seed: 1, f0From: ['colony'],
              refColony: null, skipMissing: false, validateOnly: false, root: null, log: () => {},
              ...Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)) };
  if (![o.minTonal, o.minRefTonal, o.boot, o.seed].every(Number.isInteger) || o.boot < 0) throw new LabError('--min-tonal, --min-ref-tonal, --boot and --seed must be whole numbers');
  const dir = path.resolve(o.dir), metaFile = path.resolve(o.meta || path.join(dir, 'metadata.csv'));
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) throw new LabError(`recordings folder not found: ${dir}`);
  if (!o.levels.length || o.levels.some(l => !Number.isInteger(l) || l < 0 || l > 5)) throw new LabError('--levels must be integers 0…5');
  if (!(o.band[0] >= 100 && o.band[1] > o.band[0] && o.band[1] <= 2000)) throw new LabError('--f0-band must be lo,hi with 100 ≤ lo < hi ≤ 2000 Hz');
  const md = loadMetadata(metaFile, dir, { skipMissing: o.skipMissing });
  const warnings = [...md.warnings];
  const warn = (w) => warnings.push(w);
  const root = o.root ? path.resolve(o.root) : ROOT;
  const eng = o.validateOnly ? null : H.loadEngine(o.root ? { root } : {});
  const app = appConstants(root);
  const tempCoefApp = eng && eng.WINGBEAT_MODEL ? eng.WINGBEAT_MODEL.TEMP_COEF : 0.015;
  // Two passes: empty controls first (their per-bin medians whiten recordings
  // of the same session, phone and background that have no room-only lead).
  const ctx = { dir, eng, app, levels: o.levels, band: o.band, minTonal: o.minTonal, validateOnly: o.validateOnly, controls: new Map() };
  const recs = new Array(md.rows.length), recWarn = md.rows.map(() => []);
  let count = 0;
  const one = (row, i) => {
    if (row._skip) { recs[i] = { file: row.file, row, skipped: row._skip }; return; }
    const t0 = Date.now();
    recs[i] = analyseRecording(row, { ...ctx, warn: (w) => recWarn[i].push(w) });
    o.log(`[${++count}/${md.rows.length}] ${row.file} ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  };
  md.rows.forEach((row, i) => { if (isControl(row)) one(row, i); });
  md.rows.forEach((row, i) => {
    const r = recs[i];
    if (r && r._med && !ctx.controls.has(controlKey(row))) ctx.controls.set(controlKey(row), { file: row.file, med: r._med });
  });
  md.rows.forEach((row, i) => { if (!isControl(row)) one(row, i); });
  for (const r of recs) delete r._med;
  for (const ws of recWarn) warnings.push(...ws);
  const done = recs.filter(r => !r.skipped);
  const report = {
    tool: 'tools/real/lab.js', schemaColumns: COLUMNS.length,
    engine: { files: o.validateOnly ? null : Object.fromEntries(['js/species.js', 'js/detector.js'].map(f => [f, sha256(path.join(root, f))])),
              confMin: app.CONF_MIN, confUpload: app.CONF_UPLOAD, sameInsectWindowS: app.LOCAL_CD_S, reacquireTol: app.REACQUIRE_TOL, constantsFrom: app.source,
              tempCoefAssumed: tempCoefApp, tRefC: T_REF },
    settings: { levels: o.levels, f0BandHz: o.band, minTonalFrames: o.minTonal, minReferenceTonalFrames: o.minRefTonal,
                bootstrap: o.boot, seed: o.seed, f0From: o.f0From, referenceColony: o.refColony, validateOnly: o.validateOnly },
    input: { metadata: path.basename(metaFile), rows: md.rows.length, analysed: done.length,
             skipped: recs.filter(r => r.skipped).map(r => ({ file: r.file, reason: r.skipped })),
             sessions: [...new Set(md.rows.map(r => r.session_id))].sort(), phones: [...new Set(md.rows.map(r => `${r.phone_id} (${r.phone_model})`))].sort(),
             byExperiment: countBy(md.rows.map(r => r.experiment)) },
    warnings,
  };
  if (o.validateOnly) {
    report.recordings = recs.map(r => ({ file: r.file, skipped: r.skipped || null, wav: r.wav || null, window: r.window || null }));
    return { report, markdown: renderMarkdown(report) };
  }
  const evid = flightEvidence(done, o);
  if (evid.noEvidence) warn({ code: 'no_flight_evidence', message: 'range trials: no flight_observed and no reference recorder anywhere — every trial was counted as if the mosquito flew; resting insects then look like misses at every distance' });
  for (const k of evid.conflicts) warn({ code: 'flight_conflict', message: `range trial ${k}: observer wrote 'no' flight but the reference recorder heard a tone; counted as evaluable` });
  report.range = rangeAnalysis(done, o.levels, evid);
  report.rangeEvidence = { trials: evid.byTrial.size, evaluable: [...evid.byTrial.values()].filter(v => v.evaluable).length, rule: evid.noEvidence ? 'all trials (no evidence recorded)' : `observer 'yes' OR reference recorder ≥ ${o.minRefTonal} tonal frames` };
  report.falseAlarms = rateRows(done, o.levels, r => LAB_INSECTS.has(r.row.experiment) && r.row.n_mosquitoes === 0,
                                r => `${r.row.phone_model}|${r.row.background}`, ['phoneModel', 'background']);
  report.freeFlight = rateRows(done, o.levels, r => r.row.experiment === 'free_flight' && r.row.n_mosquitoes > 0,
                               r => `${r.row.phone_model}|${r.row.background}`, ['phoneModel', 'background']);
  report.outdoor = rateRows(done, o.levels, r => r.row.experiment === 'outdoor',
                            r => `${r.row.site_type}|${windClass(r.row.wind_ms)}`, ['siteType', 'wind']);
  report.outdoorSources = outdoorSources(done, o.levels[0]);
  report.deviceCheck = deviceSummary(done);
  for (const d of report.deviceCheck.filter(d => !d.steady)) warn({ code: 'not_steady', file: d.file, message: `${d.file}: the steady test tone drifted ${d.driftDb} dB (5–95 % spread ${d.spreadDb} dB) — noise suppression or automatic gain may be ON in ${d.recorderApp} on ${d.phoneModel}` });
  const trials = f0Trials(done, o);
  const noT = trials.filter(t => !Number.isFinite(t.T));
  if (noT.length) warn({ code: 'missing_covariate', column: 'temp_c', message: `colony comparison: ${noT.length} trial(s) without temp_c left out of the temperature-adjusted model: ${noT.slice(0, 4).map(t => t.key).join(', ')}` });
  const tModel = trials.filter(t => Number.isFinite(t.T) && (t.sex === 'female' || t.sex === 'male'));
  const mixed = trials.filter(t => t.sex === 'mixed');
  if (mixed.length) warn({ code: 'mixed_sex', message: `${mixed.length} mixed-sex trial(s) left out of the f0 model (male and female wingbeats differ by ≈ 1.3–1.6×)` });
  const model = colonyModel(tModel, { refColony: o.refColony, boot: o.boot, seed: o.seed, warn });
  report.f0 = {
    perRecording: done.filter(r => r.f0).map(r => ({ file: r.file, experiment: r.row.experiment, phone: r.row.phone_id, colony: r.row.colony, sex: r.row.sex,
                                                     nMosquitoes: r.row.n_mosquitoes, tempC: r.row.temp_c, whitening: r.whitening, ...r.f0 })),
    byColonySex: f0Tables(trials.filter(t => t.sex !== 'mixed'), model.betaT, tempCoefApp),
    model: { ...model, betaT: undefined },
    balance: balance(tModel),
    ...phoneBias(done, o.minTonal),
  };
  const quiet = done.filter(r => r.f0 && r.row.n_mosquitoes === 0 && r.f0.tonalFrames >= o.minTonal);
  if (quiet.length) warn({ code: 'tonal_in_control', message: `${quiet.length} empty-cage/empty-room recording(s) contain ≥ ${o.minTonal} tonal frames (an escaped insect, or a tonal background): ${quiet.slice(0, 4).map(r => r.file).join(', ')}` });
  report.recordings = recs.map(r => ({ file: r.file, session: r.row.session_id, trial: r.row.trial_id, phone: r.row.phone_id, phoneModel: r.row.phone_model,
                                       experiment: r.row.experiment, role: r.row.role, distanceCm: r.row.distance_cm, background: r.row.background,
                                       skipped: r.skipped || null, wav: r.wav || null, window: r.window || null, whitening: r.whitening || null,
                                       whiteningControl: r.whiteningControl || null,
                                       bandNoiseDb: r.bandNoiseDb ?? null, levels: r.levels || null, f0: r.f0 || null, device: r.device || null }));
  return { report, markdown: renderMarkdown(report) };
}

function deviceSummary(done) {
  const rs = done.filter(r => r.device);
  const byTrial = groupBy(rs, r => trialKey(r.row));
  const out = [];
  for (const k of sortedKeys(byTrial)) {
    const g = byTrial.get(k), m = S.mean(g.map(r => r.device.levelDb));
    for (const r of g.sort((a, b) => (a.row.phone_id < b.row.phone_id ? -1 : 1))) {
      out.push({ trial: k, file: r.file, phone: r.row.phone_id, phoneModel: r.row.phone_model, recorderApp: r.row.recorder_app,
                 ...r.device, relativeLevelDb: g.length > 1 ? rnd(r.device.levelDb - m, 2) : null });
    }
  }
  return out;
}

function outdoorSources(done, level) {
  const rs = done.filter(r => r.row.experiment === 'outdoor' && r.levels);
  const tags = new Map();
  for (const r of rs) for (const s of r.row.other_sources || []) {
    if (!tags.has(s)) tags.set(s, { source: s, recordings: 0, withEvent: 0 });
    const t = tags.get(s); t.recordings++; if (r.levels[level].events > 0) t.withEvent++;
  }
  return [...tags.values()].sort((a, b) => (a.source < b.source ? -1 : 1));
}

// ══ Markdown ══════════════════════════════════════════════════════════════
const f = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(d));
const sgn = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : (v >= 0 ? '+' : '') + v.toFixed(d));
const table = (head, rows) => [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`, ...rows.map(r => `| ${r.join(' | ')} |`)].join('\n');

function renderMarkdown(rep) {
  const L = [];
  L.push('# MosquitoNet lab / field recordings — analysis report', '');
  L.push(`Generated by \`${rep.tool}\` from \`${rep.input.metadata}\`: ${rep.input.rows} recording(s) listed, ${rep.input.analysed} analysed` +
         `${rep.input.skipped.length ? `, ${rep.input.skipped.length} skipped` : ''}. Sessions: ${rep.input.sessions.join(', ')}.`, '');
  if (rep.engine.files) {
    L.push(`Engine: the unmodified \`js/species.js\` + \`js/detector.js\` (sha256 ${Object.values(rep.engine.files).map(h => h.slice(0, 12)).join(' / ')}), ` +
           `driven as \`tools/real/realdata.js\` drives it (44.1 kHz, 8192-point frames, hop 4096, 2 s calibration). A detection EVENT is counted as the app counts it ` +
           `(${rep.engine.confMin > 0 ? `new event at confidence ≥ ${rep.engine.confMin}` : 'every detection starts or joins an event'}; same insect if re-acquired within ±${rnd(100 * rep.engine.reacquireTol, 1)} % of its wingbeat within ${rep.engine.sameInsectWindowS} s; shared once its confidence reaches ${rep.engine.confUpload}; constants from ${rep.engine.constantsFrom}). ` +
           `Sensitivity level(s): ${rep.settings.levels.join(', ')}.`, '');
  }
  L.push('Phones: ' + rep.input.phones.join(', ') + '.', '');
  if (rep.settings.validateOnly) L.push('**Validate-only run**: metadata and audio files were checked; no analysis was run.', '');

  L.push('## Data-quality warnings', '');
  if (!rep.warnings.length) L.push('None.', '');
  else {
    const g = groupBy(rep.warnings, w => w.code);
    for (const k of sortedKeys(g)) {
      const ws = g.get(k);
      L.push(`- **${k}** (${ws.length})`);
      for (const w of ws.slice(0, 8)) L.push(`  - ${w.message.split('\n').join('\n    ')}`);
      if (ws.length > 8) L.push(`  - … ${ws.length - 8} more (see the JSON report)`);
    }
    L.push('');
  }
  if (rep.input.skipped.length) {
    L.push('Skipped recordings:', '', table(['File', 'Reason'], rep.input.skipped.map(s => [s.file, s.reason])), '');
  }
  if (rep.settings.validateOnly) return L.join('\n') + '\n';

  if (rep.deviceCheck.length) {
    L.push('## Recorder check (steady test tone)', '',
      'A recorder with noise suppression fades a steady tone within seconds; automatic gain moves its level. Steady = drift ≤ 3 dB and 5–95 % spread ≤ 6 dB. ' +
      'Relative level compares phones that recorded the same tone at the same distance (microphone sensitivity, dB).', '',
      table(['Trial', 'Phone', 'Model', 'Tone (Hz)', 'Drift (dB)', 'Spread (dB)', 'Relative level (dB)', 'Steady'],
        rep.deviceCheck.map(d => [d.trial, d.phone, d.phoneModel, f(d.toneHz, 1), sgn(d.driftDb), f(d.spreadDb), sgn(d.relativeLevelDb), d.steady ? 'yes' : '**no**'])), '');
  }

  L.push('## Detection range (caged mosquitoes at fixed distances)', '');
  L.push(`Trials with flight evidence (${rep.rangeEvidence.rule}): ${rep.rangeEvidence.evaluable} of ${rep.rangeEvidence.trials}. ` +
         'Detected = at least one detection event in the scoring window. 95 % intervals: Wilson per distance; d50 from a Firth-penalised logistic fit ' +
         'logit P = b0 + b1·ln(distance) with a profile-likelihood interval ("open" = the bound lies beyond 20× the tested range).', '');
  if (!rep.range.length) L.push('No range trials.', '');
  for (const g of rep.range) {
    L.push(`### ${g.phoneModel} — ${g.background} — level ${g.level}`, '');
    L.push(`Phones ${g.phones.join(', ')}; ${g.evaluable} evaluable of ${g.recordings} recordings.`, '');
    L.push(table(['Distance (cm)', 'Detected / trials', 'P(detect) [95 % CI]', 'Median time to first detection (s)'],
      g.byDistance.map(d => [f(d.distanceCm, 0), `${d.detected} / ${d.trials}`, `${f(d.p, 2)} [${f(d.lo, 2)}, ${f(d.hi, 2)}]`, f(d.medianFirstDetectionS, 1)])), '');
    if (g.fit) {
      if (!g.fit.declines) L.push('Fit: detection does not decline with distance in these trials — d50 not estimable.', '');
      else L.push(`Fit: **d50 = ${f(g.fit.d50Cm, 1)} cm** [${g.fit.d50Lo === null ? 'open' : f(g.fit.d50Lo, 1)}, ${g.fit.d50Hi === null ? 'open' : f(g.fit.d50Hi, 1)}]` +
                  `${g.fit.extrapolated ? ' (outside the tested distances — extrapolated)' : ''}; odds of detection × ${f(g.fit.oddsRatioPerDoubling, 3)} per doubling of distance (b1 = ${f(g.fit.b1PerLnCm, 3)} per ln cm).`, '');
    }
  }

  const rateTable = (rows, keys, heads) => table([...heads, 'Recordings', 'Hours', 'Events', 'Events/h [95 % CI]', 'Recordings with ≥ 1 event'],
    rows.map(r => [...keys.map(k => r[k]), r.recordings, f(r.hours, 3), r.events, `${f(r.perHour, 2)} [${f(r.perHourLo, 2)}, ${f(r.perHourHi, 2)}]`, `${r.withEvent} / ${r.recordings}`]));
  L.push('## False alarms (empty cage / empty room)', '', 'Exact (Garwood) Poisson 95 % intervals.', '');
  L.push(rep.falseAlarms.length ? rateTable(rep.falseAlarms, ['level', 'phoneModel', 'background'], ['Level', 'Phone model', 'Background']) : 'No negative-control recordings.', '');
  if (rep.freeFlight.length) L.push('## Free-flight room trials', '', rateTable(rep.freeFlight, ['level', 'phoneModel', 'background'], ['Level', 'Phone model', 'Background']), '');
  if (rep.outdoor.length) {
    L.push('## Outdoor sessions', '', 'Events per hour by site type and wind; outdoors no recording is a guaranteed negative.', '',
      rateTable(rep.outdoor, ['level', 'siteType', 'wind'], ['Level', 'Site', 'Wind']), '');
    if (rep.outdoorSources.length) L.push(table(['Other source noted', 'Recordings', 'With ≥ 1 event'], rep.outdoorSources.map(s => [s.source, s.recordings, s.withEvent])), '');
  }

  const F = rep.f0, M = F.model;
  L.push('## Wingbeat frequency (independent estimator)', '');
  L.push(`Per recording: median f0 over confidently tonal frames (band ${rep.settings.f0BandHz.join('–')} Hz); a recording counts with ≥ ${rep.settings.minTonalFrames} tonal frames. ` +
         `Per trial: mean of ln f0 over its recordings. Experiments used: ${rep.settings.f0From.join(', ')}.`, '');
  if (F.byColonySex.length) {
    L.push(table(['Colony', 'Sex', 'Trials', 'Cages', 'Median f0 (Hz) [IQR]', 'Mean T (°C)', 'f0 at 26 °C (Hz)'],
      F.byColonySex.map(r => [r.colony, r.sex, r.trials, r.cages, `${f(r.medianHz)} [${f(r.p25Hz)}, ${f(r.p75Hz)}]`, f(r.meanTempC, 1), `${f(r.f0At26Hz)}${r.slopeSource === 'fitted' ? '' : '*'}`])), '');
    if (F.byColonySex.some(r => r.slopeSource !== 'fitted')) L.push(`\\* standardised with the app's assumed ${f(100 * rep.engine.tempCoefAssumed, 1)} %/°C (the temperature coefficient was not estimable).`, '');
  } else L.push('No trials with enough tonal frames.', '');
  if (M.coefficients) {
    L.push('### Colony comparison: ln f0 ~ colony + sex + temperature', '');
    L.push(`OLS on ${M.trials} trials (${M.clusters} cages, ${M.sessions} session(s)); temperature centred at ${T_REF} °C. ` +
           `95 % intervals: cluster bootstrap over cages, stratified by colony × sex (B = ${M.bootstrap.B}, seed ${M.bootstrap.seed}, ${M.bootstrap.failed} degenerate resamples dropped). ` +
           `Residual SD ${f(100 * M.residualSd, 2)} % of f0.`, '');
    L.push(table(['Term', 'Estimate (ln units)', 'SE (OLS)', 'SE (CR1, cage)', 'Bootstrap 95 % CI'],
      M.coefficients.map(c => [c.term, f(c.estimate, 5), f(c.seOls, 5), f(c.seCr1Cage, 5), `[${f(c.bootLo, 5)}, ${f(c.bootHi, 5)}]`])), '');
    for (const c of M.colonyEffects) L.push(`- **${c.term}: ${sgn(c.percent, 2)} %** [${sgn(c.lo, 2)}, ${sgn(c.hi, 2)}] (temperature- and sex-adjusted)`);
    if (M.temperature) L.push(`- **Temperature: ${sgn(M.temperature.percentPerC, 2)} %/°C** [${sgn(M.temperature.lo, 2)}, ${sgn(M.temperature.hi, 2)}]; the app assumes ${f(100 * rep.engine.tempCoefAssumed, 1)} %/°C`);
    if (M.maleFemaleRatio) L.push(`- Male / female f0 ratio: ${f(M.maleFemaleRatio.ratio, 3)} [${f(M.maleFemaleRatio.lo, 3)}, ${f(M.maleFemaleRatio.hi, 3)}] (the app's male component assumes ≈ 1.42)`);
    if (M.temperatureNote) L.push(`- ${M.temperatureNote}`);
    L.push('');
    if (M.withSessionEffects) {
      L.push('Sensitivity — session fixed effects (contrasts within sessions; ≈ CI = estimate ± 1.96 CR1 SE):', '',
        table(['Term', 'Estimate (%)', '≈ 95 % CI (%)'], M.withSessionEffects.map(c => [c.term, sgn(c.percent, 2), `[${sgn(c.approxLo, 2)}, ${sgn(c.approxHi, 2)}]`])), '');
    }
    if (M.airDensity) {
      L.push(`Sensitivity — air density instead of temperature: SD of ln ρ ${f(M.airDensity.sdLnRho, 4)}, correlation with temperature ${f(M.airDensity.corrWithTemperature, 2)}` +
             `${Number.isFinite(M.airDensity.elasticity) ? `; elasticity d ln f0 / d ln ρ = ${f(M.airDensity.elasticity, 3)} [${f(M.airDensity.lo, 3)}, ${f(M.airDensity.hi, 3)}]` : ''}` +
             `${M.airDensity.note ? ` — ${M.airDensity.note}` : ''}.`, '');
    }
  } else if (M.note) L.push(`Colony model: ${M.note}.`, '');
  if (F.balance.length) {
    L.push('Balance of the colony trials (a colony difference is only credible if these match):', '',
      table(['Colony', 'Trials', 'Sessions', 'Mean T (°C)', 'SD T', 'Mean ZT (h)', 'Mean age (d)', 'Feeding'],
        F.balance.map(b => [b.colony, b.trials, b.sessions, f(b.meanTempC, 2), f(b.sdTempC, 2), f(b.meanZtH, 1), f(b.meanAgeDays, 1), Object.entries(b.fed).map(([k, v]) => `${k} ${v}`).join(', ')])), '');
  }
  if (F.bias.length) {
    L.push('### Per-phone f0 bias', '', "Each phone's ln f0 minus the mean over the phones that recorded the same trial (%). Microphones do not shift frequency; a consistent bias means a clock or processing problem.", '',
      table(['Phone', 'Model', 'Trials', 'Median bias (%)', 'IQR (%)'], F.bias.map(b => [b.phone, b.phoneModel, b.trials, sgn(b.medianPercent, 3), `[${sgn(b.p25, 3)}, ${sgn(b.p75, 3)}]`])), '');
  }
  if (F.engine.length) {
    L.push('Engine-reported f0 vs the independent estimate (same recording, %):', '',
      table(['Phone model', 'Recordings', 'Median (%)', 'IQR (%)'], F.engine.map(b => [b.phoneModel, b.recordings, sgn(b.medianPercent, 3), `[${sgn(b.p25, 3)}, ${sgn(b.p75, 3)}]`])), '');
  }
  L.push('## Recordings', '', table(['File', 'Exp.', 'Role', 'd (cm)', 'Background', 'Rate (Hz)', 'Window (s)', 'Events', 'Tonal frames', 'f0 median [IQR] (Hz)', 'Whitening'],
    rep.recordings.map(r => [r.file, r.experiment, r.role, f(r.distanceCm, 0), r.background, r.wav ? r.wav.sampleRate : '–', r.window ? f(r.window.seconds, 1) : '–',
      r.levels ? rep.settings.levels.map(l => r.levels[l].events).join('/') : '–', r.f0 ? r.f0.tonalFrames : '–',
      r.f0 && r.f0.median !== null ? `${f(r.f0.median)} [${f(r.f0.p25)}, ${f(r.f0.p75)}]` : '–', r.skipped ? `skipped: ${r.skipped}` : (r.whitening || '–')])), '');
  return L.join('\n') + '\n';
}

// ══ CLI ═══════════════════════════════════════════════════════════════════
function main(argv) {
  const a = argv.slice(2);
  const flags = new Set(['--skip-missing', '--validate-only', '--quiet', '--help', '-h']);
  const opt = {}, pos = [];
  for (let i = 0; i < a.length; i++) {
    if (flags.has(a[i])) opt[a[i]] = true;
    else if (a[i].startsWith('--')) { if (i + 1 >= a.length) { console.error(`${a[i]} needs a value`); return 2; } opt[a[i]] = a[++i]; }
    else pos.push(a[i]);
  }
  if (opt['--help'] || opt['-h'] || pos.length !== 1) {
    console.error('usage: node tools/real/lab.js <recordings-dir> [--meta metadata.csv] [--out prefix] [--levels 3] [--f0-band 250,1100]\n' +
                  '       [--min-tonal 10] [--min-ref-tonal 10] [--f0-from colony] [--ref-colony CODE] [--boot 2000] [--seed 1]\n' +
                  '       [--root <engine checkout>] [--skip-missing] [--validate-only] [--quiet]\n(docs/LAB_PROTOCOL.md)');
    return opt['--help'] || opt['-h'] ? 0 : 2;
  }
  const nums = (s) => s.split(',').map(Number);
  const dir = pos[0];
  try {
    const { report, markdown } = runLab({
      dir, meta: opt['--meta'], root: opt['--root'],
      levels: opt['--levels'] ? nums(opt['--levels']) : undefined,
      band: opt['--f0-band'] ? nums(opt['--f0-band']) : undefined,
      minTonal: opt['--min-tonal'] ? +opt['--min-tonal'] : undefined,
      minRefTonal: opt['--min-ref-tonal'] ? +opt['--min-ref-tonal'] : undefined,
      f0From: opt['--f0-from'] ? opt['--f0-from'].split(',').map(s => s.trim()) : undefined,
      refColony: opt['--ref-colony'], boot: opt['--boot'] ? +opt['--boot'] : undefined, seed: opt['--seed'] ? +opt['--seed'] : undefined,
      skipMissing: !!opt['--skip-missing'], validateOnly: !!opt['--validate-only'],
      log: opt['--quiet'] ? () => {} : (s) => process.stderr.write(s + '\n'),
    });
    const prefix = opt['--out'] || path.join(dir, opt['--validate-only'] ? 'lab-validation' : 'lab-report');
    fs.writeFileSync(`${prefix}.md`, markdown);
    fs.writeFileSync(`${prefix}.json`, JSON.stringify(report, null, 1) + '\n');
    for (const w of report.warnings.filter(q => q.code === 'not_wav')) console.error(`\n${w.message}`);
    console.error(`\n${report.input.analysed} of ${report.input.rows} recording(s) ${opt['--validate-only'] ? 'checked' : 'analysed'}, ${report.warnings.length} warning(s).\nWrote ${prefix}.md and ${prefix}.json`);
    return 0;
  } catch (e) {
    if (!(e instanceof LabError)) throw e;
    console.error(`error: ${e.message}`);
    for (const x of e.errors) console.error(`  - ${x}`);
    return 1;
  }
}

if (require.main === module) process.exitCode = main(process.argv);
module.exports = { SCHEMA, COLUMNS, EXPERIMENTS, LabError, parseCSV, loadMetadata, readWav, spectra, binMedians, tonalF0, appConstants, appEvents,
                   analyseRecording, flightEvidence, colonyModel, runLab, main, conversionHelp, ffmpegAvailable };
