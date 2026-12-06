/* MosquitoNet — room temperature for the wingbeat identifier (no DOM).
 *
 * Wingbeat frequency rises ≈ 1.5 %/°C (WINGBEAT_MODEL.TEMP_COEF), so the
 * identifier is sharper when it knows the room temperature
 * (MosquitoClassifier.setTemperature). Sources, in priority order:
 *   1. manual  — the user's "Room temperature" setting, ± ROOM_TEMP.MANUAL_SD;
 *   2. climate — the long-term (1991-2020) monthly mean outdoor temperature at
 *                the device's location (assets/climate-normals.json, bundled,
 *                looked up on the device; no request leaves the app) turned
 *                into a night-time ROOM temperature by roomTempFromMonthly();
 *   3. default — the engine's built-in N(26, 3.5²) (no setTemperature call).
 * Model, data source, licence and every assumption: docs/TEMPERATURE.md.
 *
 * Classic script, like js/species.js: top-level names are shared with the
 * page. Also loads in Node (module.exports) for tests and tools.
 */
'use strict';

// Indoor model. Assumptions, none fitted to data (docs/TEMPERATURE.md):
//  • mosquitoes are mostly heard at night, indoors, in a bedroom;
//  • an unconditioned room at night sits near the 24-h outdoor mean (thermal
//    mass and occupants buffer the night-time drop), slightly above it:
//    NIGHT_OFFSET;
//  • homes are heated where winters are cold: P(heated) is a logistic function
//    of the location's coldest monthly mean (50 % at HEAT_COLD_MID); a heated
//    bedroom is kept at ≥ HEAT_SETPOINT;
//  • a share P_COOL of rooms is air-conditioned to ≤ COOL_SETPOINT;
//  • heated / unheated and cooled / uncooled are mixed and moment-matched into
//    one Gaussian, so not knowing which kind of home inflates the SD; SD_BASE
//    covers the rest (climatology vs this house's site, this year's weather vs
//    the 30-year normal, house-to-house and room-to-room differences);
//  • the result is clamped to the engine's accepted range (T_MIN…T_MAX).
const ROOM_TEMP = {
  NIGHT_OFFSET: 1.5,        // °C above the 24-h outdoor mean (unconditioned room at night)
  HEAT_SETPOINT: 19,        // °C, heated bedroom at night
  HEAT_COLD_MID: 10,        // °C coldest-month mean at which half of homes are heated …
  HEAT_COLD_WIDTH: 3,       // … logistic width, °C (wide: this is a guess)
  COOL_SETPOINT: 26,        // °C, air-conditioned room
  P_COOL: 0.1,              // share of rooms air-conditioned when it is hotter than that
  SD_BASE: 2.5,             // °C
  SD_MAX: 6,                // °C
  MANUAL_SD: 1.0,           // °C, a room thermometer read by the user
  MANUAL_STEP: 0.5,         // °C, a manual reading is kept (and shared) to this step
  T_MIN: 10, T_MAX: 40,     // °C, accepted room temperatures (manual entries outside are refused)
  NEAR_CELLS: 2,            // a point off the land grid (coast, island) uses the nearest land cell within 2 cells (≤ 1°)
};

// Decoder for assets/climate-normals.json (tools/build_climate_data.py). Value
// of month m at a land cell = annual mean (0.5° grid) + anomaly of month m
// (2° grid, bilinear between valid block centres). Rows are strings, one
// printable character per cell: the difference from the previous land cell of
// the row (row start: from 0), character = alphabet[delta + zero]; `gap` = no
// data (sea, lakes, Antarctica). Rows are decoded on first use and cached.
// A damaged file (a bad regeneration, a corrupted cache entry) must never break
// listening: the constructor refuses one whose structure it cannot use, and a
// lookup that fails anyway returns null, so the app falls back to its default.
class ClimateNormals {
  constructor(doc) {
    if (!doc || doc.format !== 'mosquitonet-climate-1') throw new Error('unknown climate data format');
    const { alphabet, zero, gap, step, mean, anom } = doc;
    if (typeof alphabet !== 'string' || !Number.isInteger(zero) || typeof gap !== 'string' || !(step > 0) ||
        !Number.isFinite(step)) throw new Error('bad header');
    const okGrid = (g, n) => g && Number.isInteger(g.rows) && Number.isInteger(g.cols) && g.res > 0 &&
      Number.isFinite(g.lat0) && Number.isFinite(g.lng0) &&
      Array.isArray(g.data) && g.data.length === n && g.data.every(r => typeof r === 'string') &&
      Math.abs(g.rows * g.res - 180) < 1e-9 && Math.abs(g.cols * g.res - 360) < 1e-9;
    if (!okGrid(mean, mean && mean.rows) || !anom || !Array.isArray(anom.data) || anom.data.length !== 12 ||
        !anom.data.every(m => okGrid({ ...anom, data: m }, anom.rows))) throw new Error('bad grid');
    this.code = new Int16Array(128).fill(-32768);
    for (let i = 0; i < alphabet.length; i++) this.code[alphabet.charCodeAt(i)] = i - zero;
    this.gap = gap.charCodeAt(0);
    this.step = step; this.mean = mean; this.anom = anom;
    this.source = doc.source || null;
    this._rows = new Map();
  }
  static fromJSON(doc) { try { return new ClimateNormals(doc); } catch (e) { return null; } }

  _decode(key, s, cols) {
    let r = this._rows.get(key);
    if (r) return r;
    r = new Float32Array(cols).fill(NaN);
    let v = 0;
    for (let j = 0; j < s.length && j < cols; j++) {
      const c = s.charCodeAt(j);
      if (c === this.gap) continue;
      const d = c < 128 ? this.code[c] : -32768;
      if (d === -32768) continue;                      // corrupt character: treat as no data
      v += d; r[j] = v * this.step;
    }
    this._rows.set(key, r);
    return r;
  }
  _meanAt(i, j) {
    const g = this.mean;
    if (i < 0 || i >= g.rows) return NaN;
    return this._decode('m' + i, g.data[i], g.cols)[((j % g.cols) + g.cols) % g.cols];
  }
  _anomAt(m, i, j) {
    const g = this.anom;
    if (i < 0 || i >= g.rows) return NaN;
    return this._decode(`a${m}:${i}`, g.data[m][i], g.cols)[((j % g.cols) + g.cols) % g.cols];
  }

  // Nearest land cell of the 0.5° grid: the cell itself, else the closest one
  // within ROOM_TEMP.NEAR_CELLS (coasts, small islands, lake shores). null at
  // sea, near the poles and outside the data (Antarctica is not in the source).
  _cell(lat, lng) {
    if (!Number.isFinite(lat) || !Number.isFinite(lng) || lat < -90 || lat > 90) return null;
    const g = this.mean, res = g.res;
    const x = ((lng - g.lng0) % 360 + 360) % 360;
    const i0 = Math.min(g.rows - 1, Math.floor((g.lat0 - lat) / res)), j0 = Math.floor(x / res);
    if (Number.isFinite(this._meanAt(i0, j0))) return { i: i0, j: j0 };
    let best = null, bestD = Infinity;
    const R = ROOM_TEMP.NEAR_CELLS, k = Math.cos(lat * Math.PI / 180);
    for (let di = -R; di <= R; di++) {
      for (let dj = -R; dj <= R; dj++) {
        const i = i0 + di, j = j0 + dj;
        if (!Number.isFinite(this._meanAt(i, j))) continue;
        const cLat = g.lat0 - (i + 0.5) * res, cX = (j + 0.5) * res;
        const d = (cLat - lat) ** 2 + ((cX - x) * k) ** 2;
        if (d < bestD) { bestD = d; best = { i, j: ((j % g.cols) + g.cols) % g.cols }; }
      }
    }
    return best;
  }

  // The 12 monthly mean outdoor temperatures (°C, Jan…Dec) at a point, or null
  // (also when the data cannot be read there, or decodes to impossible values).
  monthly(lat, lng) {
    try {
      const m = this._monthly(lat, lng);
      return m && m.every(t => Number.isFinite(t) && t >= ClimateNormals.T_LO && t <= ClimateNormals.T_HI) ? m : null;
    } catch (e) {
      return null;
    }
  }
  _monthly(lat, lng) {
    const c = this._cell(lat, lng);
    if (!c) return null;
    const g = this.mean, a = this.anom, f = a.res / g.res;
    const base = this._meanAt(c.i, c.j);
    // Bilinear anomaly at the cell centre between 2° block centres (valid blocks only).
    const bi = (c.i + 0.5) / f - 0.5, bj = (c.j + 0.5) / f - 0.5;
    const i0 = Math.floor(bi), j0 = Math.floor(bj), fi = bi - i0, fj = bj - j0;
    const out = new Array(12);
    for (let m = 0; m < 12; m++) {
      let num = 0, den = 0;
      for (const [di, wi] of [[0, 1 - fi], [1, fi]]) {
        const ii = Math.max(0, Math.min(a.rows - 1, i0 + di));
        for (const [dj, wj] of [[0, 1 - fj], [1, fj]]) {
          const v = this._anomAt(m, ii, j0 + dj), w = wi * wj;
          if (Number.isFinite(v)) { num += v * w; den += w; }
        }
      }
      let an = den > 0 ? num / den : this._anomAt(m, Math.floor(c.i / f), Math.floor(c.j / f));
      if (!Number.isFinite(an)) an = 0;
      out[m] = base + an;
    }
    return out;
  }

  // Night-time room temperature { tempC, tempSD, outdoorC } at a point and date,
  // or null. Never throws.
  roomTemp(lat, lng, date) {
    try {
      const m = this.monthly(lat, lng);
      return m ? roomTempFromMonthly(m, date) : null;
    } catch (e) {
      return null;
    }
  }
}
// Monthly means outside this range (°C) can only come from damaged data.
ClimateNormals.T_LO = -90;
ClimateNormals.T_HI = 60;

// Outdoor climatological mean for a date: monthly means are read as mid-month
// values and interpolated linearly by day (UTC date, so no time zone is involved).
function outdoorTempForDate(monthly, date) {
  const d = date instanceof Date && Number.isFinite(date.getTime()) ? date : new Date();
  const y = d.getUTCFullYear(), mo = d.getUTCMonth();
  const days = new Date(Date.UTC(y, mo + 1, 0)).getUTCDate();
  const x = mo + (d.getUTCDate() - 0.5) / days - 0.5;   // in months, 0 = mid-January
  const m0 = Math.floor(x), f = x - m0;
  const a = monthly[(m0 + 12) % 12], b = monthly[(m0 + 13) % 12];
  return a + f * (b - a);
}

// Outdoor climatology → night-time room temperature (see ROOM_TEMP).
function roomTempFromMonthly(monthly, date) {
  if (!Array.isArray(monthly) || monthly.length !== 12 || !monthly.every(Number.isFinite)) return null;
  const R = ROOM_TEMP;
  const outdoorC = outdoorTempForDate(monthly, date);
  const free = outdoorC + R.NIGHT_OFFSET;
  const pHeat = 1 / (1 + Math.exp((Math.min(...monthly) - R.HEAT_COLD_MID) / R.HEAT_COLD_WIDTH));
  const gapH = Math.max(0, R.HEAT_SETPOINT - free), gapC = Math.max(0, free - R.COOL_SETPOINT);
  const mean = free + pHeat * gapH - R.P_COOL * gapC;
  const v = R.SD_BASE ** 2 + pHeat * (1 - pHeat) * gapH ** 2 + R.P_COOL * (1 - R.P_COOL) * gapC ** 2;
  const tempC = Math.max(R.T_MIN, Math.min(R.T_MAX, mean));
  // Clamping moves the estimate: keep the distance as extra uncertainty.
  const tempSD = Math.min(R.SD_MAX, Math.sqrt(v + (tempC - mean) ** 2));
  return { tempC, tempSD, outdoorC };
}

// A manual room temperature the app accepts (°C).
function validRoomTemp(c) {
  return typeof c === 'number' && Number.isFinite(c) && c >= ROOM_TEMP.T_MIN && c <= ROOM_TEMP.T_MAX;
}

// A manual reading as the app keeps it: to the nearest 0.5 °C (half-up, like
// the server). Finer is not needed (the reading's SD is 1 °C) and would make a
// distinctive value, e.g. 23.7, that could link one user's reports.
function roundRoomTemp(c) {
  return Math.round(c / ROOM_TEMP.MANUAL_STEP) * ROOM_TEMP.MANUAL_STEP;
}

// The temperature the identifier should use, in priority order: manual setting,
// climate of the location for the date, else null (the engine's default).
//   opts: { manualC: number|null, climate: ClimateNormals|null, lat, lng, date }
// → { tempC, tempSD, source: 'manual' | 'climate' } | null
function pickRoomTemperature({ manualC = null, climate = null, lat = null, lng = null, date = new Date() } = {}) {
  if (validRoomTemp(manualC)) return { tempC: manualC, tempSD: ROOM_TEMP.MANUAL_SD, source: 'manual' };
  if (climate && lat !== null && lng !== null) {
    const r = climate.roomTemp(lat, lng, date);
    if (r) return { tempC: r.tempC, tempSD: r.tempSD, source: 'climate' };
  }
  return null;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { ROOM_TEMP, ClimateNormals, outdoorTempForDate, roomTempFromMonthly, validRoomTemp, roundRoomTemp,
                     pickRoomTemperature };
}
