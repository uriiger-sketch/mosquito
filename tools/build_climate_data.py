#!/usr/bin/env python3
"""
Build assets/climate-normals.json — the offline climatology behind the "Auto"
room temperature of the wingbeat identifier (js/climate.js, docs/TEMPERATURE.md).

WHAT IT CONTAINS
  Long-term (1991-2020) monthly mean near-surface air temperature over land,
  computed here from the monthly series of the CPC Global Land Surface Air
  Temperature Analysis (GHCN_CAMS, version 3.01, 0.5 deg, land only,
  Antarctica not included), as distributed by NOAA PSL:
    https://downloads.psl.noaa.gov/Datasets/ghcncams/air.mon.mean.nc
    dataset page: https://psl.noaa.gov/data/gridded/data.ghcncams.html
  Citation: Fan, Y. and H. van den Dool (2008), A global monthly land surface
  air temperature analysis for 1948-present, J. Geophys. Res. 113, D01103,
  doi:10.1029/2007JD008470.
  Licence: produced by NOAA (NCEP Climate Prediction Center) — a work of the
  US Government, not subject to copyright in the US (17 U.S.C. 105). The file
  carries no usage restriction; PSL asks users to acknowledge the source and
  cite the dataset. Recorded in the output's "source" block.

ENCODING (decoded by ClimateNormals in js/climate.js)
  A month's value at a land cell = annual mean (0.5 deg) + monthly anomaly
  (2 deg block average of the same cells, bilinearly interpolated on device).
  The seasonal cycle varies smoothly in space; the annual mean carries the
  fine detail (coasts, mountains). Both are quantised to 1 deg C and stored as
  one printable character per cell — the difference from the previous land
  cell of the same row (row start: from 0), character = ALPHABET[delta + ZERO];
  a space is a cell without data (sea, lakes, Antarctica). Plain JSON, so both
  hosts (GitHub Pages and the backend) gzip it in transit: ~51 KB gzipped.
  Reconstruction error against the full 0.5 deg monthly normals: RMS 0.53,
  99th percentile 1.6 deg C (printed by this script).

USAGE
  /home/user/.mn-venv/bin/python -I tools/build_climate_data.py               # downloads ~190 MB once
  python3 tools/build_climate_data.py --source /path/to/air.mon.mean.nc       # use a local copy
  Needs numpy and netCDF4 (pip install netCDF4).
"""
import argparse, gzip, hashlib, json, os, sys, urllib.request
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'tools', '.cache')
OUT = os.path.join(ROOT, 'assets', 'climate-normals.json')
URL = 'https://downloads.psl.noaa.gov/Datasets/ghcncams/air.mon.mean.nc'
PAGE = 'https://psl.noaa.gov/data/gridded/data.ghcncams.html'
YEARS = (1991, 2020)           # WMO standard normal period
MIN_YEARS = 24                 # a month needs >= 80 % of the 30 years, else the cell is dropped
BLOCK = 4                      # anomaly grid: 4 x 0.5 deg = 2 deg
STEP = 1.0                     # quantisation, deg C
# One character per value: printable ASCII from '#' (0x23) to '~' (0x7e) without
# the backslash, so the strings need no JSON escaping. 91 symbols: delta -45..+45.
ALPHABET = ''.join(chr(c) for c in range(0x23, 0x7f) if chr(c) != '\\')
ZERO = 45
GAP = ' '


def fetch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f'downloading {URL} …', file=sys.stderr)
    tmp = path + '.part'
    with urllib.request.urlopen(URL, timeout=600) as r, open(tmp, 'wb') as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, path)


def normals(path):
    """(12, 360, 720) monthly means 1991-2020 in deg C, NaN without data; lat 89.75 → -89.75,
    lon rolled to -179.75 → 179.75."""
    import netCDF4
    ds = netCDF4.Dataset(path)
    t = netCDF4.num2date(ds.variables['time'][:], ds.variables['time'].units, only_use_cftime_datetimes=False)
    lat = np.asarray(ds.variables['lat'][:], 'f8')
    lon = np.asarray(ds.variables['lon'][:], 'f8')
    if lat.shape != (360,) or lon.shape != (720,) or lat[0] != 89.75 or lon[0] != 0.25:
        raise SystemExit(f'unexpected grid: lat {lat[:2]}…, lon {lon[:2]}…')
    air = ds.variables['air']
    air.set_auto_mask(False)
    lo, hi = air.valid_range
    s = np.zeros((12, 360, 720))
    n = np.zeros((12, 360, 720), int)
    for k, d in enumerate(t):
        if YEARS[0] <= d.year <= YEARS[1]:
            x = np.asarray(air[k], 'f8')
            ok = (x >= lo) & (x <= hi)
            s[d.month - 1][ok] += x[ok] - 273.15          # file units: K
            n[d.month - 1][ok] += 1
    clim = np.where(n >= MIN_YEARS, s / np.maximum(n, 1), np.nan)
    clim[:, ~np.isfinite(clim).all(axis=0)] = np.nan        # every month or nothing
    meta = {k: str(getattr(ds, k)) for k in ('title', 'version', 'dataset_title', 'References') if k in ds.ncattrs()}
    return np.roll(clim, 360, axis=2), meta


def encode(field):
    """2-D field (NaN = no data) → list of row strings (trailing gaps stripped)."""
    q = np.where(np.isfinite(field), np.round(field / STEP), np.nan)
    rows = []
    for row in q:
        out, last = [], 0
        for v in row:
            if not np.isfinite(v):
                out.append(GAP)
                continue
            d = int(v - last)
            if not -ZERO <= d <= ZERO:
                raise SystemExit(f'delta {d} does not fit the alphabet')
            out.append(ALPHABET[d + ZERO])
            last = v
        rows.append(''.join(out).rstrip(GAP))
    return rows, q


def blocks(field3):
    n, ny, nx = field3.shape
    b = field3.reshape(n, ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    w = np.isfinite(b)
    s = np.where(w, b, 0).sum(axis=(2, 4))
    c = w.sum(axis=(2, 4))
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def bilinear(aq):
    """Block anomalies → every 0.5-deg cell, as js/climate.js does it (valid blocks only)."""
    NY, NX = aq.shape[1:]
    ci = (np.arange(NY * BLOCK) + 0.5) / BLOCK - 0.5
    cj = (np.arange(NX * BLOCK) + 0.5) / BLOCK - 0.5
    I0, J0 = np.floor(ci).astype(int), np.floor(cj).astype(int)
    FI, FJ = ci - I0, cj - J0
    num = np.zeros((12, NY * BLOCK, NX * BLOCK))
    den = np.zeros((NY * BLOCK, NX * BLOCK))
    for di in (0, 1):
        ii, wi = np.clip(I0 + di, 0, NY - 1), (FI if di else 1 - FI)
        for dj in (0, 1):
            jj, wj = (J0 + dj) % NX, (FJ if dj else 1 - FJ)
            v = aq[:, ii][:, :, jj]
            w = np.outer(wi, wj)
            ok = np.isfinite(v[0])
            num += np.where(ok, v, 0) * w
            den += np.where(ok, w, 0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--source', help='local copy of air.mon.mean.nc (default: download to tools/.cache)')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    src = a.source or os.path.join(CACHE, 'ghcncams-air.mon.mean.nc')
    if not os.path.exists(src):
        fetch(src)
    with open(src, 'rb') as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    retrieved = datetime.fromtimestamp(os.path.getmtime(src), timezone.utc).strftime('%Y-%m-%d')

    clim, meta = normals(src)
    valid = np.isfinite(clim).all(axis=0)
    mean = np.where(valid, clim.mean(axis=0), np.nan)
    mrows, mq = encode(mean)
    an = blocks(clim - mean)
    arows, aq = [], np.empty_like(an)
    for m in range(12):
        r, q = encode(an[m])
        arows.append(r)
        aq[m] = q
    err = (mq * STEP + bilinear(aq * STEP) - clim)[:, valid]

    doc = {
        'format': 'mosquitonet-climate-1',
        'about': ('Long-term (1991-2020) monthly mean near-surface air temperature over land, deg C. '
                  'Used on the device only, for the "Auto" room temperature of the wingbeat identifier '
                  '(docs/TEMPERATURE.md). Built by tools/build_climate_data.py.'),
        'source': {
            'dataset': 'CPC Global Land Surface Air Temperature Analysis (GHCN_CAMS), '
                       f'version {meta.get("version", "?")}, 0.5 deg, monthly',
            'producer': 'NOAA NCEP Climate Prediction Center',
            'distributor': 'NOAA Physical Sciences Laboratory (PSL)',
            'file': URL, 'page': PAGE, 'sha256': sha, 'retrieved': retrieved,
            'period': f'{YEARS[0]}-{YEARS[1]}', 'minYears': MIN_YEARS,
            'citation': 'Fan, Y. and H. van den Dool (2008), A global monthly land surface air temperature '
                        'analysis for 1948-present, J. Geophys. Res. 113, D01103, doi:10.1029/2007JD008470',
            'licence': 'Work of the US Government (NOAA): not subject to copyright in the US (17 U.S.C. 105). '
                       'No usage restriction in the file; acknowledge NOAA PSL and cite the dataset.',
        },
        'alphabet': ALPHABET, 'zero': ZERO, 'gap': GAP, 'step': STEP,
        'mean': {'res': 0.5, 'lat0': 90, 'lng0': -180, 'rows': 360, 'cols': 720, 'data': mrows},
        'anom': {'res': 0.5 * BLOCK, 'lat0': 90, 'lng0': -180, 'rows': 360 // BLOCK, 'cols': 720 // BLOCK,
                 'data': arows},
    }
    body = json.dumps(doc, separators=(',', ':'), ensure_ascii=True).encode()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'wb') as fh:
        fh.write(body)
    print(f'{os.path.relpath(a.out, ROOT)}: {valid.sum()} land cells, {len(body)} bytes, '
          f'{len(gzip.compress(body, 9))} gzipped; reconstruction error RMS {np.sqrt(np.mean(err ** 2)):.2f}, '
          f'p99 {np.percentile(abs(err), 99):.2f}, max {abs(err).max():.1f} deg C')


if __name__ == '__main__':
    main()
