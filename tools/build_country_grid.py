#!/usr/bin/env python3
"""
Build server_data/country-grid.json.gz — the offline lookup the server uses to
record which country a located detection came from (federated_server.py,
_country_at). Private statistics only: the country is shown in the operator's
admin view and its per-country counts, never published.

WHAT IT CONTAINS
  A 0.05 deg global grid (3600 rows x 7200 columns, cell centres) of ISO 3166-1
  alpha-2 codes rasterised from Natural Earth 1:50m Admin 0 - Countries
  (public domain, https://www.naturalearthdata.com/about/terms-of-use/):
    https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson
  The code is ISO_A2_EH ("except Hong Kong"-style de-facto code: FR, NO, XK
  where ISO_A2 is -99), with Somaliland counted as SO and Northern Cyprus as
  CY; features without any code (Siachen Glacier) are left out.
  Land is then grown into the sea by COAST_CELLS cells (~33 km), nearest
  country first, so that a coastal point — the shared point is a grid centre
  moved by a secret offset of up to ~1.5 km, and may fall in the water — still
  gets its country. Anything further out is "no country" (the server then
  uses the country of the phone's time zone, if it sent one).

ENCODING
  {"source": {...}, "res": 0.05, "codes": ["AD", ...],
   "rows": [[v, n, v, n, ...], ...]}   row 0 is the southernmost (-90..-89.95),
  each row a run-length list from -180 eastwards: n cells of value v, where v
  is 0 for no country, else 1 + an index into "codes".

USAGE
  python3 -I tools/build_country_grid.py                         # downloads ~3 MB
  python3 -I tools/build_country_grid.py --source ne_50m_admin_0_countries.geojson
  Needs numpy only.
"""
import argparse, gzip, hashlib, json, os, sys, urllib.request
from datetime import datetime, timezone

import numpy as np

URL = ('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/'
       'geojson/ne_50m_admin_0_countries.geojson')
RES = 0.05
ROWS, COLS = int(round(180 / RES)), int(round(360 / RES))
COAST_CELLS = 6
NAME_CODES = {'Somaliland': 'SO', 'N. Cyprus': 'CY'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'server_data', 'country-grid.json.gz')


def code_of(props):
    name = props.get('NAME')
    if name in NAME_CODES:
        return NAME_CODES[name]
    for k in ('ISO_A2_EH', 'ISO_A2'):
        v = props.get(k)
        if isinstance(v, str) and len(v) == 2 and v.isalpha() and v.isupper():
            return v
    return None


def polygons(geom):
    if geom['type'] == 'Polygon':
        return [geom['coordinates']]
    if geom['type'] == 'MultiPolygon':
        return geom['coordinates']
    return []


def fill_polygon(grid, rings, value):
    """Even-odd scanline fill of one polygon (exterior + holes) at cell centres."""
    edges = []
    for ring in rings:
        a = np.asarray(ring, dtype=np.float64)
        if len(a) < 3:
            continue
        b = np.roll(a, -1, axis=0)
        edges.append(np.stack([a[:, 0], a[:, 1], b[:, 0], b[:, 1]], axis=1))
    if not edges:
        return
    e = np.concatenate(edges)
    e = e[e[:, 1] != e[:, 3]]                       # horizontal edges never cross a scanline
    if not len(e):
        return
    lo, hi = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    r0 = max(0, int(np.floor((lo.min() + 90) / RES - 0.5)))
    r1 = min(ROWS - 1, int(np.ceil((hi.max() + 90) / RES - 0.5)))
    for r in range(r0, r1 + 1):
        y = -90 + (r + 0.5) * RES
        m = (lo <= y) & (y < hi)                    # half-open: a vertex is counted once
        if not m.any():
            continue
        s = e[m]
        x = s[:, 0] + (y - s[:, 1]) * (s[:, 2] - s[:, 0]) / (s[:, 3] - s[:, 1])
        x.sort()
        for xa, xb in zip(x[0::2], x[1::2]):
            c0 = max(0, int(np.ceil((xa + 180) / RES - 0.5)))
            c1 = min(COLS - 1, int(np.floor((xb + 180) / RES - 0.5)))
            if c1 >= c0:
                grid[r, c0:c1 + 1] = value


def grow(grid, steps):
    """Give each empty cell next to land the neighbour's code, `steps` times
    (4-neighbourhood first, then diagonals; longitude wraps)."""
    for _ in range(steps):
        empty = grid == 0
        if not empty.any():
            break
        new = grid.copy()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            src = np.roll(grid, dc, axis=1)
            if dr:
                src = np.roll(src, dr, axis=0)
                if dr > 0:
                    src[:dr] = 0
                else:
                    src[dr:] = 0
            take = empty & (new == 0) & (src != 0)
            new[take] = src[take]
        grid = new
    return grid


def rle(row):
    out, i, n = [], 0, len(row)
    while i < n:
        j = i
        v = row[i]
        while j < n and row[j] == v:
            j += 1
        out += [int(v), j - i]
        i = j
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', help='local copy of ne_50m_admin_0_countries.geojson')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if args.source:
        raw = open(args.source, 'rb').read()
    else:
        with urllib.request.urlopen(URL, timeout=120) as r:
            raw = r.read()
    sha = hashlib.sha256(raw).hexdigest()
    feats = json.loads(raw)['features']

    codes = sorted({c for f in feats if (c := code_of(f['properties']))})
    index = {c: i + 1 for i, c in enumerate(codes)}
    grid = np.zeros((ROWS, COLS), dtype=np.uint16)
    # Small features last, so an enclave (Lesotho, San Marino, Vatican) is not
    # painted over by the country around it.
    def area(f):
        return sum(abs(np.ptp([p[0] for p in poly[0]]) * np.ptp([p[1] for p in poly[0]]))
                   for poly in polygons(f['geometry']))
    for f in sorted(feats, key=area, reverse=True):
        c = code_of(f['properties'])
        if not c:
            continue
        for poly in polygons(f['geometry']):
            fill_polygon(grid, poly, index[c])
    land = int((grid != 0).sum())
    grid = grow(grid, COAST_CELLS)

    doc = {
        'source': {
            'dataset': 'Natural Earth 1:50m Admin 0 - Countries',
            'url': URL if not args.source else os.path.basename(args.source),
            'sha256': sha, 'licence': 'public domain (naturalearthdata.com/about/terms-of-use)',
            'built': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
            'coast_cells': COAST_CELLS,
        },
        'res': RES, 'codes': codes,
        'rows': [rle(grid[r]) for r in range(ROWS)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    data = json.dumps(doc, separators=(',', ':')).encode()
    with open(args.out, 'wb') as fh:
        # mtime 0: the same input gives the same bytes.
        fh.write(gzip.compress(data, compresslevel=9, mtime=0))
    print(f'{len(codes)} codes, {land} land cells, {int((grid != 0).sum())} with coast; '
          f'{len(data)} B json, {os.path.getsize(args.out)} B gz -> {args.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
