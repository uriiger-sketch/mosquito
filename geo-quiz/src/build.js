// Builds geo-quiz/index.html from template.html: projects Natural Earth
// country shapes (world-atlas, 50m) to Equal Earth SVG paths and inlines
// country facts + the Twemoji flag font. Run: node build.js (deps: see below)
//   npm i world-atlas topojson-client topojson-simplify d3-geo world-countries country-flag-emoji-polyfill
const fs = require('fs'), path = require('path');
const topo = require('topojson-client'), simp = require('topojson-simplify');
const countries = require('world-countries');
const POP = require('./population.json'); // millions, UN WPP 2024 medium variant, 2025
const NAME = { COD: 'DR Congo', COG: 'Republic of the Congo', VAT: 'Vatican City', UNK: 'Kosovo',
  CPV: 'Cape Verde', STP: 'São Tomé and Príncipe', FSM: 'Micronesia', TUR: 'Turkey', SWZ: 'Eswatini' };
const EXTRA = new Set(['UNK', 'TWN', 'PSE']);

(async () => {
  const d3 = await import('d3-geo');
  let world = JSON.parse(fs.readFileSync(require.resolve('world-atlas/countries-50m.json')));
  world = simp.presimplify(world);
  world = simp.simplify(world, simp.quantile(world, +process.env.Q || 0.3));
  const geoms = world.objects.countries.geometries;
  const W = 2000;
  const proj = d3.geoEqualEarth().fitWidth(W, { type: 'Sphere' });
  const gp = d3.geoPath(proj).digits(1);
  const H = Math.ceil(gp.bounds({ type: 'Sphere' })[1][1]);
  const r1 = v => Math.round(v * 10) / 10;

  const byN3 = {}; countries.forEach(c => byN3[c.ccn3] = c);
  // de jure merges for unrecognised breakaway shapes
  const mergeInto = { 'Somaliland': 'SOM', 'N. Cyprus': 'CYP' };
  const groups = {}, other = [];
  for (const g of geoms) {
    const nm = g.properties.name;
    let c = g.id != null ? byN3[g.id] : null;
    if (nm === 'Kosovo') c = countries.find(x => x.cca3 === 'UNK');
    if (mergeInto[nm]) c = countries.find(x => x.cca3 === mergeInto[nm]);
    if (c && (c.independent || EXTRA.has(c.cca3))) (groups[c.cca3] = groups[c.cca3] || []).push(g);
    else if (nm !== 'Antarctica') other.push(g);
  }
  const out = [], missing = [];
  for (const c of countries) {
    if (!(c.independent || EXTRA.has(c.cca3))) continue;
    const pop = POP[c.cca3];
    if (pop == null) throw new Error('no population for ' + c.cca3 + ' ' + c.name.common);
    const rec = { id: c.cca3, a2: c.cca2, n: NAME[c.cca3] || c.name.common, r: c.region, s: c.subregion,
      cap: (c.capital || [])[0] || '', area: c.area, pop: Math.round(pop * 1e6),
      ll: [r1(c.latlng[0]), r1(c.latlng[1])] };
    const gs = groups[c.cca3];
    if (gs) {
      const geo = topo.merge(world, gs);
      rec.d = gp(geo);
      let best = null, bestA = -1;
      for (const poly of geo.coordinates) {
        const f = { type: 'Polygon', coordinates: poly }, a = gp.area(f);
        if (a > bestA) { bestA = a; best = f; }
      }
      const b = gp.bounds(best), ct = gp.centroid(best);
      rec.b = [r1(b[0][0]), r1(b[0][1]), r1(b[1][0]), r1(b[1][1])];
      rec.c = [r1(ct[0]), r1(ct[1])];
    }
    if (!rec.d) { missing.push(rec.n); const p = proj([c.latlng[1], c.latlng[0]]);
      rec.d = ''; rec.c = [r1(p[0]), r1(p[1])]; rec.b = [rec.c[0], rec.c[1], rec.c[0], rec.c[1]]; }
    out.push(rec);
  }
  const box = (w, s, e, n) => { // lon/lat box -> projected bbox
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) {
      const p = proj([w + (e - w) * i / 8, s + (n - s) * j / 8]);
      x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
    }
    return [x0, y0, x1, y1].map(Math.round);
  };
  const data = {
    W, H,
    sphere: gp({ type: 'Sphere' }),
    grat: gp(d3.geoGraticule().step([30, 30])()),
    eq: gp({ type: 'LineString', coordinates: Array.from({ length: 73 }, (_, i) => [-180 + i * 5, 0]) }),
    other: gp(topo.merge(world, other)),
    views: { World: [0, 0, W, H], Africa: box(-20, -37, 53, 39), Americas: box(-125, -57, -33, 62),
      Asia: box(27, -11, 148, 55), Europe: box(-24, 34, 45, 71), Oceania: box(112, -48, 180, 5) },
    countries: out,
  };
  const font = fs.readFileSync(require.resolve('country-flag-emoji-polyfill/dist/TwemojiCountryFlags.woff2')).toString('base64');
  const tpl = fs.readFileSync(path.join(__dirname, 'template.html'), 'utf8');
  const html = tpl.replace('/*__DATA__*/null', () => JSON.stringify(data)).replace('__FLAGFONT__', () => font);
  fs.writeFileSync(path.join(__dirname, '..', 'index.html'), html);
  console.log(out.length, 'countries; no shape:', missing.join(', ') || 'none', '| html', (html.length / 1024 | 0) + ' KB', 'H', H);
  if (process.env.NAMES) console.log(out.map(o => o.n).join(' | '));
})();
