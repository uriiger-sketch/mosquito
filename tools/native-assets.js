#!/usr/bin/env node
'use strict';
/*
 * The App Store wrapper's images, drawn from the app's own icon (icon.svg):
 *
 *   node tools/native-assets.js
 *
 *   • native/ios/…/AppIcon.appiconset/AppIcon-512@2x.png — 1024 px, square and
 *     full-bleed (iOS cuts its own corners) with NO alpha channel: App Store
 *     Connect rejects an icon that has one.
 *   • native/ios/…/Splash.imageset/splash-2732x2732.png — the launch image:
 *     the icon, small, on the app's background colour.
 * Needs Playwright with Chromium (the one the end-to-end tests use). Run it
 * again only when icon.svg changes; the results are committed.
 */
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const ROOT = path.join(__dirname, '..');
const IOS = path.join(ROOT, 'native', 'ios', 'App', 'App', 'Assets.xcassets');
const BG = '#0a1114';

// PNG (8-bit RGBA, not interlaced) → the same picture as 8-bit RGB.
function crc32(buf) {
  let c, crc = ~0;
  for (let n = 0; n < buf.length; n++) {
    c = (crc ^ buf[n]) & 0xff;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crc = (crc >>> 8) ^ c;
  }
  return ~crc >>> 0;
}
function chunk(type, data) {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])), 0);
  return Buffer.concat([head, data, crc]);
}
function dropAlpha(png) {
  let pos = 8, ihdr = null;
  const idat = [];
  while (pos < png.length) {
    const len = png.readUInt32BE(pos), type = png.toString('ascii', pos + 4, pos + 8);
    const data = png.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') ihdr = data;
    if (type === 'IDAT') idat.push(data);
    pos += 12 + len;
  }
  const w = ihdr.readUInt32BE(0), h = ihdr.readUInt32BE(4), depth = ihdr[8], colour = ihdr[9], interlace = ihdr[12];
  if (depth !== 8 || interlace !== 0 || (colour !== 6 && colour !== 2)) throw new Error(`unexpected PNG: depth ${depth}, colour type ${colour}`);
  if (colour === 2) return png;                                   // already RGB
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const bpp = 4, stride = w * bpp;
  const cur = Buffer.alloc(stride), prev = Buffer.alloc(stride);
  const out = Buffer.alloc(h * (1 + w * 3));
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    raw.copy(cur, 0, y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {                            // undo the row filter
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let p = 0;
      if (f === 1) p = a;
      else if (f === 2) p = b;
      else if (f === 3) p = (a + b) >> 1;
      else if (f === 4) { const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c); p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = (cur[i] + p) & 0xff;
    }
    const o = y * (1 + w * 3);
    out[o] = 0;
    for (let x = 0; x < w; x++) {
      if (cur[x * 4 + 3] !== 255) throw new Error(`transparent pixel at ${x},${y}: the picture must be opaque`);
      out[o + 1 + x * 3] = cur[x * 4]; out[o + 2 + x * 3] = cur[x * 4 + 1]; out[o + 3 + x * 3] = cur[x * 4 + 2];
    }
    cur.copy(prev);
  }
  const head = Buffer.from(ihdr);
  head[9] = 2;
  return Buffer.concat([png.subarray(0, 8), chunk('IHDR', head), chunk('IDAT', zlib.deflateSync(out, { level: 9 })), chunk('IEND', Buffer.alloc(0))]);
}

// icon.svg with its rounded panel made square: the corners are iOS's to cut.
function squareIcon(svg) {
  const out = svg
    .replace('<rect x="0" y="0" width="512" height="512" rx="112" fill="url(#bg)"/>', '<rect x="0" y="0" width="512" height="512" fill="url(#bg)"/>')
    .replace(/\s*<rect x="6" y="6" width="500" height="500" rx="106"[^>]*\/>/, '');
  if (out === svg || /rx="1(12|06)"/.test(out)) throw new Error('icon.svg: the rounded panel was not found');
  return out;
}

async function main() {
  const { chromium } = require('playwright');
  const svg = fs.readFileSync(path.join(ROOT, 'icon.svg'), 'utf8');
  const uri = (s) => 'data:image/svg+xml;base64,' + Buffer.from(s).toString('base64');
  const browser = await chromium.launch();
  try {
    const shot = async (size, html) => {
      const page = await browser.newPage({ viewport: { width: size, height: size }, deviceScaleFactor: 1 });
      await page.setContent(`<!doctype html><style>html,body{margin:0;width:${size}px;height:${size}px;background:${BG};overflow:hidden}</style>${html}`);
      await page.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0));
      const png = dropAlpha(await page.screenshot({ type: 'png' }));
      await page.close();
      return png;
    };
    const icon = await shot(1024, `<img src="${uri(squareIcon(svg))}" style="display:block;width:1024px;height:1024px">`);
    fs.writeFileSync(path.join(IOS, 'AppIcon.appiconset', 'AppIcon-512@2x.png'), icon);
    // Small and centred: the launch image is cropped to every screen shape.
    const splash = await shot(2732, `<img src="${uri(svg)}" style="position:absolute;left:50%;top:50%;width:440px;height:440px;margin:-220px 0 0 -220px">`);
    fs.writeFileSync(path.join(IOS, 'Splash.imageset', 'splash-2732x2732.png'), splash);
    console.log(`icon ${icon.length} bytes, launch image ${splash.length} bytes`);
  } finally {
    await browser.close();
  }
}

module.exports = { dropAlpha, squareIcon };
if (require.main === module) main().catch((e) => { console.error(e); process.exit(1); });
