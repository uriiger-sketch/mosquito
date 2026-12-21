'use strict';
// The App Store listing (appstore/) and the two public pages it links to.
// App Store Connect refuses over-long fields only at upload time, and App
// Review rejects a listing for what it says (another platform's name, a health
// claim, a price) or for a privacy policy that does not match the app — so the
// limits and the claims policy are checked here, where an edit is made.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const META = path.join(ROOT, 'appstore', 'metadata');
const field = (...p) => fs.readFileSync(path.join(META, ...p), 'utf8').replace(/\n$/, '');
const chars = (s) => [...s].length;

test('every listing field fits App Store Connect\'s limit', () => {
  const limits = { name: 30, subtitle: 30, keywords: 100, promotional_text: 170, description: 4000, release_notes: 4000 };
  for (const [name, max] of Object.entries(limits)) {
    const v = field('en-US', `${name}.txt`);
    assert.ok(chars(v) > 0 && chars(v) <= max, `${name}: ${chars(v)} characters, limit ${max}`);
  }
  for (const name of ['name', 'subtitle', 'keywords', 'promotional_text']) {
    assert.ok(!field('en-US', `${name}.txt`).includes('\n'), `${name}: one line`);
  }
  assert.ok(chars(field('review_information', 'notes.txt')) <= 4000);
  assert.match(field('primary_category.txt'), /^[A-Z_]+$/);
  assert.notEqual(field('primary_category.txt'), 'MEDICAL');
  assert.notEqual(field('secondary_category.txt'), 'MEDICAL');
});

test('keywords are comma-separated without wasted characters or the app\'s own name', () => {
  const kw = field('en-US', 'keywords.txt');
  assert.doesNotMatch(kw, /, |,,|^,|,$/);
  const words = kw.toLowerCase().split(',');
  assert.equal(new Set(words).size, words.length, 'a keyword is repeated');
  for (const w of words) assert.ok(!['mosquitonet', 'mosquito'].includes(w), `"${w}" is already in the name or subtitle`);
});

test('the listing names no other platform, no price and makes no health claim', () => {
  const text = ['name', 'subtitle', 'keywords', 'promotional_text', 'description', 'release_notes']
    .map((n) => field('en-US', `${n}.txt`)).join('\n');
  // Guideline 2.3.10 (other platforms), 2.3.7 (prices), 1.4.1 (medical claims).
  for (const banned of [/android/i, /google play/i, /\bPWA\b/, /\bbrowser\b/i, /\$\s?\d|\bfree download\b/i,
                        /\b(protects?|prevents?|cures?|repels?|kills?) (you|your family|against|from|malaria|dengue)/i,
                        /\bdiagnos(es|is of)\b/i, /\b100 ?%|\bguarantee/i, /\bbest\b|#1|number one/i]) {
    assert.doesNotMatch(text, banned);
  }
  const d = field('en-US', 'description.txt');
  assert.match(d, /not a medical device/);
  assert.match(d, /does not diagnose, prevent or treat any disease/);
  assert.match(d, /Sound alone cannot tell the species/);
  assert.match(d, /Nothing is ever recorded, stored or sent/);
});

test('the listing\'s URLs are pages this repository publishes', () => {
  for (const [name, file] of [['support_url', 'support.html'], ['privacy_url', 'privacy.html'], ['marketing_url', 'index.html']]) {
    const url = new URL(field('en-US', `${name}.txt`));
    assert.equal(url.origin, 'https://mosquito.charity');
    assert.equal(url.pathname === '/' ? 'index.html' : url.pathname.slice(1), file);
    assert.ok(fs.existsSync(path.join(ROOT, file)), file);
  }
});

test('the public pages run no script and load nothing from elsewhere', () => {
  for (const f of ['privacy.html', 'support.html']) {
    const html = fs.readFileSync(path.join(ROOT, f), 'utf8');
    assert.doesNotMatch(html, /<script\b|<iframe\b|<img\b|\son[a-z]+\s*=|@import|url\(/i, f);
    for (const [, href] of html.matchAll(/<link\b[^>]*href="([^"]+)"/g)) assert.doesNotMatch(href, /^(https?:)?\/\//, `${f}: ${href}`);
    // Outside links leave the app (Safari, or a new tab) and tell the other site nothing.
    for (const [tag, href] of html.matchAll(/<a\b[^>]*href="(https?:[^"]+)"[^>]*>/g)) {
      assert.match(tag, /target="_blank"/, href);
      assert.match(tag, /rel="noopener"/, href);
    }
    assert.match(html, /<a class="back" href="\.\/">/, `${f}: a way back to the app`);
  }
  const app = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.match(app, /<a href="privacy\.html">Privacy policy<\/a> · <a href="support\.html">Support<\/a>/);
});

test('the privacy policy says what the app does', () => {
  const policy = fs.readFileSync(path.join(ROOT, 'privacy.html'), 'utf8').replace(/&nbsp;/g, ' ');
  const app = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const server = fs.readFileSync(path.join(ROOT, 'federated_server.py'), 'utf8');
  // The numbers in the policy are the code's.
  assert.match(app, /static SHARE_MIN = 0\.70?;/);
  assert.match(policy, /at least 70% confident/);
  assert.match(server, /^RETENTION_DAYS\s*=.*\b30\b/m);
  assert.match(policy, /After 30 days a stored detection keeps no device ID hash/);
  assert.match(server, /^PRESENCE_MIN_INSTALLS\s*=.*\b3\b/m);
  assert.match(policy, /at least 3 devices on 3 different networks/);
  for (const said of [/never recorded, stored or sent/, /about 2 km/, /about 1\.5 km/, /about 5 km/,
                      /Settings → “Share detections” switches all sharing off/, /no advertising/i,
                      /OpenStreetMap Foundation/, /does not diagnose, prevent or treat any disease/]) {
    assert.match(policy, said);
  }
  // What the policy lists as shared is what statsContext sends, no less.
  const sends = app.match(/^ {2}static deviceClass\(nav, standalone\) \{[\s\S]*?^ {2}statsContext\([\s\S]*?\n {2}\}\n/m)[0];
  for (const [key, said] of [['country', /the country/], ['os', /operating system/], ['formFactor', /phone, tablet or computer/],
                             ['browser', /browser family/], ['installed', /installed or not/], ['sens', /sensitivity setting/],
                             ['sampleRate', /sample rate/], ['utcOffset', /UTC offset/]]) {
    assert.match(sends, new RegExp(`\\b${key}:`), `statsContext no longer sends ${key}?`);
    assert.match(policy, said, key);
  }
});

test('store screenshots are the sizes App Store Connect accepts', { skip: !fs.existsSync(path.join(ROOT, 'appstore', 'screenshots', 'en-US')) }, () => {
  const dir = path.join(ROOT, 'appstore', 'screenshots', 'en-US');
  const sizes = { 'iphone-6.9': [1320, 2868], 'ipad-13': [2064, 2752] };
  const seen = {};
  for (const f of fs.readdirSync(dir).filter((n) => n.endsWith('.png'))) {
    const dev = Object.keys(sizes).find((k) => f.startsWith(k));
    assert.ok(dev, `${f}: unknown device`);
    const png = fs.readFileSync(path.join(dir, f));
    assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], sizes[dev], f);
    seen[dev] = (seen[dev] || 0) + 1;
  }
  for (const dev of Object.keys(sizes)) assert.ok(seen[dev] >= 3 && seen[dev] <= 10, `${dev}: ${seen[dev] || 0} screenshots (3 to 10)`);
});
