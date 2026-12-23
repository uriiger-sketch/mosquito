'use strict';
// The App Store build: the same page inside a native iOS shell (native/,
// Capacitor). NativeApp in index.html is the whole difference on the web side —
// location from the shell's plugin, the screen kept on by the shell, nothing
// else — and in a browser it must be exactly the browser's own API. Run here
// as the REAL code from index.html against a bridge that answers the way
// Capacitor's native-bridge.js does: nativePromise resolves or rejects,
// nativeCallback calls back (data) or (null, error).
// Also checked as text: what the Xcode project must declare to pass App Review,
// and that the wrapper can never leak into the published site.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const ROOT = path.join(__dirname, '..');
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), 'utf8');
const html = read('index.html');
const src = html.match(/^const NativeApp = \{[\s\S]*?\n\};\n/m)[0];
// In this realm (not a vm context), so its objects compare with deepEqual.
const NativeApp = new Function(`${src}; return NativeApp;`)();

function bridge({ native = true } = {}) {
  const calls = [];
  const watchers = new Map();
  let answer = () => ({});
  return {
    calls, watchers,
    answerWith(fn) { answer = fn; },
    isNativePlatform: () => native,
    getPlatform: () => (native ? 'ios' : 'web'),
    nativePromise(plugin, method, options) {
      calls.push([plugin, method, options]);
      return new Promise((resolve, reject) => {
        try { resolve(answer(plugin, method, options)); } catch (e) { reject(e); }
      });
    },
    nativeCallback(plugin, method, options, cb) {
      calls.push([plugin, method, options]);
      const id = String(watchers.size + 1);
      watchers.set(id, cb);
      return id;
    },
  };
}
const fix = { timestamp: 1, coords: { latitude: 32.08, longitude: 34.78, accuracy: 25 } };
const pluginError = (n, message) => Object.assign(new Error(message), { code: `OS-PLUG-GLOC-${String(n).padStart(4, '0')}` });
const tick = () => new Promise((r) => setImmediate(r));

test('in a browser every helper is the browser\'s own API', () => {
  const geolocation = { getCurrentPosition() {}, watchPosition() {}, clearWatch() {} };
  for (const win of [{ navigator: { geolocation } },
                     { navigator: { geolocation }, Capacitor: bridge({ native: false }) },     // @capacitor/core on the web
                     { navigator: { geolocation }, Capacitor: { isNativePlatform: () => true } }, // no bridge calls: not the shell
                     { navigator: { geolocation }, get Capacitor() { throw new Error('blocked'); } }]) {
    assert.equal(NativeApp.bridge(win), null);
    assert.equal(NativeApp.geolocation(win), geolocation);
    assert.equal(NativeApp.install(win), false);
  }
  assert.equal(NativeApp.geolocation({ navigator: {} }), null);
});

test('in the shell a position comes from the Geolocation plugin, with the page\'s own options', async () => {
  const c = bridge();
  c.answerWith(() => fix);
  const geo = NativeApp.geolocation({ Capacitor: c, navigator: { geolocation: { getCurrentPosition() { throw new Error('the WebView was asked'); } } } });
  const got = [];
  const opts = { enableHighAccuracy: false, timeout: 10000, maximumAge: 120000 };
  geo.getCurrentPosition((p) => got.push(p), (e) => got.push(e), opts);
  await tick();
  assert.deepEqual(c.calls, [['Geolocation', 'getCurrentPosition', opts]]);
  assert.deepEqual(got, [fix]);
});

test('plugin errors arrive as the web API\'s codes: 1 denied, 2 no fix, 3 timed out', async () => {
  for (const [n, code] of [[3, 1], [7, 1], [8, 1], [2, 2], [10, 3], [4, 2]]) {
    const c = bridge();
    c.answerWith(() => { throw pluginError(n, 'why'); });
    const errs = [];
    NativeApp.geolocation({ Capacitor: c, navigator: {} }).getCurrentPosition(() => errs.push('ok'), (e) => errs.push(e));
    await tick();
    assert.deepEqual(errs, [{ code, message: 'why' }], `plugin error ${n}`);
  }
  assert.deepEqual(NativeApp.geoError(undefined), { code: 2, message: '' });
  assert.deepEqual(NativeApp.geoError({ code: 'something else' }), { code: 2, message: '' });
});

test('the watch is one plugin callback: fixes and errors, and its id clears it', async () => {
  const c = bridge();
  const geo = NativeApp.geolocation({ Capacitor: c, navigator: {} });
  const seen = [];
  const id = geo.watchPosition((p) => seen.push(p.coords.latitude), (e) => seen.push(e.code), { enableHighAccuracy: true });
  assert.equal(id, '1');
  const cb = c.watchers.get(id);
  cb(fix);
  cb(null, pluginError(10, 'slow'));
  cb(null, pluginError(3, 'no'));
  cb(fix);
  assert.deepEqual(seen, [32.08, 3, 1, 32.08]);
  geo.clearWatch(id);
  await tick();
  assert.deepEqual(c.calls.at(-1), ['Geolocation', 'clearWatch', { id: '1' }]);
});

test('the shell keeps the screen on through the Wake Lock the page already uses', async () => {
  const c = bridge();
  const listeners = [];
  const win = { Capacitor: c, navigator: {}, document: { documentElement: { classList: { add: (n) => listeners.push(n) } } } };
  assert.equal(NativeApp.install(win), true);
  assert.deepEqual(listeners, ['native']);
  const a = await win.navigator.wakeLock.request('screen');
  const b = await win.navigator.wakeLock.request('screen');
  assert.deepEqual(c.calls, [['KeepAwake', 'set', { on: true }], ['KeepAwake', 'set', { on: true }]]);
  assert.equal(a.released, false);
  let fired = 0;
  a.addEventListener('release', () => { fired++; });
  await a.release();
  assert.equal(a.released, true);
  assert.equal(fired, 1);
  assert.equal(c.calls.length, 2, 'the screen was let go while another lock was held');
  await a.release();                                        // twice is once
  assert.equal(fired, 1);
  await b.release();
  assert.deepEqual(c.calls.at(-1), ['KeepAwake', 'set', { on: false }]);
});

test('a refused keep-awake is a refused wake lock, as in a browser', async () => {
  const c = bridge();
  c.answerWith(() => { throw new Error('no'); });
  await assert.rejects(NativeApp.wakeLock(c).request('screen'), /no/);
});

// ── What the store build shows ───────────────────────────────────────────────
test('the store build shows no install steps, no other platform and no operator console', () => {
  const rule = html.match(/html\.native #about-install[^{]*\{[^}]*\}/);
  assert.ok(rule, 'html.native rule not found');
  for (const sel of ['#about-install', '#about-advanced', '#pwa-install-banner',
                     '.plat[data-platform]:not([data-platform="app"])', '[data-web-only]']) {
    assert.ok(rule[0].includes(`html.native ${sel}`), sel);
  }
  assert.match(rule[0], /display:\s*none\s*!important/);
  assert.match(html, /html:not\(\.native\) \.plat\[data-platform="app"\][^{]*\{\s*display:\s*none\s*!important/);
  // Both permission sheets explain the app's own switch in Settings.
  for (const id of ['dlg-mic', 'dlg-geo']) {
    const dlg = html.match(new RegExp(`<dialog class="sheet" id="${id}"[\\s\\S]*?</dialog>`))[0];
    const app = dlg.match(/<details class="plat" data-platform="app">[\s\S]*?<\/details>/);
    assert.ok(app, `${id}: no steps for the app`);
    assert.match(app[0], /MosquitoNet/);
    assert.doesNotMatch(app[0], /Safari|Chrome|Android|address bar/);
  }
  assert.match(html, /function detectPlatform\(\) \{\n {2}if \(IS_NATIVE\) return 'app';/);
});

// ── What App Review and the system need from the Xcode project ───────────────
const IOS = ['native', 'ios', 'App'];
test('Info.plist says why the app wants the microphone and the location', () => {
  const plist = read(...IOS, 'App', 'Info.plist');
  const value = (key) => (plist.match(new RegExp(`<key>${key}</key>\\s*<string>([^<]*)</string>`)) || [])[1];
  assert.match(value('NSMicrophoneUsageDescription'), /never recorded, stored or sent/);
  assert.match(value('NSLocationWhenInUseUsageDescription'), /^Optional\./);
  assert.match(value('NSLocationWhenInUseUsageDescription'), /exact position never leaves/);
  // Only what the app does: no background audio or location, no tracking, no other sensor.
  for (const k of ['UIBackgroundModes', 'NSLocationAlwaysAndWhenInUseUsageDescription', 'NSLocationAlwaysUsageDescription',
                   'NSUserTrackingUsageDescription', 'NSCameraUsageDescription', 'NSAppTransportSecurity']) {
    assert.ok(!plist.includes(`<key>${k}</key>`), k);
  }
  assert.match(plist, /<key>ITSAppUsesNonExemptEncryption<\/key>\s*<false\/>/);
});

test('the privacy manifest declares what is collected, unlinked and untracked, and is in the app', () => {
  const m = read(...IOS, 'App', 'PrivacyInfo.xcprivacy');
  assert.match(m, /<key>NSPrivacyTracking<\/key>\s*<false\/>/);
  const types = [...m.matchAll(/<key>NSPrivacyCollectedDataType<\/key>\s*<string>NSPrivacyCollectedDataType(\w+)<\/string>/g)].map((x) => x[1]);
  assert.deepEqual(types.sort(), ['CoarseLocation', 'DeviceID', 'OtherUsageData']);
  assert.ok(!/<key>NSPrivacyCollectedDataType(Linked|Tracking)<\/key>\s*<true\/>/.test(m));
  const pbx = read(...IOS, 'App.xcodeproj', 'project.pbxproj');
  assert.match(pbx, /PrivacyInfo\.xcprivacy in Resources \*\/,/);
});

test('the Xcode project carries the page\'s version scheme and the launch colours', () => {
  const pbx = read(...IOS, 'App.xcodeproj', 'project.pbxproj');
  const [maj, min] = html.match(/^const APP_VERSION = '(\d+)\.(\d+)\.\d+';$/m).slice(1);
  const marketing = [...pbx.matchAll(/MARKETING_VERSION = ([^;]+);/g)].map((m) => m[1]);
  const build = [...pbx.matchAll(/CURRENT_PROJECT_VERSION = ([^;]+);/g)].map((m) => m[1]);
  assert.equal(marketing.length, 2);
  assert.equal(new Set(marketing).size, 1);
  assert.equal(new Set(build).size, 1);
  assert.equal(marketing[0], `${maj}.${min}.${build[0]}`, 'run tools/build-native.sh after a version bump');
  const config = JSON.parse(read('native', 'capacitor.config.json'));
  assert.equal(config.webDir, 'www');
  assert.equal(config.backgroundColor, '#0a1114');
  assert.ok(pbx.includes(`PRODUCT_BUNDLE_IDENTIFIER = ${config.appId};`));
  assert.equal(config.server, undefined, 'the app must run from its bundle, never from a remote URL');
});

test('the app icon is 1024 px and has no alpha channel', () => {
  const png = fs.readFileSync(path.join(ROOT, ...IOS, 'App', 'Assets.xcassets', 'AppIcon.appiconset', 'AppIcon-512@2x.png'));
  assert.equal(png.readUInt32BE(16), 1024);
  assert.equal(png.readUInt32BE(20), 1024);
  assert.equal(png[25], 2, 'colour type must be RGB: App Store Connect rejects an icon with alpha');
});

// ── Supply chain and the published site ──────────────────────────────────────
test('the wrapper\'s dependencies are exact versions with a lockfile', () => {
  const pkg = JSON.parse(read('native', 'package.json'));
  for (const [name, v] of Object.entries({ ...pkg.dependencies, ...pkg.devDependencies })) {
    assert.match(v, /^\d+\.\d+\.\d+$/, `${name}: ${v}`);
  }
  const lock = JSON.parse(read('native', 'package-lock.json'));
  assert.equal(lock.packages['node_modules/@capacitor/ios'].version, pkg.dependencies['@capacitor/ios']);
  for (const [name, p] of Object.entries(lock.packages)) {
    if (name) assert.match(p.resolved || '', /^https:\/\/registry\.npmjs\.org\//, name);
  }
});

test('the wrapper and the store listing never reach the published site, and commit no symlink', () => {
  const build = read('tools', 'build-site.sh');
  assert.match(build, /^rm -rf [^\n]*\bnative appstore\b/m);
  assert.match(build, /^for p in [^\n]*\bnative appstore\b[^\n]*; do$/m);
  const tracked = execFileSync('git', ['ls-files', '-s', '--', 'native', 'appstore'], { cwd: ROOT, encoding: 'utf8' });
  const links = tracked.split('\n').filter((l) => l.startsWith('120000'));
  assert.deepEqual(links, [], 'a symlink is tracked (cap sync recreates CapApp-SPM/symlinks)');
  assert.ok(!/^\S+ \S+ \S+\tnative\/(www|node_modules)\//m.test(tracked), 'native/www or node_modules is tracked');
});

test('the backend accepts the shell\'s origin for writes only', () => {
  const server = read('federated_server.py');
  assert.match(server, /^_APP_ORIGINS = frozenset\(\{'capacitor:\/\/localhost'\}\)$/m);
  assert.match(server, /if o in _APP_ORIGINS:\n\s+return not _is_admin_path\(\)/);
});
