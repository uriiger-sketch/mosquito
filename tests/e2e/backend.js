'use strict';
/*
 * The real backend (federated_server.py) for the E2E suites that need one:
 * start/stop it on a free local port, poll it, and write a copy of the site
 * whose index.html points at it (tools/set-server-urls.js, as the Pages
 * deploy does).
 */
const fs = require('fs');
const net = require('net');
const http = require('http');
const path = require('path');
const { spawn, execFileSync } = require('child_process');
const { setServerUrls } = require('../../tools/set-server-urls');

const ROOT = path.join(__dirname, '..', '..');
const PY = process.env.PYTHON || 'python3';

function serverDepsInstalled() {
  try { execFileSync(PY, ['-c', 'import flask, numpy'], { stdio: 'ignore' }); return true; } catch (e) { return false; }
}
// Locally a missing Flask skips with a reason; in CI (CI=true) it must fail.
const SKIP = !process.env.CI && !serverDepsInstalled() && 'server deps missing: pip install -r requirements.txt';

function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer().once('error', reject).listen(0, '127.0.0.1', () => {
      const { port } = s.address();
      s.close(() => resolve(port));
    });
  });
}

function getJSON(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let body = '';
      res.on('data', (c) => { body += c; });
      res.on('end', () => { try { resolve(JSON.parse(body)); } catch (e) { reject(e); } });
    }).on('error', reject);
  });
}

async function until(fn, ms, what) {
  const t0 = Date.now();
  let last;
  while (Date.now() - t0 < ms) {
    try { last = await fn(); if (last) return last; } catch (e) { last = e; }
    await new Promise(r => setTimeout(r, 250));
  }
  throw new Error(`timed out after ${ms} ms waiting for ${what} (last: ${last && (last.message || JSON.stringify(last))})`);
}

function startServer(port, dataDir, log, env = {}) {
  const proc = spawn(PY, ['federated_server.py'], {
    cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'],
    // PUBLIC_TIME_STEP 0: rows are public as soon as they are stored (in
    // production, once the hour they arrived in has ended) — these suites
    // poll the live server.
    env: { ...process.env, PORT: String(port), DATA_DIR: dataDir, PUBLIC_TIME_STEP: '0', ...env },
  });
  proc.stdout.on('data', (d) => log.push(String(d)));
  proc.stderr.on('data', (d) => log.push(String(d)));
  const health = `http://127.0.0.1:${port}/health`;
  return until(() => getJSON(health).then(h => h.status === 'ok'), 20000, `server on ${port}`).then(() => proc);
}

function stopServer(proc) {
  if (!proc || proc.exitCode !== null) return Promise.resolve();
  return new Promise((resolve) => { proc.once('exit', resolve); proc.kill('SIGTERM'); });
}

// Fill `dir` with the site, its index.html pointed at `urls`; everything else
// is a symlink to the working tree.
function writeSite(dir, urls) {
  for (const name of fs.readdirSync(ROOT)) {
    if (name === 'index.html' || name === '.git') continue;
    fs.symlinkSync(path.join(ROOT, name), path.join(dir, name));
  }
  const { html } = setServerUrls(fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8'), urls.join(','));
  fs.writeFileSync(path.join(dir, 'index.html'), html);
}

module.exports = { SKIP, freePort, getJSON, until, startServer, stopServer, writeSite };
