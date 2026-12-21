#!/usr/bin/env python3
"""
MosquitoNet Federated Server v13
================================
Log format (human-readable at /log.txt):

  #42  |  device: 9f3c1e7a  |  32.08, 34.79  |  2025-01-15 14:32:07 UTC
  Ae. albopictus  |  risk: HIGH  |  668.0 Hz  |  conf: 0.83

v13 — launch hardening (security + reliability audit):
  - Abuse resistance: in-process token buckets per client IP and per device
    (one gunicorn worker owns all state, so no Redis is needed). /detection
    answers 503 + Retry-After when throttled, never 429: deployed clients DELETE
    a queued find on any 4xx but retry 5xx with backoff, so throttling must
    delay a real find, never destroy it.
  - CORS: GETs stay `*` (public, credential-free data). POSTs are reflected only
    for first-party origins (+ ALLOWED_ORIGINS) and REJECTED server-side when a
    browser sends a foreign Origin — CORS alone never stops a text/plain POST
    from being sent, so without this any web page could turn its visitors'
    browsers into a distributed spam / model-poisoning botnet. flask-cors is
    gone (three 2024 advisories in the pinned 5.0.0; the policy is ~40 lines).
  - Every client-supplied field is type-checked, bounded and sanitised before it
    reaches RAM, disk, logs or the public /log (a 250 KB `disease` string was
    stored verbatim — 20k such rows = 5 GB → OOM; an unhashable eventId → 500).
  - Privacy: each report is jittered independently on the client, so averaging
    one phone's reports recovered its home to ~100 m. Public /log and /log.txt
    now shift coordinates by a secret per-device constant offset (≈ ±2 km)
    before rounding, and replace the stable device hash with a per-day keyed
    pseudonym.
  - FedAvg: magnitude bounds, one pending update per device per round, L2
    clipping of each client's delta, step weight capped, the global model
    kept in a bounded box, and a per-IP upload budget — a single sybil can no
    longer steer the global model.
  - Durability: unbuffered O_APPEND writes rolled back on failure (a full disk
    now returns 503 so the client retries, instead of acknowledging a find that
    was never written); torn-tail repair; corrupt state quarantined and rebuilt
    from the append-only log; eventIds persisted in the log so idempotency
    survives a hard kill; single-writer lock on DATA_DIR.
  - v3 client fields (f0, genus, posterior, range, snr, appVersion): optional,
    validated, and dropped individually when invalid (see _parse_detection).
  - Presence rows (app 3.3): `level: 'presence'` is "a mosquito was heard
    here" with no taxon at all — no species, name, disease, risk, genus or
    posterior (any of them is a 400). They are stored with `level`, merged per
    device (not per species) within RECENT_WINDOW, counted apart
    ('presence_detections') and mapped on their public grid point
    (/hotspots 'presence'); per-species aggregates never see them. Rows without
    `level` (clients before 3.3) are species rows, as before.
  - Public timeline (3.3.x privacy review): every public row shows its time
    to the UTC hour only, and is released only once the hour it arrived in has
    ended (PUBLIC_TIME_STEP): /log, /log.txt and /hotspots serve rows up to a
    public watermark, so polling them no longer gives an install's bedtime,
    waking or nights away. A presence square is published only once
    PRESENCE_MIN_INSTALLS installs have been heard there within
    PRESENCE_WINDOW_DAYS (k-anonymity); below it a presence row is published
    without its point. Presence rows carry a per-row pseudonym and
    `appVersion` is published as major.minor. Rows older than RETENTION_DAYS
    are rewritten without device hash or eventId, at the hour and the public
    point. A per-address budget limits new presence squares (ip:pcell) and
    /hotspots publishes at most PRESENCE_PUBLIC_MAX of them, busiest first.
  - Red-team review of the above (3.3.x):
      · Nothing public moves with a detection before its hour is released:
        /health no longer shows the eventId count, the last state save or
        the new-square counter (the admin view does), the public counts and
        the model counters are as of the last release, a detection does not
        touch the device counters, and /detection answers no arrival-ordered
        id (`detection_id` is the row's public id once released, else null).
      · Release batches are recorded in the log ({"op":"rel"}): the rows of a
        batch get their public ids in a keyed shuffle (no arrival order
        within the hour), and a presence row shows its point only if its
        square was public when the row was released — never retroactively.
        A square's public total counts only those rows.
      · A square needs PRESENCE_MIN_INSTALLS installs AND as many networks
        (keyed tags of the client's /24, IPv6 /48; never published, pruned
        after RETENTION_DAYS like the install tags); past PRESENCE_PUBLIC_MAX,
        /hotspots keeps the squares public longest, listed in key order.
      · Only a held row is merged into; at most DETECTION_LOG_MAX rows are
        held; compaction runs only in a process that is alone on DATA_DIR.
  - Statistics context (app 3.8): optional private fields — country (the
    server's own from the shared point, server_data/country-grid.json.gz; else
    the phone's time-zone country), os, formFactor, browser, installed, sens,
    sampleRate, utcOffset — each a closed set, dropped when invalid, never
    public; the operator reads them in /admin/detections, /admin/stats and
    /admin/export.csv (time, point and version in public form only).
    Retention keeps country, os and formFactor (utcOffset on a row without
    a point).

Kept from v12: append-only JSONL with {"op":"conf"} records replayed at load,
bounded deque in RAM, batched fsync/state saves by a background flusher, O(1)
active_now(). MUST run as ONE process (gunicorn --workers 1, threads are fine):
all state lives in this process and a second writer would corrupt DATA_DIR.
"""

import os, re, io, sys, gzip, json, math, time, hmac, errno, atexit, base64, bisect, hashlib, shutil
import threading, ipaddress, functools, itertools, traceback
from collections import deque, OrderedDict
from datetime import datetime, timezone
import numpy as np
from flask import Flask, request, jsonify, Response
from werkzeug.exceptions import HTTPException, NotFound
from werkzeug.middleware.proxy_fix import ProxyFix
try:
    import fcntl
except ImportError:          # non-POSIX dev box: the single-writer guard is skipped
    fcntl = None

SERVICE = 'MosquitoNet v13'


# ── Logging ───────────────────────────────────────────────────────────────────
# LOG_FORMAT=json emits one JSON object per line — Railway parses `level` (line
# colour, @level: filter) and `message`, and every other key becomes a
# filterable attribute (@component:Det, @event:detection). LOG_FORMAT=text keeps
# plain lines. Unset = json on Railway, text everywhere else (local, tests).
# gunicorn.conf.py applies the same rule to gunicorn's own log lines.
def _on_railway():
    return bool(os.environ.get('RAILWAY_ENVIRONMENT_ID') or os.environ.get('RAILWAY_PROJECT_ID'))

LOG_FORMAT = os.environ.get('LOG_FORMAT', '').strip().lower()
if LOG_FORMAT not in ('json', 'text'):
    LOG_FORMAT = 'json' if _on_railway() else 'text'

_LOG_LEVELS = ('debug', 'info', 'warn', 'error')
_TAG = re.compile(r'\[([A-Za-z][A-Za-z0-9_-]*)')
# The last ADMIN_LOG_LINES records, for the operator's server view (GET
# /admin/logs). RAM only: the platform keeps the durable copy of stdout.
ADMIN_LOG_LINES = 1000
_recent_logs = deque(maxlen=ADMIN_LOG_LINES)

def _log(msg, level='info', **fields):
    """All server logging goes through here: one record, flushed immediately (a
    piped stdout is block-buffered, so a crash used to swallow the last lines).
    `level` is debug / info / warn / error. Keyword fields become structured
    attributes in JSON mode (text mode prints the message only, so the message
    must stand on its own). Client-supplied values must be interpolated via
    _q() so they can't forge extra log lines; in JSON mode json.dumps escapes
    them as well."""
    if level not in _LOG_LEVELS:
        level = 'info'
    _recent_logs.append({'t': round(time.time(), 3), 'level': level, 'msg': str(msg)[:2000],
                         'event': fields.get('event')})
    if LOG_FORMAT == 'json':
        rec = {'level': level, 'message': msg}
        m = _TAG.match(msg)
        if m:
            rec['component'] = m.group(1)
        for k, v in fields.items():
            if k not in rec and v is not None:
                rec[k] = v
        print(json.dumps(rec, default=str, separators=(',', ':')), flush=True)
    else:
        print(msg, flush=True)

def _stack(e):
    """The traceback frames of exception `e` (code locations only). The
    exception's message — which may echo client input — is deliberately left
    out: callers log it separately through _q()."""
    return ''.join(traceback.format_tb(e.__traceback__)).rstrip() or None

def _q(v, n=64):
    """Log-safe rendering of an untrusted value: truncated, and repr() escapes
    newlines / ANSI escapes / bidi overrides, so a request can't inject lines."""
    return repr(str(v)[:n])

def _env_num(name, default, lo, hi, cast=float):
    """Numeric env setting with bounds. A typo must not crash the boot (that is
    a full outage) — it is logged and the safe default used instead."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        v = cast(raw)
        if lo <= v <= hi:
            return v
    except (TypeError, ValueError):
        pass
    _log(f'[config] ignoring invalid {name}={_q(raw)} (allowed {lo}..{hi}) — using {default}', 'warn')
    return default


app = Flask(__name__)
# Reject oversized bodies before they are parsed (→ 413). A real detection is
# < 2 KB and a model upload < 1 KB; 64 KB is ample headroom while bounding what
# a single request can make json.loads allocate.
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024

# Client IPs for rate limiting. Every documented deployment (Railway, Render,
# Fly, nginx/Caddy) puts exactly ONE reverse proxy in front of gunicorn, which
# appends the real peer address to X-Forwarded-For; ProxyFix trusts only that
# many hops from the right, so a client can't spoof its IP by sending its own
# X-Forwarded-For. Set TRUSTED_PROXY_HOPS=0 if gunicorn is exposed directly
# (else the header is attacker-controlled), 2 behind Cloudflare → Railway, etc.
TRUSTED_PROXY_HOPS = _env_num('TRUSTED_PROXY_HOPS', 1, 0, 5, int)
if TRUSTED_PROXY_HOPS:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=TRUSTED_PROXY_HOPS)


# ── Persistence ───────────────────────────────────────────────────────────────
DATA_DIR   = os.environ.get('DATA_DIR', '/tmp')
# A freshly-mounted volume may not have the directory yet; create it rather than
# failing every write for the life of the process.
try:
    os.makedirs(DATA_DIR, exist_ok=True)
except Exception as _e:
    _log(f'[DATA_DIR] could not create {DATA_DIR}: {_e} — falling back to /tmp', 'error')
    DATA_DIR = '/tmp'
STATE_FILE = os.path.join(DATA_DIR, 'mosquitonet_state.json')
LOG_FILE   = os.path.join(DATA_DIR, 'detections.jsonl')
LOCK_FILE  = os.path.join(DATA_DIR, '.mosquitonet.lock')
# Every process using DATA_DIR holds a SHARED lock on this file for its
# lifetime; compaction takes it EXCLUSIVE (without waiting), i.e. only while no
# other process uses DATA_DIR (_take_alone).
WRITERS_FILE = os.path.join(DATA_DIR, '.mosquitonet.writers')

# How many recent detections to keep in RAM. The JSONL on disk keeps the full
# durable history; this only bounds the live window used by /log and /log.txt.
# Without this the process OOMs at ~300k detections AND — because load_all()
# re-read the whole file at boot — could never start again (permanent outage).
DETECTION_LOG_MAX = _env_num('DETECTION_LOG_MAX', 20000, 100, 2_000_000, int)
# Idempotency window (eventId → detection id). Rebuilt from the log at boot, so
# a retry that arrives after a hard kill is still recognised as a duplicate.
SEEN_EVENTS_MAX   = _env_num('SEEN_EVENTS_MAX', 20000, 100, 1_000_000, int)
FLUSH_INTERVAL    = 5.0     # seconds between background fsync + state saves
# Seconds between [Stats] summary lines in the log (0 = off).
STATS_LOG_INTERVAL = _env_num('STATS_LOG_INTERVAL', 900, 0, 86400, int)

# Single lock for in-memory state AND every append to the detection log — no
# races possible. The slow, batched I/O (fsync, state-file rewrite) runs outside
# it under _io_lock. Lock order: _io_lock before write_lock, never the reverse.
write_lock = threading.Lock()
_io_lock   = threading.RLock()

_log_fd       = None    # O_APPEND fd of the JSONL (unbuffered: see _append_entry)
_dirty        = False   # state changed since last successful save
_log_unsynced = False   # bytes written but not yet fsynced
_write_failing = False  # last append failed (disk full / volume gone) → health 'degraded'
_last_state_save = None
_lock_fh      = None    # holds the single-writer flock on DATA_DIR
_writers_fh   = None    # holds a shared flock on WRITERS_FILE
single_instance = None  # True: we own DATA_DIR; False: another process does (!)
_stop = threading.Event()

# Operational counters — process lifetime only, surfaced by /health so abuse
# and storage trouble are visible without grepping logs.
counters = {k: 0 for k in ('rejected_detections', 'rejected_uploads', 'rejected_origin',
                           'rate_limited', 'clipped_updates', 'dropped_fields',
                           'write_errors', 'admin_logins', 'admin_login_failures',
                           'presence_unmapped', 'compacted_rows')}
# The ones the public /health shows: they move only on refused or throttled
# requests, failed writes and admin logins. Not 'dropped_fields' (it moves with
# an accepted detection: polled every minute it would date held rows again),
# 'presence_unmapped' (it told whether anyone had ever posted in a square, even
# one below the threshold, even this hour) nor 'compacted_rows' (it moves with
# the rows a detection brought in); the admin view shows every counter.
# Not 'clipped_updates': it moves at a FedAvg round, i.e. live after an
# upload, while the model and its counters are published by the hour.
_PUBLIC_COUNTERS = ('rejected_detections', 'rejected_uploads', 'rejected_origin', 'rate_limited',
                    'write_errors', 'admin_logins', 'admin_login_failures')
_counter_lock = threading.Lock()

def _count(name, n=1):
    with _counter_lock:
        counters[name] = counters.get(name, 0) + n


def _mark_dirty():
    """Flag state for the background flusher instead of paying a full
    serialize+fsync inside the request (that cost ~250 KB and 2 fsyncs per
    detection, capping throughput at ~100 req/s)."""
    global _dirty
    _dirty = True

def _fsync_dir(path):
    """fsync a directory so a just-renamed file survives power loss (the rename
    itself lives in the directory, not the file)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:    os.fsync(fd)
        finally: os.close(fd)
    except OSError:
        pass     # not supported on every filesystem — best effort

def _open_log():
    """Open the append log unbuffered with O_APPEND, mode 0600 (it holds device
    hashes and coordinates). If the file does not end in a newline, the previous
    process died mid-write: terminate the torn line first — otherwise the next
    record would be glued onto it and BOTH would be unparseable at the next boot."""
    fd = os.open(LOG_FILE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        size = os.fstat(fd).st_size
        if size:
            with open(LOG_FILE, 'rb') as f:
                f.seek(size - 1)
                if f.read(1) != b'\n':
                    os.write(fd, b'\n')
                    _log('[Log] torn final line (crash mid-write) — terminated so new records stay parseable', 'warn')
    except OSError as e:
        _log(f'[Log] tail check failed: {e}', 'warn')
    return fd

def _append_entry(entry):
    """Append one JSONL line. Called under write_lock. Returns True only if the
    WHOLE line reached the file; on any failure (ENOSPC, EIO, volume detached)
    the partial line is truncated away and False is returned, so the caller can
    answer 503 and the client keeps the find queued. (v12 swallowed the error and
    acknowledged the find — the client then deleted it: silent data loss.)
    Unbuffered os.write: a buffered writer that fails half-way keeps the rest in
    its buffer and would emit it later, corrupting the next line.
    fsync is batched by the background flusher — a hard kill can lose at most
    FLUSH_INTERVAL seconds of OS-buffered writes on power loss."""
    global _log_fd, _log_unsynced, _write_failing
    data = (json.dumps(entry, separators=(',', ':')) + '\n').encode('utf-8')
    try:
        if _log_fd is None:
            _log_fd = _open_log()
        start = os.lseek(_log_fd, 0, os.SEEK_END)
        try:
            view = memoryview(data)
            while view:
                n = os.write(_log_fd, view)
                if n <= 0:
                    raise OSError(errno.EIO, 'short write')
                view = view[n:]
        except OSError:
            try:    os.ftruncate(_log_fd, start)    # drop our partial line
            except OSError: pass
            raise
    except OSError as e:
        _write_failing = True
        _count('write_errors')
        _log(f'[append] FAILED ({errno.errorcode.get(e.errno, e.errno)}): {e}', 'error',
             event='write_failed', errno=errno.errorcode.get(e.errno, e.errno))
        return False
    _log_unsynced = True
    _write_failing = False
    return True

def _state_snapshot():
    """Shallow copy of everything the state file holds. Called under write_lock
    (~1 ms at the caps); serialising and fsyncing then happen OUTSIDE the lock —
    at 20k cells + 20k eventIds that is ~40 ms, plus an fsync that can take far
    longer on a network volume, which v12 made every request wait behind.
    (Cell dicts are only ever mutated by replacing an int value, which is safe
    to serialise concurrently; a presence cell's 'devs' dict is replaced, never
    mutated: _add_tag.)"""
    fed = _fed_pub
    return {
        'stats':           dict(stats),
        'next_id':         next_detection_id[0],
        'detection_cells': dict(detection_cells),
        'hotspot_cells':   dict(hotspot_cells),
        'presence_cells':  dict(presence_cells),
        # Squares carry their installs and networks ('devs', 'nets', 'pub'), and
        # 'total' counts only the rows shown at their point (format 3) …
        'presence_cells_v': 3,
        'install_tag_key': _install_tag_key(),  # … tagged with this key (_install_tag, _net_tag)
        'public_watermark': public_watermark[0],
        'seen_events':     dict(seen_events),
        'global_W':        global_W.tolist(),
        'global_b':        global_b.tolist(),
        # The model and its counters as published (_fed_public): as of the
        # start of interval 'cut'.
        'fed_public':      None if fed.get('cut') is None else {
            'cut': fed['cut'], 'total_uploads': fed['total_uploads'], 'total_rounds': fed['total_rounds'],
            'W': fed['W'].tolist(), 'b': fed['b'].tolist()},
    }

def _save_state(payload=None):
    """Atomically replace the state file (tmp + fsync + rename + dir fsync).
    Takes the snapshot itself when not given one, so it must NOT be called with
    write_lock held. Returns True on success — the flusher only clears the dirty
    flag then, so a failed save is retried instead of forgotten."""
    global _last_state_save
    if payload is None:
        with write_lock:
            payload = _state_snapshot()
    try:
        data = json.dumps(payload, separators=(',', ':'))
        tmp = STATE_FILE + '.tmp'
        with _io_lock:                   # one writer of the tmp file at a time
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, STATE_FILE)
            _fsync_dir(DATA_DIR)
        _last_state_save = datetime.now(timezone.utc).isoformat()
        return True
    except Exception as e:
        _count('write_errors')
        _log(f'[state] save FAILED: {e}', 'error', event='write_failed')
        return False

def _flush_once(lock_timeout=-1):
    """One maintenance pass (the flusher's body; also the exit flush):
      • release the rows whose arrival hour has ended (_release_due)
      • forget presence-square tags older than RETENTION_DAYS (_prune_tags,
        at most once per PRUNE_EVERY), so the state file never keeps them
      • evict devices idle beyond ACTIVE_SEC, keeping active_now() O(1)
      • evict recent_log entries past RECENT_WINDOW (they were retained forever)
      • fsync the append log and save state at most once per FLUSH_INTERVAL
        (previously every detection paid a full state serialize + 2 fsyncs)
    The sweeps and the snapshot run under write_lock; the fsync and the state
    write run after it is released, under _io_lock only. Both registries are
    ordered oldest-first, so sweeping stops at the first live entry instead of
    scanning everything under the lock. Returns False if write_lock could not
    be taken within lock_timeout (exit path: never hang shutdown forever)."""
    global _dirty, _log_unsynced
    with _io_lock:
        if not write_lock.acquire(timeout=lock_timeout):
            return False
        try:
            now = time.time()
            _release_due(now)          # an hour ended: its rows go public within FLUSH_INTERVAL
            if time.monotonic() >= _next_prune[0]:
                _next_prune[0] = time.monotonic() + PRUNE_EVERY
                _prune_tags(now)
            while device_registry:
                h = next(iter(device_registry))
                if now - device_registry[h] <= ACTIVE_SEC:
                    break
                device_registry.pop(h, None)
                session_registry.pop(h, None)
            while recent_log:
                k = next(iter(recent_log))
                if now - recent_log[k]['ts'] <= RECENT_WINDOW:
                    break
                recent_log.pop(k, None)
            fd = _log_fd if _log_unsynced else None
            _log_unsynced = False
            snap = _state_snapshot() if _dirty else None
            _dirty = False
        finally:
            write_lock.release()
        if fd is not None:
            try:
                os.fsync(fd)    # fd is only ever closed under _io_lock, which we hold
            except OSError as e:
                _log(f'[sync] {e}', 'error', event='write_failed')
                _log_unsynced = True
        if snap is not None and not _save_state(snap):
            _dirty = True       # retried on the next pass instead of forgotten
        return True


# ── Retention (RETENTION_DAYS) ────────────────────────────────────────────────
# The JSONL kept every row's stable device hash, eventId, client time and
# client point forever. A row older than RETENTION_DAYS is rewritten to what
# /log already publishes of it: no device hash, no eventId, its time to the
# hour, its public point, its public pseudonym ('pdev') and app version — so
# every public output is unchanged — plus the science fields (frequency,
# confidence, f0, snr, range, the taxon of a species row, and the room
# temperature tempC/tempSource: science data, with no hash left to tie it to
# an install) and the coarsest statistics context: country, OS and form
# factor. Not the browser, installed flag, sensitivity or sample rate: at one
# ~5 km public point they would fingerprint an install and link its rows again
# once the hash is gone. The UTC offset stays only on a row without a point
# (a located row's point already gives its time zone). Its conf-update lines lose their eventId and time. Ids stay, so
# counters, /log paging and the boot recount work as before; the idempotency
# map lives in the state file, and the log keeps eventIds for RETENTION_DAYS.
_COMPACT_KEEP = ('level', 'species', 'name', 'disease', 'risk', 'asymptomatic', 'freq', 'conf',
                 'f0', 'genus', 'posterior', 'range', 'snr', 'tempC', 'tempSource', 'unmapped',
                 'country', 'countrySource', 'os', 'formFactor')
_TS_FIELD_RE = re.compile(rb'"ts":"([^"\\]{1,40})"')
_ID_FIELD_RE = re.compile(rb'"id":(\d{1,19})')

def _expired(rec, cutoff):
    if rec.get('compacted'):
        return False
    t = _ts_epoch(rec.get('ts'))
    return t is None or t < cutoff

def _compacted(rec):
    """The minimal form of a stored row (see above). The network tag ('net')
    goes with the device hash. A row in RAM keeps its release facts (public id,
    batch, point shown: _release_batch); in the file they live in the row's
    {"op":"rel"} record, which compaction copies as it is."""
    out = {'id': rec['id'], 'ts': _public_ts(rec.get('ts')), 'compacted': True,
           'pdev': _public_device(rec)}
    pt = _public_point(rec)
    out['lat'], out['lng'] = pt if pt else (None, None)
    for k in _COMPACT_KEEP + ('pid', 'plo', 'pt'):
        if k in rec:
            out[k] = rec[k]
    version = _public_version(rec.get('appVersion'))
    if version:
        out['appVersion'] = version
    if out['lat'] is None and _is_int(rec.get('utcOffset')):
        out['utcOffset'] = rec['utcOffset']
    return out

def _compact_lines(src, dst, limit, cutoff, ids):
    """Copy JSONL lines from `src` (binary, from where it stands to byte `limit`,
    or to EOF) to `dst`, rows past retention compacted. `ids` (bounded set +
    order) collects compacted row ids, so their conf lines are stripped too.
    With dst None it only looks, and stops at the first line to rewrite.
    Returns how many lines were (or would be) rewritten."""
    n = 0
    seen, order = ids
    while limit is None or src.tell() < limit:
        line = src.readline()
        if not line:
            break
        out = line
        if b'"op":' in line:
            if b'"eid"' in line or b'"at"' in line:
                m = _ID_FIELD_RE.search(line)
                if m and int(m.group(1)) in seen:
                    try:
                        rec = json.loads(line)
                        out = (json.dumps({'op': rec['op'], 'id': rec['id'], 'conf': rec.get('conf')},
                                          separators=(',', ':')) + '\n').encode()
                    except Exception:
                        pass
        elif b'"compacted":true' in line:
            m = _ID_FIELD_RE.search(line)
            if m:
                seen.add(int(m.group(1))); order.append(int(m.group(1)))
        else:
            m = _TS_FIELD_RE.search(line)
            t = _ts_epoch(m.group(1).decode('utf-8', 'replace')) if m else None
            if t is None or t < cutoff:
                try:
                    rec = json.loads(line)
                except Exception:
                    rec = None
                if (isinstance(rec, dict) and rec.get('op') is None and _is_int(rec.get('id'))
                        and rec['id'] >= 1 and _expired(rec, cutoff)):
                    if dst is None:
                        return 1
                    out = (json.dumps(_compacted(_bounded_record(rec)), separators=(',', ':')) + '\n').encode()
                    seen.add(rec['id']); order.append(rec['id'])
        while len(order) > 200_000:
            seen.discard(order.popleft())
        if out is not line:
            n += 1
            if dst is None:
                return n
        if dst is not None:
            dst.write(out)
    return n

def _compact_log(now=None):
    """Rewrite the JSONL with every row older than RETENTION_DAYS compacted.
    Atomic like the state save: a temp file, fsynced, renamed over the log.
    Lines appended meanwhile are copied over under write_lock just before the
    rename (and the append fd reopened), so no row is lost. The same rows are
    compacted in RAM (not those still held for release: their release facts
    land on the dict _held refers to). Returns the number of lines rewritten.
    At boot, then every RETENTION_EVERY by the flusher.

    Only in a process that is alone on DATA_DIR (_take_alone): another
    process appending to the log would go on writing to the replaced file,
    and every row it acknowledged from then on would be lost. And the file
    must be exactly what was copied when it is replaced (same inode, same
    size), else the pass is abandoned and the log left as it is. Either way
    the flusher tries again within PRUNE_EVERY (_compact_skipped)."""
    global _log_fd, _log_unsynced
    if RETENTION_DAYS <= 0:
        return 0
    now = time.time() if now is None else now
    cutoff = now - RETENTION_DAYS * 86400
    tmp = LOG_FILE + '.compact'
    with _io_lock:
        _compact_skipped[0] = True
        if not _take_alone():
            _log('[Retention] compaction skipped: another process may be using DATA_DIR '
                 f'(single_instance={single_instance}); retried within the hour', 'warn',
                 event='retention_skipped')
            return 0
        try:
            with write_lock:                       # a line boundary: appends are whole lines
                size0 = os.path.getsize(LOG_FILE)
            with open(LOG_FILE, 'rb') as src:
                if not _compact_lines(src, None, size0, cutoff, (set(), deque())):
                    _compact_skipped[0] = False
                    return 0
            ids = (set(), deque())
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'wb') as dst, open(LOG_FILE, 'rb') as src:
                n = _compact_lines(src, dst, size0, cutoff, ids)
                with write_lock:
                    n += _compact_lines(src, dst, None, cutoff, ids)    # what arrived meanwhile
                    cur, mine = os.stat(LOG_FILE), os.fstat(src.fileno())
                    if (cur.st_ino, cur.st_dev, cur.st_size) != (mine.st_ino, mine.st_dev, src.tell()):
                        raise RuntimeError('the log changed under the pass (another writer?)')
                    dst.flush()
                    os.fsync(dst.fileno())
                    os.replace(tmp, LOG_FILE)
                    _fsync_dir(DATA_DIR)
                    if _log_fd is not None:                # it points at the old file
                        try: os.close(_log_fd)
                        except OSError: pass
                        _log_fd = None
                    _log_unsynced = False
                    wm = public_watermark[0]
                    if any(e['id'] <= wm and _expired(e, cutoff) for e in detection_log):
                        kept = [_compacted(e) if e['id'] <= wm and _expired(e, cutoff) else e
                                for e in detection_log]
                        detection_log.clear()
                        detection_log.extend(kept)
        except FileNotFoundError:
            _compact_skipped[0] = False
            return 0
        except Exception as e:
            try: os.remove(tmp)
            except OSError: pass
            _count('write_errors')
            _log(f'[Retention] compaction FAILED, log unchanged: {type(e).__name__}: {e}', 'error',
                 event='write_failed', stack=_stack(e))
            return 0
        finally:
            _end_alone()
    _compact_skipped[0] = False
    _count('compacted_rows', n)
    _log(f'[Retention] {n} log line(s) older than {RETENTION_DAYS} days compacted '
         '(no device hash or eventId; hour; public point)', event='retention', compacted=n)
    return n


# ── Load-time type checking ───────────────────────────────────────────────────
# Everything read back from disk is re-validated: a hand-edited, truncated or
# legacy file must degrade gracefully, never poison the running process (a
# string in stats['total_detections'] used to make EVERY detection a 500).
def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def _finite(v):
    """Strict number → float, or None. Accepts int/float and short numeric
    strings (older clients); rejects bool, NaN and ±Inf (json.loads accepts the
    NaN/Infinity literals, so they DO arrive)."""
    if isinstance(v, bool):
        return None
    try:
        if isinstance(v, (int, float)):
            f = float(v)
        elif isinstance(v, str) and len(v) <= 32:
            f = float(v)
        else:
            return None
    except (ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None

def _bstr(v, n):
    return v[:n] if isinstance(v, str) else None

def _bounded_record(rec):
    """Rebuild a detection record read from the JSONL with known keys only and
    bounded values. Rows written before v13 could carry arbitrarily large
    strings (a few hundred such rows can exhaust RAM at boot) or odd types."""
    out = {'id': rec['id']}
    for k, n in (('ts', 40), ('device', 16), ('species', 40), ('name', 64),
                 ('disease', 128), ('risk', 16), ('conf_updated', 40),
                 ('genus', 24), ('range', 8), ('appVersion', 16), ('eid', 64), ('tempSource', 8),
                 ('pdev', 16), ('net', 16), ('country', 2), ('countrySource', 8),
                 ('os', 8), ('formFactor', 8), ('browser', 8)):
        if k in rec:
            out[k] = _bstr(rec[k], n)
    for k in ('lat', 'lng', 'freq', 'conf', 'f0', 'snr', 'tempC'):
        if k in rec:
            out[k] = _finite(rec[k])
    if 'asymptomatic' in rec:
        out['asymptomatic'] = rec['asymptomatic'] is True
    for k in ('sens', 'sampleRate', 'utcOffset'):
        if _is_int(rec.get(k)):
            out[k] = rec[k]
    if isinstance(rec.get('installed'), bool):
        out['installed'] = rec['installed']
    for k in ('compacted', 'unmapped'):          # retention form; refused by the new-square budget
        if rec.get(k) is True:
            out[k] = True
    post = rec.get('posterior')
    if isinstance(post, list):
        clean = [{'id': p['id'][:40], 'p': _finite(p.get('p'))}
                 for p in post[:POSTERIOR_MAX]
                 if isinstance(p, dict) and isinstance(p.get('id'), str)]
        if clean:
            out['posterior'] = clean
    if rec.get('level') in LEVELS:
        out['level'] = rec['level']
        if rec['level'] == 'presence':           # never a taxon on a presence row
            for k in TAXON_FIELDS:
                out.pop(k, None)
    return out

def _load_state_file():
    """Read and type-check the state file. Returns True if usable state was
    loaded. A file that exists but cannot be parsed is renamed aside (kept for
    forensics) and the caller rebuilds what it can from the append-only log —
    v12 silently started from zero and overwrote the evidence 5 s later."""
    global detection_cells, hotspot_cells, presence_cells, seen_events, global_W, global_b
    try:
        with open(STATE_FILE, encoding='utf-8') as f:
            d = json.load(f)
        if not isinstance(d, dict):
            raise ValueError('state root is not an object')
    except FileNotFoundError:
        _log('[State] no state file — fresh start (cells/counters rebuilt from the log if present)')
        return False
    except Exception as e:
        bad = f'{STATE_FILE}.corrupt-{int(time.time())}'
        try:
            os.replace(STATE_FILE, bad)
        except OSError:
            bad = '(could not move it aside)'
        _log(f'[State] CORRUPT state file ({type(e).__name__}: {_q(e, 120)}) moved to {bad} '
              f'— rebuilding counters and cells from the detection log', 'error')
        return False

    st = d.get('stats') if isinstance(d.get('stats'), dict) else {}
    for k in stats:
        v = st.get(k)
        if k == 'last_aggregate':
            if v is None or isinstance(v, str):
                stats[k] = v if v is None else v[:40]
        elif _is_int(v) and v >= 0:
            stats[k] = v
    if _is_int(d.get('next_id')) and d['next_id'] >= 1:
        next_detection_id[0] = d['next_id']

    def _cells(raw):
        out = {}
        if not isinstance(raw, dict):
            return out
        for k, v in raw.items():
            if (isinstance(k, str) and len(k) <= 80 and isinstance(v, dict)
                    and _is_int(v.get('total')) and _finite(v.get('lat')) is not None
                    and _finite(v.get('lng')) is not None and isinstance(v.get('species'), str)):
                out[k] = {'species': v['species'][:40], 'total': v['total'],
                          'risk': str(v.get('risk', 'UNKNOWN'))[:16],
                          'lat': _finite(v['lat']), 'lng': _finite(v['lng'])}
        return out
    detection_cells = _cells(d.get('detection_cells'))
    hotspot_cells   = _cells(d.get('hotspot_cells'))
    _trim(detection_cells, DETECTION_CELLS_MAX)
    _trim(hotspot_cells, DETECTION_CELLS_MAX)

    def _pcells(raw):
        out = {}
        if not isinstance(raw, dict):
            return out
        for k, v in raw.items():
            if not (isinstance(k, str) and len(k) <= 40 and isinstance(v, dict)
                    and _is_int(v.get('total')) and v['total'] >= 0):
                continue
            lat, lng = _finite(v.get('lat')), _finite(v.get('lng'))
            if lat is not None and lng is not None and -90 <= lat <= 90 and -180 <= lng <= 180:
                since = v.get('since')
                cell = {'lat': lat, 'lng': lng, 'total': v['total'], 'devs': {}, 'nets': {}, 'pub': 0,
                        'since': since if _is_int(since) and since >= 0 else 0}
                for field, keep in (('devs', PRESENCE_MIN_INSTALLS), ('nets', NETS_KEEP)):
                    tags = v.get(field)
                    if isinstance(tags, dict):
                        for tag, t in itertools.islice(tags.items(), 64):
                            if isinstance(tag, str) and 1 <= len(tag) <= 16 and _is_int(t) and t >= 0:
                                _add_tag(cell, field, tag, t, keep)
                cell['pub'] = _pub_until(cell)            # re-derived for today's threshold
                if cell['total'] or cell['devs'] or cell['nets']:
                    out[k] = cell
        return out
    # Squares written before format 3 do not say which networks were heard in
    # them (and their totals count rows never shown), a 3.3.0 server's not even
    # which installs, and a server before 3.3 writes none at all (a rollback,
    # then forward again): all are recounted from the log (load_all), never
    # left empty or published without the threshold. Tags made with another
    # PSEUDONYM_SECRET would count each install twice towards the threshold:
    # recount those too.
    _state_has['presence_v3'] = (d.get('presence_cells_v') == 3
                                 and d.get('install_tag_key') == _install_tag_key())
    presence_cells = _pcells(d.get('presence_cells')) if _state_has['presence_v3'] else {}
    _trim(presence_cells, DETECTION_CELLS_MAX)
    wm = d.get('public_watermark')
    _state_has['watermark'] = wm if _is_int(wm) and wm >= 0 else None
    fp = d.get('fed_public')
    if (isinstance(fp, dict) and _is_int(fp.get('cut')) and _is_int(fp.get('total_uploads'))
            and _is_int(fp.get('total_rounds')) and _valid_weights({'W': fp.get('W'), 'b': fp.get('b')})):
        _fed_pub.update(cut=fp['cut'], total_uploads=fp['total_uploads'], total_rounds=fp['total_rounds'],
                        W=np.array(fp['W'], dtype=float), b=np.array(fp['b'], dtype=float))

    se = d.get('seen_events')
    seen_events = {k: v for k, v in se.items() if isinstance(k, str) and len(k) <= 64 and _is_int(v)} \
        if isinstance(se, dict) else {}
    _trim(seen_events, SEEN_EVENTS_MAX)

    # Restore the trained global model — but only if it is well-shaped, finite
    # and in bounds; otherwise keep the seed rather than adopt a corrupt blob.
    if 'global_W' in d and 'global_b' in d:
        if _valid_weights({'W': d['global_W'], 'b': d['global_b']}):
            global_W = np.array(d['global_W'], dtype=float)
            global_b = np.array(d['global_b'], dtype=float)
        else:
            _log('[State] persisted global model invalid — keeping seed', 'warn')
    _log(f'[State] loaded, total={stats["total_detections"]}, seen_events={len(seen_events)}, '
          f'rounds={stats["total_rounds"]}')
    return True

def _trim(d, cap):
    """Evict the oldest entries of an insertion-ordered dict down to `cap`."""
    while len(d) > cap:
        d.pop(next(iter(d)), None)

def _scan_releases():
    """The release records of the log ({"op":"rel"}, appended by
    _release_batch), in order: [[lo, hi, shown bits, run]]. A quick first
    pass (a bytes test per line), so the main pass knows, as it reads each
    row, whether it was released and whether its point was shown. One record
    per released batch: about one an hour — but one per row with
    PUBLIC_TIME_STEP 0, so consecutive one-row batches are kept as one run
    (`run`: each row its own batch, its public id its id), a bit per row."""
    rels = []
    try:
        with open(LOG_FILE, 'rb') as f:
            for line in f:
                if b'"rel"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                lo, hi = rec.get('lo'), rec.get('hi')
                if not (rec.get('op') == 'rel' and _is_int(lo) and _is_int(hi) and 1 <= lo <= hi
                        and (not rels or lo > rels[-1][1])):
                    continue
                bits = b''
                if isinstance(rec.get('pts'), str):
                    try:
                        bits = base64.b64decode(rec['pts'], validate=True)
                    except (ValueError, TypeError):
                        bits = b''
                if lo == hi and rels and rels[-1][3] and rels[-1][1] + 1 == lo:
                    run = rels[-1]                  # one more one-row batch
                    run[1] = lo
                    if _bit(bits, 0):
                        i = lo - run[0]
                        run[2].extend(bytes((i >> 3) + 1 - len(run[2])))
                        run[2][i >> 3] |= 1 << (i & 7)
                    continue
                rels.append([lo, hi, bytearray(bits), lo == hi])
    except OSError:
        pass
    return rels

def _shown(e):
    """Whether a released row's point was shown at its release. A row
    released with no release record (by a server before them): only while
    there is no threshold at all — with one, it is not known whether its
    square was public when it was released."""
    return e.get('pt', False) if 'plo' in e else PRESENCE_MIN_INSTALLS <= 1

def _bit(bits, i):
    return (i >> 3) < len(bits) and (bits[i >> 3] >> (i & 7)) & 1 == 1

def _apply_release(e, rel):
    """Set a row's release facts from its batch record: its public id ('pid',
    _batch_pid), its batch ('plo') and whether its point is shown ('pt')."""
    lo, hi, bits, run = rel
    if run:
        e['pid'] = e['plo'] = e['id']
    else:
        e['pid'] = _batch_pid(lo, hi, e['id'])
        e['plo'] = lo
    if _bit(bits, e['id'] - lo):
        e['pt'] = True

def _load_log(rebuild_cells, rebuild_presence=None, state_ok=False, state_wm=None):
    """Stream the JSONL. `detection_log` is a bounded deque, so a huge file can
    never blow up RAM at boot — only the tail is kept. {"op":"conf"} lines are
    confidence updates replayed onto the entry they refer to. Records carry
    their eventId ('eid'), so the idempotency map is rebuilt from the durable
    log rather than trusting a state file that may be up to FLUSH_INTERVAL old.
    If the state file was missing/corrupt, hotspot cells are recounted too;
    presence squares also when the state file's predate format 3
    (rebuild_presence).

    Which rows are public: those up to the state file's watermark
    (`state_wm`) or covered by a release record (_scan_releases), whichever
    reaches further; the rest were not public yet and are held again (released
    at the end of this hour) — at most HELD_MAX of them, the newest, so every
    held row is in the in-memory log; any older ones go public at once,
    without their point. Rows between the state's watermark and the last
    release record were released after the state was saved (a hard kill):
    they are counted into the squares now. With a state file from a server
    before the watermark (which published at once) every row is public; with
    no state file, every row the release records cover (all of them if there
    are none). A row no release record covers keeps its id as its public id
    and shows no point."""
    if rebuild_presence is None:
        rebuild_presence = rebuild_cells
    conf_updates = {}
    eid_tail = deque(maxlen=SEEN_EVENTS_MAX)
    held = deque()          # rows not yet public, at most HELD_MAX (all in detection_log)
    now = time.time()
    n_read = n_bad = max_id = n_presence = late = 0
    rels = _scan_releases()
    los = [r[0] for r in rels]
    rel_hi = rels[-1][1] if rels else 0
    if state_ok and state_wm is not None:
        top, counted = max(state_wm, rel_hi), state_wm
    elif state_ok:
        top, counted = math.inf, math.inf
    else:
        top, counted = (rel_hi if rels else math.inf), 0
    species_upto = 0 if rebuild_cells else counted
    presence_upto = 0 if rebuild_presence else counted

    def rel_of(rid):
        j = bisect.bisect_right(los, rid) - 1
        return rels[j] if j >= 0 and rels[j][1] >= rid else None

    try:
        with open(LOG_FILE, encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    n_bad += 1          # torn line from a crash, or garbage
                    continue
                if isinstance(rec, dict) and rec.get('op') == 'rel':
                    continue            # read by _scan_releases
                if not isinstance(rec, dict) or not _is_int(rec.get('id')) or rec['id'] < 1:
                    n_bad += 1
                    continue
                rid, op, eid = rec['id'], rec.get('op'), rec.get('eid')
                if op == 'conf':
                    c = _finite(rec.get('conf'))
                    if c is not None and 0.0 <= c <= 1.0:
                        u = conf_updates.setdefault(rid, {})
                        u['conf'] = c
                        if isinstance(rec.get('at'), str):
                            u['at'] = rec['at'][:40]
                    if isinstance(eid, str) and len(eid) <= 64:
                        eid_tail.append((eid, rid))
                    # conf ops always follow their detection closely; forget the
                    # ones whose record has already scrolled out of the window,
                    # so this map stays bounded on a multi-million-line file.
                    if len(conf_updates) > 2 * DETECTION_LOG_MAX and detection_log:
                        head = detection_log[0]['id']
                        for k in [k for k in conf_updates if k < head]:
                            del conf_updates[k]
                    continue
                if op is not None:
                    n_bad += 1          # unknown record type (from a newer version?)
                    continue
                rec = _bounded_record(rec)
                n_read += 1
                n_presence += rec.get('level') == 'presence'
                max_id = max(max_id, rid)
                detection_log.append(rec)     # deque(maxlen) evicts the head
                if isinstance(rec.get('eid'), str):
                    eid_tail.append((rec['eid'], rid))
                if rid > top:
                    held.append(rec)
                    if len(held) > HELD_MAX:
                        # More unreleased rows than may wait (a stale state
                        # file): the oldest go public now, without a point
                        # or a release record — they have left the in-memory
                        # log anyway, so only the counts see them.
                        old = held.popleft()
                        late = old['id']
                        _count_cell(old)
                        _count_logged_presence(old, now, PRESENCE_MIN_INSTALLS <= 1)
                    continue
                if rid > species_upto:
                    _count_cell(rec)
                if rid > presence_upto and _row_level(rec) == 'presence':
                    rel = rel_of(rid)
                    _count_logged_presence(rec, now, _bit(rel[2], rid - rel[0]) if rel else PRESENCE_MIN_INSTALLS <= 1)
    except FileNotFoundError:
        _log(f'[Log] starting fresh at {LOG_FILE}')
        return
    except Exception as e:
        _log(f'[Log load] {e}', 'error', stack=_stack(e))
        return
    for e in detection_log:
        u = conf_updates.get(e['id'])
        if u:
            e['conf'] = u['conf']
            if 'at' in u:
                e['conf_updated'] = u['at']
        rel = rel_of(e['id']) if e['id'] <= top else None
        if rel is not None:
            _apply_release(e, rel)
    for eid, rid in eid_tail:                  # the log is the source of truth:
        seen_events.pop(eid, None)             # newest last, so trimming evicts oldest
        seen_events[eid] = rid
    _trim(seen_events, SEEN_EVENTS_MAX)
    # Self-heal counters from the durable log. State is saved by a background
    # flusher, so a hard kill (SIGKILL/OOM) can leave state.json slightly
    # behind the append-only log. Detection ids are sequential, so the log
    # tells us where to resume — this prevents duplicate detection ids and
    # stops the public "total detections" counter going backwards.
    if max_id:
        if next_detection_id[0] <= max_id:
            _log(f'[State] next_id {next_detection_id[0]} behind log (max {max_id}) — recovering', 'warn')
            next_detection_id[0] = max_id + 1
        if stats['total_detections'] < max_id:
            _log(f'[State] total_detections {stats["total_detections"]} behind log — recovering to {max_id}', 'warn')
            stats['total_detections'] = max_id
    # The log keeps every row ever stored, so it counts presence rows exactly.
    stats['presence_detections'] = max(stats['presence_detections'], n_presence)
    public_watermark[0] = max(public_watermark[0], max_id if top == math.inf else top, late)
    for rec in held:                          # stored, not yet public: public at this hour's end
        place = _presence_place(rec) if _row_level(rec) == 'presence' else None
        own = not rec.get('compacted')
        dev = rec.get('device')
        _hold(rec, now, place, _install_tag(dev) if own and isinstance(dev, str) else None,
              _logged_net(rec) if own else None)
    _pub_log_size[0] = max(0, len(detection_log) - len(_held))
    if n_bad:
        _log(f'[Log] skipped {n_bad} unparseable/invalid line(s)', 'warn')
    _log(f'[Log] {n_read} entries on disk; kept most recent {len(detection_log)} '
          f'(cap {DETECTION_LOG_MAX}), {len(conf_updates)} conf-updates replayed, '
          f'{len(eid_tail)} eventIds recovered, {len(rels)} release records, '
          f'{len(_held)} held for release'
          + (f', {len(detection_cells)} cells rebuilt' if rebuild_cells else '')
          + (f', {len(presence_cells)} presence cells rebuilt' if rebuild_presence else ''))

def _count_logged_presence(rec, now, shown):
    """Count a released presence row read back from the log into its square
    (a rebuild, or a row released after the state was saved). The install and
    its network are heard at the row's own time — the server's arrival time is
    not stored — never later than now; a compacted row has neither. The
    square's total counts the row only if its point was shown when it was
    released (its release record says)."""
    if _row_level(rec) != 'presence' or rec.get('unmapped'):
        return
    place = _presence_place(rec)
    if place is None:
        return
    t = _ts_epoch(rec.get('ts'))
    own = not rec.get('compacted') and t is not None
    dev = rec.get('device')
    cell = _square(place)
    if own:
        _heard(cell, _install_tag(dev) if isinstance(dev, str) else None, _logged_net(rec), min(t, now))
    if shown:
        cell['total'] += 1
        if not cell.get('since'):
            cell['since'] = int(min(t, now)) if own else int(now)
    _trim_presence(now)

def load_all():
    state_ok = _load_state_file()
    rebuild_presence = not (state_ok and _state_has['presence_v3'])
    _load_log(rebuild_cells=not state_ok, rebuild_presence=rebuild_presence, state_ok=state_ok,
              state_wm=_state_has['watermark'] if state_ok else None)
    if (not state_ok or rebuild_presence) and detection_log:
        _mark_dirty()          # persist the rebuilt state on the first flush

def _acquire_single_writer_lock():
    """Advisory flock on DATA_DIR. Two processes sharing DATA_DIR (gunicorn
    --workers 2, WEB_CONCURRENCY injected by a platform, an overlapping
    deploy) each keep their own in-memory state and overwrite each other's
    state file — silent data loss. We can't safely refuse to boot (that is an
    outage), so we shout in the logs and report it in /health instead."""
    global _lock_fh, single_instance
    if fcntl is None:
        return
    try:
        _lock_fh = open(LOCK_FILE, 'a+')
    except OSError as e:
        # Can't even create the lock file: a permissions/volume problem (which
        # /health's `writable` reports), not a second writer — don't cry wolf.
        _log(f'[lock] cannot open {LOCK_FILE}: {e} — single-writer check skipped', 'warn')
        return
    try:
        fcntl.flock(_lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        single_instance = True
    except OSError as e:
        if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            _log(f'[lock] flock failed: {e} — single-writer check skipped', 'warn')
            return
        single_instance = False
        _log(f'[lock] WARNING: another process already holds {LOCK_FILE}.\n'
             '          Run exactly ONE worker per DATA_DIR (gunicorn --workers 1);\n'
             '          concurrent writers lose detections and corrupt the state file.',
             'error', event='second_writer')

def _join_writers():
    """Hold a SHARED lock on WRITERS_FILE for the life of the process (see
    _take_alone). Blocking: only a running compaction holds it exclusively,
    and only for that pass."""
    global _writers_fh
    if fcntl is None:
        return
    try:
        fh = open(WRITERS_FILE, 'a+')
    except OSError as e:
        _log(f'[lock] cannot open {WRITERS_FILE}: {e} — retention compaction disabled', 'warn')
        return
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
    except OSError as e:
        fh.close()
        _log(f'[lock] flock failed: {e} — retention compaction disabled', 'warn')
        return
    _writers_fh = fh

def _take_alone():
    """True if this process may rewrite the log: it owns the single-writer lock
    AND no other process holds WRITERS_FILE (every one does, shared, from
    boot to exit — whether or not it got the single-writer lock). Holds it
    EXCLUSIVE until _end_alone, so a process booting meanwhile waits at
    _join_writers, before it reads or appends anything. Under _io_lock."""
    if _writers_fh is None or single_instance is not True:
        return False
    try:
        fcntl.flock(_writers_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        # flock converts by dropping the lock first: take the shared one back.
        try: fcntl.flock(_writers_fh.fileno(), fcntl.LOCK_SH)
        except OSError: pass
        return False

def _end_alone():
    if _writers_fh is not None:
        try: fcntl.flock(_writers_fh.fileno(), fcntl.LOCK_SH)
        except OSError: pass

@atexit.register
def _flush_on_exit():
    global _dirty
    if _stop.is_set():
        return                 # already shut down (tests / double signal)
    _stop.set()
    _log('[Exit] flushing...')
    _dirty = True              # always write a final state file
    # Append-only log: just fsync, never rewrite the whole file. Bounded wait:
    # never hang the shutdown forever behind a stuck request.
    if not _flush_once(lock_timeout=10):
        _log('[Exit] state lock busy for 10 s — fsyncing the log only', 'warn')
        with _io_lock:
            if _log_fd is not None:
                try: os.fsync(_log_fd)
                except OSError: pass
    with _counter_lock:
        ctr = dict(counters)
    _log('[Exit] done', event='exit', total_detections=stats.get('total_detections'),
         uptime_seconds=int(time.time() - start_time), **ctr)

def _graceful_exit(signum, _frame):
    """Plain `python federated_server.py` dies on SIGTERM WITHOUT running atexit,
    which would drop the batched state (counters, seen_events, trained model).
    Flush explicitly, then exit. Under gunicorn the worker raises SystemExit and
    atexit runs, so this is only installed for the standalone path."""
    _log(f'[Signal {signum}] flushing before exit')
    try:
        _flush_on_exit()
    finally:
        os._exit(0)

def _shutdown(flush=True):
    """Stop the flusher and release files/locks. For tests and embedding:
    flush=False emulates a hard kill (no final fsync/state save)."""
    global _log_fd, _lock_fh, _writers_fh
    if flush:
        _flush_on_exit()
    _stop.set()
    with _io_lock, write_lock:          # lock order: _io_lock, then write_lock
        if _log_fd is not None:
            try: os.close(_log_fd)
            except OSError: pass
            _log_fd = None
    if _lock_fh is not None:
        try: _lock_fh.close()
        except OSError: pass
        _lock_fh = None
    with _io_lock:
        if _writers_fh is not None:
            try: _writers_fh.close()
            except OSError: pass
            _writers_fh = None


# ── Model ─────────────────────────────────────────────────────────────────────
global_W = np.array([[ 2.8,0.9,1.2,0.8],[-0.6,0.7,1.0,0.7],
                     [-1.1,0.7,1.0,0.6],[ 1.8,0.8,1.3,0.9]], dtype=float)
global_b = np.array([-0.4,-0.3,-0.3,-0.4], dtype=float)

# Poisoning resistance. The model is a 4×4 logistic layer; the seed is within
# ±3 and the client trains with LR 0.01 and clipped gradients, so no honest
# upload comes anywhere near these bounds.
FED_WEIGHT_ABS_MAX = 50.0   # any |w| above this is rejected outright (400)
# Clipping bounds each ROUND, not the sum of rounds: sybils (device ids are free)
# could drive many rounds in one direction until the global model itself passed
# FED_WEIGHT_ABS_MAX — honest clients merging it would then be rejected, and the
# persisted model would fail validation and silently reset at the next boot. So
# the global model is kept inside a box well within the upload bound.
FED_GLOBAL_ABS_MAX = 20.0
FED_CLIP_NORM  = _env_num('FED_CLIP_NORM', 2.0, 0.01, 1000.0)   # L2 cap on (client − global)
FED_MAX_STEPS  = 50         # step weight cap (honest clients send 1, up to ~20 when catching up; was 500)
# The model and its counters as published: as of the start of the current
# PUBLIC_TIME_STEP interval ('cut'), live when it is 0. A phone uploads its
# model after training on its own detections, so a live upload count (or a
# model that moved) would date a held detection again. Rolled on the first
# public read or upload of each interval, before that upload counts.
_fed_pub = {'cut': None, 'total_uploads': 0, 'total_rounds': 0, 'W': None, 'b': None}

def _fed_roll(now):
    if PUBLIC_TIME_STEP <= 0:
        return
    cut = int(now // PUBLIC_TIME_STEP)
    if cut != _fed_pub['cut']:
        _fed_pub.update(cut=cut, total_uploads=stats['total_uploads'], total_rounds=stats['total_rounds'],
                        W=global_W.copy(), b=global_b.copy())

def _fed_public(now):
    """{'total_uploads', 'total_rounds', 'W', 'b'} as published. Under write_lock."""
    if PUBLIC_TIME_STEP <= 0:
        return {'total_uploads': stats['total_uploads'], 'total_rounds': stats['total_rounds'],
                'W': global_W, 'b': global_b}
    _fed_roll(now)
    return _fed_pub


# ── State ─────────────────────────────────────────────────────────────────────
device_registry   = {}     # ACTIVE devices, oldest-seen first; hash → last_seen
known_devices     = OrderedDict()  # recently seen hashes (ever-count dedupe), LRU-bounded
session_registry  = {}
pending_updates   = {}     # device hash → latest update this round (one vote per device)
detection_log     = deque(maxlen=DETECTION_LOG_MAX)   # bounded live window
detection_cells   = {}     # LRU by last detection: hot cells stay, cold ones age out
hotspot_cells     = {}
presence_cells    = {}     # public grid point → {lat, lng, total, devs, nets, pub} of presence rows, LRU
next_detection_id = [1]
recent_log        = {}     # rkey → {det_id, ts, cts, conf, entry}, oldest first (swept by _flusher)
RECENT_WINDOW     = 60     # seconds: conf update allowed (exactly 1 minute)
seen_events       = {}     # clientEventId → det_id (idempotency: retries never double-count)
# Release (see _release_due): every row with id ≤ public_watermark is public;
# the rest wait in _held, in id order, until the hour they arrived in ends.
public_watermark  = [0]
_held             = deque()   # (arrival, entry, place, tag, net) of rows not yet public
_held_presence    = [0]       # how many of them are presence rows
_held_places      = {}        # presence square key → held mappable rows there
# At most this many rows wait for release: past it the oldest go public early
# (_enforce_held_cap), so a flood cannot grow memory past the in-memory log.
HELD_MAX          = DETECTION_LOG_MAX
# len(detection_log) as of the last release: /federated/stats' public log_size.
_pub_log_size     = [0]
# What the state file said about itself (load_all reads it): whether its
# presence squares carry their installs and networks (format 3), and its watermark.
_state_has        = {'presence_v3': False, 'watermark': None}

# Hard caps on every per-key structure. All keys (device ids, coordinates,
# eventIds) are chosen by anonymous clients, so without a cap an attacker who
# rotates them grows memory — and the state file rewritten every 5 s — forever.
ACTIVE_MAX          = 200_000
KNOWN_DEVICES_MAX   = 200_000
RECENT_MAX          = 100_000
DETECTION_CELLS_MAX = _env_num('DETECTION_CELLS_MAX', 20000, 100, 1_000_000, int)
# Presence squares /hotspots publishes: the busiest. Every map open fetches
# /hotspots every 30 s and draws each square, so the answer is bounded however
# many squares are tracked (a client rotating device ids used to fill all
# DETECTION_CELLS_MAX: a 1.2 MB answer).
PRESENCE_PUBLIC_MAX = _env_num('PRESENCE_PUBLIC_MAX', 2000, 100, 1_000_000, int)

# ── Detection validation (defence in depth; the client also gates at 0.70) ──────
MIN_CONF     = 0.5         # reject anything below this — well under the client's 0.70 gate,
                          # so no real client find is affected, but blocks conf=0 / spoofed junk
FREQ_MIN     = 50.0        # Hz — below any mosquito wingbeat fundamental
FREQ_MAX     = 2000.0      # Hz — above the 3rd harmonic of the highest species
KNOWN_SPECIES = {
    'anopheles', 'anopheles_stephensi', 'aedes_aegypti', 'aedes_albopictus',
    'culex', 'aedes_japonicus', 'aedes_vexans', 'mansonia_uniformis',
    'culex_pipiens', 'culiseta_annulata', 'ochlerotatus_caspius', 'toxorhynchites',
}
KNOWN_RISKS  = {'CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'NONE', 'UNKNOWN'}
# v3 optional fields
GENERA       = {g.lower(): g for g in ('Anopheles', 'Aedes', 'Culex', 'Mansonia',
                                       'Culiseta', 'Toxorhynchites')}
RANGES       = {'near', 'far'}
POSTERIOR_MAX = 5
POSTERIOR_EPS = 0.01       # Σp may exceed 1 by client-side rounding, not more
SNR_MIN, SNR_MAX = -20.0, 120.0
APP_VERSION_RE = re.compile(r'[0-9A-Za-z.+-]{1,16}')
# Room temperature the client's identifier assumed (docs/TEMPERATURE.md): °C,
# stored to 0.5 °C; the client sends 10-40 °C, a little slack either side.
# Private like 'eid': stored and shown to the admin, never in /log or /log.txt.
TEMP_MIN, TEMP_MAX = 0.0, 50.0
TEMP_SOURCES = {'manual', 'climate', 'default'}
# Context for statistics (app 3.8+), private like the temperature: stored and
# shown to the admin (/admin/detections, /admin/stats, /admin/export.csv),
# never in /log, /log.txt or /hotspots. Each is a small closed vocabulary, so
# none of them can carry a free-text fingerprint.
#   country     — ISO 3166-1 alpha-2. The server's own, from the sent point
#                 (_country_at: countrySource 'location'); else the one the
#                 client derived from its time zone ('timezone').
#   os, formFactor, browser, installed — the device class, coarse (no model,
#                 no version): which platforms the detector runs and alarms on.
#   sens        — the sensitivity level (0-5): the operating point of the find.
#   sampleRate  — the audio sample rate, Hz.
#   utcOffset   — the phone's UTC offset, minutes: the local hour of a find.
COUNTRY_RE   = re.compile(r'[A-Z]{2}')
COUNTRY_SOURCES = ('location', 'timezone')
OS_NAMES     = ('android', 'ios', 'windows', 'macos', 'linux', 'chromeos', 'other')
FORM_FACTORS = ('phone', 'tablet', 'desktop')
BROWSERS     = ('chrome', 'safari', 'firefox', 'edge', 'samsung', 'opera', 'other')
SENS_MIN, SENS_MAX = 0, 5
SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
UTC_OFFSET_MIN, UTC_OFFSET_MAX = -720, 840
# The level a row is published at (app 3.3+; docs/CATALOGUE.md §6): 'species'
# — a species row; 'presence' — "a mosquito was heard here", no taxon at all.
# A row without one (every client before 3.3) is a species row.
LEVELS = ('species', 'presence')
# Every field that names or describes a taxon. A presence row carrying any of
# them is refused (400): it is either a species row mislabelled or a client
# leaking what its public identification did not claim.
TAXON_FIELDS = ('species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior')
EVENT_ID_RE    = re.compile(r'[A-Za-z0-9._:-]{1,64}')   # UUID or base36-hex from the client
TS_MAX_FUTURE  = 24 * 3600          # clock skew tolerated on client timestamps
TS_MAX_AGE     = 365 * 24 * 3600    # queued offline finds can be old, not ancient
# Control characters, bidi overrides and zero-width characters: never useful in a
# species/disease label, but they forge lines in /log.txt and spoof display text.
_CTRL_RE = re.compile('[\x00-\x1f\x7f-\x9f​-‏ -‮⁠-⁩﻿]')

stats = {
    'total_detections': 0,
    'total_sessions':   0,
    'total_uploads':    0,
    'total_rounds':     0,
    'last_aggregate':   None,
    'ever_devices':     0,     # monotonic count of distinct devices ever seen
    'presence_detections': 0,  # rows with level 'presence' (also in total_detections)
}
ACTIVE_SEC        = 90
HOTSPOT_THRESHOLD = 100
MIN_UPLOADS       = 3
start_time        = time.time()


# ── Public-output privacy ─────────────────────────────────────────────────────
# Clients before v13 jittered each report independently, so the mean of one
# device's reports converged on its true location — even without a device id,
# by clustering reports around a home. Since then the client sends one constant
# point per install (its ~2 km grid cell centre moved by a secret offset kept
# on the phone; no per-report jitter since 3.3.x), and this server adds a
# second SECRET, PER-DEVICE, CONSTANT offset (±PUBLIC_GEO_OFFSET degrees:
# ≈ ±2.2 km north–south, less east–west away from the equator) before
# rounding: averaging any number of reports, over any number of days, converges
# on that offset point, which an outsider cannot remove. A phone's public point
# is the same every day, so it is snapped to a PUBLIC_COORD_STEP grid (0.05°,
# the hotspot cell size) that many phones share. Devices appear as a keyed
# pseudonym: per row for presence rows, per UTC day for species rows. The
# stored client point and the stable hash stay in the private JSONL for the
# operator, until RETENTION_DAYS.
PUBLIC_COORD_DECIMALS = _env_num('PUBLIC_COORD_DECIMALS', 2, 0, 4, int)
PUBLIC_GEO_OFFSET     = _env_num('PUBLIC_GEO_OFFSET', 0.02, 0.0, 0.5)
PUBLIC_COORD_STEP     = _env_num('PUBLIC_COORD_STEP', 0.05, 0.0, 1.0)
# When a row becomes public. Polling /log or /hotspots every minute used to
# give each install's nightly timeline — bedtime, waking, nights away — from
# millisecond timestamps and live counts at a point that is fixed per install.
# Now a row is published only once the PUBLIC_TIME_STEP interval (UTC-aligned)
# it ARRIVED in has ended, and shows its time to the UTC hour only. 0 publishes
# at once (tests, and the e2e suites that poll the live server); the time is
# still shown to the hour.
PUBLIC_TIME_STEP      = _env_num('PUBLIC_TIME_STEP', 3600, 0, 86400, int)
# k-anonymity of the presence map: a square is published only once this many
# distinct installs were heard there within PRESENCE_WINDOW_DAYS (counted when
# their rows are released). Below it, the square is not on /hotspots and its
# presence rows are in /log without lat/lng (still counted). 1 turns it off.
PRESENCE_MIN_INSTALLS = _env_num('PRESENCE_MIN_INSTALLS', 3, 1, 1000, int)
PRESENCE_WINDOW_DAYS  = _env_num('PRESENCE_WINDOW_DAYS', 30, 1, 3650, int)
# Rows older than this (by their time) are rewritten in the private JSONL to
# what /log already publishes of them: no device hash, no eventId, the time to
# the hour, the public point (see _compact_log). 0 keeps everything.
RETENTION_DAYS        = _env_num('RETENTION_DAYS', 30, 0, 36500, int)
RETENTION_EVERY       = 24 * 3600     # seconds between compaction passes (and one at boot)
# Presence squares forget installs and networks heard more than RETENTION_DAYS
# ago at most this often (_prune_tags; the first flusher pass does it at once).
PRUNE_EVERY           = 3600
_next_prune           = [0.0]
_compact_skipped      = [False]   # the last compaction pass was skipped or failed

# ── Country of a located row (private statistics) ─────────────────────────────
# A 0.05° grid of ISO 3166-1 alpha-2 codes rasterised from Natural Earth
# (public domain; tools/build_country_grid.py), with land grown ~33 km into
# the sea so a coastal shared point still gets its country. Loaded at boot
# (and on first use, if that failed to run); a missing or damaged file only means no 'location' country (the
# client's time-zone country is used instead), never a failed detection.
COUNTRY_GRID_FILE = os.environ.get('COUNTRY_GRID_FILE') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'server_data', 'country-grid.json.gz')
_country_grid = None            # None: not loaded yet; False: unavailable
_country_grid_lock = threading.Lock()

def _load_country_grid():
    global _country_grid
    with _country_grid_lock:
        if _country_grid is not None:
            return _country_grid
        try:
            with open(COUNTRY_GRID_FILE, 'rb') as fh:
                doc = json.loads(gzip.decompress(fh.read(8 * 1024 * 1024)))
            res, codes, raw_rows = float(doc['res']), list(doc['codes']), doc['rows']
            nrows, ncols = int(round(180 / res)), int(round(360 / res))
            if len(raw_rows) != nrows or not all(isinstance(c, str) and COUNTRY_RE.fullmatch(c) for c in codes):
                raise ValueError('malformed grid')
            rows = []
            for r in raw_rows:
                starts, vals, at = [], [], 0
                for i in range(0, len(r), 2):
                    v, n = int(r[i]), int(r[i + 1])
                    if not (0 <= v <= len(codes)) or n <= 0:
                        raise ValueError('malformed run')
                    starts.append(at); vals.append(v); at += n
                if at != ncols:
                    raise ValueError('row width')
                rows.append((starts, vals))
            _country_grid = {'res': res, 'codes': codes, 'rows': rows, 'ncols': ncols}
            _log(f'[geo] country grid loaded: {len(codes)} codes at {res}°', event='country_grid')
        except Exception as e:
            _country_grid = False
            _log(f'[geo] country grid unavailable ({type(e).__name__}: {_q(str(e), 120)}) — '
                 f'countries come from the client time zone only', 'warn', event='country_grid_missing')
        return _country_grid

def _country_at(lat, lng):
    """ISO alpha-2 code of the country at (lat, lng), or None (sea, no grid)."""
    lat, lng = _finite(lat), _finite(lng)
    if lat is None or lng is None or not (-90 <= lat <= 90) or not (-180 <= lng <= 180):
        return None
    g = _load_country_grid()
    if not g:
        return None
    res, rows = g['res'], g['rows']
    r = min(len(rows) - 1, int((lat + 90) / res))
    c = min(g['ncols'] - 1, int((lng + 180) / res))
    starts, vals = rows[r]
    v = vals[bisect.bisect_right(starts, c) - 1]
    return g['codes'][v - 1] if v else None

def _row_country(e):
    """(country, source) of a stored row: its own, else — rows stored before
    app 3.8 — looked up at its stored point now. (None, None) when unknown."""
    c = e.get('country')
    if isinstance(c, str) and COUNTRY_RE.fullmatch(c):
        return c, e.get('countrySource') if e.get('countrySource') in COUNTRY_SOURCES else None
    c = _country_at(e.get('lat'), e.get('lng'))
    return (c, 'location') if c else (None, None)

def _public_coord(v, lo, hi):
    if PUBLIC_COORD_STEP:
        v = round(v / PUBLIC_COORD_STEP) * PUBLIC_COORD_STEP
    return round(min(hi, max(lo, v)), PUBLIC_COORD_DECIMALS)
_DAY_RE = re.compile(r'\d{4}-\d{2}-\d{2}')

def _server_secret():
    """Key for pseudonyms and offsets. It must outlive restarts — a new key
    would give every device a fresh offset, and averaging across keys undoes
    the protection — so it is created once in DATA_DIR (0600) unless
    PSEUDONYM_SECRET provides one."""
    env = os.environ.get('PSEUDONYM_SECRET')
    if env:
        return env.encode()
    path = os.path.join(DATA_DIR, '.server_secret')
    for _ in range(2):
        try:
            with open(path, 'rb') as f:
                key = f.read()
            if len(key) >= 32:
                return key
        except FileNotFoundError:
            pass
        except OSError as e:
            _log(f'[privacy] cannot read {path}: {e}', 'error')
            break
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as f:
                f.write(os.urandom(32))
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            continue                     # another process won the race: read theirs
        except OSError as e:
            _log(f'[privacy] cannot persist {path}: {e}', 'error')
            break
    _log('[privacy] WARNING: using a temporary key — public offsets/pseudonyms change on restart', 'warn')
    return os.urandom(32)

_PSEUDO_KEY = _server_secret()

@functools.lru_cache(maxsize=65536)
def _pseudonym(device, day):
    return hmac.new(_PSEUDO_KEY, f'{device}|{day}'.encode(), hashlib.sha256).hexdigest()[:16]

@functools.lru_cache(maxsize=65536)
def _geo_offset(device):
    """(Δlat, Δlng) in ±PUBLIC_GEO_OFFSET: uniform, secret, fixed per device."""
    d = hmac.new(_PSEUDO_KEY, f'geo|{device}'.encode(), hashlib.sha256).digest()
    u = [int.from_bytes(d[i:i + 8], 'big') / 2.0 ** 64 for i in (0, 8)]
    return tuple((2.0 * x - 1.0) * PUBLIC_GEO_OFFSET for x in u)

@functools.lru_cache(maxsize=65536)
def _install_tag(device):
    """A short keyed tag that tells installs apart in a presence square's
    k-anonymity count (presence_cells[…]['devs']) without putting the device
    hash itself in the state file."""
    return hmac.new(_PSEUDO_KEY, f'k|{device}'.encode(), hashlib.sha256).hexdigest()[:8]

def _install_tag_key():
    """Names the key the install tags are made with (not the key itself)."""
    return hmac.new(_PSEUDO_KEY, b'install-tag-key', hashlib.sha256).hexdigest()[:12]

def _public_device(e):
    """The pseudonym a row is published under. A presence row gets its own, per
    row: grouping one install's rows for a day (their point set, mean f0, app
    version, first and last time) linked its days. A species row keeps the
    per-UTC-day pseudonym. A compacted row (RETENTION_DAYS) keeps the one it
    was published with."""
    if e.get('compacted') and isinstance(e.get('pdev'), str):
        return e['pdev']
    device = str(e.get('device', ''))
    if _row_level(e) == 'presence':
        return _pseudonym(device, f'row|{e.get("id")}')
    ts = e.get('ts')
    day = ts[:10] if isinstance(ts, str) and _DAY_RE.match(ts) else 'na'
    return _pseudonym(device, day)

def _ts_epoch(ts):
    """A stored ISO-8601 time → epoch seconds, or None. Naive times are UTC (as
    _valid_ts reads them)."""
    if not isinstance(ts, str) or not (10 <= len(ts) <= 40):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, OverflowError, OSError):
        return None

def _hour_iso(t):
    return datetime.fromtimestamp(t // 3600 * 3600, timezone.utc).strftime('%Y-%m-%dT%H:00:00Z')

def _public_ts(ts):
    """A row's public time: the UTC hour it falls in ('2026-11-03T02:00:00Z'),
    or None when it cannot be read. Never the minute: one install's rows at a
    fixed point would otherwise give its bedtime and waking."""
    t = _ts_epoch(ts)
    return None if t is None else _hour_iso(t)

_VERSION_RE = re.compile(r'(\d{1,4})\.(\d{1,4})(?![0-9])')

def _public_version(v):
    """'3.3.141' → '3.3'. The build number is a deploy cohort (which page load
    a phone runs), so it would link one install's rows; the operator keeps the
    full value. None when it does not start with major.minor."""
    m = _VERSION_RE.match(v) if isinstance(v, str) else None
    return f'{int(m.group(1))}.{int(m.group(2))}' if m else None

# Never public: 'device', 'eid', 'conf_updated' (a second detection's time,
# to the microsecond), the room temperature ('tempC', 'tempSource' — a manual
# reading says something about the home; kept for the admin only), the
# statistics context ('country', 'countrySource', 'os', 'formFactor',
# 'browser', 'installed', 'sens', 'sampleRate', 'utcOffset': a presence row
# below the k-threshold is published without its point, and its country would
# place it again) and the retention bookkeeping ('compacted', 'pdev', 'unmapped').
_PUBLIC_KEYS = ('id', 'level', 'species', 'name', 'disease', 'freq', 'conf', 'risk',
                'asymptomatic', 'f0', 'genus', 'posterior', 'range', 'snr')

def _public_point(e):
    """A stored entry's public location — its device's secret constant offset,
    then the public grid — or None. The one projection /log, /log.txt and the
    presence map use, so the map can never show a row more precisely than /log.
    A compacted row stores this point already."""
    lat, lng = _finite(e.get('lat')), _finite(e.get('lng'))
    if lat is None or lng is None:
        return None
    if e.get('compacted'):
        return lat, lng
    dlat, dlng = _geo_offset(str(e.get('device', '')))
    return _public_coord(lat + dlat, -90.0, 90.0), _public_coord(lng + dlng, -180.0, 180.0)

def _presence_place(e):
    """(square key, lat, lng) of a presence row's public point, or None."""
    pt = _public_point(e)
    if pt is None:
        return None
    return f'{pt[0]:.{PUBLIC_COORD_DECIMALS}f},{pt[1]:.{PUBLIC_COORD_DECIMALS}f}', pt[0], pt[1]

def _public_row(e, point=True):
    """What /log may show of a stored entry: an allowlist of keys (private ones
    such as 'eid' never leak), the time to the hour, the app version as
    major.minor, offset + rounded coordinates (None when `point` is false: a
    presence row whose square is below PRESENCE_MIN_INSTALLS), a
    pseudonymous device, and the row's public id (_pid)."""
    out = {k: e[k] for k in _PUBLIC_KEYS if k in e}
    out['id'] = _pid(e)
    out['ts'] = _public_ts(e.get('ts'))
    version = _public_version(e.get('appVersion'))
    if version:
        out['appVersion'] = version
    out['device'] = _public_device(e)
    pt = _public_point(e) if point else None
    out['lat'], out['lng'] = pt if pt else (None, None)
    return out

def _cell_public(cell, now):
    """Whether a presence square is public now: PRESENCE_MIN_INSTALLS distinct
    installs AND as many distinct networks heard there within
    PRESENCE_WINDOW_DAYS ('pub' is when that stops being true; see _heard).
    Always, when the threshold is 1."""
    if cell is None:
        return False
    return PRESENCE_MIN_INSTALLS <= 1 or cell.get('pub', 0) > now

def _public_rows(rows, now):
    """Project rows for /log and /log.txt. A presence row shows its point only
    if its square was public when the row was released ('pt', recorded in the
    log: _release_batch) AND still is — a square that becomes public later
    never reveals the rows released before. The square keys are computed
    outside the lock (an HMAC per new device); their status is read under it,
    briefly."""
    places = {}
    for e in rows:
        if _row_level(e) == 'presence' and _shown(e):
            place = _presence_place(e)
            if place is not None:
                places[e['id']] = place[0]
    shown = {}
    if places and PRESENCE_MIN_INSTALLS > 1:
        keys = set(places.values())
        with write_lock:
            shown = {k: _cell_public(presence_cells.get(k), now) for k in keys}
    elif places:
        shown = dict.fromkeys(places.values(), True)
    return [_public_row(e, _row_level(e) != 'presence' or shown.get(places.get(e['id']), False))
            for e in rows]

def _row_level(e):
    """'presence' or 'species': a stored row without `level` (written before
    app 3.3) is a species row."""
    return 'presence' if e.get('level') == 'presence' else 'species'


# ── Helpers ───────────────────────────────────────────────────────────────────
def dh(raw):
    return hashlib.sha256(str(raw)[:256].encode()).hexdigest()[:16]

def active_now():
    """O(1). `device_registry` holds only devices seen within ACTIVE_SEC — the
    background flusher evicts the rest — so its length IS the active count.
    (Previously this scanned a never-evicted dict on every heartbeat, which made
    total work O(devices^2) at 10 heartbeats/minute/device.)"""
    return len(device_registry)

def touch(h):
    # pop + re-insert keeps the dict ordered by last-seen, so the flusher can
    # sweep idle devices from the head in O(evicted) and the cap evicts the
    # longest-idle device.
    device_registry.pop(h, None)
    device_registry[h] = time.time()
    while len(device_registry) > ACTIVE_MAX:
        old = next(iter(device_registry))
        device_registry.pop(old, None)
        session_registry.pop(old, None)
    if h in known_devices:
        known_devices.move_to_end(h)
    else:
        # Dedupe window is bounded (it was an unbounded set — a heartbeat flood
        # with random ids grew it forever). A device returning after falling
        # out of the window, or after a restart, is counted again: the public
        # "ever" figure is an upper bound, as it always was across restarts.
        known_devices[h] = None
        if len(known_devices) > KNOWN_DEVICES_MAX:
            known_devices.popitem(last=False)
        stats['ever_devices'] = stats.get('ever_devices', 0) + 1
        _mark_dirty()

def cell_key(lat, lng, sp):
    return f'{round(float(lat)/0.05)*0.05:.3f},{round(float(lng)/0.05)*0.05:.3f},{sp}'

def _count_cell(entry):
    """Count a detection into its 0.05° hotspot cell. Called under write_lock
    (or single-threaded at boot when rebuilding from the log)."""
    lat, lng, sp = entry.get('lat'), entry.get('lng'), entry.get('species')
    if lat is None or lng is None or not isinstance(sp, str) or _row_level(entry) == 'presence':
        return
    try:
        ck = cell_key(lat, lng, sp)
        cell = detection_cells.pop(ck, None)      # re-insert = most recently used
        if cell is None:
            cell = {'species': sp, 'total': 0, 'risk': entry.get('risk') or 'UNKNOWN',
                    'lat': round(float(lat)/0.05)*0.05,
                    'lng': round(float(lng)/0.05)*0.05}
        detection_cells[ck] = cell
        cell['total'] += 1
        if cell['total'] >= HOTSPOT_THRESHOLD:
            hotspot_cells.pop(ck, None)
            hotspot_cells[ck] = dict(cell)
            _trim(hotspot_cells, DETECTION_CELLS_MAX)
        _trim(detection_cells, DETECTION_CELLS_MAX)   # evicts the coldest cell
    except Exception as e:
        _log(f'[Cell] {e}', 'error', stack=_stack(e))

# Networks a presence square remembers: the PRESENCE_MIN_INSTALLS most recent,
# which decide whether it is public (like its installs). No more are kept:
# nothing else uses them.
NETS_KEEP = PRESENCE_MIN_INSTALLS
# Starts every network tag: names the key it was made with. A row's tag is
# stored with the row (the address is not), so after a PSEUDONYM_SECRET
# change a recount from the log must tell old tags apart, or each network
# would count twice towards the threshold (_logged_net).
_NET_KEY_ID = hmac.new(_PSEUDO_KEY, b'net-tag-key', hashlib.sha256).hexdigest()[:4]

@functools.lru_cache(maxsize=65536)
def _net_tag(ip):
    """A short keyed tag of the client's network — its /24 (IPv4) or /48 (IPv6)
    — from the address the rate limits use (_client_ip: IPv6 already as its
    /64). A presence square needs PRESENCE_MIN_INSTALLS of them as well as
    that many installs, so device ids rotated from one network open nothing.
    Kept on the private row ('net') and in the square's 'nets' until
    RETENTION_DAYS; never published. None when the address cannot be read."""
    try:
        if ':' in ip:
            net = ipaddress.ip_network(ip, strict=False)
            if net.prefixlen > 48:
                net = net.supernet(new_prefix=48)
        else:
            net = ipaddress.ip_network(f'{ip}/24', strict=False)
    except ValueError:
        return None
    return _NET_KEY_ID + hmac.new(_PSEUDO_KEY, f'net|{net}'.encode(), hashlib.sha256).hexdigest()[:8]

def _logged_net(rec):
    """The network tag stored on a row read back from the log, if it was made
    with the current key (None otherwise: that row counts for no network)."""
    net = rec.get('net')
    return net if isinstance(net, str) and net.startswith(_NET_KEY_ID) else None

def _square(place):
    """The presence square of a public point, created if new, made most
    recently used. Every key at creation: a state snapshot serialises these
    dicts outside the lock, so later updates only replace values."""
    ck, lat, lng = place
    cell = presence_cells.pop(ck, None)
    if cell is None:
        cell = {'lat': lat, 'lng': lng, 'total': 0, 'devs': {}, 'nets': {}, 'pub': 0, 'since': 0}
    presence_cells[ck] = cell
    return cell

def _add_tag(cell, field, tag, t, keep):
    """Note that `tag` (an install or a network) was heard in this square at
    time `t`; keep the `keep` most recent. Copy-on-write: the old dict may be
    being serialised. True if anything changed."""
    old = cell.get(field) or {}
    if old.get(tag, -1) >= t:
        return False
    tags = dict(old)
    tags[tag] = t
    while len(tags) > keep:
        del tags[min(tags, key=tags.get)]
    if tag not in tags:
        return False
    cell[field] = tags
    return True

def _pub_until(cell):
    """Until when a square may be published: k installs (k networks) were
    heard within the window exactly while the k-th most recent one was, so it
    is the older of the two k-th most recent times plus the window; 0 if
    either is short."""
    k = PRESENCE_MIN_INSTALLS
    devs, nets = cell.get('devs') or {}, cell.get('nets') or {}
    if len(devs) < k or len(nets) < k:
        return 0
    return min(sorted(devs.values())[-k], sorted(nets.values())[-k]) + PRESENCE_WINDOW_DAYS * 86400

def _heard(cell, tag, net, t):
    """Install `tag` from network `net` was heard in this square at time `t`
    (kept to the hour). Either may be None (a compacted or legacy row)."""
    t = int(t // 3600 * 3600)
    changed = False
    if tag is not None:
        changed = _add_tag(cell, 'devs', tag, t, PRESENCE_MIN_INSTALLS)
    if net is not None:
        changed = _add_tag(cell, 'nets', net, t, NETS_KEEP) or changed
    if changed:
        cell['pub'] = _pub_until(cell)

def _trim_presence(now):
    """Evict presence squares down to DETECTION_CELLS_MAX: the least recently
    heard square that is not public, among the 256 least recent, else the
    least recent. A flood of one-install squares (each below the threshold)
    then evicts its own squares, not the established ones."""
    while len(presence_cells) > DETECTION_CELLS_MAX:
        victim = next(iter(presence_cells))
        if PRESENCE_MIN_INSTALLS > 1:
            for k, c in itertools.islice(presence_cells.items(), 256):
                if not _cell_public(c, now):
                    victim = k
                    break
        presence_cells.pop(victim, None)

def _prune_tags(now):
    """Forget the installs and networks a presence square heard more than
    RETENTION_DAYS ago (the state file keeps no tag longer than the log keeps
    the row's device hash), and squares left with nothing. Replaces the
    square dicts it changes (a snapshot may be serialising the old ones).
    Under write_lock. Returns the number of squares changed."""
    if RETENTION_DAYS <= 0:
        return 0
    edge = now - RETENTION_DAYS * 86400
    n = 0
    for ck in list(presence_cells):
        cell = presence_cells[ck]
        new = None
        for field in ('devs', 'nets'):
            tags = cell.get(field) or {}
            if any(t < edge for t in tags.values()):
                new = new or dict(cell)
                new[field] = {k: t for k, t in tags.items() if t >= edge}
        if new is None:
            continue
        n += 1
        new['pub'] = _pub_until(new)
        if new['total'] or new['devs'] or new['nets']:
            presence_cells[ck] = new          # same key: keeps its LRU place
        else:
            del presence_cells[ck]
    if n:
        _mark_dirty()
    return n

def _hold(entry, arrival, place=None, tag=None, net=None):
    """Queue a stored row for release (_release_due). `place`/`tag`/`net`: its
    presence square, install tag and network tag, computed when it arrived (a
    compaction may rewrite the stored row before it is released). Under
    write_lock."""
    presence = _row_level(entry) == 'presence'
    mappable = presence and place is not None and not entry.get('unmapped')
    _held.append((arrival, entry, place if mappable else None, tag, net))
    if presence:
        _held_presence[0] += 1
    if mappable:
        _held_places[place[0]] = _held_places.get(place[0], 0) + 1

def _pid(e):
    """A row's public id: assigned when it was released (_release_batch); a
    row released before release records existed keeps its id."""
    return e.get('pid', e['id'])

@functools.lru_cache(maxsize=64)
def _batch_key(lo, hi):
    return hmac.new(_PSEUDO_KEY, f'pid|{lo}|{hi}'.encode(), hashlib.sha256).digest()

@functools.lru_cache(maxsize=8)
def _batch_order(lo, hi):
    """rid → public id for the release batch lo..hi: the rows ranked by a keyed
    HMAC of their id (_batch_key), so the order is a pseudorandom permutation
    with the full key behind it, not one of a few billion small-domain tables
    that matching in the middle can search (red-team A2, a 4-round Feistel on
    2-bit halves). Cached: a batch is computed once, at release and at boot."""
    key = _batch_key(lo, hi)
    ranked = sorted(range(lo, hi + 1),
                    key=lambda r: hmac.new(key, r.to_bytes(8, 'big'), hashlib.sha256).digest())
    return {rid: lo + i for i, rid in enumerate(ranked)}

def _batch_pid(lo, hi, rid):
    """The public id of row `rid` in the release batch of ids lo..hi: its rank
    among the batch's rows ordered by a keyed HMAC of their ids (_batch_order),
    so the public ids of a batch say nothing about the order its rows arrived
    in, yet every public id stays in lo..hi: above everything public before the
    batch, below everything after it. Computed from (lo, hi) alone — after a
    restart, from the batch's release record — and the same on every Python."""
    if hi <= lo:
        return rid
    return _batch_order(lo, hi)[rid]

def _release_due(now, force=0):
    """Publish every held row whose arrival interval (PUBLIC_TIME_STEP,
    UTC-aligned) has ended — and at least the `force` oldest — as one batch
    (_release_batch). Rows leave in id order, so the watermark only grows and
    from_id paging never skips a row. Under write_lock."""
    if not _held:
        return
    cutoff = math.inf if PUBLIC_TIME_STEP <= 0 else now // PUBLIC_TIME_STEP * PUBLIC_TIME_STEP
    n = 0
    for item in _held:
        if item[0] >= cutoff and n >= force:
            break
        n += 1
    if n:
        _release_batch(n, now)

def _release_batch(n, now):
    """Release the n oldest held rows, ids lo..hi: it moves the public
    watermark to hi and only now counts them into the species and presence
    squares, so /log, /log.txt and /hotspots all show the same rows, and none
    before its interval is over.

    A presence row shows its point only if its square is public once the row
    is counted (its install and network heard: _heard) — at release, never
    later — and only those rows count into the square's public total. That
    decision and the batch are recorded in the log first ({"op":"rel","lo",
    "hi","pts": bit i set = row lo+i shown}), so a restart, a rebuild from the
    log or a compaction gives every row the same public id (_batch_pid) and
    the same point as before. If the record cannot be written, nothing is
    released (retried on the next call). Under write_lock."""
    batch = list(itertools.islice(_held, n))
    lo, hi = batch[0][1]['id'], batch[-1][1]['id']
    cells, bits = {}, bytearray((hi - lo) // 8 + 1)
    for arrival, e, place, tag, net in batch:
        if place is None:
            continue
        cell = cells.get(place[0])
        if cell is None:
            old = presence_cells.get(place[0])
            cell = dict(old) if old is not None else {
                'lat': place[1], 'lng': place[2], 'total': 0, 'devs': {}, 'nets': {}, 'pub': 0, 'since': 0}
            cells[place[0]] = cell
        _heard(cell, tag, net, arrival)
        if _cell_public(cell, now):
            cell['total'] += 1
            if not cell.get('since'):
                cell['since'] = int(now)
            i = e['id'] - lo
            bits[i >> 3] |= 1 << (i & 7)
    rec = {'op': 'rel', 'lo': lo, 'hi': hi}
    if any(bits):
        rec['pts'] = base64.b64encode(bytes(bits)).decode()
    if not _append_entry(rec):
        return False
    for arrival, e, place, tag, net in batch:
        _held.popleft()
        _apply_release(e, (lo, hi, bits, False))
        _count_cell(e)
        if _row_level(e) == 'presence':
            _held_presence[0] -= 1
            if place is not None:
                left = _held_places.get(place[0], 0) - 1
                if left > 0:
                    _held_places[place[0]] = left
                else:
                    _held_places.pop(place[0], None)
    for ck, cell in cells.items():                # most recently heard last
        presence_cells.pop(ck, None)
        presence_cells[ck] = cell
    _trim_presence(now)
    public_watermark[0] = max(public_watermark[0], hi)
    _pub_log_size[0] = max(0, len(detection_log) - len(_held))
    _mark_dirty()
    return True

def _enforce_held_cap(now):
    """At most HELD_MAX rows wait: past it, the oldest go public at once, down
    to half the cap, as one batch (so its public ids are shuffled too). Only
    a flood of HELD_MAX rows within an hour does this — the rate limits make
    that take many addresses — and it bounds memory: every held row is in the
    in-memory log. Under write_lock."""
    if len(_held) > HELD_MAX:
        _release_due(now, force=len(_held) - HELD_MAX // 2)

def _opens_new_square(place):
    """Whether a presence row at `place` would open a square that neither
    exists nor waits for release. Under write_lock."""
    return place is not None and place[0] not in presence_cells and not _held_places.get(place[0])

def _pcell_budget_spent(ip):
    """Take a token from the address's budget for NEW presence squares
    (RATE_LIMITS['ip:pcell']). IPv6 counts per /48: the other buckets' /64
    would let one subscriber with a /56 open 256 times as many squares. The
    row is stored, acknowledged and counted either way; only the map skips it."""
    if RATE_LIMIT_SCALE <= 0:
        return False
    key = ip
    if ':' in ip:
        try:
            key = str(ipaddress.ip_network(ip, strict=False).supernet(new_prefix=48))
        except ValueError:
            pass
    cap, rate = RATE_LIMITS['ip:pcell']
    if _ip_limiter.hit(f'ip:pcell|{key}', cap * RATE_LIMIT_SCALE, rate * RATE_LIMIT_SCALE):
        _count('presence_unmapped')
        return True
    return False

def _remember_event(event_id, det_id):
    """Record an eventId→det_id mapping for idempotency. Called under write_lock.
    Evicts the oldest entries (dicts preserve insertion order) once the cap is hit."""
    seen_events[event_id] = det_id
    _trim(seen_events, SEEN_EVENTS_MAX)

def full_stats(private=False):
    """Server counters. Public: nothing in it moves when a detection arrives,
    only when rows are released — the detection counts and the in-memory log
    size are as of the public watermark, the model counters as of the start
    of the PUBLIC_TIME_STEP interval (_fed_public: an install's model upload
    follows its detections), and a detection does not touch the device
    counters (heartbeats do). A live count polled every minute would date
    each detection to the minute again. `private` (the operator's views and
    logs): the live counts. Under write_lock."""
    now = time.time()
    if private:
        held = held_presence = 0
        fed = stats
        log_size = len(detection_log)
    else:
        _release_due(now)
        held, held_presence = len(_held), _held_presence[0]
        fed = _fed_public(now)
        log_size = _pub_log_size[0]
    return {
        'active_now':       active_now(),
        'unique_devices':   stats.get('ever_devices', 0),
        'ever_connected':   stats.get('ever_devices', 0),
        'total_sessions':   stats['total_sessions'],
        'total_uploads':    fed['total_uploads'],
        'total_rounds':     fed['total_rounds'],
        'total_detections': stats['total_detections'] - held,
        'presence_detections': stats['presence_detections'] - held_presence,
        # The row levels this server accepts: a client sends a presence row
        # only to a server that lists 'presence' (an older one refuses it).
        'levels':           list(LEVELS),
        'hotspot_count':    len(hotspot_cells),
        'log_size':         log_size,
        'uptime_seconds':   int(now - start_time),
    }

def _valid_weights(w):
    """True iff w = {'W': 4x4, 'b': len-4}, all finite numbers with |v| ≤
    FED_WEIGHT_ABS_MAX. Rejects the poison payloads that would otherwise
    silently corrupt the global model (1e300 is finite, and survived v12).
    Shape is validated on the RAW lists BEFORE np.array() — otherwise a crafted
    100M-element payload would allocate hundreds of MB and OOM the worker before
    the shape check could reject it."""
    if not isinstance(w, dict):
        return False
    W_raw, b_raw = w.get('W'), w.get('b')
    nrow, ncol = global_W.shape
    if not (isinstance(W_raw, list) and len(W_raw) == nrow):
        return False
    if not (isinstance(b_raw, list) and len(b_raw) == global_b.shape[0]):
        return False
    for row in W_raw:
        if not (isinstance(row, list) and len(row) == ncol):
            return False
    for v in [v for row in W_raw for v in row] + b_raw:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return False
        try:
            f = float(v)                     # a 400-digit int overflows here
        except OverflowError:
            return False
        if not (math.isfinite(f) and abs(f) <= FED_WEIGHT_ABS_MAX):
            return False
    return True

def _disk_free_mb():
    try:
        return shutil.disk_usage(DATA_DIR).free // (1024 * 1024)
    except OSError:
        return None

_stats_prev = {}    # counters + total detections as of the previous [Stats] line

def _log_stats():
    """One operational summary line: proves the process is alive in the logs
    and shows the trend (traffic, abuse, storage) since the previous line,
    without logging every heartbeat. Level error while writes are failing."""
    global _stats_prev
    with write_lock:
        snap = dict(full_stats(private=True))
        failing = _write_failing
    with _counter_lock:
        now = dict(counters)
    now['detections'] = snap['total_detections']
    d = {k: v - _stats_prev.get(k, v if k == 'detections' else 0) for k, v in now.items()}
    _stats_prev = now
    rejected = d['rejected_detections'] + d['rejected_uploads'] + d['rejected_origin']
    disk = _disk_free_mb()
    _log(f'[Stats] active={snap["active_now"]} detections={snap["total_detections"]} '
         f'(+{d["detections"]}) uploads={snap["total_uploads"]} rounds={snap["total_rounds"]} '
         f'rate_limited=+{d["rate_limited"]} rejected=+{rejected} '
         f'write_errors=+{d["write_errors"]} disk_free_mb={disk}',
         'error' if failing or d['write_errors'] else 'info',
         event='stats', active_now=snap['active_now'], total_detections=snap['total_detections'],
         new_detections=d['detections'], total_uploads=snap['total_uploads'],
         total_rounds=snap['total_rounds'], rate_limited=d['rate_limited'], rejected=rejected,
         write_errors=d['write_errors'], disk_free_mb=disk, uptime_seconds=snap['uptime_seconds'])

def _flusher():
    next_stats = time.monotonic() + STATS_LOG_INTERVAL
    # The boot pass ran already; one that was skipped or failed is retried sooner.
    next_compact = time.monotonic() + (PRUNE_EVERY if _compact_skipped[0] else RETENTION_EVERY)
    while not _stop.wait(FLUSH_INTERVAL):
        try:
            _flush_once()
            if STATS_LOG_INTERVAL and time.monotonic() >= next_stats:
                next_stats = time.monotonic() + STATS_LOG_INTERVAL
                _log_stats()
            if RETENTION_DAYS and time.monotonic() >= next_compact:
                _compact_log()
                next_compact = time.monotonic() + (PRUNE_EVERY if _compact_skipped[0] else RETENTION_EVERY)
        except Exception as e:
            _log(f'[flusher] {e}', 'error', stack=_stack(e))

def fedavg(updates):
    """Robust FedAvg over client MODEL WEIGHTS.
    Each client's delta from the current global model is L2-clipped to
    FED_CLIP_NORM, then the step-weighted mean delta is blended in at 0.7.
    For honest updates (delta under the clip) this is exactly the v12 rule
    0.3·global + 0.7·Σ(steps·W)/Σsteps — but one poisoned upload can now move
    the model by at most 0.7·FED_CLIP_NORM per round, however extreme it is
    (Sun et al. 2019, "Can you really backdoor federated learning?")."""
    global global_W, global_b
    # Keep only structurally valid contributions; an invalid upload must NOT count
    # its steps toward the weighted average (the old code let it bias the result).
    valid = [u for u in updates if _valid_weights(u['weights'])]
    total = sum(u['steps'] for u in valid)
    if not total:
        return
    dW = np.zeros_like(global_W); db = np.zeros_like(global_b)
    for u in valid:
        uW = np.array(u['weights']['W'], dtype=float) - global_W
        ub = np.array(u['weights']['b'], dtype=float) - global_b
        norm = math.sqrt(float(np.sum(uW * uW) + np.sum(ub * ub)))
        if norm > FED_CLIP_NORM:
            uW *= FED_CLIP_NORM / norm
            ub *= FED_CLIP_NORM / norm
            _count('clipped_updates')
        w = u['steps'] / total
        dW += w * uW
        db += w * ub
    # Conservative 0.3 global / 0.7 new keeps a single round from dominating
    # while still converging.
    cand_W = np.clip(global_W + 0.7 * dW, -FED_GLOBAL_ABS_MAX, FED_GLOBAL_ABS_MAX)
    cand_b = np.clip(global_b + 0.7 * db, -FED_GLOBAL_ABS_MAX, FED_GLOBAL_ABS_MAX)
    if not (np.all(np.isfinite(cand_W)) and np.all(np.isfinite(cand_b))):
        _log('[FedAvg] non-finite result — keeping previous global model', 'warn')
        return
    global_W, global_b = cand_W, cand_b
    stats['total_rounds'] += 1
    stats['last_aggregate'] = datetime.now(timezone.utc).isoformat()


# ── Rate limiting ─────────────────────────────────────────────────────────────
class _RateLimiter:
    """Token buckets in an LRU-bounded map (keys are attacker-chosen, so the
    map must not grow without bound; an evicted bucket simply restarts full).
    One process owns all traffic (1 gunicorn worker), so in-process is exact."""

    def __init__(self, max_keys):
        self._lock = threading.Lock()
        self._buckets = OrderedDict()      # key → [tokens, last_refill]
        self._max = max_keys

    def hit(self, key, capacity, rate, now=None):
        """Take one token. Returns 0.0 if allowed, else seconds until one is free."""
        now = time.monotonic() if now is None else now
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                b = self._buckets[key] = [capacity, now]
                if len(self._buckets) > self._max:
                    self._buckets.popitem(last=False)
            else:
                b[0] = min(capacity, b[0] + (now - b[1]) * rate)
                b[1] = now
                self._buckets.move_to_end(key)
            if b[0] >= 1.0:
                b[0] -= 1.0
                return 0.0
            return (1.0 - b[0]) / rate

# (burst capacity, sustained refill per second), multiplied by RATE_LIMIT_SCALE
# (0 disables limiting). Per-IP buckets are sized for carrier-grade NAT / campus
# Wi-Fi where hundreds of honest phones share one address; per-device buckets
# sit well above the real client's cadence (heartbeat every 10 s + 30 s, stats
# every 15 s, a model upload per confident detection — at most one per insect,
# typically a few a night) but stop a runaway or scripted
# client. Device ids are client-chosen, so the per-IP buckets are the real
# abuse control and the per-device ones catch a single misbehaving install.
RATE_LIMITS = {
    'ip:any':        (600, 20.0),   # every request from one IP
    'ip:write':      (120, 1.0),    # POST /detection + /federated/upload per IP
    'ip:log':        (30, 0.5),     # /log, /log.txt — up to 5000 rows each
    'ip:upload':     (10, 1 / 60),  # model uploads: honest phones send one per confident
                                    # detection; this caps how many FedAvg rounds one IP can drive
    'ip:health':     (120, 2.0),    # own bucket: probes must not starve behind other traffic
    'ip:pcell':      (30, 1 / 120), # NEW presence squares per address (IPv6: per /48). The row
                                    # is stored and counted either way, only not mapped: a
                                    # phone's public point moves only with its ~2 km grid cell
    'dev:detection': (60, 0.25),    # burst = draining an offline queue; then 15/min
    'dev:heartbeat': (60, 1.0),     # ~9/min per open tab; leaves room for several tabs
    'dev:upload':    (6, 1 / 30),
}
RATE_LIMIT_SCALE = _env_num('RATE_LIMIT_SCALE', 1.0, 0.0, 1000.0)
_ip_limiter  = _RateLimiter(50_000)
_dev_limiter = _RateLimiter(100_000)   # separate map: rotating device ids can't evict IP buckets

def _client_ip():
    ip = request.remote_addr or 'unknown'
    if ':' in ip:
        try:
            addr = ipaddress.ip_address(ip)
            if addr.ipv4_mapped:          # ::ffff:1.2.3.4 (dual-stack socket / proxy)
                return str(addr.ipv4_mapped)   # …would otherwise all collapse into ::/64
            # One IPv6 subscriber typically holds a whole /64; keying on the full
            # address would hand an attacker 2^64 fresh buckets.
            return str(ipaddress.ip_network(f'{ip}/64', strict=False))
        except ValueError:
            pass
    return ip

def _throttled(scope, key):
    """Take a token from bucket (scope, key): 0.0 if allowed, else wait seconds."""
    if RATE_LIMIT_SCALE <= 0:
        return 0.0
    cap, rate = RATE_LIMITS[scope]
    lim = _ip_limiter if scope.startswith('ip:') else _dev_limiter
    wait = lim.hit(f'{scope}|{key}', cap * RATE_LIMIT_SCALE, rate * RATE_LIMIT_SCALE)
    if wait:
        _count('rate_limited')
    return wait

def _rate_limited(wait):
    retry = max(1, math.ceil(wait))
    if request.path == '/detection':
        # 503, not 429: deployed clients drop a queued find on ANY 4xx but retry
        # 5xx with exponential backoff — a throttled find is delayed, never lost.
        resp = jsonify({'received': False, 'reason': 'rate limited', 'retry_after': retry})
        resp.status_code = 503
    else:
        resp = jsonify({'error': 'rate limited', 'retry_after': retry})
        resp.status_code = 429
    resp.headers['Retry-After'] = str(retry)
    return resp


# ── CORS + request guard ──────────────────────────────────────────────────────
# Reads (GET/HEAD) are public, credential-free data: `*` is fine and lets
# researchers' dashboards use /log and /hotspots. Writes (POST) are reflected
# only for first-party origins. ALLOWED_ORIGINS (comma-separated; ALLOWED_ORIGIN
# is accepted too, as older docs named it) EXTENDS the built-in list and never
# replaces it, so a typo in the env var can't lock out the production app.
_ORIGIN_PATTERNS = [re.compile(p) for p in (
    r'https://uriiger-sketch\.github\.io',
    r'https://([a-z0-9-]+\.)*mosquito\.charity',
    r'https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?',
)]
# The App Store build: the same page inside a native WebView, whose origin is
# always this one (Capacitor on iOS). It may write like the web app, but never
# use the admin API — the store build has no admin screens, and every other
# Capacitor app on a phone has this very origin.
_APP_ORIGINS = frozenset({'capacitor://localhost'})

def _norm_origin(o):
    """'https://Example.org/path/' → 'https://example.org' (origins carry no path)."""
    o = o.strip().lower()
    m = re.match(r'^([a-z][a-z0-9+.-]*://[^/?#]+)', o)
    return m.group(1) if m else o

_EXTRA_ORIGINS = {
    _norm_origin(o)
    for var in ('ALLOWED_ORIGINS', 'ALLOWED_ORIGIN')
    for o in os.environ.get(var, '').split(',')
    if o.strip() and o.strip() != '*'
}

def _origin_allowed(origin):
    if not origin:
        return False
    o = origin.strip().lower()
    # 'null' (sandboxed iframes, file://) is deliberately NOT allowed: any page
    # can produce it, so it would reopen the drive-by hole.
    if o in _APP_ORIGINS:
        return not _is_admin_path()
    return o in _EXTRA_ORIGINS or any(p.fullmatch(o) for p in _ORIGIN_PATTERNS)

def _reject_origin():
    _count('rejected_origin')
    _log(f'[CORS] rejected {request.method} {_q(request.path)} from origin '
          f'{_q(request.headers.get("Origin"))}', 'warn', event='rejected_origin')
    if request.path == '/detection':
        return jsonify({'received': False, 'reason': 'origin not allowed'}), 403
    return jsonify({'error': 'origin not allowed'}), 403

def _is_admin_path():
    return request.path == '/admin' or request.path.startswith('/admin/')

@app.before_request
def _guard():
    """Per-IP rate limits and the Origin check for writes. OPTIONS (preflight,
    no state touched) is exempt; /health has its own generous bucket so
    platform liveness probes never starve behind a busy shared IP."""
    if request.method == 'OPTIONS':
        return None
    ip = _client_ip()
    if request.path == '/health':
        wait = _throttled('ip:health', ip)
        return _rate_limited(wait) if wait else None
    wait = _throttled('ip:any', ip)       # first, so even rejected requests cost a token
    if wait:
        return _rate_limited(wait)
    if request.method == 'POST' or _is_admin_path():
        origin = request.headers.get('Origin')
        # No Origin header = not a browser cross-site request (curl, native
        # app); those can forge anything anyway and are handled by rate limits.
        if origin is not None and not _origin_allowed(origin):
            return _reject_origin()
    if request.method == 'POST' and request.path in ('/detection', '/federated/upload'):
        wait = _throttled('ip:write', ip)
    if not wait and request.method == 'POST' and request.path == '/federated/upload':
        wait = _throttled('ip:upload', ip)
    if not wait and request.path in ('/log', '/log.txt'):
        wait = _throttled('ip:log', ip)
    if wait:
        return _rate_limited(wait)
    return None

@app.after_request
def cors_hdr(r):
    origin = request.headers.get('Origin')
    method = request.method
    if method == 'OPTIONS':
        method = request.headers.get('Access-Control-Request-Method', 'POST').upper()
    # The admin API is never `*`, reads included: only the app's own origins
    # may read an operator's answers.
    if method in ('GET', 'HEAD') and not _is_admin_path():
        r.headers['Access-Control-Allow-Origin'] = '*'
    else:
        r.headers.add('Vary', 'Origin')
        if _origin_allowed(origin):
            r.headers['Access-Control-Allow-Origin'] = origin
    r.headers['Access-Control-Allow-Headers'] = 'Content-Type,Accept,Authorization'
    r.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    if request.method == 'OPTIONS':
        r.headers['Access-Control-Max-Age'] = '600'
    # Security headers: this is a JSON/text API — nothing here is ever meant to
    # be rendered, framed or cached by an intermediary.
    r.headers.setdefault('X-Content-Type-Options', 'nosniff')
    r.headers.setdefault('X-Frame-Options', 'DENY')
    r.headers.setdefault('Referrer-Policy', 'no-referrer')
    r.headers.setdefault('Content-Security-Policy', "default-src 'none'; frame-ancestors 'none'")
    r.headers.setdefault('Cross-Origin-Resource-Policy', 'cross-origin')
    r.headers.setdefault('Strict-Transport-Security', 'max-age=31536000')
    r.headers.setdefault('Cache-Control', 'no-store')
    return r

@app.route('/', defaults={'p':''}, methods=['OPTIONS'])
@app.route('/<path:p>', methods=['OPTIONS'])
def opts(p): return '', 204


# ── Errors: JSON, never a stack trace or an internal path ─────────────────────
@app.errorhandler(HTTPException)
def _http_error(e):
    body = {'error': (e.name or 'error').lower()}
    if request.path == '/detection':
        body = {'received': False, 'reason': body['error']}
    resp = jsonify(body)
    resp.status_code = e.code or 500
    if getattr(e, 'valid_methods', None):          # keep `Allow` on 405
        resp.headers['Allow'] = ', '.join(e.valid_methods)
    return resp

@app.errorhandler(Exception)
def _internal_error(e):
    _log(f'[500] {request.method} {_q(request.path)}: {type(e).__name__}: {_q(e, 200)}', 'error',
         event='internal_error', exc_type=type(e).__name__, stack=_stack(e))
    if request.path == '/detection':
        return jsonify({'received': False, 'reason': 'internal error'}), 500
    return jsonify({'error': 'internal error'}), 500

def _json_body():
    """Parse the body as JSON whatever its Content-Type (the PWA posts
    text/plain to avoid a CORS preflight). Never raises for bad input — a body
    nested 100k deep raises RecursionError, which get_json(silent=True) does not
    catch — but lets 413 (body too large) propagate."""
    try:
        return request.get_json(force=True, silent=True)
    except HTTPException:
        raise
    except Exception:
        return None

# ══════════════════════════════════════════════════════════════════════════════

@app.route('/heartbeat', methods=['GET','POST'])
def heartbeat():
    if request.method == 'GET':
        raw_id = request.args.get('deviceId', 'anon')
        sess   = request.args.get('sess', '')
    else:
        # A non-dict JSON body (e.g. `[1,2]`) is truthy, so `or {}` would not fire
        # and .get() raised AttributeError → unhandled 500. Guard on the type.
        body   = _json_body()
        body   = body if isinstance(body, dict) else {}
        raw_id = body.get('deviceId', 'anon')
        # v3 clients POST the heartbeat so the raw device id never appears in a
        # URL (URLs end up in platform/CDN access logs next to the client IP).
        # They send the session start time as a number.
        sess   = body.get('sess', '')
        if isinstance(sess, (int, float)) and not isinstance(sess, bool):
            sess = str(int(sess)) if math.isfinite(sess) and sess > 0 else ''
    sess = sess[:32] if isinstance(sess, str) else ''   # stored per device: bound it
    h = dh(raw_id)
    wait = _throttled('dev:heartbeat', h)
    if wait:
        return _rate_limited(wait)
    with write_lock:
        new_s = sess and session_registry.get(h) != sess
        touch(h)
        if new_s:
            session_registry[h] = sess
            stats['total_sessions'] += 1
            _mark_dirty()
        snap = dict(full_stats())   # snapshot under the lock (reading device_registry
                                    # unlocked could raise "dict changed size")
    return jsonify(snap)


def _reject(reason, code=400):
    """Reject a malformed / invalid detection with a logged 4xx (never a 500).
    `reason` may contain client input: it is truncated for the response and
    escaped for the log."""
    _count('rejected_detections')
    reason = str(reason)[:160]
    _log(f'[Det REJECT {code}] {_q(reason, 160)}', 'warn', event='rejected_detection')
    return jsonify({'received': False, 'reason': reason}), code

def _clean_str(v, n):
    """Single-line printable string of at most n chars, or None."""
    if not isinstance(v, str):
        return None
    v = _CTRL_RE.sub(' ', v[:4 * n]).strip()
    return v[:n] or None

def _valid_ts(v, now):
    """A client ISO-8601 timestamp within [now − 1 y, now + 1 d], else None."""
    if not isinstance(v, str) or not (10 <= len(v) <= 40):
        return None
    try:
        dt = datetime.fromisoformat(v.replace('Z', '+00:00'))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        t = dt.timestamp()
    except (OverflowError, OSError, ValueError):
        return None
    return v if now - TS_MAX_AGE <= t <= now + TS_MAX_FUTURE else None

def _parse_posterior(v):
    """≤ POSTERIOR_MAX entries of {id: known species, p: 0..1}, distinct ids,
    Σp ≤ 1 + ε. Returns the normalised list or None (whole field dropped: a
    partially-kept distribution would misstate the classifier's belief)."""
    if not isinstance(v, list) or not (1 <= len(v) <= POSTERIOR_MAX):
        return None
    out, seen, total = [], set(), 0.0
    for item in v:
        if not isinstance(item, dict):
            return None
        sid, p = item.get('id'), _finite(item.get('p'))
        if not isinstance(sid, str) or sid not in KNOWN_SPECIES or sid in seen:
            return None
        if p is None or isinstance(item.get('p'), str) or not (0.0 <= p <= 1.0):
            return None
        seen.add(sid)
        total += p
        out.append({'id': sid, 'p': round(p, 4)})
    return out if total <= 1.0 + POSTERIOR_EPS else None

def _parse_detection(d, now):
    """Validate one /detection payload → (fields, None) or (None, reason).

    Core fields (level, species, confidence, frequency, coordinates, eventId)
    are strict: failing them is a 400, which the client treats as permanent and
    drops — correct, since that payload can never succeed on retry.

    `level` (app 3.3+): absent or 'species' — a species row, `species` required
    as always; 'presence' — no species, and ANY taxon field (TAXON_FIELDS) is a
    400; anything else is a 400.

    Everything else is best effort. Legacy display fields (speciesName, disease,
    risk, ts) are sanitised/bounded in place. The OPTIONAL v3 fields (f0, genus,
    posterior, range, snr, appVersion, tempC, tempSource, and the statistics
    context country, os, formFactor, browser, installed, sens, sampleRate,
    utcOffset) are validated
    individually and an invalid
    one is DROPPED — named in the response's `dropped` list — while the
    detection is still accepted. Rationale: deployed clients delete a queued
    find permanently on any 4xx, so rejecting the whole upload because, say, a
    newer client sent a posterior entry for a species this server doesn't know
    yet would destroy a real, otherwise valid observation to protect an
    auxiliary field. Dropping keeps the core data and still keeps junk out."""
    dropped = []

    level = d.get('level')
    if level is not None and not (isinstance(level, str) and level in LEVELS):
        return None, f'unknown level: {str(level)[:16]!r}'
    presence = level == 'presence'
    if presence:
        carried = [k for k in TAXON_FIELDS if d.get(k) is not None]
        if carried:
            return None, f'presence row carries taxon field(s): {",".join(carried)}'
        species = None
    else:
        species = d.get('species')
        if not isinstance(species, str) or species not in KNOWN_SPECIES:
            return None, f'unknown species: {str(species)[:40]!r}'

    # ── Numeric parsing — guarded so bad input is a clean 400, not an unhandled 500 ──
    conf, freq = _finite(d.get('confidence')), _finite(d.get('frequency'))
    if conf is None or freq is None:
        return None, 'confidence/frequency not numeric'
    conf, freq = round(conf, 3), round(freq, 1)
    if not (0.0 <= conf <= 1.0):
        return None, f'confidence out of range: {conf}'
    if conf < MIN_CONF:
        return None, f'confidence below floor: {conf} < {MIN_CONF}'
    if not (FREQ_MIN <= freq <= FREQ_MAX):
        return None, f'frequency out of range: {freq}'

    lat_raw, lng_raw = d.get('lat'), d.get('lng')
    lat = None if lat_raw is None else _finite(lat_raw)
    lng = None if lng_raw is None else _finite(lng_raw)
    if (lat_raw is not None and lat is None) or (lng_raw is not None and lng is None):
        return None, 'lat/lng not numeric'
    if lat is not None and not (-90.0 <= lat <= 90.0):
        return None, f'latitude out of range: {lat}'
    if lng is not None and not (-180.0 <= lng <= 180.0):
        return None, f'longitude out of range: {lng}'
    if (lat is None) != (lng is None):
        lat = lng = None            # half a coordinate places nothing on a map
        dropped.append('lat/lng')

    event_id = d.get('eventId')
    if _is_int(event_id):
        event_id = str(event_id)
    if event_id is not None and not (isinstance(event_id, str) and EVENT_ID_RE.fullmatch(event_id)):
        # Was stored verbatim: a list → unhashable → 500; a 60 KB string × the
        # idempotency map = hundreds of MB, rewritten to disk every 5 s.
        return None, 'invalid eventId'

    ts = d.get('ts')
    ts_ok = _valid_ts(ts, now)
    if ts is not None and ts_ok is None:
        dropped.append('ts')        # replaced by server time below
    fields = {
        'event_id':     event_id,
        'level':        level,
        'species':      species,
        'conf':         conf,
        'freq':         freq,
        'lat':          lat,
        'lng':          lng,
        'ts':           ts_ok or datetime.now(timezone.utc).isoformat(),
        'extra':        {},
    }
    if not presence:
        risk = _clean_str(d.get('risk'), 16)
        asymp = d.get('asymptomatic', False)
        fields.update({
            'name':         _clean_str(d.get('speciesName'), 64) or species,
            'disease':      _clean_str(d.get('disease'), 128) or '',
            'risk':         risk.upper() if risk and risk.upper() in KNOWN_RISKS else 'UNKNOWN',
            'asymptomatic': asymp is True or asymp == 1 or
                            (isinstance(asymp, str) and asymp.strip().lower() in ('true', '1')),
        })

    # ── Optional v3 fields: absent/null = not sent; invalid = dropped ─────────
    for key, check in OPTIONAL_FIELDS:
        if d.get(key) is not None:
            val = check(d[key])
            if val is None:
                dropped.append(key)
            else:
                fields['extra'][key] = val

    # Country: the server's own from the sent point (already coarsened and
    # offset by the client); else the client's time-zone country.
    tz_country = fields['extra'].pop('country', None)
    loc_country = _country_at(lat, lng) if lat is not None else None
    if loc_country or tz_country:
        fields['extra']['country'] = loc_country or tz_country
        fields['extra']['countrySource'] = 'location' if loc_country else 'timezone'

    fields['dropped'] = dropped
    return fields, None

def _opt_number(lo, hi):
    # New fields are numbers on the wire; unlike the legacy ones, strings are not accepted.
    def check(v):
        f = None if isinstance(v, str) else _finite(v)
        return round(f, 1) if f is not None and lo <= f <= hi else None
    return check

def _opt_choice(canonical, max_len):
    def check(v):
        return canonical.get(v.strip().lower()) if isinstance(v, str) and len(v) <= max_len else None
    return check

def _opt_temp(v):
    """Room temperature, °C: a number (not a string) in [TEMP_MIN, TEMP_MAX],
    stored to the nearest 0.5 °C (half-up, as the client's Math.round)."""
    f = None if isinstance(v, str) else _finite(v)
    if f is None or not (TEMP_MIN <= f <= TEMP_MAX):
        return None
    return math.floor(f * 2 + 0.5) / 2

def _opt_int(allowed):
    # An integer on the wire (not a bool, a float or a string) in `allowed`.
    def check(v):
        return v if _is_int(v) and v in allowed else None
    return check

def _opt_country(v):
    return v if isinstance(v, str) and COUNTRY_RE.fullmatch(v) else None

def _opt_offset(v):
    # Real offsets are whole quarter hours (e.g. +5:45 Nepal).
    return v if _is_int(v) and UTC_OFFSET_MIN <= v <= UTC_OFFSET_MAX and v % 15 == 0 else None

OPTIONAL_FIELDS = (                                  # (payload key, validator → value | None)
    ('f0',         _opt_number(FREQ_MIN, FREQ_MAX)),             # measured fundamental, Hz
    ('genus',      _opt_choice(GENERA, 24)),
    ('posterior',  _parse_posterior),
    ('range',      _opt_choice({r: r for r in RANGES}, 8)),
    ('snr',        _opt_number(SNR_MIN, SNR_MAX)),               # dB
    ('appVersion', lambda v: v if isinstance(v, str) and APP_VERSION_RE.fullmatch(v) else None),
    ('tempC',      _opt_temp),                                   # room temperature, °C (private)
    ('tempSource', _opt_choice({t: t for t in TEMP_SOURCES}, 12)), # manual | climate | default (private)
    # Statistics context (private; see COUNTRY_RE above).
    ('country',    _opt_country),                                # from the phone's time zone
    ('os',         _opt_choice({o: o for o in OS_NAMES}, 12)),
    ('formFactor', _opt_choice({f: f for f in FORM_FACTORS}, 12)),
    ('browser',    _opt_choice({b: b for b in BROWSERS}, 12)),
    ('installed',  lambda v: v if isinstance(v, bool) else None),
    ('sens',       _opt_int(range(SENS_MIN, SENS_MAX + 1))),
    ('sampleRate', _opt_int(SAMPLE_RATES)),
    ('utcOffset',  _opt_offset),
)

def _find_entry(det_id):
    """The in-memory row with this id, or None (binary search: ids grow along
    detection_log). Under write_lock."""
    lo, hi = 0, len(detection_log)
    while lo < hi:
        mid = (lo + hi) // 2
        if detection_log[mid]['id'] < det_id:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(detection_log) and detection_log[lo]['id'] == det_id:
        return detection_log[lo]
    return None

def _public_id(det_id):
    """What /detection answers as `detection_id`: the row's public id once it
    is released (and still in memory), else None. Under write_lock."""
    if det_id > public_watermark[0]:
        return None
    e = _find_entry(det_id)
    return _pid(e) if e is not None else None

def _storage_unavailable():
    """The durable write failed (disk full, volume gone). 503 + Retry-After so
    the client keeps the find queued and retries — never a false ack."""
    resp = jsonify({'received': False, 'reason': 'storage unavailable'})
    resp.status_code = 503
    resp.headers['Retry-After'] = '30'
    return resp

@app.route('/detection', methods=['POST'])
def detection():
    d = _json_body()
    if not isinstance(d, dict):
        return _reject('body is not a JSON object')

    now = time.time()
    f, why = _parse_detection(d, now)
    if f is None:
        return _reject(why)
    h = dh(d.get('deviceId', 'anon'))
    wait = _throttled('dev:detection', h)
    if wait:
        return _rate_limited(wait)

    species, conf, event_id = f['species'], f['conf'], f['event_id']
    presence = f['level'] == 'presence'
    dropped = f['dropped']
    if dropped:
        _count('dropped_fields', len(dropped))
        _log(f'[Det] dropped invalid optional field(s): {",".join(dropped)}', event='dropped_fields')
    # Merge key: a second row within RECENT_WINDOW updates the first. Species
    # rows merge per device and species, as always; presence rows per device —
    # one "mosquito heard" per phone per window, the client's own upload
    # cooldown (index.html SERVER_CD) — so a modified client cannot multiply
    # them by varying f0. ('presence' is not a species id: the keys never meet.)
    rkey = f'{h}:presence' if presence else f'{h}:{species}'
    # The time the phone heard it: rows queued offline overnight reach the
    # server seconds apart in the morning, and must not merge on arrival time.
    cts = _ts_epoch(f['ts'])
    lat4 = round(f['lat'], 4) if f['lat'] is not None else None
    lng4 = round(f['lng'], 4) if f['lng'] is not None else None
    # A presence row's public square, install tag and network tag (HMACs:
    # outside the lock).
    place = _presence_place({'device': h, 'lat': lat4, 'lng': lng4}) if presence else None
    tag = _install_tag(h) if place is not None else None
    ip = _client_ip()
    net = _net_tag(ip) if place is not None else None

    with write_lock:
        # No touch(h): the device counters are public and move with
        # heartbeats only (full_stats). Rows whose hour has ended are released
        # first, so none of them is merged into below.
        _release_due(now)

        # ── Idempotency: a retried upload carries the same eventId. Acknowledge
        #    it without creating a duplicate row or bumping the counter. ────────
        if event_id is not None and event_id in seen_events:
            snap = dict(full_stats())
            return jsonify({'received': True, 'duplicate': True,
                            'detection_id': _public_id(seen_events[event_id]), **snap})

        # ── Conf update for recent detection? ─────────────────────────────────
        # Only into a row that is not public yet: a released row stays as it
        # was published (its confidence moving on /log within the minute
        # would date this second detection). Past the watermark, it is a row
        # of its own. (With PUBLIC_TIME_STEP 0 every row is public at once,
        # and merges as before.)
        rec = recent_log.get(rkey)
        if (rec and (now - rec['ts']) < RECENT_WINDOW
                and (cts is None or rec.get('cts') is None or abs(cts - rec['cts']) < RECENT_WINDOW)
                and (PUBLIC_TIME_STEP <= 0 or rec['det_id'] > public_watermark[0])):
            improved = conf > rec['conf']
            if improved or event_id is not None:
                # Record the change as a single appended line (replaced a
                # full-file rewrite that cost ~139ms under the global lock). It
                # also carries the eventId, so this retry stays a duplicate even
                # if the process is killed before the next state save.
                op = {'op': 'conf', 'id': rec['det_id'], 'conf': max(conf, rec['conf'])}
                if improved:
                    op['at'] = datetime.now(timezone.utc).isoformat()
                if event_id is not None:
                    op['eid'] = event_id
                if not _append_entry(op):
                    return _storage_unavailable()
                if improved:
                    # Mutate the entry through the reference we kept when it was
                    # created — O(1), no scan of the log at all. (detection_log
                    # holds the same dict object, so this updates what /log serves.)
                    e = rec.get('entry')
                    if isinstance(e, dict):
                        e['conf'] = conf
                        e['conf_updated'] = op['at']
                    rec['conf'] = conf
                if event_id is not None:
                    _remember_event(event_id, rec['det_id'])
                _mark_dirty()
            snap = dict(full_stats())
            body = {'received': True, 'updated': True, 'detection_id': _public_id(rec['det_id']), **snap}
            if dropped:
                body['dropped'] = dropped
            return jsonify(body)

        # ── New detection ─────────────────────────────────────────────────────
        det_id = next_detection_id[0]
        entry = {
            'id':           det_id,
            'ts':           f['ts'],
            'device':       h,
            'lat':          lat4,
            'lng':          lng4,
        }
        if presence:
            # Nothing about which mosquito: no species, name, disease, risk.
            entry.update({'level': 'presence', 'freq': f['freq'], 'conf': conf})
        else:
            entry.update({
                'species':      species,
                'name':         f['name'],
                'disease':      f['disease'],
                'freq':         f['freq'],
                'conf':         conf,
                'risk':         f['risk'],
                'asymptomatic': f['asymptomatic'],
            })
            if f['level'] == 'species':
                entry['level'] = 'species'
        entry.update(f['extra'])
        if event_id is not None:
            entry['eid'] = event_id      # private: never served by /log
        # A presence row that would open a NEW square spends one token of its
        # address's budget; with none left it is stored, acknowledged and
        # counted, but never mapped (persisted, so a rebuild agrees).
        if _opens_new_square(place) and _pcell_budget_spent(ip):
            entry['unmapped'] = True
        elif net is not None:
            entry['net'] = net           # private: a keyed /24 (/48) tag, until RETENTION_DAYS

        # Durable record FIRST, under the same lock. Only once it is on disk do
        # we consume the id and touch in-memory state, so a failed write leaves
        # nothing half-applied. The fsync and the state save are batched by the
        # background flusher (was: a full state serialize + 2 fsyncs on EVERY
        # detection, which capped throughput near 100 req/s).
        if not _append_entry(entry):
            return _storage_unavailable()
        next_detection_id[0] += 1
        stats['total_detections'] += 1
        if presence:
            stats['presence_detections'] += 1
        detection_log.append(entry)
        recent_log.pop(rkey, None)       # re-insert keeps recent_log oldest-first
        recent_log[rkey] = {'det_id': det_id, 'ts': now, 'cts': cts, 'conf': conf, 'entry': entry}
        _trim(recent_log, RECENT_MAX)
        if event_id is not None:
            _remember_event(event_id, det_id)
        # Public (/log, the species and presence squares) only once this hour
        # has ended: _release_due. At once when PUBLIC_TIME_STEP is 0.
        arrival = time.time()
        _hold(entry, arrival, place, tag, entry.get('net'))
        _release_due(arrival)
        _enforce_held_cap(arrival)
        _mark_dirty()
        snap = dict(full_stats())   # snapshot inside lock — consistent with what was written
        pub_id = _public_id(det_id)

    _log(f'[Det #{det_id}] {entry.get("name") or "presence"} conf={conf:.3f} freq={entry["freq"]:.1f}Hz '
          f'located={entry["lat"] is not None}', event='detection', det_id=det_id,
         species=species, row_level='presence' if presence else 'species', conf=round(conf, 3),
         freq=entry['freq'], located=entry['lat'] is not None)
    # The row's public id once it is public, else null: its stored id is
    # sequential, so it would tell the order rows arrived in within the hour.
    body = {'received': True, 'detection_id': pub_id, **snap}
    if dropped:
        body['dropped'] = dropped
    return jsonify(body)


def _int_arg(name, default, lo, hi):
    try:
        return max(lo, min(int(request.args.get(name, default)), hi))
    except (TypeError, ValueError):
        return default

def _select_rows(from_id, limit, sp_filter=None, dev_filter=None, level_filter=None):
    """Newest-first PUBLIC log entries (id ≤ the public watermark, taken under
    the lock with the stats) → (rows, stats snapshot, now). Unfiltered, walk
    newest→oldest and stop at `limit`, so the lock is held for O(limit) rather
    than O(entire log). A selective filter may have to walk the whole window
    (and HMAC every row for `device`), so then the deque's references are copied
    under the lock — a fast C-level copy — and filtered outside it: one picky
    query must not stall every detection behind the global lock.
    `from_id` and the order are by public id (_pid)."""
    with write_lock:
        now = time.time()
        _release_due(now)
        top = public_watermark[0]
        snap = dict(full_stats())
        if not (sp_filter or dev_filter or level_filter):
            return _newest_public(reversed(detection_log), top, from_id, limit), snap, now
        pool = list(detection_log)
    keep = lambda e: ((not sp_filter or e.get('species') == sp_filter)
                      and (not level_filter or _row_level(e) == level_filter)
                      and (not dev_filter or _public_device(e) == dev_filter))
    return _newest_public(reversed(pool), top, from_id, limit, keep), snap, now

def _newest_public(rows, top, from_id, limit, keep=None):
    """The `limit` released rows with the highest public ids above `from_id`
    that `keep` accepts, highest first, from `rows` (newest first by stored
    id). A release batch's public ids are a permutation of its stored ids
    (_batch_pid), so the walk finishes the batch in which it has enough rows,
    or reaches from_id, then stops: every older batch's ids are lower."""
    out, floor = [], None
    for e in rows:
        i = e['id']
        if i > top:
            continue                           # held: not public yet
        if floor is not None and i < floor:
            break
        if _pid(e) > from_id and (keep is None or keep(e)):
            out.append(e)
        if floor is None and (len(out) >= limit or e.get('plo', i) <= from_id):
            floor = e.get('plo', i)
    out.sort(key=_pid, reverse=True)
    return out[:limit]

@app.route('/log', methods=['GET'])
def log_json():
    # Cap at 5000 (was 50000 → a 13 MB unauthenticated response per request).
    rows, s, now = _select_rows(_int_arg('from_id', 0, 0, 2**62), _int_arg('limit', 500, 1, 5000),
                                request.args.get('species'),
                                request.args.get('device'),   # the public pseudonym (_public_device)
                                request.args.get('level'))    # 'species' (incl. legacy rows) | 'presence'
    # Project outside the lock (pure reads of dicts whose keys we only add).
    return jsonify({'total_ever': s['total_detections'], 'total_log': s['log_size'],
                    'returned': len(rows), 'detections': _public_rows(rows, now)})


@app.route('/log.txt', methods=['GET'])
def log_txt():
    rows, s, now = _select_rows(_int_arg('from_id', 0, 0, 2**62), _int_arg('limit', 2000, 1, 5000),
                                request.args.get('species'), level_filter=request.args.get('level'))
    total_ever, total_log = s['total_detections'], s['log_size']

    buf = io.StringIO()
    buf.write('━' * 60 + '\n')
    buf.write(f'  MosquitoNet Detection Log\n')
    buf.write(f'  Total ever: {total_ever}  |  In log: {total_log}\n')
    buf.write(f'  {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")} UTC\n')
    buf.write('━' * 60 + '\n\n')

    # Every row is formatted defensively: one malformed/legacy record (a string
    # where a float is expected) must not take the whole endpoint down with a 500.
    def _num(v, fmt):
        try:    return format(float(v), fmt)
        except (TypeError, ValueError): return 'n/a'

    def _txt(v, n):
        # Strip control chars so a stored label can't fake extra log rows.
        return _CTRL_RE.sub(' ', str(v))[:n]

    # Every value shown is the public projection (_public_rows): the time to
    # the hour, the pseudonym, the public point (none below the threshold).
    cfmt = f'.{PUBLIC_COORD_DECIMALS}f'
    for e, p in zip(rows, _public_rows(rows, now)):
      try:
        det_id  = p.get('id', '?')
        device  = p['device'][:8]
        lat     = _num(p['lat'], cfmt)
        lng     = _num(p['lng'], cfmt)
        ts      = (p['ts'][:10] + ' ' + p['ts'][11:16] + ' UTC') if p.get('ts') else 'n/a'

        if _row_level(e) == 'presence':
            # "A mosquito was heard": there is no species, and no risk, to show.
            sp_name, risk = 'mosquito heard (no species)', 'n/a'
        else:
            sp_name = _txt(e.get('name') or e.get('species', '?'), 64)
            parts   = sp_name.split()
            if len(parts) >= 2:
                sp_name = parts[0][0] + '. ' + ' '.join(parts[1:])
            risk    = _txt(e.get('risk', '?'), 16)
        freq    = _num(e.get('freq'), '.1f') + ' Hz'
        conf    = _num(e.get('conf'), '.2f')

        buf.write(f'#{det_id}  |  device: {device}  |  {lat}, {lng}  |  {ts}\n')
        buf.write(f'  {sp_name}  |  risk: {risk}  |  {freq}  |  conf: {conf}\n')
        buf.write('\n')
      except Exception:
        continue   # skip an unrenderable row rather than 500 the endpoint

    return Response(buf.getvalue(), mimetype='text/plain; charset=utf-8')


@app.route('/hotspots', methods=['GET'])
def hotspots():
    # Only references are copied under the lock; the answer (up to
    # DETECTION_CELLS_MAX dicts) is built outside it, so a public read can't
    # hold up detections. Safe: _count_cell only ever bumps a cell's `total`
    # in place — it never adds or removes keys, so copying one can't fail —
    # and a presence square is replaced whole, never changed in place.
    # Species cells (hotspots/approaching) count species rows only; presence
    # rows have their own bucket, 'presence': every public grid point that is
    # public now (PRESENCE_MIN_INSTALLS installs and as many networks heard
    # within PRESENCE_WINDOW_DAYS: _cell_public) with at least one row shown
    # at it ('total' counts only those: _release_batch), at most
    # PRESENCE_PUBLIC_MAX of them (those public longest: 'since'), in key
    # order, `presence_step` degrees on a side, no taxon. Everything is
    # as of the public watermark: a row counts here when it shows in /log,
    # not before.
    with write_lock:
        now = time.time()
        _release_due(now)
        hot_src  = list(hotspot_cells.items())
        near_src = [(k, v) for k, v in detection_cells.items()
                    if k not in hotspot_cells and v.get('total', 0) >= 50]
        pres_src = list(presence_cells.items())
        pres_total = stats['presence_detections'] - _held_presence[0]
    hot  = [{'key':k,**v} for k,v in hot_src]
    near = [{'key':k,**v,'approaching':True} for k,v in near_src]
    # Filter and rank outside the lock.
    pres_src = [(k, c) for k, c in pres_src if c.get('total', 0) >= 1 and _cell_public(c, now)]
    if len(pres_src) > PRESENCE_PUBLIC_MAX:
        # The squares public longest first ('since': when a square first
        # showed a row). Every public square already has k networks, so more
        # networks or more rows (both cheap for an attacker with k networks:
        # red-team A6v3) must not outrank it: a flood can add squares after
        # the real ones, never push them off the map.
        pres_src = sorted(pres_src, key=lambda kc: kc[1].get('since') or now)[:PRESENCE_PUBLIC_MAX]
    # In key order: the order of the answer says nothing about which square
    # was heard most recently.
    pres_src.sort(key=lambda kc: kc[0])
    pres = [{'key': k, 'lat': c['lat'], 'lng': c['lng'], 'total': c['total']} for k, c in pres_src]
    return jsonify({'hotspots':hot,'approaching':near,'threshold':HOTSPOT_THRESHOLD,
                    'presence': pres, 'presence_total': pres_total,
                    'presence_min_installs': PRESENCE_MIN_INSTALLS,
                    'presence_step': PUBLIC_COORD_STEP or 10.0 ** -PUBLIC_COORD_DECIMALS})

def _reject_upload(msg, log_reason):
    _count('rejected_uploads')
    _log(f'[Fed REJECT 400] {log_reason}', 'warn', event='rejected_upload')
    return jsonify({'error': msg}), 400

@app.route('/federated/upload', methods=['POST'])
def upload():
    d = _json_body()
    if not isinstance(d, dict) or not all(k in d for k in ['deviceId','weights','steps']):
        return _reject_upload('missing required fields', 'missing deviceId/weights/steps')
    # Reject malformed / non-finite / wrong-shape / absurd-magnitude model
    # uploads up front so they never reach the aggregator.
    if not _valid_weights(d['weights']):
        return _reject_upload('weights must be 4x4 W and length-4 b, all finite',
                              f'weights not 4x4/len-4 finite with |w|<={FED_WEIGHT_ABS_MAX}')
    steps = _finite(d.get('steps', 1))
    if steps is None:          # was int(): Infinity → OverflowError → 500
        return _reject_upload('steps not an integer', 'steps not numeric')
    steps = int(min(max(steps, 1), FED_MAX_STEPS))
    h = dh(d['deviceId'])
    wait = _throttled('dev:upload', h)
    if wait:
        return _rate_limited(wait)
    with write_lock:
        # No touch(h) (an upload follows the install's detections), and the
        # upload counts in public only from the next interval (_fed_public).
        now = time.time()
        _fed_roll(now)
        stats['total_uploads'] += 1
        # One vote per device per round: a re-upload replaces the device's
        # pending update, so a single install can't fill a round on its own.
        pending_updates.pop(h, None)
        pending_updates[h] = {'steps': steps, 'weights': d['weights']}
        if len(pending_updates) >= MIN_UPLOADS:
            fedavg(list(pending_updates.values())); pending_updates.clear()
        _mark_dirty()   # global model / counters persisted by the background flusher
        snap = dict(full_stats())
        fed = _fed_public(now)
        gW, gB = fed['W'].tolist(), fed['b'].tolist()
    return jsonify({'status':'accepted','weights':{'W':gW,'b':gB}, **snap})

@app.route('/federated/model',  methods=['GET'])
def model():
    with write_lock:
        fed = _fed_public(time.time())
        return jsonify({'round': fed['total_rounds'],
                        'weights': {'W': fed['W'].tolist(), 'b': fed['b'].tolist()}})

@app.route('/federated/stats',  methods=['GET'])
def get_stats():
    with write_lock: return jsonify(full_stats())

@app.route('/health', methods=['GET'])
def health():
    return jsonify(_health_body())

def _health_body(private=False):
    """/health, and with `private` the operator's view (/admin/server). The
    public body shows nothing that moves when a detection arrives: the counts
    are full_stats' public ones, and the eventId count, the last state save,
    the free disk space (the log grows with every row) and the counters an
    accepted detection moves ('dropped_fields', 'presence_unmapped') are in
    the private view only."""
    with write_lock:
        snap = dict(full_stats(private=private))
        n_seen = len(seen_events)
        failing = _write_failing
        saved = _last_state_save
    with _counter_lock:
        ctr = dict(counters)
    body = {
        # 'degraded' = the last durable write failed (disk full / volume gone):
        # detections are being refused with 503 and retried by clients. HTTP
        # stays 200 because restarting the process would not fix the disk.
        'status':       'degraded' if failing else 'ok',
        'service':      SERVICE,
        'data_dir':     DATA_DIR,
        'log_file':     LOG_FILE,
        # major.minor only — the full build string fingerprints the patch level.
        'python':       f'{sys.version_info.major}.{sys.version_info.minor}',
        'writable':     os.access(DATA_DIR, os.W_OK) and not failing,
        # true = the data will NOT survive a redeploy; ephemeral_reason says why.
        'ephemeral':    EPHEMERAL_REASON is not None,
        'ephemeral_reason': EPHEMERAL_REASON,
        'single_instance': single_instance,
        'min_conf':     MIN_CONF,
        'log_cap':      DETECTION_LOG_MAX,
        'rate_limit_scale': RATE_LIMIT_SCALE,
        # The address rate limits key on for THIS request — the caller's own IP,
        # so echoing it is harmless. If it shows a proxy/CDN address instead of
        # your public IP, TRUSTED_PROXY_HOPS is wrong and everyone shares a bucket.
        'client_ip':    _client_ip(),
        'counters':     ctr if private else {k: ctr.get(k, 0) for k in _PUBLIC_COUNTERS},
        **snap,
    }
    if private:
        body.update({'disk_free_mb': _disk_free_mb(), 'last_state_save': saved, 'seen_events': n_seen})
    return body

# ── Admin (operator) API ──────────────────────────────────────────────────────
# Off unless ADMIN_PASSWORD is set: every /admin/* path is then a plain 404.
# About → Advanced in the app is checked in the browser against a hash that
# ships in the public page, so it can never guard data; this is the real check.
# The right password returns a random bearer token that the app keeps in memory
# only (that one tab: gone on reload) and that expires after ADMIN_SESSION_SEC.
# An admin sees what this server already stores, nothing more: the stored
# detection records (with the locations devices shared, already gridded and
# offset on the phone — never a raw GPS fix), the recent server log and the
# files in DATA_DIR. There is no list of connected or listening devices.
# Logins, failures and logouts are logged.
ADMIN_PASSWORD     = os.environ.get('ADMIN_PASSWORD', '').strip()
ADMIN_SESSION_SEC  = _env_num('ADMIN_SESSION_SEC', 4 * 3600, 300, 86400, int)
ADMIN_SESSIONS_MAX = 16
_ADMIN_PW_DIGEST   = hashlib.sha256(ADMIN_PASSWORD.encode()).digest() if ADMIN_PASSWORD else None
_admin_sessions    = OrderedDict()   # sha256(token) → session, oldest first
_admin_lock        = threading.Lock()
# Password guessing is limited per IP and across all IPs together. Deliberately
# NOT scaled by RATE_LIMIT_SCALE: turning rate limiting off must not open the
# login to brute force.
ADMIN_LOGIN_LIMITS = {'ip': (5, 1 / 60), 'all': (30, 1 / 20)}
_admin_limiter     = _RateLimiter(10_000)
if ADMIN_PASSWORD and len(ADMIN_PASSWORD) < 12:
    _log('[Admin] ADMIN_PASSWORD is shorter than 12 characters — use a long random one', 'warn',
         event='admin_weak_password')

def _admin_enabled():
    if _ADMIN_PW_DIGEST is None:
        raise NotFound()

def _admin_session():
    """The caller's live admin session, or None. Expired sessions are dropped."""
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return None
    key = hashlib.sha256(auth[7:].strip().encode('utf-8', 'replace')).hexdigest()
    now = time.time()
    with _admin_lock:
        s = _admin_sessions.get(key)
        if s is not None and s['exp'] <= now:
            _admin_sessions.pop(key, None)
            s = None
        return s

def _admin_only(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        _admin_enabled()
        s = _admin_session()
        if s is None:
            return jsonify({'error': 'admin session required'}), 401
        return view(s, *args, **kwargs)
    return wrapped

@app.route('/admin/login', methods=['POST'])
def admin_login():
    _admin_enabled()
    ip = _client_ip()
    cap, rate = ADMIN_LOGIN_LIMITS['ip']
    wait = _admin_limiter.hit(f'ip|{ip}', cap, rate)
    if not wait:
        cap, rate = ADMIN_LOGIN_LIMITS['all']
        wait = _admin_limiter.hit('all', cap, rate)
    if wait:
        _log(f'[Admin] login throttled from {ip}', 'warn', event='admin_login_throttled')
        return _rate_limited(wait)
    body = _json_body()
    body = body if isinstance(body, dict) else {}
    pw = body.get('password')
    ok = isinstance(pw, str) and len(pw) <= 256 and hmac.compare_digest(
        hashlib.sha256(pw.encode('utf-8', 'replace')).digest(), _ADMIN_PW_DIGEST)
    if not ok:
        _count('admin_login_failures')
        _log(f'[Admin] login FAILED from {ip}', 'warn', event='admin_login_failed')
        return jsonify({'error': 'wrong password'}), 401
    token = base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip('=')
    now = time.time()
    device = dh(body.get('deviceId', 'anon'))
    with _admin_lock:
        for k in [k for k, v in _admin_sessions.items() if v['exp'] <= now]:
            _admin_sessions.pop(k, None)
        _admin_sessions[hashlib.sha256(token.encode()).hexdigest()] = {
            'created': now, 'exp': now + ADMIN_SESSION_SEC, 'device': device, 'ip': ip}
        while len(_admin_sessions) > ADMIN_SESSIONS_MAX:
            _admin_sessions.popitem(last=False)
    _count('admin_logins')
    # The IP is logged on purpose (who logged in as admin); no device id beside it.
    _log(f'[Admin] login from {ip}', 'warn', event='admin_login')
    return jsonify({'token': token, 'expires_in': ADMIN_SESSION_SEC, 'device': device})

@app.route('/admin/logout', methods=['POST'])
@_admin_only
def admin_logout(s):
    with _admin_lock:
        for k in [k for k, v in _admin_sessions.items() if v is s]:
            _admin_sessions.pop(k, None)
    _log(f'[Admin] logout device {s["device"][:8]}', event='admin_logout', device=s['device'][:8])
    return jsonify({'ok': True})

@app.route('/admin/detections', methods=['GET'])
@_admin_only
def admin_detections(_s):
    """Stored detection records, newest first, every stored field — the private
    hash and the device-offset coordinates, not the public projections."""
    from_id = _int_arg('from_id', 0, 0, 2**62)
    limit = _int_arg('limit', 200, 1, 2000)
    dev = (request.args.get('device') or '').strip().lower()[:16]
    with write_lock:
        snap = dict(full_stats(private=True))
        rows = (e for e in reversed(detection_log)
                if e['id'] > from_id and (not dev or str(e.get('device', '')).startswith(dev)))
        rows = [dict(e) for e in itertools.islice(rows, limit)]
    return jsonify({'total_ever': snap['total_detections'], 'total_log': snap['log_size'],
                    'log_cap': DETECTION_LOG_MAX, 'returned': len(rows), 'detections': rows})

# The statistics breakdowns /admin/stats counts, in this order.
_STATS_FIELDS = ('country', 'countrySource', 'os', 'formFactor', 'browser', 'installed',
                 'sens', 'sampleRate', 'utcOffset', 'appVersion', 'level', 'range')

def _stats_value(e, k):
    if k in ('country', 'countrySource'):
        return _row_country(e)[0 if k == 'country' else 1]
    if k == 'appVersion':
        return _public_version(e.get('appVersion'))
    if k == 'level':
        return _row_level(e)
    v = e.get(k)
    return v if isinstance(v, (str, bool, int)) else None

def _admin_rows(days):
    """Copies of the stored rows in memory, newest first, within `days` of now
    by their time (0: all)."""
    cutoff = time.time() - days * 86400 if days else None
    with write_lock:
        rows = [dict(e) for e in reversed(detection_log)]
    if cutoff is not None:
        rows = [e for e in rows if (_ts_epoch(e.get('ts')) or 0) >= cutoff]
    return rows

@app.route('/admin/stats', methods=['GET'])
@_admin_only
def admin_stats(_s):
    """Counts of the stored rows in memory by country, device class,
    sensitivity, sample rate, UTC offset, app version, level and range;
    detections per country per month; and the local hour of the finds (from
    the UTC time and the phone's UTC offset). `days` limits it to the last N
    days (default all in memory)."""
    days = _int_arg('days', 0, 0, 36500)
    rows = _admin_rows(days)
    by = {k: {} for k in _STATS_FIELDS}
    months, hours, devices = {}, [0] * 24, {}
    for e in rows:
        for k in _STATS_FIELDS:
            v = _stats_value(e, k)
            key = 'unknown' if v is None else str(v).lower() if isinstance(v, bool) else str(v)
            by[k][key] = by[k].get(key, 0) + 1
        country = _row_country(e)[0] or 'unknown'
        t = _ts_epoch(e.get('ts'))
        if t is not None:
            m = datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m')
            months.setdefault(country, {})
            months[country][m] = months[country].get(m, 0) + 1
            off = e.get('utcOffset')
            if _is_int(off):
                hours[int(((t / 60 + off) // 60) % 24)] += 1
        dev = e.get('device')
        if isinstance(dev, str):
            devices.setdefault(country, set()).add(dev)
    order = lambda d: dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))
    return jsonify({
        'rows': len(rows), 'days': days or None, 'log_cap': DETECTION_LOG_MAX,
        'by': {k: order(v) for k, v in by.items()},
        'country_month': {c: dict(sorted(v.items())) for c, v in sorted(months.items())},
        'devices_by_country': order({c: len(v) for c, v in devices.items()}),
        'local_hour': hours,
    })

# Columns of /admin/export.csv: the statistics fields of each row, with its
# time, point and app version in their PUBLIC form (to the hour, the public
# grid point, major.minor): a downloaded file has no retention, so it must not
# keep what the server itself deletes after RETENTION_DAYS. Never the device
# hash, the eventId or the network tag. The country is the server's own,
# from the stored point.
_EXPORT_COLS = ('id', 'ts', 'level', 'species', 'genus', 'conf', 'freq', 'f0', 'snr', 'range',
                'lat', 'lng', 'country', 'countrySource', 'os', 'formFactor', 'browser', 'installed',
                'sens', 'sampleRate', 'utcOffset', 'tempC', 'tempSource', 'appVersion', 'compacted')

@app.route('/admin/export.csv', methods=['GET'])
@_admin_only
def admin_export(_s):
    """The stored rows in memory as CSV, oldest first, for offline statistics
    (`days` as /admin/stats), in their public form (_EXPORT_COLS)."""
    rows = _admin_rows(_int_arg('days', 0, 0, 36500))
    rows.reverse()
    out = io.StringIO()
    out.write(','.join(_EXPORT_COLS) + '\n')
    for e in rows:
        country, src = _row_country(e)
        pt = _public_point(e)
        pub = {'country': country, 'countrySource': src, 'ts': _public_ts(e.get('ts')),
               'lat': pt[0] if pt else None, 'lng': pt[1] if pt else None,
               'appVersion': _public_version(e.get('appVersion'))}
        vals = []
        for k in _EXPORT_COLS:
            v = pub[k] if k in pub else e.get(k)
            if v is None:
                vals.append('')
            elif isinstance(v, bool):
                vals.append('true' if v else 'false')
            elif isinstance(v, (int, float)):
                vals.append(repr(v) if isinstance(v, float) else str(v))
            else:
                # Stored strings are bounded and control-free; quote any comma,
                # quote, or a leading formula character (spreadsheet injection).
                v = str(v)
                if v[:1] in ('=', '+', '-', '@'):
                    v = "'" + v
                vals.append('"' + v.replace('"', '""') + '"' if any(ch in v for ch in ',"\n\r') else v)
        out.write(','.join(vals) + '\n')
    resp = Response(out.getvalue(), mimetype='text/csv')
    resp.headers['Content-Disposition'] = 'attachment; filename="mosquitonet-detections.csv"'
    return resp

@app.route('/admin/logs', methods=['GET'])
@_admin_only
def admin_logs(_s):
    """The most recent server log records (this process only), newest first."""
    limit = _int_arg('limit', 300, 1, ADMIN_LOG_LINES)
    level = request.args.get('level', 'debug')
    floor = _LOG_LEVELS.index(level) if level in _LOG_LEVELS else 0
    recs = [r for r in list(_recent_logs) if _LOG_LEVELS.index(r['level']) >= floor]
    recs.reverse()
    return jsonify({'capacity': ADMIN_LOG_LINES, 'returned': min(limit, len(recs)), 'logs': recs[:limit]})

def _data_dir_files(cap=200):
    """Names, sizes and times of what is in DATA_DIR (never file contents)."""
    out = []
    try:
        with os.scandir(DATA_DIR) as it:
            for ent in itertools.islice(it, cap):
                try:
                    st = ent.stat(follow_symlinks=False)
                except OSError:
                    continue
                out.append({'name': ent.name, 'dir': ent.is_dir(follow_symlinks=False),
                            'size': st.st_size,
                            'mtime': datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()})
    except OSError as e:
        return [{'error': f'{type(e).__name__}: {e}'}]
    return sorted(out, key=lambda f: f['name'])

@app.route('/admin/server', methods=['GET'])
@_admin_only
def admin_server(s):
    now = time.time()
    with _admin_lock:
        n_sessions = sum(1 for v in _admin_sessions.values() if v['exp'] > now)
    return jsonify({
        'health': _health_body(private=True),
        'files':  _data_dir_files(),
        'config': {
            'service': SERVICE, 'commit': (os.environ.get('RAILWAY_GIT_COMMIT_SHA') or '')[:12] or None,
            'data_dir': DATA_DIR, 'log_format': LOG_FORMAT, 'detection_log_max': DETECTION_LOG_MAX,
            'seen_events_max': SEEN_EVENTS_MAX, 'active_sec': ACTIVE_SEC,
            'rate_limit_scale': RATE_LIMIT_SCALE, 'trusted_proxy_hops': TRUSTED_PROXY_HOPS,
            'public_geo_offset': PUBLIC_GEO_OFFSET, 'public_coord_decimals': PUBLIC_COORD_DECIMALS,
            'public_coord_step': PUBLIC_COORD_STEP, 'public_time_step': PUBLIC_TIME_STEP,
            'presence_min_installs': PRESENCE_MIN_INSTALLS, 'presence_window_days': PRESENCE_WINDOW_DAYS,
            'presence_public_max': PRESENCE_PUBLIC_MAX, 'retention_days': RETENTION_DAYS,
            'held_rows': len(_held), 'held_max': HELD_MAX, 'public_watermark': public_watermark[0],
            'extra_origins': sorted(_EXTRA_ORIGINS), 'site_files': len(_SITE),
        },
        'admin': {'sessions': n_sessions, 'session_sec': ADMIN_SESSION_SEC,
                  'expires_in': round(s['exp'] - now), 'device': s['device']},
    })


@app.route('/', methods=['GET'])
def index():
    if _SITE:
        return _site_response('index.html')
    return jsonify({'service':SERVICE,'data_dir':DATA_DIR,
                    'endpoints':['GET /heartbeat','POST /detection',
                                 'GET /log','GET /log.txt','GET /hotspots',
                                 'POST /federated/upload','GET /federated/model',
                                 'GET /federated/stats','GET /health']})

# ── The app itself ────────────────────────────────────────────────────────────
# The Pages deploy also builds the minified PWA into ./site on the `release`
# branch, which is what Railway deploys: then this server is a full copy of the
# app at / (https://mosquito.charity), on the same origin as the API. Without a
# built site (main branch, local runs, most tests) nothing below is registered
# and / stays the JSON service description. Files are read once at boot and
# served from memory (about 1 MB), so no filesystem path is ever built from a
# request.
SITE_DIR = os.environ.get('SITE_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site')
_SITE_TYPES = {
    '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8', '.json': 'application/json',
    '.webmanifest': 'application/manifest+json', '.svg': 'image/svg+xml',
    '.png': 'image/png', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.woff': 'font/woff',
    '.txt': 'text/plain; charset=utf-8', '.xml': 'application/xml',
}
_SITE_GZIP = ('.html', '.js', '.css', '.json', '.webmanifest', '.svg', '.txt', '.xml')
# Re-validated on every load (an ETag round trip): the page and the service
# worker must pick up a new release at once. Everything else may be cached a day;
# app code is fetched with ?v=<commit>, so a release never pairs with stale code.
_SITE_NO_CACHE = ('index.html', 'sw.js', 'manifest.webmanifest', 'map-data.json')

def _load_site(root):
    if not os.path.isfile(os.path.join(root, 'index.html')):
        return {}
    files = {}
    real_root = os.path.realpath(root)
    for dirpath, dirnames, filenames in os.walk(root):      # never descends symlinked dirs
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if name.startswith('.') or ext not in _SITE_TYPES:
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, '/')
            # Regular files that really live under the site, nothing else: a
            # symlink in a build (a merged PR, a compromised minifier) would
            # publish its target — /proc/self/environ holds ADMIN_PASSWORD.
            if (os.path.islink(full) or not os.path.isfile(full)
                    or os.path.commonpath([real_root, os.path.realpath(full)]) != real_root):
                _log(f'[Site] skipped {_q(rel)}: not a regular file inside SITE_DIR', 'warn',
                     event='site_file_skipped')
                continue
            with open(full, 'rb') as fh:
                body = fh.read()
            gz = gzip.compress(body, 9, mtime=0) if ext in _SITE_GZIP else None
            files[rel] = {
                'body': body, 'gz': gz if gz is not None and len(gz) < len(body) else None,
                'type': _SITE_TYPES[ext], 'etag': hashlib.sha256(body).hexdigest()[:32],
                'cache': 'no-cache' if rel in _SITE_NO_CACHE else 'public, max-age=86400',
            }
    return files if 'index.html' in files else {}

def _site_csp(index_html):
    """The page's Content-Security-Policy. Inline scripts run only if their exact
    text is listed by hash, so markup injected into the page can never run code;
    only the OpenStreetMap tile servers are allowed besides this origin (and
    HTTPS endpoints for the API failover list)."""
    hashes = []
    for attrs, code in re.findall(r'<script\b([^>]*)>(.*?)</script>', index_html, re.S | re.I):
        if re.search(r'\bsrc\s*=', attrs, re.I):
            continue
        t = re.search(r'\btype\s*=\s*["\']?([^"\'\s>]+)', attrs, re.I)
        if t and t.group(1).lower() not in ('text/javascript', 'application/javascript', 'module'):
            continue                                   # data blocks (JSON-LD) never execute
        digest = base64.b64encode(hashlib.sha256(code.encode('utf-8')).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
    return '; '.join([
        "default-src 'self'",
        "script-src 'self' " + ' '.join(hashes),
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob: https://*.tile.openstreetmap.org",
        "font-src 'self'",
        "connect-src 'self' https:",
        "manifest-src 'self' blob:",
        "worker-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ])

def _site_response(rel):
    f = _SITE.get(rel)
    if f is None:
        raise NotFound()
    gz = f['gz'] is not None and 'gzip' in request.headers.get('Accept-Encoding', '')
    r = Response(f['gz'] if gz else f['body'], content_type=f['type'])
    if f['gz'] is not None:
        r.headers['Vary'] = 'Accept-Encoding'
    if gz:
        r.headers['Content-Encoding'] = 'gzip'
    r.set_etag(f['etag'] + ('-gz' if gz else ''))
    r.headers['Cache-Control'] = f['cache']
    r.headers['Content-Security-Policy'] = _SITE_CSP
    # Not the API's no-referrer: the OpenStreetMap tile servers refuse requests
    # that carry no Referer at all. Cross-origin, only the origin is sent.
    r.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    return r.make_conditional(request)

_SITE = _load_site(SITE_DIR)
_SITE_CSP = _site_csp(_SITE['index.html']['body'].decode('utf-8')) if _SITE else ''
if _SITE:
    @app.route('/<path:p>', methods=['GET'])
    def site_file(p):
        return _site_response(p)

# ── Storage check ─────────────────────────────────────────────────────────────
# The old check only flagged /tmp, so a Railway service with NO volume attached
# reported "ephemeral": false while every redeploy silently wiped its data.
def _in_container():
    return os.path.exists('/.dockerenv') or os.path.exists('/run/.containerenv')

def _on_mounted_volume(path):
    """True if `path` lives on a mount other than the root filesystem."""
    p = os.path.realpath(path)
    while True:
        if os.path.ismount(p):
            return p != '/'
        parent = os.path.dirname(p)
        if parent == p:
            return False
        p = parent

def _ephemeral_reason(path):
    """Why data in `path` would NOT survive a restart/redeploy, or None when it
    is (as far as can be told) on persistent storage."""
    path = os.path.abspath(path)
    if path == '/tmp' or path.startswith('/tmp/'):
        return 'DATA_DIR is under /tmp'
    if _on_railway():
        vol = os.environ.get('RAILWAY_VOLUME_MOUNT_PATH', '').strip()
        if not vol:
            return 'no Railway volume is attached to this service'
        vol = os.path.realpath(vol)
        real = os.path.realpath(path)
        if real != vol and not real.startswith(vol.rstrip('/') + '/'):
            return f'DATA_DIR is not on the Railway volume (mounted at {vol})'
        return None
    if _in_container() and not _on_mounted_volume(path):
        return 'DATA_DIR is on the container filesystem (no volume mounted)'
    return None

EPHEMERAL_REASON = _ephemeral_reason(DATA_DIR)


_acquire_single_writer_lock()
_join_writers()          # before reading the log: waits out a compaction in progress
load_all()
_compact_log()          # retention: rows past RETENTION_DAYS lose their device hash and eventId
_load_country_grid()    # ~30 ms; at boot, so no detection waits for it
# Started in the process that serves requests. (Under gunicorn do NOT use
# --preload: the thread would live in the master and die at fork.)
threading.Thread(target=_flusher, daemon=True, name='flusher').start()

def _log_boot():
    """One line with everything needed to tell from the logs alone which build
    is running, as whom, and whether its storage is safe."""
    global _stats_prev
    uid = os.getuid() if hasattr(os, 'getuid') else None
    commit = (os.environ.get('RAILWAY_GIT_COMMIT_SHA') or '')[:12] or None
    with write_lock:
        total, kept = stats['total_detections'], len(detection_log)
    with _counter_lock:
        _stats_prev = {**counters, 'detections': total}
    _log(f'[Boot] {SERVICE} pid={os.getpid()} uid={uid} commit={commit or "-"} '
         f'data_dir={DATA_DIR} storage={"EPHEMERAL" if EPHEMERAL_REASON else "persistent"} '
         f'writable={os.access(DATA_DIR, os.W_OK)} disk_free_mb={_disk_free_mb()} '
         f'detections={total} in_ram={kept} single_instance={single_instance} '
         f'log_format={LOG_FORMAT} site_files={len(_SITE)}',
         event='boot', service=SERVICE, pid=os.getpid(), uid=uid, commit=commit,
         deployment=os.environ.get('RAILWAY_DEPLOYMENT_ID'), data_dir=DATA_DIR,
         ephemeral=EPHEMERAL_REASON is not None, total_detections=total,
         rate_limit_scale=RATE_LIMIT_SCALE, trusted_proxy_hops=TRUSTED_PROXY_HOPS,
         extra_origins=len(_EXTRA_ORIGINS), site_files=len(_SITE))
    if EPHEMERAL_REASON:
        _log(f'[Storage] EPHEMERAL: {EPHEMERAL_REASON} (DATA_DIR={DATA_DIR}).\n'
             '          Every restart/redeploy will PERMANENTLY DELETE all detections,\n'
             '          all statistics and the trained federated model.\n'
             '          Mount a persistent volume at DATA_DIR before going live.',
             'error', event='ephemeral_storage', reason=EPHEMERAL_REASON)
    if uid == 0 and (_in_container() or _on_railway()):
        _log('[Boot] running as root: the platform start command bypassed the image '
             'entrypoint (which drops to uid 10001). Use '
             '"/usr/local/bin/docker-entrypoint gunicorn federated_server:app" '
             'or no custom start command.', 'warn', event='running_as_root')

_log_boot()

if __name__ == '__main__':
    import signal as _signal
    for _s in (_signal.SIGTERM, _signal.SIGINT):
        try: _signal.signal(_s, _graceful_exit)
        except Exception: pass
    port = int(os.environ.get('PORT', 5001))
    _log(f'[Boot] standalone development server on 0.0.0.0:{port} '
         f'(production runs under gunicorn: see gunicorn.conf.py)')
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
