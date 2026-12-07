"""The hourly release under a red-team review (3.3.x): how rows become
public, and what that may and may not reveal.

  N1 (a) a presence row shows its point only if its square was public when
     the row was released — recorded in the log ({"op":"rel"}), so a hard
     kill, a lost state file and a compaction never place a row later.
     ((b), k networks per square: test_public_privacy.)
  N3 the rows of a release batch get their public ids in a keyed shuffle;
     from_id paging, idempotency and restarts work on public ids.
  N4 retention compaction runs only in a process alone on DATA_DIR, and only
     if the log it copied is the log it replaces.
  N5 at most HELD_MAX rows are held, all in the in-memory log, at boot too.
  N6 only a held row is merged into: a published row stays as published.
  N7 presence squares forget installs and networks after RETENTION_DAYS.
  The model and its counters are published as of the start of the hour.
(B1, nothing public moves with a held detection: test_routes; N2, the
squares /hotspots keeps: test_presence_abuse.)"""
import base64
import datetime as dt
import json
import os
import time as _time

from conftest import _import_server, detection, post, weights
from test_public_privacy import HOUR, Clock, boot, iso, net, ok, presence, rows

ENV = dict(PRESENCE_MIN_INSTALLS='3', PUBLIC_TIME_STEP='3600', PRESENCE_WINDOW_DAYS='60')


def placed(c):
    """Public id → public point (None when not shown) of every presence row."""
    return {x['id']: x['lat'] and (x['lat'], x['lng'])
            for x in rows(c, 'level=presence&limit=5000')}


def releases(harness):
    return [r for r in harness.log_lines(releases=True) if r.get('op') == 'rel']


# ── N1 (a): no retroactive point ─────────────────────────────────────────────
def test_rows_released_below_k_are_never_placed_later(harness):
    t0 = _time.time() // HOUR * HOUR - 40 * 86400            # 40 days ago, on the hour
    srv, c, clock = boot(harness, t0 + 60, **ENV)
    ok(post(c, '/detection', presence('victim', clock.t), **net(1)))
    ok(post(c, '/detection', presence('victim', clock.t + 120), **net(1)))
    ok(post(c, '/detection', presence('other', clock.t + 240), **net(2)))
    clock.t = t0 + HOUR + 60                                   # hour 1 released: below k
    assert list(placed(c).values()) == [None] * 3
    ok(post(c, '/detection', presence('third', clock.t), **net(3)))
    clock.t = t0 + 2 * HOUR + 60                               # hour 2: public with this row
    view = placed(c)
    assert sorted(v is not None for v in view.values()) == [False, False, False, True]
    assert [(r['lo'], r['hi']) for r in releases(harness)] == [(1, 3), (4, 4)]
    assert 'pts' not in releases(harness)[0] and base64.b64decode(releases(harness)[1]['pts']) == b'\x01'

    def same(srv2):
        srv2.time = Clock(clock.t)
        assert placed(srv2.app.test_client()) == view
        return srv2
    srv = same(harness.restart(srv, graceful=False, **ENV))      # hard kill: no state file
    srv = same(harness.restart(srv, **ENV))                      # graceful
    srv._shutdown()
    os.remove(harness.state_path)
    srv = same(harness.start(**ENV))                             # rebuilt from the log
    srv = same(harness.restart(srv, RETENTION_DAYS='30', **ENV))  # the boot pass compacts (file, RAM)
    assert all(r.get('compacted') for r in harness.log_lines())
    srv = same(harness.restart(srv, RETENTION_DAYS='30', **ENV))  # read back compacted
    srv._shutdown()
    os.remove(harness.state_path)
    srv = harness.start(RETENTION_DAYS='30', **ENV)
    # A compacted row has no install or network left to count: the square is
    # not public after this rebuild. Never the other way round.
    now_view = placed(srv.app.test_client())
    assert set(now_view) == set(view) and all(v is None or v == view[k] for k, v in now_view.items())
    # Three new installs on three networks make the square public again:
    # the first three rows stay without their point.
    c = srv.app.test_client()
    for i, dev in enumerate('xyz'):
        ok(post(c, '/detection', presence(dev, _time.time()), **net(10 + i)))
    srv.time = Clock(_time.time() + HOUR)
    final = placed(c)
    assert [final[k] for k in view if view[k] is None] == [None] * 3


def test_the_release_record_decides_after_the_threshold_changes(harness):
    """The point is decided once, at release: a laxer k later does not place
    a row released below the old one."""
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3')
    for i, dev in enumerate('ab'):
        ok(post(c, '/detection', presence(dev, _time.time()), **net(i)))
    srv._shutdown()
    os.remove(harness.state_path)
    srv2 = harness.start(PRESENCE_MIN_INSTALLS='2')
    c2 = srv2.app.test_client()
    assert list(placed(c2).values()) == [None, None]
    ok(post(c2, '/detection', presence('a', _time.time()), **net(0)))
    assert sorted(v is not None for v in placed(c2).values()) == [False, False, True]


def test_a_release_record_that_cannot_be_written_releases_nothing(harness, monkeypatch):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    ok(post(c, '/detection', presence()))
    real = srv._append_entry
    monkeypatch.setattr(srv, '_append_entry', lambda e: False if e.get('op') == 'rel' else real(e))
    clock.t += HOUR
    assert rows(c) == [] and len(srv._held) == 1 and srv.public_watermark[0] == 0   # still held
    monkeypatch.setattr(srv, '_append_entry', real)
    assert len(rows(c)) == 1 and len(srv._held) == 0 and len(releases(harness)) == 1


def test_bad_release_records_are_ignored(harness):
    os.makedirs(harness.data_dir, exist_ok=True)
    with open(harness.log_path, 'w') as f:
        for i in (1, 2, 3):
            f.write(json.dumps({'id': i, 'ts': '2026-10-22T10:00:00Z', 'device': 'x', 'lat': 1.0, 'lng': 2.0,
                                'level': 'presence', 'freq': 455.0, 'conf': 0.8}) + '\n')
        for rec in ({'op': 'rel', 'lo': 1, 'hi': 1, 'pts': '!!'},      # bad base64: shown nowhere
                    {'op': 'rel', 'lo': 1, 'hi': 2},                   # overlaps: ignored
                    {'op': 'rel', 'lo': 'x', 'hi': 3}, [1], {'op': 'rel', 'lo': 3, 'hi': 2}):
            f.write(json.dumps(rec) + '\n')
        f.write('{"op":"rel" torn\n')
    srv, c, _ = boot(harness, PRESENCE_MIN_INSTALLS='2')
    assert srv._scan_releases() == [[1, 1, bytearray(), True]]
    assert [(e['id'], e.get('plo'), e.get('pt')) for e in srv.detection_log] == [(1, 1, None), (2, None, None),
                                                                                (3, None, None)]
    # No state file: what the release records cover is public, the rest is
    # held again (released at the end of this hour).
    assert srv.public_watermark[0] == 1 and [h[1]['id'] for h in srv._held] == [2, 3]
    assert list(placed(c).values()) == [None] * 3                  # PUBLIC_TIME_STEP 0: at once
    with open(harness.log_path, encoding='utf-8') as f:
        assert json.loads(f.readlines()[-1]) == {'op': 'rel', 'lo': 2, 'hi': 3}


def test_one_row_batches_are_read_back_as_one_run(harness):
    """PUBLIC_TIME_STEP 0 releases every row on its own: one record per row,
    read back as one run (a bit per row), with the same points."""
    srv, c, clock = boot(harness, _time.time(), PRESENCE_MIN_INSTALLS='2')
    for i in range(12):
        ok(post(c, '/detection', presence(f'd{i}', _time.time()), **net(i % 3)))
    view = placed(c)
    assert len(releases(harness)) == 12 and sum(v is not None for v in view.values()) == 11
    srv2 = harness.restart(srv, PRESENCE_MIN_INSTALLS='2')
    (run,) = srv2._scan_releases()
    assert run[:2] == [1, 12] and run[3] is True
    assert placed(srv2.app.test_client()) == view
    assert [srv2._pid(e) for e in srv2.detection_log] == list(range(1, 13))


# ── N3: shuffled public ids ──────────────────────────────────────────────────
def test_batch_public_ids_are_a_keyed_permutation(srv):
    for lo, n in ((1, 1), (5, 2), (100, 3), (7, 17), (1000, 255), (3, 1000)):
        hi = lo + n - 1
        out = [srv._batch_pid(lo, hi, r) for r in range(lo, hi + 1)]
        assert sorted(out) == list(range(lo, hi + 1))
        if n >= 17:
            assert out != list(range(lo, hi + 1))
    before = [srv._batch_pid(7, 23, r) for r in range(7, 24)]
    srv._batch_key.cache_clear()
    srv._batch_order.cache_clear()
    assert [srv._batch_pid(7, 23, r) for r in range(7, 24)] == before      # from (lo, hi) alone


def test_small_batches_draw_from_every_permutation(srv):
    """Red-team A2 on a 4-round Feistel: for a batch of 5-16 rows every round
    was a 2-bit table, so only 2^32 permutations existed and a matching in the
    middle placed a victim's row in its hour. Ranked by a keyed HMAC, a batch
    of 4 takes each of its 24 orders about equally often across batches."""
    seen = {}
    for lo in range(1, 4 * 2400, 4):
        perm = tuple(srv._batch_pid(lo, lo + 3, r) - lo for r in range(lo, lo + 4))
        seen[perm] = seen.get(perm, 0) + 1
    assert len(seen) == 24
    assert min(seen.values()) > 50 and max(seen.values()) < 160          # ~100 each


def test_public_ids_hide_the_arrival_order_within_an_hour(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    t0 = clock.t
    for i in range(30):
        clock.t = t0 + i * 10
        p = presence(f'd{i}', clock.t) if i % 3 else detection(deviceId=f's{i}', ts=iso(clock.t))
        body = ok(post(c, '/detection', p))
        assert body['detection_id'] is None                     # held: no arrival-ordered id
    clock.t = t0 + HOUR
    pub = [x['id'] for x in rows(c, 'limit=5000')]
    assert pub == sorted(pub, reverse=True) and sorted(pub) == list(range(1, 31))
    by_arrival = [srv._pid(e) for e in srv.detection_log]
    assert by_arrival != list(range(1, 31))                     # not the arrival order
    assert sorted(by_arrival) == list(range(1, 31))
    # A retry is acknowledged with the row's public id now.
    first = srv.detection_log[0]
    dup = ok(post(c, '/detection', detection(deviceId='s0', eventId=first['eid'], ts=first['ts'])))
    assert dup['duplicate'] is True and dup['detection_id'] == srv._pid(first)
    # The same ids after a restart, and after a rebuild from the log.
    srv2 = harness.restart(srv, PUBLIC_TIME_STEP='3600')
    assert [srv2._pid(e) for e in srv2.detection_log] == by_arrival
    srv2._shutdown()
    os.remove(harness.state_path)
    srv3 = harness.start(PUBLIC_TIME_STEP='3600')
    assert [srv3._pid(e) for e in srv3.detection_log] == by_arrival
    c3 = srv3.app.test_client()
    # /log.txt prints the public ids.
    txt = c3.get('/log.txt?limit=5000').get_data(as_text=True)
    assert [int(line.split()[0][1:]) for line in txt.splitlines() if line.startswith('#')] == pub


def test_paging_by_public_id_matches_a_brute_force_answer(harness):
    """Batches of several sizes, legacy rows before them, filters: every
    (from_id, limit) answer is exactly the highest public ids above from_id."""
    os.makedirs(harness.data_dir, exist_ok=True)
    with open(harness.log_path, 'w') as f:                     # 5 rows released before release records
        for i in range(1, 6):
            f.write(json.dumps({'id': i, 'ts': '2026-11-03T00:00:00Z', 'device': 'x', 'species': 'culex',
                                'freq': 455.0, 'conf': 0.8}) + '\n')
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    t0 = clock.t
    n = 5
    for hour, size in enumerate((1, 9, 4, 16)):
        for j in range(size):
            clock.t = t0 + hour * HOUR + j
            p = presence(f'h{hour}-{j}', clock.t) if j % 2 else detection(deviceId=f'h{hour}-{j}', ts=iso(clock.t))
            ok(post(c, '/detection', p))
            n += 1
    clock.t = t0 + 4 * HOUR
    everything = {x['id']: x for x in rows(c, 'limit=5000')}
    assert srv.public_watermark[0] == n and len(releases(harness)) == 4
    assert sorted(everything) == list(range(1, n + 1))
    for q, keep in (('', lambda x: True), ('&level=presence', lambda x: x.get('level') == 'presence'),
                    ('&species=aedes_albopictus', lambda x: x.get('species') == 'aedes_albopictus')):
        for from_id in range(0, n + 1):
            for limit in (1, 3, 7, 100):
                want = sorted((i for i, x in everything.items() if i > from_id and keep(x)), reverse=True)[:limit]
                got = [x['id'] for x in rows(c, f'from_id={from_id}&limit={limit}{q}')]
                assert got == want, (q, from_id, limit)


# ── N4: compaction only alone ────────────────────────────────────────────────
def test_compaction_runs_only_in_a_process_alone_on_the_data_dir(harness):
    now = _time.time()
    srv = harness.start(RETENTION_DAYS='30')
    ok(post(srv.app.test_client(), '/detection', presence('a', now - 40 * 86400)))
    other = _import_server('federated_server_second')        # an overlapping deploy, say
    try:
        assert srv.single_instance is True and other.single_instance is False
        assert other._compact_skipped[0] is True                # its boot pass: skipped
        assert srv._compact_log() == 0 and srv._compact_skipped[0] is True
        assert 'device' in harness.log_lines()[0]               # untouched
        ok(post(other.app.test_client(), '/detection', presence('b', now)))
    finally:
        other._shutdown(flush=False)
    assert srv._compact_log() == 1 and srv._compact_skipped[0] is False
    assert [l.get('compacted', False) for l in harness.log_lines()] == [True, False]
    # A process that cannot take the writers' lock never compacts.
    srv._writers_fh.close()
    srv._writers_fh = None
    assert srv._take_alone() is False


def test_compaction_is_abandoned_if_the_log_changes_under_it(harness):
    now = _time.time()
    srv = harness.start(RETENTION_DAYS='30')
    c = srv.app.test_client()
    ok(post(c, '/detection', presence('a', now - 40 * 86400)))
    real = srv._compact_lines

    def foreign_append(src, dst, limit, cutoff, ids):
        n = real(src, dst, limit, cutoff, ids)
        if dst is not None and limit is None:                   # after the last copy, before the rename
            with open(harness.log_path, 'a') as f:              # a writer that is not this process
                f.write(json.dumps({'id': 99, 'ts': iso(now), 'device': 'z', 'species': 'culex',
                                    'freq': 455.0, 'conf': 0.8}) + '\n')
        return n
    srv._compact_lines = foreign_append
    assert srv._compact_log() == 0 and srv._compact_skipped[0] is True
    srv._compact_lines = real
    lines = harness.log_lines()
    assert [l['id'] for l in lines] == [1, 99] and 'device' in lines[0]     # nothing lost
    assert not os.path.exists(harness.log_path + '.compact') and srv.counters['write_errors'] == 1


def test_a_skipped_compaction_is_retried_within_the_hour(harness, monkeypatch):
    srv = harness.start(RETENTION_DAYS='30')
    calls = []
    monkeypatch.setattr(srv, '_compact_log', lambda: calls.append(1) or 0)
    monkeypatch.setattr(srv, 'FLUSH_INTERVAL', 0.01)
    srv._compact_skipped[0] = True
    t = [1000.0]
    monkeypatch.setattr(srv.time, 'monotonic', lambda: t[0])
    stop = srv._stop
    seen = []

    def wait(_):
        t[0] += srv.PRUNE_EVERY + 1
        seen.append(1)
        return len(seen) > 2
    monkeypatch.setattr(stop, 'wait', wait)
    srv._flusher()
    assert len(calls) == 2


# ── N5: a bounded number of held rows ────────────────────────────────────────
def test_at_most_held_max_rows_wait(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600', DETECTION_LOG_MAX='100')
    assert srv.HELD_MAX == 100
    for i in range(100):
        ok(post(c, '/detection', detection(deviceId=f'd{i}')))
    assert len(srv._held) == 100 and srv.public_watermark[0] == 0
    ok(post(c, '/detection', detection(deviceId='d100')))
    # Over the cap: the oldest go public at once, down to half, as one batch.
    assert len(srv._held) == 50 and srv.public_watermark[0] == 51
    assert [(r['lo'], r['hi']) for r in releases(harness)] == [(1, 51)]
    assert c.get('/federated/stats').get_json()['total_detections'] == 51
    assert len(rows(c, 'limit=5000')) == 50                     # row 1 has left the in-memory log
    assert {id(h[1]) for h in srv._held} <= {id(e) for e in srv.detection_log}


def test_a_stale_watermark_holds_at_most_held_max_rows_at_boot(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600', DETECTION_LOG_MAX='1000')
    for i in range(300):
        ok(post(c, '/detection', presence(f'd{i}', clock.t)))
    assert len(srv._held) == 300
    srv2 = harness.restart(srv, PUBLIC_TIME_STEP='3600', DETECTION_LOG_MAX='100')
    assert len(srv2._held) == 100 and [h[1]['id'] for h in srv2._held] == list(range(201, 301))
    assert srv2._held[0][1] is srv2.detection_log[0]            # every held row is in RAM
    assert srv2.public_watermark[0] == 200
    st = srv2.app.test_client().get('/federated/stats').get_json()
    assert st['total_detections'] == 200 and st['presence_detections'] == 200
    assert st['log_size'] == 0
    assert sum(cell['total'] for cell in srv2.presence_cells.values()) == 200   # k = 1: all placed


# ── N6: a published row stays as published ───────────────────────────────────
def test_only_a_held_row_is_merged_into(harness):
    t = dt.datetime(2026, 11, 3, 2, 59, 30, tzinfo=dt.timezone.utc).timestamp()
    srv, c, clock = boot(harness, t, PUBLIC_TIME_STEP='3600')
    ok(post(c, '/detection', detection(deviceId='s', ts=iso(t), confidence=0.8, eventId='first')))
    upd = ok(post(c, '/detection', detection(deviceId='s', ts=iso(t + 10), confidence=0.85)))
    assert upd['updated'] is True and upd['detection_id'] is None
    assert len(srv.detection_log) == 1 and srv.detection_log[0]['conf'] == 0.85     # merged while held
    clock.t = t + 40                                             # 03:00:10: row 1 is public now
    assert [x['conf'] for x in rows(c, 'level=species')] == [0.85]
    second = ok(post(c, '/detection', detection(deviceId='s', ts=iso(t + 40), confidence=0.95,
                                                eventId='second')))
    assert 'updated' not in second and second['detection_id'] is None
    assert [e['conf'] for e in srv.detection_log] == [0.85, 0.95]
    assert [x['conf'] for x in rows(c, 'level=species')] == [0.85]           # as published
    # A retry of either is still acknowledged, as a duplicate.
    for eid in ('first', 'second'):
        dup = ok(post(c, '/detection', detection(deviceId='s', eventId=eid, ts=iso(t))))
        assert dup['duplicate'] is True
    # Nothing lost: both rows, public once their hours are over.
    clock.t += HOUR
    assert sorted(x['conf'] for x in rows(c, 'level=species')) == [0.85, 0.95]
    assert len([l for l in harness.log_lines() if 'op' not in l]) == 2


# ── N7: square tags pruned after RETENTION_DAYS ──────────────────────────────
def test_square_tags_older_than_retention_are_pruned(harness):
    now = _time.time()
    srv, c, clock = boot(harness, now - 35 * 86400, PRESENCE_MIN_INSTALLS='3', RETENTION_DAYS='30')
    for i, dev in enumerate('abc'):                              # square A: public, one row shown
        ok(post(c, '/detection', presence(dev, clock.t), **net(i)))
    ok(post(c, '/detection', presence('lone', clock.t, lat=40.0, lng=40.0), **net(9)))   # square B: hidden
    clock.t = now
    ok(post(c, '/detection', presence('fresh', now, lat=50.0, lng=50.0), **net(5)))     # square C: recent
    assert len(srv.presence_cells) == 3
    srv._next_prune[0] = 0
    srv._flush_once()
    a, c_ = srv.presence_cells.get('7.37,2.61'), srv.presence_cells.get('50.00,50.00')
    assert '40.00,40.00' not in srv.presence_cells                # nothing left of B
    assert a['devs'] == {} and a['nets'] == {} and a['total'] == 1 and a['pub'] == 0
    assert len(c_['devs']) == 1 and len(c_['nets']) == 1
    st = json.load(open(harness.state_path))
    edge = now - 30 * 86400
    assert all(t >= edge for v in st['presence_cells'].values() for f in ('devs', 'nets') for t in v[f].values())
    srv._next_prune[0] = float('inf')
    assert srv._prune_tags(now) == 0                              # nothing left to prune
    srv.RETENTION_DAYS = 0
    assert srv._prune_tags(now + 1e9) == 0                        # retention off: kept


# ── The model and its counters: as of the start of the hour ──────────────────
def test_the_model_and_its_counters_are_published_by_the_hour(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    srv.MIN_UPLOADS = 1
    model0 = c.get('/federated/model').get_json()
    stats0 = c.get('/federated/stats').get_json()
    up = post(c, '/federated/upload', {'deviceId': 'u' * 32, 'weights': weights(0.5), 'steps': 1}).get_json()
    assert up['weights'] == model0['weights'] and up['total_uploads'] == stats0['total_uploads'] == 0
    assert srv.stats['total_rounds'] == 1                         # aggregated …
    assert c.get('/federated/model').get_json() == model0         # … published at the next hour
    srv2 = harness.restart(srv, PUBLIC_TIME_STEP='3600')         # the snapshot survives a restart
    srv2.time = Clock(clock.t)
    c2 = srv2.app.test_client()
    assert c2.get('/federated/model').get_json() == model0
    assert c2.get('/federated/stats').get_json()['total_uploads'] == 0
    srv2.time.t += HOUR
    m1 = c2.get('/federated/model').get_json()
    assert m1['round'] == 1 and m1['weights'] != model0['weights']
    assert c2.get('/federated/stats').get_json()['total_uploads'] == 1
    # The operator sees the live counters.
    assert srv2.full_stats(private=True)['total_uploads'] == 1
