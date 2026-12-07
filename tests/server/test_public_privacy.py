"""What the public outputs (/log, /log.txt, /hotspots) may reveal of an
install's nights (3.3.x privacy review), and how long the private log keeps
the rest.

  P1 (a) time to the UTC hour, no conf_updated; (b) a row is public only once
     the hour it arrived in has ended (one watermark for /log, /log.txt and
     /hotspots); (c) a presence square is public only once
     PRESENCE_MIN_INSTALLS installs and as many networks were heard there
     within PRESENCE_WINDOW_DAYS, and a row shows its point only if its
     square was public when the row was released (never later).
  P2 (a) a per-row pseudonym for presence rows; (b) appVersion as major.minor.
  P3 RETENTION_DAYS: old rows lose their device hash and eventId, keep their
     public form.
  Rows queued offline overnight do not merge on their morning arrival.

The conftest harness turns these off (PUBLIC_TIME_STEP=0,
PRESENCE_MIN_INSTALLS=1, RETENTION_DAYS=0); each test here turns its own on.
Time is a fake clock on the module (`srv.time`)."""
import datetime as dt
import json
import os
import time as _time
import uuid

import pytest

from conftest import detection, post

UTC = dt.timezone.utc
T = dt.datetime(2026, 11, 3, 2, 14, 37, 123000, tzinfo=UTC)
HOUR = 3600


class Clock:
    """Stands in for the module's `time`: time() is settable, the rest is real."""
    def __init__(self, t):
        self.t = t

    def time(self):
        return self.t

    def __getattr__(self, k):
        return getattr(_time, k)


def iso(t):
    return dt.datetime.fromtimestamp(t, UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def presence(dev='a' * 32, t=None, **over):
    d = {'eventId': str(uuid.uuid4()), 'deviceId': dev, 'confidence': 0.82, 'frequency': 480.0, 'f0': 480.0,
         'ts': iso(T.timestamp() if t is None else t), 'lat': 7.3712, 'lng': 2.6093,
         'range': 'far', 'snr': 12.0, 'appVersion': '3.3.141', 'level': 'presence',
         'tempC': 24.0, 'tempSource': 'manual'}
    d.update(over)
    return {k: v for k, v in d.items() if v is not None}


def boot(harness, t=None, **env):
    srv = harness.start(**env)
    clock = Clock(T.timestamp() if t is None else t)
    srv.time = clock
    return srv, srv.app.test_client(), clock


def ok(r):
    assert r.status_code == 200, r.get_data(as_text=True)
    assert r.get_json()['received'] is True
    return r.get_json()


def rows(c, q='level=presence'):
    return c.get(f'/log?{q}').get_json()['detections']


def mapped(c):
    return sum(p['total'] for p in c.get('/hotspots').get_json()['presence'])


def log_txt_body(c, q=''):
    """/log.txt without its header (which carries the current time)."""
    return c.get(f'/log.txt?{q}').get_data(as_text=True).split('━' * 60 + '\n\n', 1)[1]


# ── P1 (a): the time, to the hour ─────────────────────────────────────────────
def test_public_time_of_a_row_is_the_utc_hour(harness):
    srv, c, clock = boot(harness)
    ok(post(c, '/detection', presence()))
    ok(post(c, '/detection', presence(confidence=0.9)))               # a conf update
    ok(post(c, '/detection', detection(ts='2026-11-03T03:44:59.999+01:00', deviceId='s')))
    r = rows(c, 'limit=10')
    assert [x['ts'] for x in r] == ['2026-11-03T02:00:00Z', '2026-11-03T02:00:00Z']
    assert all('conf_updated' not in x for x in r)
    assert srv.detection_log[0]['conf_updated'] and srv.detection_log[0]['ts'] == iso(T.timestamp())
    txt = log_txt_body(c)
    assert '02:14' not in txt and ':37' not in txt and 'conf updated' not in txt
    assert txt.count('2026-11-03 02:00 UTC') == 2


def test_an_unreadable_stored_time_is_not_published(harness):
    os.makedirs(harness.data_dir, exist_ok=True)
    with open(harness.log_path, 'w') as f:
        f.write(json.dumps({'id': 1, 'ts': 'yesterday-ish', 'device': 'x', 'species': 'culex',
                            'freq': 455.0, 'conf': 0.8}) + '\n')
    srv, c, _ = boot(harness)
    assert c.get('/log').get_json()['detections'][0]['ts'] is None
    assert '#1  |  device: ' in log_txt_body(c) and 'n/a' in log_txt_body(c)


# ── P1 (b): released by the hour ──────────────────────────────────────────────
def test_presence_rows_are_released_only_after_their_hour(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    ok(post(c, '/detection', presence()))
    assert rows(c) == []                                        # same hour: not yet public
    assert c.get('/log.txt').get_data(as_text=True).count('#1 ') == 0
    hs = c.get('/hotspots').get_json()
    assert hs['presence'] == [] and hs['presence_total'] == 0   # nor counted on the map
    # Stored, and counted for the operator; the public counts wait too (a live
    # count polled every minute would date the row again).
    assert srv.stats['presence_detections'] == 1 and len(harness.log_lines()) == 1
    st = c.get('/federated/stats').get_json()
    assert st['presence_detections'] == 0 and st['total_detections'] == 0 and st['log_size'] == 0
    assert c.get('/health').get_json()['total_detections'] == 0
    assert post(c, '/heartbeat', {'deviceId': 'x' * 32}).get_json()['total_detections'] == 0
    assert c.get('/log').get_json()['total_ever'] == 0
    clock.t = dt.datetime(2026, 11, 3, 2, 59, 59, tzinfo=UTC).timestamp()
    assert rows(c) == []
    clock.t = dt.datetime(2026, 11, 3, 3, 0, 1, tzinfo=UTC).timestamp()
    assert len(rows(c)) == 1                                    # released with its hour
    assert mapped(c) == 1 and c.get('/hotspots').get_json()['presence_total'] == 1
    assert c.get('/federated/stats').get_json()['presence_detections'] == 1


def test_one_watermark_keeps_paging_monotonic_and_the_outputs_consistent(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    srv.HOTSPOT_THRESHOLD = 2
    seen, last = [], 0

    def poll():
        nonlocal last
        new = c.get(f'/log?from_id={last}&limit=5000').get_json()['detections']
        new.sort(key=lambda x: x['id'])
        if new:
            last = new[-1]['id']
        seen.extend(x['id'] for x in new)
        return [x['id'] for x in new]

    t0 = T.timestamp()
    for i in range(6):                                          # alternate presence and species rows
        clock.t = t0 + i * 900                                  # 02:14, 02:29, 02:44, 02:59, 03:14, 03:29
        p = presence(f'd{i}', clock.t) if i % 2 == 0 else detection(deviceId=f'd{i}', ts=iso(clock.t))
        ok(post(c, '/detection', p))
        poll()
    assert seen == [1, 2, 3, 4]                                 # 02:xx rows, released at 03:00
    assert srv.public_watermark[0] == 4
    hs = c.get('/hotspots').get_json()
    assert hs['presence_total'] == 2 and mapped(c) == 2  # rows 1 and 3
    assert [h['total'] for h in hs['hotspots']] == [2]          # species rows 2 and 4, at release
    clock.t = t0 + 2 * HOUR
    assert poll() == [5, 6] and seen == [1, 2, 3, 4, 5, 6]      # no row skipped, none twice
    assert c.get('/hotspots').get_json()['presence_total'] == 3


def test_the_flusher_releases_and_held_rows_survive_a_restart(harness):
    srv, c, clock = boot(harness, PUBLIC_TIME_STEP='3600')
    clock.t = _time.time()
    ok(post(c, '/detection', presence(t=clock.t)))
    ok(post(c, '/detection', detection(deviceId='s', ts=iso(clock.t))))
    srv._flush_once()
    assert srv.public_watermark[0] == 0
    st = json.load(open(harness.state_path))
    assert st['public_watermark'] == 0 and st['presence_cells'] == {}
    # Restarted before the hour ended: held again, public at the end of the boot hour.
    srv2 = harness.restart(srv, PUBLIC_TIME_STEP='3600')
    c2 = srv2.app.test_client()
    clock2 = Clock(_time.time())
    srv2.time = clock2
    assert len(srv2._held) == 2 and srv2._held_presence[0] == 1
    assert c2.get('/log').get_json()['detections'] == []
    clock2.t += HOUR
    srv2._flush_once()                                          # the flusher's pass releases them
    assert srv2.public_watermark[0] == 2 and len(srv2._held) == 0
    assert [x['id'] for x in c2.get('/log').get_json()['detections']] == [2, 1]
    assert mapped(c2) == 1
    # And the next boot does not hold them again.
    srv3 = harness.restart(srv2, PUBLIC_TIME_STEP='3600')
    assert len(srv3._held) == 0 and srv3.public_watermark[0] == 2
    assert sum(p['total'] for p in srv3.presence_cells.values()) == 1


def test_a_state_file_without_a_watermark_publishes_what_the_log_holds(harness):
    """A server before the watermark published every row at once: so do we."""
    srv, c, _ = boot(harness)
    ok(post(c, '/detection', presence()))
    srv._shutdown()
    st = json.load(open(harness.state_path))
    st.pop('public_watermark')
    json.dump(st, open(harness.state_path, 'w'))
    srv2 = harness.start(PUBLIC_TIME_STEP='3600')
    assert srv2.public_watermark[0] == 1 and len(rows(srv2.app.test_client())) == 1


# ── P1 (c): k installs and k networks per presence square ─────────────────────
def net(i):
    """Headers that put a request on network i (its own /24)."""
    return {'X-Forwarded-For': f'203.0.{i}.7'}


def test_a_presence_square_needs_k_installs_and_its_rows_their_point(harness):
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS=None)       # the default: 3
    assert srv.PRESENCE_MIN_INSTALLS == 3
    for dev, n in (('a', 1), ('a', 2), ('b', 3)):                    # one install twice: still 2
        clock.t += 120
        ok(post(c, '/detection', presence(dev, clock.t), **net(n)))
    hs = c.get('/hotspots').get_json()
    assert hs['presence'] == [] and hs['presence_total'] == 3 and hs['presence_min_installs'] == 3
    r = rows(c)
    assert len(r) == 3 and all(x['lat'] is None and x['lng'] is None for x in r)   # counted, not placed
    assert '#1  |  device: ' in log_txt_body(c) and 'n/a, n/a' in log_txt_body(c)
    clock.t += 120
    ok(post(c, '/detection', presence('c', clock.t), **net(4)))
    hs = c.get('/hotspots').get_json()
    # Public now — with the row that made it so, the only one shown at it and
    # counted on the map: the rows released below k never get their point.
    assert [(p['lat'], p['lng'], p['total']) for p in hs['presence']] == [(7.37, 2.61, 1)]
    assert [(x['lat'], x['lng']) for x in rows(c)] == [(7.37, 2.61)] + [(None, None)] * 3
    assert set(hs['presence'][0]) == {'key', 'lat', 'lng', 'total'}               # no installs listed
    clock.t += 120
    ok(post(c, '/detection', presence('a', clock.t), **net(1)))      # rows from now on: placed
    assert mapped(c) == 2 and sum(x['lat'] is not None for x in rows(c)) == 2
    # Species rows are not subject to it.
    ok(post(c, '/detection', detection(deviceId='s')))
    assert rows(c, 'level=species')[0]['lat'] is not None


def test_installs_on_one_network_open_no_square(harness):
    """Device ids are free; networks are not. k installs from one /24 (IPv6:
    one /48) are one network: the square stays hidden however many ids."""
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3')
    for i in range(6):
        clock.t += 120
        ok(post(c, '/detection', presence(f'v4-{i}', clock.t), **{'X-Forwarded-For': f'198.51.100.{i + 1}'}))
        ok(post(c, '/detection', presence(f'v6-{i}', clock.t, lat=40.0, lng=40.0),
                **{'X-Forwarded-For': f'2001:db8:7:{i:x}00::1'}))       # a new /64 each time
    assert c.get('/hotspots').get_json()['presence'] == []
    assert all(x['lat'] is None for x in rows(c, 'level=presence&limit=100'))
    assert {len(cell['nets']) for cell in srv.presence_cells.values()} == {1}
    assert {len(cell['devs']) for cell in srv.presence_cells.values()} == {3}
    # Two more networks: public, and only from then on are rows placed.
    ok(post(c, '/detection', presence('x', clock.t + 120), **net(1)))
    assert c.get('/hotspots').get_json()['presence'] == []
    ok(post(c, '/detection', presence('y', clock.t + 240), **net(2)))
    assert [(p['lat'], p['total']) for p in c.get('/hotspots').get_json()['presence']] == [(7.37, 1)]
    # A row from an address the network cannot be read from counts for no network.
    assert srv._net_tag('unknown') is None and srv._net_tag('2001:db8::/64') == srv._net_tag('2001:db8::1/64')
    # The network tags are private: never in a public answer, never an address in the state.
    srv._flush_once()
    state = open(harness.state_path).read()
    assert '198.51.100' not in state and '203.0.' not in state and '2001:db8' not in state
    tags = {t for cell in srv.presence_cells.values() for t in cell['nets']}
    public = (c.get('/log?limit=100').get_data(as_text=True) + c.get('/hotspots').get_data(as_text=True)
              + log_txt_body(c, 'limit=100') + c.get('/health').get_data(as_text=True))
    assert tags and not any(t in public for t in tags)
    assert all('net' not in x for x in rows(c, 'limit=100'))


def test_a_square_falls_below_k_when_its_installs_age_out_of_the_window(harness):
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3', PRESENCE_WINDOW_DAYS='30')
    for i, dev in enumerate('abc'):
        clock.t += 120
        ok(post(c, '/detection', presence(dev, clock.t), **net(i)))
    assert mapped(c) == 1
    clock.t += 29 * 86400
    assert mapped(c) == 1
    ok(post(c, '/detection', presence('a', clock.t), **net(0)))    # a and b … c is the oldest now
    ok(post(c, '/detection', presence('b', clock.t + 70), **net(1)))
    assert mapped(c) == 3                                          # released while public: placed
    clock.t += 2 * 86400                                           # c heard 31 days ago
    assert c.get('/hotspots').get_json()['presence'] == []
    assert all(x['lat'] is None for x in rows(c))
    ok(post(c, '/detection', presence('d', clock.t), **net(3)))   # a new install: 3 within 30 days
    assert mapped(c) == 4
    assert [x['lat'] for x in rows(c)] == [7.37] * 4 + [None] * 2  # the first two: never


def test_the_installs_of_a_square_survive_a_restart_and_a_change_of_k(harness):
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3')
    clock.t = _time.time()
    for i, dev in enumerate('abcd'):
        ok(post(c, '/detection', presence(dev, clock.t), **net(i)))
    srv._shutdown()
    st = json.load(open(harness.state_path))
    assert st['presence_cells_v'] == 3
    (cell,) = st['presence_cells'].values()
    assert len(cell['devs']) == 3 and len(cell['nets']) == 3      # the 3 most recent installs and networks only
    assert cell['total'] == 2                                      # c's and d's rows: shown
    assert not any(h in json.dumps(st) for h in {e['device'] for e in harness.log_lines()})
    srv2 = harness.start(PRESENCE_MIN_INSTALLS='3')
    assert mapped(srv2.app.test_client()) == 2
    srv3 = harness.restart(srv2, PRESENCE_MIN_INSTALLS='4')       # stricter now: hidden
    assert srv3.app.test_client().get('/hotspots').get_json()['presence'] == []
    assert all(x['lat'] is None for x in rows(srv3.app.test_client()))
    srv4 = harness.restart(srv3, PRESENCE_MIN_INSTALLS='2')       # laxer: b's row stays as released
    assert mapped(srv4.app.test_client()) == 2
    assert sum(x['lat'] is not None for x in rows(srv4.app.test_client())) == 2


def test_a_3_3_0_state_file_is_recounted_with_its_installs(harness):
    """Squares saved by 3.3.0 (no 'presence_cells_v') say nothing about their
    installs: they are recounted from the log, with the threshold — and each
    row keeps the point it was released with (the log's release records)."""
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3')
    now = _time.time()
    for i, dev in enumerate('ab'):
        ok(post(c, '/detection', presence(dev, now), **net(i)))
    ok(post(c, '/detection', presence('c', now, lat=40.0, lng=40.0), **net(2)))
    srv._shutdown()
    st = json.load(open(harness.state_path))
    st.pop('presence_cells_v')
    for v in st['presence_cells'].values():
        v.pop('devs'), v.pop('nets'), v.pop('pub')
    json.dump(st, open(harness.state_path, 'w'))
    srv2 = harness.start(PRESENCE_MIN_INSTALLS='2')
    c2 = srv2.app.test_client()
    assert sorted(len(v['devs']) for v in srv2.presence_cells.values()) == [1, 2]
    assert sorted(len(v['nets']) for v in srv2.presence_cells.values()) == [1, 2]
    # Public now (2 installs, 2 networks), but its rows were released below k.
    assert c2.get('/hotspots').get_json()['presence'] == []
    assert all(x['lat'] is None for x in rows(c2))
    ok(post(c2, '/detection', presence('a', now + 120), **net(0)))
    assert [(p['lat'], p['total']) for p in c2.get('/hotspots').get_json()['presence']] == [(7.37, 1)]


def test_a_new_pseudonym_secret_recounts_the_installs_of_each_square(harness):
    """Install and network tags are keyed: after a key change the old tags
    would count each install (each network) a second time towards the
    threshold, so the squares are recounted — and the network tags stored on
    the rows, made with the old key, count for no network."""
    srv, c, clock = boot(harness, PRESENCE_MIN_INSTALLS='3')
    now = _time.time()
    for i, dev in enumerate('ab'):
        ok(post(c, '/detection', presence(dev, now), **net(i)))
    old = srv._net_tag('203.0.0.7')
    srv._shutdown()
    srv2 = harness.start(PRESENCE_MIN_INSTALLS='3', PSEUDONYM_SECRET='another-test-secret')
    c2 = srv2.app.test_client()
    assert srv2._net_tag('203.0.0.7') != old and srv2._logged_net({'net': old}) is None
    ok(post(c2, '/detection', presence('a', now + 60), **net(0)))  # a, under its new tags
    assert c2.get('/hotspots').get_json()['presence'] == []       # still 2 installs, not 3
    ok(post(c2, '/detection', presence('c', now + 120), **net(2)))
    assert c2.get('/hotspots').get_json()['presence'] == []       # 3 installs, 2 networks, not 4
    ok(post(c2, '/detection', presence('b', now + 180), **net(1)))
    assert mapped(c2) == 1                                        # b's row: placed; c's: never
    srv2._shutdown()
    srv3 = harness.start(PRESENCE_MIN_INSTALLS='3', PSEUDONYM_SECRET='another-test-secret')
    (cell,) = srv3.presence_cells.values()                        # a state of this key: kept
    assert len(cell['nets']) == 3 and all(t.startswith(srv3._NET_KEY_ID) for t in cell['nets'])


# ── P2: pseudonyms and app version ────────────────────────────────────────────
def test_presence_rows_of_one_install_do_not_share_a_public_pseudonym(harness):
    srv, c, clock = boot(harness)
    for k in range(3):
        clock.t = T.timestamp() + 300 * k
        ok(post(c, '/detection', presence('a' * 32, clock.t)))
    r = rows(c)
    assert len(r) == 3 and len({x['device'] for x in r}) == 3
    # The /log?device= filter finds one row by its pseudonym.
    assert [x['id'] for x in rows(c, f'device={r[1]["device"]}')] == [r[1]['id']]
    # Species rows keep the per-UTC-day pseudonym.
    for k in range(2):
        clock.t += 300
        ok(post(c, '/detection', detection(deviceId='s', species=('culex', 'anopheles')[k], ts=iso(clock.t))))
    assert len({x['device'] for x in rows(c, 'level=species')}) == 1


def test_public_app_version_is_major_minor(harness):
    srv, c, clock = boot(harness)
    ok(post(c, '/detection', presence()))
    assert rows(c)[0]['appVersion'] == '3.3'
    assert srv.detection_log[-1]['appVersion'] == '3.3.141'        # the operator keeps the full version
    assert srv._public_version('10.04.1-rc') == '10.4' and srv._public_version('3') is None


# ── Merge on the time the phone heard it, not on arrival ─────────────────────
def test_an_offline_night_flushed_in_the_morning_is_not_merged(harness):
    srv, c, clock = boot(harness)
    night = dt.datetime(2026, 11, 2, 23, tzinfo=UTC).timestamp()
    clock.t = dt.datetime(2026, 11, 3, 7, tzinfo=UTC).timestamp()
    for i in range(10):                                    # sent 2 s apart, heard 30 min apart
        clock.t += 2
        b = ok(post(c, '/detection', presence(t=night + i * 1800, confidence=0.75 + i * 0.01)))
        assert 'updated' not in b
    assert len(rows(c, 'limit=50')) == 10
    # Heard within the window AND sent within it: still one row.
    clock.t += 2
    b = ok(post(c, '/detection', presence(t=night + 9 * 1800 + 20, confidence=0.99)))
    assert b['updated'] is True and len(rows(c, 'limit=50')) == 10


# ── P3: retention ─────────────────────────────────────────────────────────────
def _public_view(c):
    return (c.get('/log?limit=5000').get_json()['detections'], log_txt_body(c),
            c.get('/hotspots').get_json())


def test_retention_compacts_old_rows_and_changes_no_public_output(harness):
    now = _time.time()
    old, young = now - 40 * 86400, now - 86400
    srv = harness.start(RETENTION_DAYS='30', PUBLIC_GEO_OFFSET='0.02', PUBLIC_COORD_STEP='0.05')
    c = srv.app.test_client()
    srv.HOTSPOT_THRESHOLD = 1
    ok(post(c, '/detection', presence('p1', old, eventId='old-1', confidence=0.7)))
    ok(post(c, '/detection', presence('p1', old + 5, eventId='old-2', confidence=0.9)))     # conf update
    ok(post(c, '/detection', presence('p2', old, eventId='old-3', lat=None, lng=None)))
    ok(post(c, '/detection', detection(deviceId='s1', ts=iso(old), eventId='old-4', appVersion='3.2.7')))
    ok(post(c, '/detection', presence('p3', young, eventId='young-1')))
    ok(post(c, '/detection', detection(deviceId='s2', ts=iso(young), eventId='young-2')))
    before = _public_view(c)
    devices = {l['device'] for l in harness.log_lines() if 'device' in l}

    assert srv._compact_log() == 4                         # 3 old rows + the old conf line
    lines = harness.log_lines()
    by_id = {l['id']: l for l in lines if 'op' not in l}
    for i in (1, 2, 3):
        r = by_id[i]
        assert r['compacted'] is True and 'device' not in r and 'eid' not in r and 'conf_updated' not in r
        assert r['ts'].endswith(':00:00Z')
        assert r['lat'] is None or (abs(r['lat'] / 0.05 - round(r['lat'] / 0.05)) < 1e-6)
    assert by_id[1]['tempC'] == 24.0 and by_id[1]['tempSource'] == 'manual'    # science data, no hash
    assert by_id[3]['appVersion'] == '3.2' and by_id[3]['species'] == 'aedes_albopictus'
    assert [l for l in lines if l.get('op') == 'conf'] == [{'op': 'conf', 'id': 1, 'conf': 0.9}]
    assert by_id[4]['device'] and by_id[4]['eid'] == 'young-1' and 'compacted' not in by_id[4]
    assert not any(d in json.dumps(by_id[i]) for d in devices for i in (1, 2, 3))
    assert _public_view(c) == before                       # nothing public changed (RAM)
    assert all('device' not in e for e in list(srv.detection_log)[:3])
    assert srv._compact_log() == 0                         # idempotent

    # After a restart (the log is the source), and after a lost state file.
    srv2 = harness.restart(srv, RETENTION_DAYS='30', PUBLIC_GEO_OFFSET='0.02', PUBLIC_COORD_STEP='0.05')
    c2 = srv2.app.test_client()
    srv2.HOTSPOT_THRESHOLD = 1
    assert _public_view(c2) == before
    assert srv2.stats['total_detections'] == 5 and srv2.stats['presence_detections'] == 3
    assert post(c2, '/detection', presence('p3', young, eventId='young-1')).get_json()['duplicate'] is True
    assert ok(post(c2, '/detection', presence('p9', now)))['detection_id'] == 6
    assert [x['id'] for x in c2.get('/log?from_id=2').get_json()['detections']] == [6, 5, 4, 3]
    srv2._shutdown()
    os.remove(harness.state_path)
    srv3 = harness.start(RETENTION_DAYS='30', PUBLIC_GEO_OFFSET='0.02', PUBLIC_COORD_STEP='0.05')
    pres = srv3.app.test_client().get('/hotspots').get_json()
    assert pres['presence_total'] == 4
    # The same squares, recounted from the compacted rows' public points, plus p9's row.
    b = {p['key']: p['total'] for p in before[2]['presence']}
    a = {p['key']: p['total'] for p in pres['presence']}
    assert sum(b.values()) == 2 and sum(a.values()) == 3 and all(a.get(k, 0) >= n for k, n in b.items())


def test_retention_runs_at_boot_and_keeps_appends_made_during_a_pass(harness):
    now = _time.time()
    srv = harness.start()
    c = srv.app.test_client()
    for i in range(3):
        ok(post(c, '/detection', presence(f'd{i}', now - 50 * 86400, eventId=f'e{i}')))
    srv._shutdown()
    srv = harness.start(RETENTION_DAYS='30')                 # the boot pass
    assert all(l.get('compacted') for l in harness.log_lines())
    c = srv.app.test_client()
    ok(post(c, '/detection', presence('x', now - 45 * 86400, eventId='late')))   # a find queued 45 days
    real = srv._compact_lines

    def racing(src, dst, limit, cutoff, ids):
        n = real(src, dst, limit, cutoff, ids)
        if dst is not None and limit is not None:          # between the two halves of a pass
            ok(post(c, '/detection', presence('y', now, eventId='during')))
        return n
    srv._compact_lines = racing
    assert srv._compact_log() == 1
    srv._compact_lines = real
    ok(post(c, '/detection', presence('z', now, eventId='after')))     # appends go to the new file
    lines = [l for l in harness.log_lines() if 'op' not in l]
    assert [l['id'] for l in lines] == [1, 2, 3, 4, 5, 6]
    assert [l.get('eid') for l in lines] == [None, None, None, None, 'during', 'after']
    assert oct(os.stat(harness.log_path).st_mode & 0o777) == '0o600'
    assert not os.path.exists(harness.log_path + '.compact')


def test_retention_off_and_a_failed_pass_change_nothing(harness, monkeypatch):
    now = _time.time()
    srv = harness.start(RETENTION_DAYS='0')
    ok(post(srv.app.test_client(), '/detection', presence(t=now - 100 * 86400)))
    assert srv._compact_log() == 0 and 'device' in harness.log_lines()[0]
    srv2 = harness.restart(srv, RETENTION_DAYS='30')
    before = open(harness.log_path).read()
    assert 'device' not in before                        # the boot pass compacted it
    ok(post(srv2.app.test_client(), '/detection', presence('b', now - 40 * 86400)))
    before = open(harness.log_path).read()

    def boom(*a, **k):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(srv2.os, 'replace', boom)
    assert srv2._compact_log() == 0
    assert open(harness.log_path).read() == before and not os.path.exists(harness.log_path + '.compact')
    assert srv2.counters['write_errors'] >= 1
