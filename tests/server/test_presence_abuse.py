"""The presence map under abuse, and across versions (3.3.x server review).

  S1 /hotspots publishes at most PRESENCE_PUBLIC_MAX squares (those public
     longest, in key order); one address can open only so
     many NEW squares ('ip:pcell'): further rows are stored, acknowledged and
     counted, but not mapped.
  S2 a presence row is never refused as an 'unknown species' (the 3.3 client
     keeps such rows queued: a pre-3.3 server says that); /federated/stats
     lists the levels this server accepts.
  S3 a state file that predates presence squares (or their installs) has them
     recounted from the log, with the k threshold."""
import datetime as dt
import json
import os
import time as _time
import uuid

import pytest

from conftest import detection, post
from test_presence import _ok, _post, presence


def _pres(dev, lat, lng, **over):
    d = {'eventId': str(uuid.uuid4()), 'deviceId': dev, 'confidence': 0.8, 'frequency': 455.0,
         'lat': lat, 'lng': lng, 'level': 'presence'}
    d.update(over)
    return d


class _Clock:
    """Stands in for the module's `time`: time() steps one second per call
    to tick(), the rest is real."""
    def __init__(self, t):
        self.t = t

    def time(self):
        return self.t

    def tick(self):
        self.t += 1

    def __getattr__(self, k):
        return getattr(_time, k)


def _clocked(srv):
    srv.time = clock = _Clock(_time.time())
    return clock


def _keys_sorted(presence):
    return [p['key'] for p in presence] == sorted(p['key'] for p in presence)


# ── S1: bounded answer, bounded squares per address ──────────────────────────
def test_hotspots_keeps_the_squares_public_longest(harness):
    srv = harness.start(PRESENCE_PUBLIC_MAX='100')
    c = srv.app.test_client()
    clock = _clocked(srv)
    for i in range(3):                                   # a real square: three phones
        _ok(post(c, '/detection', _pres(f'real{i}', 32.08, 34.79)))
        clock.tick()
    for i in range(150):                                 # spam: one row per square
        _ok(post(c, '/detection', _pres(f'spam{i}', -50 + i * 0.1, 10.0)))
        clock.tick()
    hs = c.get('/hotspots').get_json()
    assert hs['presence_total'] == 153
    assert len(hs['presence']) == 100                    # bounded answer
    assert _keys_sorted(hs['presence'])                  # the order says nothing about recency
    real = [p for p in hs['presence'] if p['lat'] == 32.08]
    assert len(real) == 1 and real[0]['total'] == 3      # public first: kept
    # The squares that became public first are kept; later ones wait.
    assert {p['lat'] for p in hs['presence'] if p['lat'] != 32.08} == {round(-50 + i * 0.1, 2) for i in range(99)}


@pytest.mark.parametrize('spam_nets', [2, 8])
def test_a_flood_cannot_push_the_real_squares_off_the_map(harness, spam_nets):
    """A flood that comes later — busier squares, from as many networks as it
    likes (red-team A6v3: 8 networks beat squares heard from 3 when squares
    were ranked by networks) — adds squares after the real ones but never
    pushes them off the map."""
    srv = harness.start(PRESENCE_PUBLIC_MAX='100', PRESENCE_MIN_INSTALLS='2')
    c = srv.app.test_client()
    clock = _clocked(srv)
    for s in range(5):                                   # real squares: 3 phones on 3 networks
        for i in range(3):
            _ok(post(c, '/detection', _pres(f'real{s}-{i}', 10.0 + s, 10.0),
                     **{'X-Forwarded-For': f'203.0.{s * 3 + i}.1'}))
            clock.tick()
    for s in range(150):                                 # spam: 6 rows per square
        for i in range(6):
            _ok(post(c, '/detection', _pres(f'spam{s}-{i}', -50 + s * 0.1, 20.0),
                     **{'X-Forwarded-For': f'198.51.{i % spam_nets}.1'}))
            clock.tick()
    hs = c.get('/hotspots').get_json()
    assert len(hs['presence']) == 100 and _keys_sorted(hs['presence'])
    real = sorted((p['lat'], p['total']) for p in hs['presence'] if p['lng'] == 10.0)
    assert real == [(10.0 + s, 2) for s in range(5)]
    assert sum(p['lng'] == 20.0 for p in hs['presence']) == 95


def test_one_address_cannot_open_unbounded_presence_squares(harness):
    srv = harness.start(RATE_LIMIT_SCALE='1')
    c = srv.app.test_client()
    xff = {'X-Forwarded-For': '198.51.100.7'}
    cap = srv.RATE_LIMITS['ip:pcell'][0]
    for i in range(cap + 10):
        r = post(c, '/detection', _pres(f'spam{i}', -50 + i * 0.1, 10.0), **xff)
        assert r.status_code == 200 and r.get_json()['received'] is True   # never a lost row
    assert len(srv.presence_cells) == cap
    assert srv.stats['presence_detections'] == cap + 10                   # every row still counted
    assert srv.counters['presence_unmapped'] == 10
    hs = c.get('/hotspots').get_json()
    assert hs['presence_total'] == cap + 10 and sum(p['total'] for p in hs['presence']) == cap
    assert sum(1 for line in harness.log_lines() if line.get('unmapped')) == 10
    # A row on a square that already exists still counts on the map.
    _ok(post(c, '/detection', _pres('again', -50.0, 10.0), **xff))
    assert srv.presence_cells['-50.00,10.00']['total'] == 2
    # Another address opens its own squares; species rows are not affected.
    _ok(post(c, '/detection', _pres('other', 60.0, 60.0), **{'X-Forwarded-For': '203.0.113.5'}))
    assert '60.00,60.00' in srv.presence_cells
    _ok(post(c, '/detection', detection(deviceId='sp', lat=-10.0, lng=-10.0), **xff))
    # The decision is stored with the row: a restart that recounts the squares
    # from the log maps the same rows.
    srv._shutdown()
    os.remove(harness.state_path)
    srv2 = harness.start(RATE_LIMIT_SCALE='1')
    assert len(srv2.presence_cells) == cap + 1
    assert srv2.presence_cells['-50.00,10.00']['total'] == 2


def test_an_ipv6_subscriber_prefix_shares_one_square_budget(harness):
    """Other buckets key IPv6 by /64; a /56 holds 256 of those, so the square
    budget keys by /48."""
    srv = harness.start(RATE_LIMIT_SCALE='1')
    c = srv.app.test_client()
    cap = srv.RATE_LIMITS['ip:pcell'][0]
    for i in range(cap + 20):
        ip = f'2001:db8:42:{i % 256:x}00::{i + 1:x}'                      # a new /64 every row
        _ok(post(c, '/detection', _pres(f'v6-{i}', -40 + i * 0.1, 20.0), **{'X-Forwarded-For': ip}))
    assert len(srv.presence_cells) == cap
    _ok(post(c, '/detection', _pres('v6-other', 50.0, 50.0), **{'X-Forwarded-For': '2001:db8:43::1'}))
    assert len(srv.presence_cells) == cap + 1


def test_a_flood_of_one_install_squares_does_not_evict_public_squares(harness):
    srv = harness.start(PRESENCE_MIN_INSTALLS='3', DETECTION_CELLS_MAX='100')
    c = srv.app.test_client()
    for i in range(3):                     # three phones on three networks
        _ok(post(c, '/detection', _pres(f'real{i}', 32.08, 34.79), **{'X-Forwarded-For': f'203.0.{i}.9'}))
    for i in range(400):
        _ok(post(c, '/detection', _pres(f'spam{i}', -50 + i * 0.1, 10.0)))
    assert len(srv.presence_cells) == 100
    hs = c.get('/hotspots').get_json()
    # The square went public with the third phone's row: only that row is
    # shown at it, so only that row counts on the map.
    assert [(p['lat'], p['total']) for p in hs['presence']] == [(32.08, 1)]


# ── S2: a presence row is never an 'unknown species' ─────────────────────────
@pytest.mark.parametrize('over,accepted', [
    ({}, True), ({'species': None}, True), ({'f0': None}, True), ({'range': None, 'snr': None}, True),
    ({'level': 'presence', 'tempC': None}, True), ({'lat': None, 'lng': None}, True),
    ({'species': 'culex'}, False), ({'species': 'not-a-species'}, False), ({'species': 42}, False),
    ({'genus': 'Aedes'}, False), ({'species': 'unknown'}, False), ({'disease': 'x'}, False),
])
def test_a_presence_row_is_never_refused_as_an_unknown_species(client, over, accepted):
    """The 3.3 client keeps a presence row whose refusal starts with 'unknown
    species' (what a pre-3.3 server answers); this server must never say it,
    or such a row would stay queued for ever. A row the client never sends
    (with a taxon) is refused for what it is."""
    r = _post(client, **over)
    reason = (r.get_json() or {}).get('reason', '')
    assert not reason.startswith('unknown species')
    if accepted:
        assert r.status_code == 200 and r.get_json()['presence_detections'] == 1, reason
    else:
        assert r.status_code == 400 and reason.startswith('presence row carries taxon')


def test_stats_and_heartbeat_list_the_accepted_levels(client):
    assert client.get('/federated/stats').get_json()['levels'] == ['species', 'presence']
    hb = post(client, '/heartbeat', {'deviceId': 'x' * 32}).get_json()
    assert hb['levels'] == ['species', 'presence']


# ── S3: squares recounted when the state file predates them ──────────────────
@pytest.mark.parametrize('k', ['1', '3'])
def test_presence_cells_rebuilt_when_the_state_file_predates_them(harness, k):
    srv = harness.start(PRESENCE_MIN_INSTALLS=k)
    c = srv.app.test_client()
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
    for i, dev in enumerate(('p1', 'p2', 'p3')):        # heard within the window, on three networks
        _ok(post(c, '/detection', presence(deviceId=dev, ts=ts), **{'X-Forwarded-For': f'198.51.{i}.1'}))
    _ok(_post(c, deviceId='p4', lat=40.0, lng=40.0, ts=ts))
    srv._shutdown()
    with open(harness.state_path) as f:                 # what a pre-3.3 server saves
        st = json.load(f)
    for key in ('presence_cells', 'presence_cells_v', 'public_watermark'):
        st.pop(key)
    st['stats'].pop('presence_detections')
    with open(harness.state_path, 'w') as f:
        json.dump(st, f)
    srv2 = harness.start(PRESENCE_MIN_INSTALLS=k)
    hs = srv2.app.test_client().get('/hotspots').get_json()
    assert hs['presence_total'] == 4
    # Each row is shown (and counted on the map) as it was when it was
    # released — the log's release records say — not as the square is now:
    # with k = 3 only the row that made the square public.
    assert sorted(p['total'] for p in hs['presence']) == ([1, 3] if k == '1' else [1])
    # Saved on the next flush: the boot after that does not recount.
    srv2._flush_once()
    st = json.load(open(harness.state_path))
    assert st['presence_cells_v'] == 3
    assert sum(v['total'] for v in st['presence_cells'].values()) == (4 if k == '1' else 1)
