"""Presence rows on /detection (app 3.3, docs/CATALOGUE.md §6).

`level: 'presence'` is "a mosquito was heard here": no species and no other
taxon field (any of them is a 400). It is stored with its level, merged per
device (not per species) within RECENT_WINDOW, counted in its own bucket
('presence_detections', /hotspots 'presence', mapped on the row's PUBLIC grid
point), and never enters a per-species aggregate. Rows without `level` — every
client before 3.3 — are species rows, exactly as before."""
import json
import uuid

import pytest

from conftest import detection, post, post_det

PW = 'correct horse battery staple'
TAXON = ('species', 'speciesName', 'name', 'disease', 'risk', 'asymptomatic', 'genus', 'posterior')


def presence(**over):
    """A presence row as index.html (FederatedLearningClient.reportDetection) sends it."""
    d = {
        'eventId':    str(uuid.uuid4()),
        'deviceId':   'b' * 32,
        'confidence': 0.81,
        'frequency':  455.3,
        'ts':         '2026-10-22T10:00:00.000Z',
        'lat':        32.0812,
        'lng':        34.7913,
        'f0':         455.3,
        'range':      'far',
        'snr':        14.2,
        'appVersion': '3.3.0',
        'level':      'presence',
        'tempC':      26.5,
        'tempSource': 'climate',
    }
    d.update(over)
    return {k: v for k, v in d.items() if v is not None}


def _ok(r):
    assert r.status_code == 200, r.get_data(as_text=True)
    body = r.get_json()
    assert body['received'] is True
    return body


def _post(client, **over):
    return post(client, '/detection', presence(**over))


# ── accepted, stored, counted ────────────────────────────────────────────────
def test_presence_row_is_accepted_and_stored_without_any_taxon(client, harness, srv):
    body = _ok(_post(client))
    assert 'dropped' not in body
    assert body['total_detections'] == 1 and body['presence_detections'] == 1
    row = harness.log_lines()[-1]
    assert row['level'] == 'presence'
    assert not set(TAXON) & set(row)
    assert set(row) == {'id', 'ts', 'device', 'lat', 'lng', 'level', 'freq', 'conf', 'eid', 'net',
                        'f0', 'range', 'snr', 'appVersion', 'tempC', 'tempSource',
                        'country', 'countrySource'}   # the server's own, from the point
    assert (row['conf'], row['freq'], row['f0'], row['range'], row['snr']) == (0.81, 455.3, 455.3, 'far', 14.2)
    assert srv.detection_log[-1] is not None and srv.detection_log[-1]['level'] == 'presence'


def test_presence_row_without_location_is_accepted_but_not_mapped(client, srv):
    _ok(_post(client, lat=None, lng=None))
    hs = client.get('/hotspots').get_json()
    assert hs['presence'] == [] and hs['presence_total'] == 1


@pytest.mark.parametrize('field,value', [
    ('species', 'culex'), ('species', 'not_a_species'), ('speciesName', 'Culex pipiens'),
    ('name', 'Culex'), ('disease', 'West Nile'), ('risk', 'HIGH'), ('asymptomatic', False),
    ('asymptomatic', True), ('genus', 'Culex'), ('posterior', [{'id': 'culex', 'p': 0.5}]),
    ('species', ''), ('genus', ''), ('posterior', []),
])
def test_presence_row_carrying_a_taxon_field_is_refused(client, harness, field, value):
    r = _post(client, **{field: value})
    assert r.status_code == 400
    assert field in r.get_json()['reason']
    assert harness.log_lines() == []


def test_presence_row_with_null_taxon_fields_carries_none(client, harness):
    # JSON null is "not sent", as for every optional field.
    _ok(post(client, '/detection', {**presence(), **{k: None for k in TAXON}}))
    assert not set(TAXON) & set(harness.log_lines()[-1])


@pytest.mark.parametrize('level', ['genus', 'Presence', 'PRESENCE', '', 'unknown', 3, True, ['presence'],
                                   {'presence': 1}])
def test_unknown_level_is_refused(client, harness, level):
    r = _post(client, level=level)
    assert r.status_code == 400 and 'level' in r.get_json()['reason']
    r = post_det(client, level=level)                  # a species row with a bad level too
    assert r.status_code == 400
    assert harness.log_lines() == []


@pytest.mark.parametrize('over,why', [
    ({'confidence': 0.49}, 'below floor'), ({'confidence': 1.2}, 'out of range'),
    ({'frequency': 40.0}, 'frequency'), ({'frequency': 2500.0}, 'frequency'),
    ({'confidence': 'x'}, 'numeric'), ({'lat': 95.0}, 'latitude'), ({'eventId': ['x']}, 'eventId'),
])
def test_presence_row_keeps_the_core_validation(client, harness, over, why):
    r = _post(client, **over)
    assert r.status_code == 400 and why in r.get_json()['reason']
    assert harness.log_lines() == []


def test_presence_optional_fields_are_dropped_like_any_other(client, harness):
    body = _ok(_post(client, f0=5000.0, snr='12', range='close'))
    assert sorted(body['dropped']) == ['f0', 'range', 'snr']
    row = harness.log_lines()[-1]
    assert row['level'] == 'presence' and not {'f0', 'snr', 'range'} & set(row)


# ── species rows: legacy unchanged, explicit level stored ────────────────────
def test_legacy_row_without_level_is_a_species_row_unchanged(client, harness):
    body = _ok(post_det(client))
    assert body['presence_detections'] == 0
    row = harness.log_lines()[-1]
    assert 'level' not in row
    assert row['species'] == 'aedes_albopictus' and row['risk'] == 'HIGH' and row['name'] == 'Aedes albopictus'
    pub = client.get('/log').get_json()['detections'][0]
    assert 'level' not in pub and pub['species'] == 'aedes_albopictus'


def test_species_row_with_level_species_is_stored_with_it(client, harness):
    _ok(post_det(client, level='species', genus='Aedes'))
    row = harness.log_lines()[-1]
    assert row['level'] == 'species' and row['species'] == 'aedes_albopictus' and row['genus'] == 'Aedes'
    assert client.get('/log').get_json()['detections'][0]['level'] == 'species'


def test_species_row_still_needs_a_known_species(client):
    for over in ({'species': None}, {'species': 'presence'}, {'level': 'species', 'species': None}):
        d = detection(**over)
        if d.get('species') is None:
            d.pop('species')
        r = post(client, '/detection', d)
        assert r.status_code == 400 and 'unknown species' in r.get_json()['reason']


# ── merge key and idempotency ────────────────────────────────────────────────
def test_presence_rows_merge_per_device_within_the_window(client, harness, srv):
    b1 = _ok(_post(client, confidence=0.75, f0=455.0, frequency=455.0))
    # The same phone, another wingbeat, within RECENT_WINDOW: one presence row
    # per phone per window (index.html SERVER_CD) — a confidence update.
    b2 = _ok(_post(client, confidence=0.9, f0=640.0, frequency=640.0))
    assert b2.get('updated') is True and b2['detection_id'] == b1['detection_id']
    assert b2['total_detections'] == 1 and b2['presence_detections'] == 1
    assert srv.detection_log[-1]['conf'] == 0.9
    # A species row from the same phone is a different key: not merged.
    b3 = _ok(post_det(client, deviceId='b' * 32, species='culex', frequency=455.0))
    assert 'updated' not in b3 and b3['total_detections'] == 2 and b3['presence_detections'] == 1
    # Another phone: its own row.
    b4 = _ok(_post(client, deviceId='c' * 32))
    assert 'updated' not in b4 and b4['presence_detections'] == 2
    # After the window: a new row.
    for rec in srv.recent_log.values():
        rec['ts'] -= srv.RECENT_WINDOW + 1
    b5 = _ok(_post(client))
    assert 'updated' not in b5 and b5['presence_detections'] == 3
    lines = [l for l in harness.log_lines() if l.get('op') is None]
    assert [l.get('level') for l in lines] == ['presence', None, 'presence', 'presence']


def test_presence_retry_is_a_duplicate(client):
    p = presence(eventId='evt-presence-1')
    b1 = _ok(post(client, '/detection', p))
    b2 = _ok(post(client, '/detection', p))
    assert b2['duplicate'] is True and b2['detection_id'] == b1['detection_id']
    assert b2['total_detections'] == 1 and b2['presence_detections'] == 1


# ── public outputs ───────────────────────────────────────────────────────────
def test_log_serves_presence_rows_with_level_and_no_taxon(client):
    _ok(_post(client))
    _ok(post_det(client))
    rows = client.get('/log').get_json()['detections']
    pres = [r for r in rows if r.get('level') == 'presence']
    assert len(pres) == 1
    assert not set(TAXON) & set(pres[0])
    assert 'tempC' not in pres[0] and 'tempSource' not in pres[0] and 'eid' not in pres[0]
    assert set(pres[0]) == {'id', 'ts', 'level', 'freq', 'conf', 'f0', 'range', 'snr', 'appVersion',
                            'device', 'lat', 'lng'}
    # Filters: by level, and a species filter never matches a presence row.
    only = client.get('/log?level=presence').get_json()['detections']
    assert [r['level'] for r in only] == ['presence']
    sp = client.get('/log?level=species').get_json()['detections']
    assert len(sp) == 1 and sp[0]['species'] == 'aedes_albopictus'
    assert all(r.get('species') == 'aedes_albopictus'
               for r in client.get('/log?species=aedes_albopictus').get_json()['detections'])


def test_log_txt_labels_presence_rows(client):
    _ok(_post(client))
    _ok(post_det(client))
    txt = client.get('/log.txt').get_data(as_text=True)
    assert 'mosquito heard (no species)  |  risk: n/a  |  455.3 Hz  |  conf: 0.81' in txt
    assert 'A. albopictus  |  risk: HIGH' in txt
    assert 'None' not in txt and '?' not in txt.split('━')[-1]
    only = client.get('/log.txt?level=presence').get_data(as_text=True)
    assert 'mosquito heard' in only and 'albopictus' not in only


def test_hotspots_have_a_presence_bucket_and_species_cells_ignore_it(client, srv):
    srv.HOTSPOT_THRESHOLD = 2
    for i in range(3):
        _ok(_post(client, deviceId=f'p{i}'))
    hs = client.get('/hotspots').get_json()
    assert hs['hotspots'] == [] and hs['approaching'] == []        # no species cell from presence rows
    assert srv.detection_cells == {}
    assert hs['presence_total'] == 3
    assert sum(c['total'] for c in hs['presence']) == 3
    for c in hs['presence']:
        assert set(c) == {'key', 'lat', 'lng', 'total'}
    assert hs['presence_step'] == pytest.approx(0.01)               # PUBLIC_COORD_STEP=0 in tests: 2 decimals
    # Species rows still make species cells, and never the presence bucket.
    for i in range(2):
        _ok(post_det(client, deviceId=f's{i}'))
    hs = client.get('/hotspots').get_json()
    assert [c['species'] for c in hs['hotspots']] == ['aedes_albopictus']
    assert hs['presence_total'] == 3 and sum(c['total'] for c in hs['presence']) == 3


def test_presence_cell_is_the_rows_public_point(harness):
    """The map shows a presence row exactly where /log shows it: device offset,
    then the public grid. It adds no precision."""
    srv = harness.start(PUBLIC_GEO_OFFSET='0.02', PUBLIC_COORD_STEP='0.05')
    c = srv.app.test_client()
    for i, dev in enumerate(['d1', 'd1', 'd2', 'd3']):
        _ok(_post(c, deviceId=dev, lat=32.081 + i * 0.0005, lng=34.791))
        for rec in srv.recent_log.values():
            rec['ts'] -= srv.RECENT_WINDOW + 1
    rows = c.get('/log?level=presence').get_json()['detections']
    assert len(rows) == 4
    want = {}
    for r in rows:
        k = (r['lat'], r['lng'])
        want[k] = want.get(k, 0) + 1
    hs = c.get('/hotspots').get_json()
    got = {(p['lat'], p['lng']): p['total'] for p in hs['presence']}
    assert got == want
    assert hs['presence_step'] == 0.05
    for lat, lng in got:                        # on the 0.05° grid
        assert abs(lat / 0.05 - round(lat / 0.05)) < 1e-6 and abs(lng / 0.05 - round(lng / 0.05)) < 1e-6


# ── persistence ──────────────────────────────────────────────────────────────
def test_presence_counts_and_cells_survive_a_restart(harness):
    srv = harness.start()
    c = srv.app.test_client()
    _ok(_post(c, deviceId='p1'))
    _ok(_post(c, deviceId='p2', lat=10.0, lng=20.0))
    _ok(post_det(c))
    srv2 = harness.restart(srv)
    hs = srv2.app.test_client().get('/hotspots').get_json()
    assert hs['presence_total'] == 2 and sum(p['total'] for p in hs['presence']) == 2
    assert srv2.stats['presence_detections'] == 2 and srv2.stats['total_detections'] == 3
    assert [e.get('level') for e in srv2.detection_log] == ['presence', 'presence', None]


def test_presence_count_self_heals_from_the_log_after_a_hard_kill(harness):
    srv = harness.start()
    c = srv.app.test_client()
    _ok(_post(c, deviceId='p1'))
    srv._flush_once()                       # state says 1 presence row
    _ok(_post(c, deviceId='p2'))
    _ok(_post(c, deviceId='p3'))            # … the log has 3
    srv2 = harness.restart(srv, graceful=False)
    s = srv2.app.test_client().get('/federated/stats').get_json()
    assert s['presence_detections'] == 3 and s['total_detections'] == 3


def test_presence_cells_are_rebuilt_when_the_state_file_is_lost(harness):
    srv = harness.start()
    c = srv.app.test_client()
    for dev in ('p1', 'p2'):
        _ok(_post(c, deviceId=dev))
    _ok(post_det(c))
    srv._shutdown()
    import os
    os.remove(harness.state_path)
    srv2 = harness.start()
    hs = srv2.app.test_client().get('/hotspots').get_json()
    assert sum(p['total'] for p in hs['presence']) == 2 and hs['presence_total'] == 2
    assert all(cell['species'] == 'aedes_albopictus' for cell in srv2.detection_cells.values())


def test_bad_presence_cells_in_the_state_file_are_ignored(harness):
    srv = harness.start()
    _ok(_post(srv.app.test_client()))
    srv._shutdown()
    with open(harness.state_path) as f:
        st = json.load(f)
    good = next(iter(st['presence_cells'].items()))
    st['presence_cells'] = {
        good[0]: good[1],
        'x' * 41: {'lat': 1, 'lng': 1, 'total': 1},          # key too long
        'a': {'lat': 'n', 'lng': 1, 'total': 1},             # not numeric
        'b': {'lat': 91, 'lng': 1, 'total': 1},              # off the globe
        'c': {'lat': 1, 'lng': 1, 'total': 0},               # empty
        'd': {'lat': 1, 'lng': 1, 'total': '3'},             # not an int
        'e': [1, 2],
    }
    with open(harness.state_path, 'w') as f:
        json.dump(st, f)
    srv2 = harness.start()
    assert list(srv2.presence_cells) == [good[0]]
    srv3 = harness.restart(srv2)
    st['presence_cells'] = 'garbage'
    srv3._shutdown()
    with open(harness.state_path, 'w') as f:
        json.dump(st, f)
    assert harness.start().presence_cells == {}


def test_a_presence_row_in_the_log_never_comes_back_with_a_taxon(harness):
    """Defence in depth on load: a hand-edited or corrupted log line with
    level 'presence' is served without any taxon field."""
    import os
    os.makedirs(harness.data_dir, exist_ok=True)
    with open(harness.log_path, 'w') as f:
        f.write(json.dumps({'id': 1, 'ts': '2026-10-22T10:00:00Z', 'device': 'x', 'lat': 1.0, 'lng': 2.0,
                            'level': 'presence', 'species': 'culex', 'name': 'Culex', 'risk': 'HIGH',
                            'genus': 'Culex', 'freq': 455.0, 'conf': 0.8}) + '\n')
        f.write(json.dumps({'id': 2, 'ts': '2026-10-22T10:00:00Z', 'device': 'x', 'species': 'culex',
                            'level': 'bogus', 'freq': 455.0, 'conf': 0.8}) + '\n')
    srv = harness.start()
    e1, e2 = list(srv.detection_log)
    assert e1['level'] == 'presence' and not set(TAXON) & set(e1)
    assert 'level' not in e2 and e2['species'] == 'culex'
    assert srv.stats['presence_detections'] == 1
    assert sum(p['total'] for p in srv.presence_cells.values()) == 1   # no state file: rebuilt


# ── admin ────────────────────────────────────────────────────────────────────
def test_admin_sees_presence_rows_and_count(harness):
    srv = harness.start(ADMIN_PASSWORD=PW)
    c = srv.app.test_client()
    _ok(_post(c))
    r = post(c, '/admin/login', {'password': PW, 'deviceId': 'admin-device'})
    auth = {'Authorization': 'Bearer ' + r.get_json()['token']}
    d = c.get('/admin/detections', headers=auth).get_json()['detections'][0]
    assert d['level'] == 'presence' and d['tempC'] == 26.5 and not set(TAXON) & set(d)
    h = c.get('/admin/server', headers=auth).get_json()['health']
    assert h['presence_detections'] == 1 and h['total_detections'] == 1


def test_health_and_heartbeat_report_the_presence_count(client):
    _ok(_post(client))
    assert client.get('/health').get_json()['presence_detections'] == 1
    assert client.get('/heartbeat?deviceId=z').get_json()['presence_detections'] == 1


def test_detection_log_line_names_presence(client, srv, capsys):
    _ok(_post(client))
    out = capsys.readouterr().out
    assert '] presence conf=0.810 freq=455.3Hz located=True' in out
