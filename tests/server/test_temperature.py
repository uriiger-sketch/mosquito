"""Room temperature on /detection (docs/TEMPERATURE.md): optional `tempC` (°C,
stored to 0.5 °C, 0-50) and `tempSource` (manual | climate | default). Invalid
values are dropped like any optional field; valid ones are stored with the
detection and shown to the admin, but never published (/log, /log.txt)."""
import json

import pytest

from conftest import post, post_det

PW = 'correct horse battery staple'


def _ok(r):
    assert r.status_code == 200, r.get_data(as_text=True)
    body = r.get_json()
    assert body['received'] is True
    return body


@pytest.mark.parametrize('temp,source,stored', [
    (22.26, 'manual', 22.5), (27.0, 'climate', 27.0), (26, 'default', 26.0),
    (24.74, ' Climate ', 24.5), (24.75, 'MANUAL', 25.0),           # half-up to 0.5 °C, enum canonicalised
    (0, 'manual', 0.0), (50, 'manual', 50.0),                       # boundaries
])
def test_valid_temperature_is_stored(client, harness, temp, source, stored):
    body = _ok(post_det(client, tempC=temp, tempSource=source))
    assert 'dropped' not in body
    row = harness.log_lines()[-1]
    assert row['tempC'] == stored
    assert row['tempSource'] == source.strip().lower()


@pytest.mark.parametrize('field,value', [
    ('tempC', -0.1), ('tempC', 50.1), ('tempC', '22'), ('tempC', True), ('tempC', [22]),
    ('tempC', {'c': 22}), ('tempC', float('nan')), ('tempC', 1e309),
    ('tempSource', 'sensor'), ('tempSource', ''), ('tempSource', 3), ('tempSource', 'climate' * 3),
    ('tempSource', ['manual']),
])
def test_invalid_temperature_is_dropped_but_detection_kept(client, harness, field, value):
    other = {'tempC': 23.5, 'tempSource': 'manual'}
    other.pop(field)
    payload = {**other, field: value}
    if isinstance(value, float) and value != value:                 # NaN: as json.dumps writes it
        r = post(client, '/detection', None, raw=json.dumps({**_base(), **payload}))
    else:
        r = post_det(client, **payload)
    body = _ok(r)
    assert body['dropped'] == [field]
    row = harness.log_lines()[-1]
    assert field not in row
    assert next(iter(other)) in row                                  # the valid sibling survives


def _base():
    from conftest import detection
    return detection()


def test_absent_or_null_temperature_adds_nothing(client, harness):
    _ok(post_det(client))
    _ok(post_det(client, tempC=None, tempSource=None, species='culex', frequency=455.0))
    for row in harness.log_lines():
        assert 'tempC' not in row and 'tempSource' not in row


def test_temperature_is_never_public(client, harness):
    _ok(post_det(client, tempC=21.5, tempSource='manual'))
    _ok(post_det(client, tempC=28.0, tempSource='climate', species='culex', frequency=455.0))
    assert all('tempC' in r and 'tempSource' in r for r in harness.log_lines())   # stored …
    rows = client.get('/log?limit=50').get_json()['detections']
    assert len(rows) == 2
    for row in rows:                                                 # … but not published
        assert 'tempC' not in row and 'tempSource' not in row
    txt = client.get('/log.txt').get_data(as_text=True)
    assert '21.5' not in txt and 'manual' not in txt and 'climate' not in txt
    hot = client.get('/hotspots').get_data(as_text=True)
    assert 'temp' not in hot.lower()


def test_admin_sees_the_stored_temperature(harness):
    srv = harness.start(ADMIN_PASSWORD=PW)
    c = srv.app.test_client()
    _ok(post_det(c, tempC=19.0, tempSource='manual'))
    r = post(c, '/admin/login', {'password': PW, 'deviceId': 'admin-device'})
    assert r.status_code == 200
    auth = {'Authorization': 'Bearer ' + r.get_json()['token']}
    d = c.get('/admin/detections', headers=auth).get_json()['detections'][0]
    assert d['tempC'] == 19.0 and d['tempSource'] == 'manual'


def test_temperature_survives_a_restart(harness):
    srv = harness.start()
    _ok(post_det(srv.app.test_client(), tempC=30.5, tempSource='climate'))
    srv2 = harness.restart(srv)
    rows = [e for e in srv2.detection_log if e.get('tempC') == 30.5]
    assert rows and rows[0]['tempSource'] == 'climate'
