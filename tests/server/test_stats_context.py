"""Statistics context on detections (app 3.8+): the country (the server's own
from the shared point, else the phone's time-zone country), the coarse device
class, sensitivity, sample rate and UTC offset. All private: stored and shown
to the operator (/admin/detections, /admin/stats, /admin/export.csv), never
in /log, /log.txt or /hotspots; invalid values are dropped, never a 400; the
coarse ones survive retention, the browser and installed flag do not."""
import csv
import io
import json
import time as _time
import uuid
from datetime import datetime, timezone

import pytest

from conftest import detection, post

PW = 'correct horse battery staple'
CONTEXT = {'country': 'KE', 'os': 'android', 'formFactor': 'phone', 'browser': 'chrome',
           'installed': True, 'sens': 1, 'sampleRate': 48000, 'utcOffset': 180}
PRIVATE = set(CONTEXT) | {'countrySource'}


def presence(device='p1', **over):
    d = {'eventId': f'e-{device}-{uuid.uuid4().hex[:8]}', 'deviceId': device,
         'confidence': 0.81, 'frequency': 455.3, 'ts': '2026-10-22T10:00:00.000Z',
         'lat': 32.0812, 'lng': 34.7913, 'f0': 455.3, 'appVersion': '3.8.1', 'level': 'presence'}
    d.update(over)
    return {k: v for k, v in d.items() if v is not None or k in ('lat', 'lng')}


def ok(r):
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def stored(harness):
    return [l for l in harness.log_lines() if 'op' not in l][-1]


@pytest.fixture
def admin_srv(harness):
    return harness.start(ADMIN_PASSWORD=PW)


def bearer(c):
    r = post(c, '/admin/login', {'password': PW, 'deviceId': 'admin'})
    return {'Authorization': 'Bearer ' + r.get_json()['token']}


# ── Country lookup ────────────────────────────────────────────────────────────
@pytest.mark.parametrize('lat,lng,code', [
    (32.08, 34.79, 'IL'), (48.85, 2.35, 'FR'), (51.5, -0.12, 'GB'), (-1.29, 36.82, 'KE'),
    (40.7, -74.0, 'US'), (35.68, 139.7, 'JP'), (-29.3, 27.5, 'LS'), (43.93, 12.45, 'SM'),
    (-23.55, -46.63, 'BR'), (28.61, 77.21, 'IN'), (6.52, 3.38, 'NG'), (64.1, -21.9, 'IS'),
    (1.29, 103.85, 'SG'), (-33.87, 151.21, 'AU'), (55.75, 37.62, 'RU'), (19.43, -99.13, 'MX'),
])
def test_country_grid_knows_the_cities(srv, lat, lng, code):
    assert srv._country_at(lat, lng) == code


def test_country_grid_covers_the_coast_not_the_open_sea(srv):
    assert srv._country_at(32.08, 34.70) == 'IL'          # ~8 km off Tel Aviv
    assert srv._country_at(0.0, -30.0) is None            # mid-Atlantic
    for bad in [(None, 1), (91, 0), (0, 181), ('x', 0), (float('nan'), 0)]:
        assert srv._country_at(*bad) is None


def test_a_missing_grid_falls_back_to_the_time_zone(harness, tmp_path, capsys):
    srv = harness.start(COUNTRY_GRID_FILE=str(tmp_path / 'nope.json.gz'))
    assert 'country grid unavailable' in capsys.readouterr().out
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(country='IL')))
    row = stored(harness)
    assert (row['country'], row['countrySource']) == ('IL', 'timezone')


# ── Storage and validation ────────────────────────────────────────────────────
def test_context_is_stored_and_the_location_country_wins(harness, srv):
    c = srv.app.test_client()
    body = ok(post(c, '/detection', presence(**CONTEXT)))     # sent KE, point in Israel
    assert 'dropped' not in body
    row = stored(harness)
    assert (row['country'], row['countrySource']) == ('IL', 'location')
    assert {k: row[k] for k in CONTEXT if k != 'country'} == {k: v for k, v in CONTEXT.items() if k != 'country'}


def test_without_a_location_the_time_zone_country_is_kept(harness, srv):
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(lat=None, lng=None, country='KE')))
    row = stored(harness)
    assert row['lat'] is None and (row['country'], row['countrySource']) == ('KE', 'timezone')
    ok(post(c, '/detection', presence('p2', lat=None, lng=None)))
    assert 'country' not in stored(harness) and 'countrySource' not in stored(harness)


def test_a_point_at_sea_uses_the_time_zone_country(harness, srv):
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(lat=0.0, lng=-30.0, country='BR')))
    assert (stored(harness)['country'], stored(harness)['countrySource']) == ('BR', 'timezone')


@pytest.mark.parametrize('key,bad', [
    ('country', 'il'), ('country', 'ISR'), ('country', 7), ('country', 'I\nL'),
    ('os', 'Android 14'), ('os', 'symbian'), ('formFactor', 'watch'), ('browser', 'Mozilla/5.0 (X11)'),
    ('installed', 'true'), ('installed', 1),
    ('sens', 6), ('sens', -1), ('sens', 1.5), ('sens', '1'), ('sens', True),
    ('sampleRate', 44101), ('sampleRate', 48000.0), ('sampleRate', '48000'),
    ('utcOffset', 7), ('utcOffset', 900), ('utcOffset', -735), ('utcOffset', 120.0),
])
def test_an_invalid_context_field_is_dropped_never_a_400(harness, srv, key, bad):
    c = srv.app.test_client()
    body = ok(post(c, '/detection', presence(lat=None, lng=None, **{key: bad})))
    assert body['dropped'] == [key]
    assert key not in stored(harness)


def test_case_of_closed_vocabularies_is_normalised(harness, srv):
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(os='iOS', formFactor='Tablet', browser='Safari')))
    row = stored(harness)
    assert (row['os'], row['formFactor'], row['browser']) == ('ios', 'tablet', 'safari')


def test_nepal_and_chatham_offsets_are_valid(harness, srv):
    c = srv.app.test_client()
    for i, off in enumerate((345, 765, -570, 0)):
        ok(post(c, '/detection', presence(f'd{i}', utcOffset=off)))
        assert stored(harness)['utcOffset'] == off


def test_species_rows_carry_the_context_too(harness, srv):
    c = srv.app.test_client()
    ok(post(c, '/detection', detection(**CONTEXT)))
    row = stored(harness)
    assert row['species'] == 'aedes_albopictus' and row['country'] == 'IL' and row['sens'] == 1


# ── Never public ──────────────────────────────────────────────────────────────
def test_context_never_reaches_the_public_outputs(harness, srv):
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(**CONTEXT)))
    ok(post(c, '/detection', detection(deviceId='s', **CONTEXT)))
    rows = c.get('/log').get_json()['detections']
    assert len(rows) == 2 and not any(PRIVATE & set(r) for r in rows)
    txt = c.get('/log.txt').get_data(as_text=True)
    for needle in ('android', 'chrome', '48000', 'countrySource', 'formFactor'):
        assert needle not in txt
    hot = json.dumps(c.get('/hotspots').get_json())
    for needle in ('android', 'chrome', '"IL"', 'country'):
        assert needle not in hot


# ── Retention ─────────────────────────────────────────────────────────────────
def test_retention_keeps_the_coarse_context_and_drops_the_rest(harness):
    old = _time.time() - 40 * 86400
    ts = datetime.fromtimestamp(old, timezone.utc).isoformat()
    srv = harness.start(RETENTION_DAYS='30')
    c = srv.app.test_client()
    ok(post(c, '/detection', presence(ts=ts, **CONTEXT)))
    assert srv._compact_log() == 1
    row = stored(harness)
    assert row['compacted'] is True and 'device' not in row
    assert {k: row.get(k) for k in ('country', 'countrySource', 'os', 'formFactor')} == \
           {'country': 'IL', 'countrySource': 'location', 'os': 'android', 'formFactor': 'phone'}
    # What would fingerprint an install at its public point goes with the hash;
    # a located row's point already gives its time zone.
    for k in ('browser', 'installed', 'sens', 'sampleRate', 'utcOffset'):
        assert k not in row, k
    ok(post(c, '/detection', presence('p2', ts=ts, lat=None, lng=None, utcOffset=180, country='KE')))
    assert srv._compact_log() == 1
    row = stored(harness)
    assert (row['utcOffset'], row['country'], row['countrySource']) == (180, 'KE', 'timezone')
    srv2 = harness.restart(srv, RETENTION_DAYS='30')         # read back through _bounded_record
    first = next(e for e in srv2.detection_log if e['id'] == 1)
    assert first['country'] == 'IL' and first['os'] == 'android' and 'sens' not in first


# ── Admin views ───────────────────────────────────────────────────────────────
def test_admin_stats_count_by_country_device_and_hour(admin_srv):
    c = admin_srv.app.test_client()
    ok(post(c, '/detection', presence('a', **CONTEXT)))                                     # IL, 10:00Z +3h → 13
    ok(post(c, '/detection', presence('b', lat=-1.29, lng=36.82, os='ios', formFactor='phone',
                                      browser='safari', sens=3, utcOffset=180)))            # KE
    ok(post(c, '/detection', presence('c', lat=None, lng=None, country='KE', os='windows',
                                      formFactor='desktop', ts='2026-11-02T23:30:00Z', utcOffset=180)))  # 02 local
    ok(post(c, '/detection', presence('d', lat=None, lng=None)))                            # unknown
    # A row stored before 3.8 (no country): looked up from its point.
    ok(post(c, '/detection', detection(deviceId='old', lat=48.85, lng=2.35)))
    auth = bearer(c)
    s = c.get('/admin/stats', headers=auth).get_json()
    assert s['rows'] == 5
    assert s['by']['country'] == {'KE': 2, 'FR': 1, 'IL': 1, 'unknown': 1}
    assert s['by']['countrySource'] == {'location': 3, 'timezone': 1, 'unknown': 1}
    assert s['by']['os'] == {'unknown': 2, 'android': 1, 'ios': 1, 'windows': 1}
    assert s['by']['installed'] == {'unknown': 4, 'true': 1}
    assert s['by']['level'] == {'presence': 4, 'species': 1}
    assert s['country_month']['KE'] == {'2026-10': 1, '2026-11': 1}
    assert s['devices_by_country'] == {'KE': 2, 'FR': 1, 'IL': 1, 'unknown': 1}
    assert s['local_hour'][13] == 2 and s['local_hour'][2] == 1 and sum(s['local_hour']) == 3
    recent = c.get('/admin/stats?days=1', headers=auth).get_json()
    assert recent['rows'] == 0 and recent['days'] == 1      # the fixtures are dated 2026


def test_admin_export_is_csv_without_device_hash_or_event_id(admin_srv):
    c = admin_srv.app.test_client()
    ok(post(c, '/detection', presence('a', **CONTEXT)))
    ok(post(c, '/detection', detection(deviceId='old', lat=48.85, lng=2.35)))
    r = c.get('/admin/export.csv', headers=bearer(c))
    assert r.status_code == 200 and r.mimetype == 'text/csv'
    assert 'attachment' in r.headers['Content-Disposition']
    text = r.get_data(as_text=True)
    rows = list(csv.DictReader(io.StringIO(text)))
    assert [x['id'] for x in rows] == ['1', '2']                       # oldest first
    # Public form only: the time to the hour, the public point, major.minor.
    assert rows[0]['ts'] == '2026-10-22T10:00:00Z' and rows[0]['appVersion'] == '3.8'
    pub = c.get('/log').get_json()['detections']
    assert {(float(x['lat']), float(x['lng'])) for x in rows} == {(p['lat'], p['lng']) for p in pub}
    assert rows[0]['country'] == 'IL' and rows[0]['os'] == 'android' and rows[0]['installed'] == 'true'
    assert rows[1]['country'] == 'FR' and rows[1]['countrySource'] == 'location'
    for secret in (admin_srv.dh('a'), admin_srv.dh('old'), 'e-a-'):
        assert secret not in text
    assert 'device' not in rows[0] and 'eid' not in rows[0]


def test_admin_export_needs_a_session(admin_srv):
    c = admin_srv.app.test_client()
    assert c.get('/admin/export.csv').status_code == 401
    assert c.get('/admin/stats').status_code == 401
