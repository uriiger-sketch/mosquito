"""
Where a mosquito on the map is a REAL vector: the areas with documented local
transmission of the disease it carries. Used by tools/build_map_data.py to mark
each record (`tx`), so that the map draws a mosquito as a disease vector only
where that disease is actually caught, not wherever the mosquito lives.

CRITERION (the same for every disease)
  An area is listed when the pathogen is ENDEMIC there, or transmitted locally
  (autochthonous human cases) in most seasons of 2015-2025. Isolated outbreaks
  — e.g. the dengue clusters in France, Italy and Spain, Madeira 2012, Tokyo
  2014, Hawaii 2015, Texas and California — are NOT listed: there the mosquito is
  present but the pathogen is not established, and the map must not suggest
  otherwise. Countries certified malaria-free by WHO are not listed.
  Where transmission covers only part of a country, the area is a box
  (south, west, north, east in degrees) around the affected region; a country
  where transmission is focal (forest, border or rural foci) but whose foci we
  cannot draw is listed with focal=True, and the map says "in parts of".

SPECIES -> DISEASE
  Only proven field vectors of human disease are marked. Ae. japonicus,
  Ae. vexans and Mansonia uniformis are competent in the laboratory or
  implicated locally, but no area is listed for them: they are shown as
  "no documented local transmission". Non-vector species never are.

SOURCES
  Malaria: WHO World Malaria Report 2024 (countries with indigenous cases,
    certifications to 2025: Egypt, Cabo Verde 2024; Georgia, Suriname,
    Timor-Leste 2025).
  Dengue: WHO global dengue surveillance and Disease Outbreak News 2023-2024;
    PAHO PLISA dengue indicators; ECDC "Dengue worldwide overview" (monthly)
    and ECDC "Local transmission of dengue virus in mainland EU/EEA" (sporadic,
    hence excluded); CDC "Areas with risk of dengue" (2024).
  West Nile: ECDC seasonal surveillance of West Nile virus infections
    (2018-2025, areas with human cases in most seasons); CDC ArboNET (all
    contiguous US states, recurrent); PHAC (southern Canada); Israel Ministry of
    Health; WHO fact sheet (Africa, Middle East).
  This is a curated, conservative table: it errs towards NOT marking an area.
  Corrections with a source are welcome.
"""

def box(s, w, n, e):
    return (s, w, n, e)

# Overseas regions that the country grid files under FR / NL.
_FR_GF = box(2.0, -54.7, 5.9, -51.5)           # French Guiana
_FR_ANTILLES = box(14.3, -61.9, 18.2, -60.7)   # Guadeloupe, Martinique, St-Martin, St-Barth
_FR_RE = box(-21.5, 55.1, -20.8, 55.9)         # Réunion
_FR_YT = box(-13.1, 44.9, -12.5, 45.4)         # Mayotte
_NL_CARIB = box(11.9, -70.2, 12.6, -68.1)      # Aruba, Curaçao, Bonaire

TRANSMISSION = {
    'malaria': {
        'name': 'Malaria',
        'species': ['anopheles', 'anopheles_stephensi'],
        'source': 'WHO World Malaria Report 2024; WHO malaria-free certifications to 2025',
        'areas': [
            # Africa
            *[{'cc': c} for c in (
                'AO BJ BF BI CM CF TD KM CG CD CI DJ GQ ER SZ ET GA GM GH GN GW KE LR MG MW ML MR '
                'MZ NE NG RW ST SN SL SO SS SD TG UG TZ ZM ZW').split()],
            {'cc': 'BW', 'box': box(-21.5, 20.0, -17.7, 29.5)},     # north
            {'cc': 'NA', 'box': box(-19.5, 13.0, -16.9, 25.3)},     # north
            {'cc': 'ZA', 'box': box(-27.5, 29.5, -22.1, 33.0)},     # Limpopo, Mpumalanga, north KZN
            # Americas
            *[{'cc': c} for c in 'BO CO DO EC GT GY HT HN NI PA PE VE CR'.split()],
            {'cc': 'BR', 'box': box(-18.0, -74.0, 5.5, -44.0)},     # Legal Amazon
            {'cc': 'FR', 'box': _FR_GF},
            # Asia, Middle East, Pacific
            *[{'cc': c} for c in 'AF BD BT KH KP LA MM NP PK PG SB VU YE'.split()],
            *[{'cc': c, 'focal': True} for c in 'IN MY TH VN'.split()],
            {'cc': 'ID', 'box': box(-11.0, 115.5, 6.0, 141.1), 'focal': True},   # Nusa Tenggara, Sulawesi, Maluku, Papua
            {'cc': 'PH', 'box': box(8.3, 116.9, 12.5, 120.4)},      # Palawan
            {'cc': 'IR', 'box': box(25.0, 55.0, 30.5, 63.5)},       # south-east
            {'cc': 'KR', 'box': box(37.4, 126.0, 38.7, 129.0)},     # near the DMZ (P. vivax)
            {'cc': 'SA', 'box': box(16.3, 41.5, 19.5, 44.5)},       # Jazan, Asir
        ],
    },
    'dengue': {
        'name': 'Dengue',
        'species': ['aedes_aegypti', 'aedes_albopictus'],
        'source': 'WHO dengue surveillance and DONs 2023-2024; PAHO PLISA; ECDC dengue worldwide overview; CDC areas with risk of dengue 2024',
        'areas': [
            # Americas and the Caribbean
            *[{'cc': c} for c in (
                'MX GT BZ HN SV NI CR PA CO VE EC PE BO BR PY GY SR CU DO HT JM PR BS BB TT LC VC GD DM '
                'AG KN VG VI KY TC AW CW SX MF BL AI MS').split()],
            {'cc': 'AR', 'box': box(-35.5, -73.6, -21.7, -53.6)},   # centre and north
            {'cc': 'CL', 'box': box(-27.3, -109.6, -27.0, -109.2)}, # Easter Island
            {'cc': 'US', 'box': box(24.3, -83.2, 27.5, -79.9)},     # south Florida (Miami-Dade, most seasons since 2019)
            {'cc': 'FR', 'box': _FR_GF}, {'cc': 'FR', 'box': _FR_ANTILLES},
            {'cc': 'NL', 'box': _NL_CARIB},
            # Africa and the Indian Ocean
            *[{'cc': c} for c in 'BF CI SN ML KE TZ SO DJ SD ET CV MU SC'.split()],
            {'cc': 'EG', 'box': box(22.0, 30.5, 27.7, 35.5)},       # Upper Egypt, Red Sea
            {'cc': 'FR', 'box': _FR_RE}, {'cc': 'FR', 'box': _FR_YT},
            # Asia and the Middle East
            *[{'cc': c} for c in 'IN PK BD LK NP BT MV MM TH LA KH VN MY SG ID PH BN TL YE OM'.split()],
            {'cc': 'SA', 'box': box(16.3, 38.5, 24.6, 43.5)},       # Jeddah, Makkah, Jazan
            {'cc': 'CN', 'box': box(18.0, 97.3, 27.0, 120.0)},      # Guangdong, Guangxi, Hainan, Yunnan, Fujian
            {'cc': 'TW', 'box': box(21.8, 119.9, 23.6, 121.0)},     # Tainan, Kaohsiung, Pingtung
            # Oceania
            *[{'cc': c} for c in 'FJ PF NC WS AS TO CK KI MH FM PW SB VU PG NR TV WF'.split()],
            {'cc': 'AU', 'box': box(-19.8, 141.0, -9.0, 147.5)},    # north Queensland, Torres Strait
        ],
    },
    'westnile': {
        'name': 'West Nile fever',
        'species': ['culex_pipiens', 'culex'],
        'source': 'ECDC West Nile virus seasonal surveillance 2018-2025; CDC ArboNET; PHAC; Israel MoH; WHO fact sheet',
        'areas': [
            {'cc': 'US', 'box': box(24.3, -125.0, 49.1, -66.9)},    # contiguous states
            {'cc': 'CA', 'box': box(41.6, -120.0, 52.0, -70.0)},    # southern prairies, Ontario, Quebec
            *[{'cc': c} for c in 'IT GR RO HU RS HR BG AT CY MK IL'.split()],
            {'cc': 'ES', 'box': box(36.0, -7.6, 39.5, -4.5)},       # Andalusia, Extremadura
            {'cc': 'FR', 'box': box(42.3, 2.8, 44.5, 7.8)},         # Occitanie, Provence
            {'cc': 'DE', 'box': box(50.5, 10.8, 53.7, 15.1)},       # Saxony, Saxony-Anhalt, Berlin, Brandenburg
            {'cc': 'RU', 'box': box(43.0, 38.0, 50.5, 49.5)},       # Volgograd, Astrakhan, Rostov
            {'cc': 'EG'}, {'cc': 'ZA'},
        ],
    },
}


def lookup(sp, cc, lat, lng):
    """(disease key, focal) where species `sp` at (lat, lng) in country `cc`
    is in an area of local transmission, else (None, False)."""
    if not cc:
        return None, False
    for key, d in TRANSMISSION.items():
        if sp not in d['species']:
            continue
        for a in d['areas']:
            if a['cc'] != cc:
                continue
            b = a.get('box')
            if b and not (b[0] <= lat <= b[2] and b[1] <= lng <= b[3]):
                continue
            return key, bool(a.get('focal'))
    return None, False


def meta():
    """What map-data.json says about the table (for the map's popups and legend)."""
    return {k: {'name': d['name'], 'species': d['species'], 'source': d['source']}
            for k, d in TRANSMISSION.items()}
