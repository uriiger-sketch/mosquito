# Atlas Rounds

A self-contained world geography quiz (`index.html`, no network needed apart from web fonts):
name the highlighted country, find a country on the map, identify flags, or compare
countries by area and population. 197 countries, Equal Earth projection.

`index.html` is generated. To rebuild after editing `src/template.html` or `src/population.json`:

    cd geo-quiz/src
    npm i --no-save world-atlas topojson-client topojson-simplify d3-geo world-countries country-flag-emoji-polyfill
    node build.js

Data: Natural Earth shapes (world-atlas), world-countries (names, capitals, areas),
UN 2025 population estimates (rounded), Twemoji flags (CC BY 4.0).
