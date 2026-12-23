# MosquitoNet threat model

Keep this current: any change that adds an endpoint, a stored field, a
third-party origin, a secret or a deploy path updates it.

## System in one paragraph

A PWA (`index.html` + `js/` + `sw.js`, minified by `tools/build-site.sh`) runs
on-device mosquito detection from the microphone and shares confirmed finds
(species, confidence, frequency, an offset location) with a Flask backend
(`federated_server.py`, one gunicorn worker, state in RAM + an append-only
JSONL and a state file in `DATA_DIR` on a Railway volume). The same backend
serves the built app at `https://mosquito.charity`; GitHub Pages serves a copy
at `https://uriiger-sketch.github.io/mosquito/` that calls the API
cross-origin. Every push to `main` runs CI, then `deploy-pages.yml` builds the
site, pushes it with the server code to the `release` branch (Railway deploys
it) and to Pages. An operator can open an admin session with the server's
`ADMIN_PASSWORD`. The App Store app (`native/`, Capacitor) is the same built
site in a native iOS shell, served from the app bundle at
`capacitor://localhost` with no service worker; it reaches the same API
cross-origin and shows no admin screens.

## Assets (what an attacker wants)

| Asset | Where | Why it matters |
|---|---|---|
| Admin session / `ADMIN_PASSWORD` | Railway env; token in one tab's memory; hashed tokens in server RAM | Unlocks stored detections (with shared locations), logs, files — deliberately no device list |
| Stored detections | `DATA_DIR/detections.jsonl` (stable device hash, 4-decimal client-offset coordinates, exact times, eventIds, a keyed tag of the sender's /24 or /48 on presence rows — for `RETENTION_DAYS`, then only the public form) | Linkable per device; closest data to a user's home |
| `.server_secret` / `PSEUDONYM_SECRET` | `DATA_DIR`, env | Undoes the public offsets and pseudonyms (per row for presence rows, per day for species rows), the public-id shuffle, and the install and network tags that count a presence square's installs and networks |
| Install timelines | Arrival times of one install's rows at its fixed public point | Bedtime, waking, nights away; withheld by hour release (nothing public moves before it), hour times, per-row pseudonyms, ids shuffled within each release, and the k threshold (installs and networks, at release) |
| Raw device id | Phone `localStorage`; sent in heartbeat/detection/upload bodies, hashed on arrival | Links a phone's reports across days |
| Client location offset | Phone `localStorage` | With it, a phone's reports point back at its home |
| Service availability | The single process | One process = one outage domain |
| Global federated model | Server RAM/state file | Poisoning degrades every user's detector |
| Public map / hotspots integrity | `/hotspots`, `/log` | Fake outbreaks mislead health decisions |
| Build & release pipeline | GitHub Actions, `release` branch, Railway | Code execution on every user's phone and the server |

## Adversaries

- **Anonymous internet client** — curl, scripts, botnets; chooses every field,
  rotates device ids and IPs (IPv6 /64s), replays, floods.
- **Malicious web page** — runs in a real user's or the admin's browser:
  cross-origin requests, CSRF-style POSTs (text/plain needs no preflight),
  attempts to read admin responses, clickjacking.
- **Curious data consumer** — reads public `/log`, `/log.txt`, `/hotspots`
  over time (polling every minute) and tries to re-identify homes, link
  devices across days or read one install's nightly timeline.
- **Network attacker** — on hostile Wi-Fi; TLS is the defence; `http://` LAN
  mode exists for development only.
- **Compromised dependency / action / CDN** — npm minifiers, pip packages,
  GitHub Actions referenced by tag, vendored Leaflet, OpenStreetMap tiles.
- **Someone with the phone** — reads `localStorage` (history, device id,
  offset). Out of scope beyond not storing secrets there.
- **Insider with Railway / GitHub access** — trusted; but limit blast radius
  (least-privilege tokens, no secrets in logs).

## Trust boundaries and entry points

| Boundary | Entry points | Existing controls |
|---|---|---|
| Internet → server | `POST /heartbeat`, `/detection`, `/federated/upload`; `GET /log`, `/log.txt`, `/hotspots`, `/health`, `/federated/model`, `/federated/stats`; site files; `OPTIONS` | Per-IP and per-device token buckets, 64 KB body cap, strict validation with bounded strings, control-char stripping, `_q()` log escaping, JSON-only errors, security headers, idempotent eventIds |
| Browser origin → server writes | All POSTs | Origin allowlist enforced server-side (403), reflected CORS only for first-party |
| Native shell → server writes | All POSTs from `capacitor://localhost` | Allowed like a first-party origin for writes (`_APP_ORIGINS`), refused for `/admin/*` (403, no CORS): that origin is every Capacitor app's, and a native client can forge `Origin` anyway, so it grants nothing a script outside a browser did not already have; rate limits and validation apply as for any client |
| Native shell ↔ page | `window.Capacitor` bridge: `Geolocation` (plugin), `KeepAwake` (`CapacitorView.swift`) | The WebView loads only the app bundle (no `server.url`, no navigation allowlist: other hosts open in Safari); the page's CSP `<meta>` applies there too; the bridge exposes only the two plugins plus Capacitor's built-ins; no secrets in the bundle |
| Admin | `POST /admin/login`, `/admin/logout`; `GET /admin/*` | Off unless `ADMIN_PASSWORD`; constant-time compare; non-scaled login throttles; bearer token (hash stored), expiry, cap; first-party CORS only; SW never caches `/admin/`; `[Admin]` audit lines |
| Server → public | `/log`, `/log.txt`, `/hotspots`, stats | Allowlisted fields, secret per-device offset + rounding, keyed pseudonyms (per row for presence rows, per UTC day for species rows), time to the UTC hour, `appVersion` major.minor, rows released by the hour (one public watermark for all outputs and the public counts, `PUBLIC_TIME_STEP`); public ids shuffled within each release (rank of a keyed HMAC of the row id: a full-key pseudorandom permutation, not a small-domain cipher); nothing public moves on a held detection: `/health` and `/federated/stats` count as of the watermark, the model and its counters change by the hour, and the eventId count, last state save, free disk and the counters an accepted row or a model round moves (`dropped_fields`, `presence_unmapped`, `clipped_updates`) are admin-only (`/admin/server`); `detection_id` is `null` until release; ~5 km hotspot cells |
| Server → public: presence squares (3.3) | `/hotspots` `presence`, and the point of presence rows in `/log`/`/log.txt` | The row's public point (no more precise than `/log`); a square is published only while `PRESENCE_MIN_INSTALLS` (3) installs **and** 3 networks (keyed tag of the /24, IPv6 /48, from the rate limiter's address; private, pruned after `RETENTION_DAYS`; no readable address = no network) were heard there within `PRESENCE_WINDOW_DAYS` (30); a row shows the point only if its square was public at its release, recorded in the log (`{"op":"rel"}`) so restarts, rebuilds and compaction never reveal it later; at most `PRESENCE_PUBLIC_MAX` (2000) squares, those public longest, listed in key order (a later flood cannot push them off the map, nor does the order say which square was heard last); per-address budget for new squares (`ip:pcell`, IPv6 per /48: over it a row is stored and counted, not mapped); eviction prefers non-public squares; the client draws at most 2000 |
| Page → browser | DOM rendering of server and stored data | `esc()` on interpolation; CSP with the hashed inline script as a header (backend) AND a `<meta>` (both hosts, `tools/csp-meta.js`; `connect-src` = self + SERVER_URLS); `frame-ancestors 'none'` on the backend |
| Service worker | Fetch interception | API and `/admin/` never intercepted; network-first app code, one cached copy per file; only the scope's HTML becomes the offline shell; bounded tile cache |
| Phone → server (location) | `lat`/`lng` on detections | Snapped to a fixed 0.02° grid, then the phone's secret ≤ 1.5 km offset (`reportDetection`): survives storage wipes |
| Repo → production | `main` push → CI → `release` branch → Railway; Pages | Full CI gate incl. the image test; build job read-only (npm code, no credentials/cache/scripts), deploy job writes but runs no npm code; actions pinned by SHA; build refuses symlinks; server serves only regular files inside SITE_DIR |

## Known accepted risks (re-evaluate, don't rediscover)

- Device ids are client-chosen: per-device limits only catch one misbehaving
  install; per-IP limits are the real abuse control.
- GitHub Pages cannot set response headers: the Pages copy has the `<meta>`
  CSP but no `frame-ancestors` (a meta can't carry it) and no other headers.
- Slow-header clients: gthread reads headers with no timeout, so ~4 stalled
  connections block the one worker; only the platform edge can enforce read
  timeouts (documented in DEPLOY.md). Never "fix" it with more workers.
- `/hotspots` species cells count the stored (client-offset) point, without
  the server's public offset (presence squares use the public point); the
  5 km cells, the 50/100-row thresholds and the client grid bound what that
  reveals. After `RETENTION_DAYS` a rebuilt species cell uses the public
  point instead (a shift of at most one cell, accepted).
- The private JSONL keeps the stable device hash, eventIds, exact times and
  client-offset points for `RETENTION_DAYS` (30); older rows keep only their
  public form plus acoustic fields, `tempC`/`tempSource` and the coarse
  statistics context `country`/`countrySource`/`os`/`formFactor` (`utcOffset`
  only on a row without a point; no device hash).
  Insider/backup exposure only; backups taken earlier keep the full rows.
- Statistics context (app 3.8): closed-set private fields per row (country,
  os, formFactor, browser, installed, sens, sampleRate, utcOffset), never
  public; `/admin/stats` (aggregates) and `/admin/export.csv` (public time,
  point and version only, no hash/eid/net) are admin-only. A presence row may
  go without a point, with the time-zone country, when location is off and
  there is no fix at all (`countryOnly`): never mappable, so square counts and
  the k-threshold are unchanged. Accepted: a `utcOffset` on such a row narrows
  a multi-zone country to a region, for the operator only.
- A public row still dates a detection to its UTC hour at a ~5 km point that
  at least 3 installs on 3 networks were heard at; nights an install did not
  listen are not attributable to it at a busy point. `active_now` (heartbeat
  count, no location) and `uptime_seconds` are live. A square that falls below
  the threshold hides its rows' points again, so a row's point can disappear
  from `/log` (never appear later).
- The k threshold counts networks, not people: someone with installs on 3
  networks (/24s) near a home opens its square, and rows released there from
  then on show its point — never the earlier ones. Phones of one household or
  one carrier's CGNAT /24 count as one network (their square stays hidden
  until other networks join). The new-square budget (`ip:pcell`) is a weak
  oracle of whether a square already exists, usable only with k networks and
  only for rows already released. A row from a compacted log line (no tags) or
  under a changed `PSEUDONYM_SECRET` (old network tags) counts for no
  network: after a state loss a square can stay hidden until heard again.
- At most `HELD_MAX` (= `DETECTION_LOG_MAX`) rows wait for release: a flood
  past it releases the oldest early (bracketed by the flood's own pace, and it
  needs many addresses past the write limits). A night queued offline
  arrives, and is released, as one batch: shuffled ids hide its order, not
  that it is a queued night. With `PUBLIC_TIME_STEP` 0 (tests) every row
  writes its own release record.
- Retention compaction rewrites the log, so it runs only in a process alone on
  `DATA_DIR` (single-writer lock plus no other holder of
  `.mosquitonet.writers`; skipped and retried within the hour otherwise; the
  pass is abandoned if the file changed under it). On platforms without
  `fcntl` it never runs. Railway never overlaps two deployments on a volume.
- A 3.3.x client sends presence rows only to a server that lists `presence`
  in `levels` and keeps a presence row refused as "unknown species" (a
  pre-3.3 server): after a rollback such rows wait in the phones' queues
  (cap 200, oldest dropped), across reloads, until the server is forward
  again. Roll back the server only (`git restore --source=1855bb5 --staged
  --worktree -- federated_server.py tests/server` on `main`, deploy with
  `skip_e2e`; DEPLOY.md), never with Railway's rollback button: its image
  also serves the 3.1.x app at `https://mosquito.charity`. A pre-3.3 server
  boots on 3.3 data (it skips the release records) but publishes, while it
  runs, the rows within `RETENTION_DAYS` with exact times, the points of
  presence rows in squares below k, and per-day pseudonyms that group an
  install's presence rows again (older, compacted rows with their hour and
  public point, also below k). What it published stays published.
- Model updates are noised but give no meaningful differential privacy
  (ε ≈ 400 per step); they carry 16 weights, no audio or location.
- The client grid keeps an install in one cell (≈ 280 m hysteresis), but a
  home within ~280 m of a cell edge still lands in either cell across WIPED
  storage sessions; the server's public offset hides it from public outputs.
- The Pages copy's `script-src 'self'` is the whole `uriiger-sketch.github.io`
  origin: every Pages site of that account. Keep third-party code off them.
- The App Store app is updated only through App Review: a fix to the page
  reaches it days after the web. Its npm packages (`native/package.json`,
  exact versions, lockfile, installed with `--ignore-scripts` in CI) and the
  Swift packages they pull at build time (Capacitor, `ion-ios-geolocation`)
  are compiled into the app: review them on every bump. Signing keys and the
  App Store Connect login live with the account holder, never in this
  repository or its CI.
- `/federated/upload` is sent as `application/json` (a CORS preflight), unlike
  the other writes; it is not on the no-lost-detections path.
- Releases up to v3.1.11 shipped an unsalted SHA-256 of the old in-page
  Advanced password; it is public forever (history, caches). That password
  must never be an `ADMIN_PASSWORD`.
- The global admin-login bucket can be exhausted by a distributed guesser,
  delaying legitimate admin logins (never granting access).
- Public reads are deliberately unauthenticated and CORS `*`.
