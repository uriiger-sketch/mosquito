#!/usr/bin/env bash
# Build the web app into the App Store wrapper (native/, Capacitor → iOS):
#
#   [BUILD=<build number>] [SERVER_URLS=a,b] tools/build-native.sh
#
# The wrapper ships the SAME site the web serves — tools/build-site.sh, with its
# minification, CSP <meta> and leak checks — in native/www, from where
# `cap sync` copies it into the Xcode project. BUILD is the App Store build
# number (default 1; every upload to App Store Connect needs a higher one). As
# on the web, it is also the last part of the version the app shows and reports
# (X.Y.<build>), and this script writes both numbers into the Xcode project.
#
# Needs `npm ci` in the repository root (the minifiers) and, for the sync step,
# Node 24+ with `npm ci` in native/. Then: open native/ios/App/App.xcodeproj.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${BUILD:-1}
case "$BUILD" in ''|0*|*[!0-9]*) echo "BUILD must be a positive integer, got: $BUILD" >&2; exit 1 ;; esac
SHA=$(git -C "$ROOT" rev-parse HEAD)
if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
  echo "warning: uncommitted changes — the build is stamped $SHA but contains them" >&2
fi

WWW="$ROOT/native/www"
SITE_RUN="$BUILD" SITE_SHA="$SHA" "$ROOT/tools/build-site.sh" "$WWW" >/dev/null
# Web-only files: the shell serves the app from its bundle (no service worker)
# and is not a website (no crawler files, no web-app manifest to install from).
rm -f "$WWW/sw.js" "$WWW/robots.txt" "$WWW/sitemap.xml"

# The version the page was stamped with, exactly as the app will report it.
VERSION=$(node -e '
  const m = require("fs").readFileSync(process.argv[1], "utf8").match(/["\x27](\d+\.\d+\.\d+)["\x27]/g) || [];
  const want = new RegExp("^[\"\x27]\\d+\\.\\d+\\." + process.argv[2] + "[\"\x27]$");
  const hit = m.find((v) => want.test(v));
  if (!hit) process.exit(1);
  process.stdout.write(hit.slice(1, -1));
' "$WWW/index.html" "$BUILD") || { echo "could not read the stamped version from native/www/index.html" >&2; exit 1; }

PBX="$ROOT/native/ios/App/App.xcodeproj/project.pbxproj"
sed -i.bak -E \
  -e "s/(MARKETING_VERSION = )[^;]+;/\1$VERSION;/" \
  -e "s/(CURRENT_PROJECT_VERSION = )[^;]+;/\1$BUILD;/" "$PBX" && rm -f "$PBX.bak"
[ "$(grep -c "MARKETING_VERSION = $VERSION;" "$PBX")" = 2 ] || { echo "MARKETING_VERSION not set in the Xcode project" >&2; exit 1; }
[ "$(grep -c "CURRENT_PROJECT_VERSION = $BUILD;" "$PBX")" = 2 ] || { echo "CURRENT_PROJECT_VERSION not set in the Xcode project" >&2; exit 1; }

echo "native/www: MosquitoNet $VERSION (build $BUILD, commit ${SHA:0:12}), $(find "$WWW" -type f | wc -l | tr -d ' ') files"
if [ "${SKIP_SYNC:-}" = 1 ]; then
  echo "SKIP_SYNC=1: run \`npx cap sync ios\` in native/ before opening Xcode"
elif [ -x "$ROOT/native/node_modules/.bin/cap" ]; then
  (cd "$ROOT/native" && npx cap sync ios)
else
  echo "native/node_modules is missing: run \`npm ci\` in native/ (Node 24+), then \`npx cap sync ios\`" >&2
  exit 1
fi
