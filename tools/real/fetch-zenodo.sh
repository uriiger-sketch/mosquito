#!/usr/bin/env bash
# Fetch the Zenodo-hosted labelled mosquito recordings used by tools/real/benchmark.js
# (docs/BENCHMARK.md), resumably, with checksum verification.
#
#   tools/real/fetch-zenodo.sh [dest] [humbugdb|biodcase|abuzz ...]
#        dest default: /home/user/mosquito-real-data   (never inside the repository)
#
# Pinned records (Zenodo record id → what is taken):
#   humbugdb  4904800   HumBugDB, Kiskin et al. NeurIPS 2021 (CC BY 4.0) — the four-part
#                       audio archive humbugdb_neurips_2021_{1..4}.zip, 4,055,443,016 bytes
#                       (listing verified 2026-12-06; not used by the committed results);
#                       metadata is cloned from GitHub HumBug-Mosquito/HumBugDB @ 5065675
#                       into humbugdb/meta.
#   biodcase  19095788  BioDCASE 2026 Task 5 development set (v1, CC BY 4.0; v2 with
#                       the evaluation set is record 20478577) — every file of the record
#                       (Development_data.zip, 3,799,065,219 bytes).
#   abuzz     4964774   Abuzz, Mukundarajan et al. eLife 2017 (Zenodo copy of the
#                       Dryad data, doi:10.5061/dryad.98d7s; CC0) — by default the
#                       9 archives of the BioDCASE species (Aedes aegypti, albopictus;
#                       Anopheles arabiensis, dirus, gambiae, minimus, stephensi; Culex
#                       pipiens, quinquefasciatus), 504,553,266 bytes; ABUZZ_ALL=1 takes
#                       all 20 per-species .rar archives (1,232,964,187 bytes).
#
# File names, sizes and MD5 checksums come from the record's API entry (saved
# next to the data as zenodo-<id>.json) or, when the API fails, from the record's
# HTML page (zenodo-<id>-record.html); every download is verified against them
# and SHA-256 sums are appended to <dataset>/SHA256SUMS. A file that is already
# complete and verified is skipped; a partial one is resumed (curl -C -). The
# total of a dataset's files must fit the remaining budget (MAX_GB, default 25,
# counted over everything under dest). Archives are unpacked into
# <dataset>/audio (zip: unzip -n; rar: bsdtar, else the system libarchive via
# Python ctypes); only regular files with safe relative names are written and
# nothing from the data is ever executed. A manifest.csv for
# tools/real/benchmark-data.js is then written for biodcase and abuzz.
#
# Override when neither the API nor the page answers but names and MD5s are known:
#   ZENODO_FILES_<dataset>="name1 md5 size;name2 md5 size"   (size in bytes; spaces in names as %20)
set -euo pipefail
DEST="${1:-/home/user/mosquito-real-data}"; shift || true
[ $# -gt 0 ] || set -- humbugdb biodcase abuzz
SETS=("$@")
MAX_GB="${MAX_GB:-25}"
PY="${PYTHON:-python3}"
CURL=(curl -sS -L --fail --retry 5 --retry-delay 20 --retry-all-errors --connect-timeout 30)

declare -A RECORD=([humbugdb]=4904800 [biodcase]=19095788 [abuzz]=4964774)
ABUZZ9='^(Aedes (aegypti|albopictus)|Anopheles (arabiensis|dirus|gambiae|minimus|stephensi)|Culex (pipiens|quinquefasciatus))\.rar$'
declare -A PATTERN=([humbugdb]='^humbugdb_neurips_2021_[1-4]\.zip$' [biodcase]='.*' [abuzz]="$ABUZZ9")
[ "${ABUZZ_ALL:-0}" = 1 ] && PATTERN[abuzz]='.*'

case "$DEST" in "$(git rev-parse --show-toplevel 2>/dev/null || echo /nonexistent)"*) echo "refusing to download into the repository" >&2; exit 2;; esac
mkdir -p "$DEST"

used_bytes() { du -sb "$DEST" | cut -f1; }

# The record page embeds the files' metadata as JSON ("entries": {...}).
page_listing() {   # html → lines "name md5 size"
  "$PY" -I - "$1" <<'PYEOF'
import json, sys
page = open(sys.argv[1], encoding="utf-8").read()
dec, pos = json.JSONDecoder(), 0
while True:
    i = page.find('"entries": {', pos)
    if i < 0:
        sys.exit(0)
    j = page.index("{", i)
    try:
        entries, _ = dec.raw_decode(page, j)
    except ValueError:
        entries = None
    if entries:
        break
    pos = j
for key, e in sorted(entries.items()):
    print(key, (e.get("checksum") or "").replace("md5:", ""), e.get("size"))
PYEOF
}

listing() {   # dataset → lines "url-name md5 size"
  local ds=$1 id=${RECORD[$1]} dir=$DEST/$1 var="ZENODO_FILES_$1"
  if [ -n "${!var:-}" ]; then tr ';' '\n' <<<"${!var}"; return; fi
  local js="$dir/zenodo-$id.json" html="$dir/zenodo-$id-record.html"
  if [ ! -s "$js" ]; then
    "${CURL[@]}" --max-time 180 -o "$js.part" "https://zenodo.org/api/records/$id" && mv "$js.part" "$js" || rm -f "$js.part"
  fi
  if [ -s "$js" ]; then
    jq -r '.files[] | "\(.key) \(.checksum | sub("^md5:"; "")) \(.size)"' "$js"
  else
    if [ ! -s "$html" ]; then
      "${CURL[@]}" --max-time 180 -o "$html.part" "https://zenodo.org/records/$id" && mv "$html.part" "$html" || rm -f "$html.part"
    fi
    [ -s "$html" ] && page_listing "$html"
  fi | while read -r name md5 size; do
    if [[ "$name" =~ ${PATTERN[$ds]} ]]; then echo "${name// /%20} $md5 $size"; fi
  done
}

fetch_one() {   # dataset url-name md5 size   (url-name: spaces as %20)
  local ds=$1 url=$2 md5=$3 size=$4 id=${RECORD[$1]} dir=$DEST/$1 f name
  name=${url//%20/ }
  case "$name" in */*|.*) echo "refusing file name $name" >&2; return 1;; esac
  f="$dir/$name"
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ] && grep -qF " $name" "$dir/MD5OK" 2>/dev/null; then echo "  ok   $name"; return; fi
  echo "  get  $name ($size bytes)"
  "${CURL[@]}" -C - -o "$f" "https://zenodo.org/records/$id/files/$url?download=1"
  [ "$(stat -c %s "$f")" = "$size" ] || { echo "size mismatch: $name" >&2; return 1; }
  echo "$md5  $f" | md5sum -c --quiet - || { echo "MD5 mismatch: $name" >&2; return 1; }
  echo "$md5 $name" >> "$dir/MD5OK"
  (cd "$dir" && sha256sum "$name") >> "$dir/SHA256SUMS"
}

unrar_to() {   # archive outdir
  if command -v bsdtar > /dev/null; then bsdtar -x -k -f "$1" -C "$2"; return; fi
  "$PY" -I - "$1" "$2" <<'PYEOF'
import ctypes, os, sys
lib = ctypes.CDLL("libarchive.so.13")
P, S = ctypes.c_void_p, ctypes.c_char_p
for fn, args, res in [("archive_read_new", [], P), ("archive_read_support_format_all", [P], ctypes.c_int),
                      ("archive_read_support_filter_all", [P], ctypes.c_int),
                      ("archive_read_open_filename", [P, S, ctypes.c_size_t], ctypes.c_int),
                      ("archive_read_next_header", [P, ctypes.POINTER(P)], ctypes.c_int),
                      ("archive_entry_pathname", [P], S), ("archive_entry_size", [P], ctypes.c_int64),
                      ("archive_entry_filetype", [P], ctypes.c_uint), ("archive_read_data_skip", [P], ctypes.c_int),
                      ("archive_read_data", [P, P, ctypes.c_size_t], ctypes.c_ssize_t),
                      ("archive_error_string", [P], S), ("archive_read_free", [P], ctypes.c_int)]:
    getattr(lib, fn).argtypes, getattr(lib, fn).restype = args, res
arc, out = sys.argv[1], sys.argv[2]
a = lib.archive_read_new()
lib.archive_read_support_format_all(a); lib.archive_read_support_filter_all(a)
if lib.archive_read_open_filename(a, arc.encode(), 1 << 16) != 0:
    sys.exit("open failed: %s" % lib.archive_error_string(a))
e, buf, n = P(), ctypes.create_string_buffer(1 << 20), 0
while True:
    r = lib.archive_read_next_header(a, ctypes.byref(e))
    if r == 1:
        break
    if r not in (0, -20):
        sys.exit("header error: %s" % lib.archive_error_string(a))
    name = (lib.archive_entry_pathname(e) or b"").decode("utf-8", "replace")
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    ok = (lib.archive_entry_filetype(e) == 0o100000 and parts and ".." not in parts
          and not name.startswith(("/", "\\")) and ":" not in name and all(ord(c) >= 32 for c in name))
    dest = os.path.join(out, *parts) if ok else None
    if not ok or os.path.exists(dest):
        lib.archive_read_data_skip(a)
        continue
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    got = 0
    with open(dest + ".part", "wb") as f:
        while True:
            k = lib.archive_read_data(a, buf, len(buf))
            if k < 0:
                sys.exit("data error in %s: %s" % (name, lib.archive_error_string(a)))
            if k == 0:
                break
            f.write(buf.raw[:k]); got += k
    size = lib.archive_entry_size(e)
    if size >= 0 and got != size:
        sys.exit("size mismatch in %s" % name)
    os.replace(dest + ".part", dest); n += 1
lib.archive_read_free(a)
print("  extracted %d file(s) from %s" % (n, os.path.basename(arc)))
PYEOF
}

for ds in "${SETS[@]}"; do
  [ -n "${RECORD[$ds]:-}" ] || { echo "unknown dataset $ds" >&2; exit 2; }
  dir=$DEST/$ds; mkdir -p "$dir"
  if [ "$ds" = humbugdb ]; then
    # HumBugDB metadata (species, sex, site, device per clip) from GitHub, pinned;
    # also needed for the MozzBNN copies of HumBugDB recordings (benchmark-data.js).
    [ -d "$dir/meta/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone --quiet https://github.com/HumBug-Mosquito/HumBugDB "$dir/meta"
    git -C "$dir/meta" checkout --quiet 50656758594982480f568598874f79c222432e01
  fi
  echo "== $ds (Zenodo ${RECORD[$ds]})"
  mapfile -t FILES < <(listing "$ds" | grep -E '^[^ ]+ [0-9a-f]{32} [0-9]+$')
  [ "${#FILES[@]}" -gt 0 ] || { echo "no files listed for $ds" >&2; continue; }
  need=0; for l in "${FILES[@]}"; do need=$((need + ${l##* })); done
  budget=$((MAX_GB * 1024 * 1024 * 1024 - $(used_bytes)))
  echo "  ${#FILES[@]} file(s), $need bytes; budget left $budget bytes"
  [ "$need" -le "$budget" ] || { echo "  over budget: skipping $ds" >&2; continue; }
  for l in "${FILES[@]}"; do read -r name md5 size <<<"$l"; fetch_one "$ds" "$name" "$md5" "$size"; done
  mkdir -p "$dir/audio"
  for l in "${FILES[@]}"; do   # only the archives listed (and verified) above
    read -r name _ <<<"$l"; f="$dir/${name//%20/ }"
    case "$f" in *.zip) unzip -n -q "$f" -d "$dir/audio";; *.rar) unrar_to "$f" "$dir/audio";; esac
  done
  if [ "$ds" = biodcase ]; then
    # Manifest for tools/real/benchmark-data.js: species and domain from the file
    # name S_<speciesID>_D_<domainID>_<clip> (CD-MSC baseline, framework/metadata.py).
    # Source recordings are not identified in the release, so the domain is the
    # finest group that is never split (recording = domain).
    {
      echo "file,species,sex,site,device,country,recording"
      find "$dir/audio" -type f -name 'S_*_D_*_*.wav' -printf '%P\n' | sort | awk -F/ '{
        n=$NF; sub(/\.wav$/, "", n); split(n, p, "_");
        sp["1"]="aedes aegypti"; sp["2"]="aedes albopictus"; sp["3"]="culex quinquefasciatus"; sp["4"]="anopheles gambiae";
        sp["5"]="anopheles arabiensis"; sp["6"]="anopheles dirus"; sp["7"]="culex pipiens"; sp["8"]="anopheles minimus"; sp["9"]="anopheles stephensi";
        printf "audio/%s,%s,,D%s,D%s,,D%s\n", $0, sp[p[2]], p[4], p[4], p[4] }'
    } > "$dir/manifest.csv"
    echo "  manifest: $(($(wc -l < "$dir/manifest.csv") - 1)) clips"
  fi
  if [ "$ds" = abuzz ]; then
    # Layout <Genus species [strain]>/<Lab>[_<colony>]_<Phone>/<recording>.wav, or
    # <Genus species [strain]>/<Phone>/… for the phone-comparison recordings,
    # whose lab is not named (site "unnamed"). Each WAV is one recording (the
    # group never split); "Snipped" sub-folders (one level deeper) hold excerpts
    # of the same recordings and are left out so nothing is counted twice.
    {
      echo "file,species,strain,sex,site,device,country,recording"
      find "$dir/audio" -type f -iname '*.wav' -printf '%P\n' | sort | awk -F/ 'NF == 3 && $0 !~ /,/ {
        n = split(tolower($1), w, " "); sp = w[1] " " w[2]; strain = ""; for (i = 3; i <= n; i++) strain = strain (i > 3 ? " " : "") w[i];
        k = split($2, p, "_"); dev = p[k]; site = p[1]; for (i = 2; i < k; i++) site = site "_" p[i];
        if (k < 2) { site = "unnamed"; dev = $2 }
        printf "audio/%s,%s,%s,,%s,%s,,%s\n", $0, sp, strain, site, dev, $0 }'
    } > "$dir/manifest.csv"
    echo "  manifest: $(($(wc -l < "$dir/manifest.csv") - 1)) recordings"
  fi
done
echo "export HUMBUGDB_AUDIO=$DEST/humbugdb/audio BIODCASE_DIR=$DEST/biodcase ABUZZ_DIR=$DEST/abuzz"
