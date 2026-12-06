#!/usr/bin/env bash
# Render solution.html (three.js) to solution-3d.png with headless Chrome, and FAIL if any step label still
# overlaps a card, a zone badge, another label or another connection. Nothing leaves the machine: three.js is
# vendored (vendor/three) and the page is served from localhost.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/solution-3d.png"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PORT="${PORT:-8765}"
URL="http://127.0.0.1:$PORT/solution.html?still"
FLAGS=(--headless=new --hide-scrollbars --use-angle=swiftshader --enable-unsafe-swiftshader
       --window-size=2880,1620 --force-device-scale-factor=1 --virtual-time-budget=15000
       --run-all-compositor-stages-before-draw)
python3 -m http.server "$PORT" --bind 127.0.0.1 -d "$HERE" >/tmp/diagram-http.log 2>&1 &
SERVER=$!; trap 'kill $SERVER' EXIT; sleep 1
LOG=$("$CHROME" "${FLAGS[@]}" --enable-logging=stderr --v=0 --screenshot="$OUT" "$URL" 2>&1 || true)
LINE=$(grep -o 'LABEL-CHECK overlaps=[0-9]*[^"]*' <<<"$LOG" | tail -1)
N=$(sed -n 's/LABEL-CHECK overlaps=\([0-9]*\).*/\1/p' <<<"$LINE")
DETAIL=$(sed -n 's/LABEL-CHECK overlaps=[0-9]* //p' <<<"$LINE")
echo "wrote $OUT"
if [[ -z "$N" ]]; then echo "label check did not run" >&2; exit 1; fi
if [[ "$N" != 0 ]]; then echo "$N label(s) still overlap: $DETAIL" >&2; exit 1; fi
echo "label check: no label overlaps a card, badge, label or other connection"
