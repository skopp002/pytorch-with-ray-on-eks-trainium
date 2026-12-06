#!/usr/bin/env bash
# Render the three.js diagrams to PNG with headless Chrome, and FAIL if any connection label overlaps a card, a
# zone badge, another label or another connection (or cards overlap each other or the legend).
#
#   docs/diagrams/render_diagrams.sh                  # every diagram
#   docs/diagrams/render_diagrams.sh solution-usage   # just one
#
# Nothing leaves the machine: three.js is local (vendor/three, see icons/SOURCE.md), served from 127.0.0.1.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PORT="${PORT:-8765}"
NAMES=("$@"); [[ ${#NAMES[@]} -gt 0 ]] || NAMES=(solution-usage solution-architecture)
[[ -f "$HERE/vendor/three/three.module.js" ]] || { echo "three.js missing: see icons/SOURCE.md" >&2; exit 1; }
FLAGS=(--headless=new --hide-scrollbars --use-angle=swiftshader --enable-unsafe-swiftshader
       --window-size=2880,1620 --force-device-scale-factor=1 --virtual-time-budget=15000
       --run-all-compositor-stages-before-draw)
python3 -m http.server "$PORT" --bind 127.0.0.1 -d "$HERE" >/tmp/diagram-http.log 2>&1 &
SERVER=$!; trap 'kill $SERVER' EXIT; sleep 1
FAIL=0
for NAME in "${NAMES[@]}"; do
  OUT="$HERE/$NAME.png"
  LOG=$("$CHROME" "${FLAGS[@]}" --enable-logging=stderr --v=0 --screenshot="$OUT" \
        "http://127.0.0.1:$PORT/$NAME.html?still" 2>&1 || true)
  LINE=$(grep -o 'LABEL-CHECK overlaps=[0-9]*[^"]*' <<<"$LOG" | tail -1)
  N=$(sed -n 's/LABEL-CHECK overlaps=\([0-9]*\).*/\1/p' <<<"$LINE")
  DETAIL=$(sed -n 's/LABEL-CHECK overlaps=[0-9]* //p' <<<"$LINE")
  echo "wrote $OUT"
  if [[ -z "$N" ]]; then echo "   $NAME: label check did not run" >&2; FAIL=1
  elif [[ "$N" != 0 ]]; then echo "   $NAME: $N overlap(s): $DETAIL" >&2; FAIL=1
  else echo "   $NAME: label check passed"; fi
done
exit $FAIL
