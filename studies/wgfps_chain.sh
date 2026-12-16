#!/bin/sh
# Query-snapping chain (15 Dec 2026). Resumable; steps retry (memory is tight on this machine).
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
retry() { n=0; until "$@"; do n=$((n+1)); [ $n -ge 5 ] && return 1; echo "retry $n: $*"; sleep 60; done; }
STEP2_SPLIT=official_val20 retry $PY -u -I studies/wg_fp.py run AS1
retry $PY -u -I studies/wg_check.py run WGFPAS1
$PY -u -I studies/wg_check.py verdict
C=$($PY -I -c "import json;print(json.load(open('studies/results/wg_check.json')).get('chosen_fps') or '')")
if [ -n "$C" ]; then
  STEP2_SPLIT=official_test retry $PY -u -I studies/wg_fp.py run AS1
  WG_SPLIT=official_test retry $PY -u -I studies/wg_check.py test_fps
else
  echo "query snapping not adopted: official test NOT opened"
fi
