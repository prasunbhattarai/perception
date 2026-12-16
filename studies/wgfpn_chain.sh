#!/bin/sh
# Surface-only update chain (16 Dec 2026). Resumable; steps retry (memory is tight on this machine).
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
retry() { n=0; until "$@"; do n=$((n+1)); [ $n -ge 5 ] && return 1; echo "retry $n: $*"; sleep 60; done; }
retry $PY -u -I studies/wg_check.py run WGFPAN
$PY -u -I studies/wg_check.py verdict
C=$($PY -I -c "import json;print(json.load(open('studies/results/wg_check.json')).get('chosen_fpn') or '')")
if [ -n "$C" ]; then
  WG_SPLIT=official_test retry $PY -u -I studies/wg_check.py test_fpn
else
  echo "surface-only update not adopted: official test NOT opened"
fi
