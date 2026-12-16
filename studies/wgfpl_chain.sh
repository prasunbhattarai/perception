#!/bin/sh
# Learned birth detector chain (14 Dec 2026). Resumable: every step skips finished work.
# Needs the base filter estimates on official_train (python -I studies/e2_completion.py dump official_train).
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
# retry a step up to 5 times (memory is tight on this machine; every step resumes)
retry() { n=0; until "$@"; do n=$((n+1)); [ $n -ge 5 ] && return 1; echo "retry $n: $*"; sleep 60; done; }
$PY -u -I studies/wg_birth.py build official_train
[ -f studies/results/wg_birth/model.pkl ] || $PY -u -I studies/wg_birth.py train
for R in L3 L5 L7; do STEP2_SPLIT=official_val20 retry $PY -u -I studies/wg_fp.py run $R; done
retry $PY -u -I studies/wg_check.py run WGFPL3,WGFPL5,WGFPL7
$PY -u -I studies/wg_check.py verdict
R=$($PY -I -c "import json;c=json.load(open('studies/results/wg_check.json')).get('chosen_fpl');print(c[4:] if c else '')")
if [ -n "$R" ]; then
  STEP2_SPLIT=official_test retry $PY -u -I studies/wg_fp.py run $R
  WG_SPLIT=official_test retry $PY -u -I studies/wg_check.py test_fpl
else
  echo "learned detector not adopted: official test NOT opened"
fi
