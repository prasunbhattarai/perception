#!/bin/sh
# Filter-placed whole-garment chain (14 Dec 2026). Resumable: every step skips finished work.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
$PY -u -I studies/wg_fp.py calib
for R in A B C; do STEP2_SPLIT=official_val20 $PY -u -I studies/wg_fp.py run $R; done
$PY -u -I studies/wg_check.py run WGFPA,WGFPB,WGFPC
$PY -u -I studies/wg_check.py verdict
R=$($PY -I -c "import json;print(json.load(open('studies/results/wg_check.json'))['chosen_fp'][-1])")
STEP2_SPLIT=official_test $PY -u -I studies/wg_fp.py run $R
WG_SPLIT=official_test $PY -u -I studies/wg_check.py test_fp
