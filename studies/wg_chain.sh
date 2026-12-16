#!/bin/sh
# Whole-garment build chain (13 Dec 2026). Resumable: every step skips finished work.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
STEP2_SPLIT=official_test  $PY -u -I studies/wg_tracks.py run
STEP2_SPLIT=official_train $PY -u -I studies/wg_tracks.py run 300
$PY -u -I studies/wg_train.py hidden
$PY -u -I studies/wg_check.py run WGREALT
$PY -u -I studies/wg_check.py verdict
WG_SPLIT=official_test $PY -u -I studies/wg_check.py test
