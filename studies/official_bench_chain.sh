#!/bin/sh
# 9 Dec 2026: official-split head-to-head, run one step after another (no parallel heavy jobs). Log: studies/official_bench_log.txt
set -e
PY=.venv/Scripts/python.exe
echo "== $(date) replays for official-test videos without them"
STEP2_SPLIT=official_test_missing STEP2_TEXTURES=pattern $PY -u -I studies/step2_trackers.py run tapnextpp 1000
$PY -u -I studies/step2_trackers.py obs
echo "== $(date) motion model"; $PY -u -I studies/official_bench.py motion
echo "== $(date) hidden-state model"; $PY -u -I studies/official_bench.py a1
echo "== $(date) official test run"; $PY -u -I studies/official_bench.py run
echo "== $(date) DONE"
