#!/bin/sh
# E2 chain (NEDO assessment): dump filter estimates on official_val20, complete, verdict. Resumable.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
$PY -u -I studies/e2_completion.py dump official_val20
$PY -u -I studies/e2_completion.py complete official_val20
$PY -u -I studies/e2_completion.py verdict
