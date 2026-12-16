#!/bin/sh
# Oracle ablation chain (15 Dec 2026), val only. Resumable; steps retry (memory is tight on this machine).
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
retry() { n=0; until "$@"; do n=$((n+1)); [ $n -ge 5 ] && return 1; echo "retry $n: $*"; sleep 60; done; }
for R in OT OW OP OTP; do STEP2_SPLIT=official_val20 retry $PY -u -I studies/wg_fp.py run $R; done
retry $PY -u -I studies/wg_check.py run WGFPOT,WGFPOW,WGFPOP,WGFPOTP
$PY -u -I studies/wg_check.py verdict
