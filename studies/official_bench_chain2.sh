#!/bin/sh
# 9 Dec 2026 restart after the low-memory stop (replays already done). Starts no new step after DEADLINE (epoch s).
set -e
PY=.venv/Scripts/python.exe; DEADLINE=$(date -d "${DEADLINE_AT:-23:59}" +%s)   # DEADLINE_AT=HH:MM to stop starting new steps
for step in motion a1 run; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "== $(date) deadline reached; not starting '$step'"; exit 0; fi
  echo "== $(date) $step"; $PY -u -I studies/official_bench.py $step
done
echo "== $(date) DONE"
