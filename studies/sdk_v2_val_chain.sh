#!/bin/sh
# resumable chain for studies/sdk_v2_val.py; retries each arm up to 6 times (the machine's commit limit makes CUDA
# allocations fail when other programs hold memory; every finished video is saved)
cd "$(dirname "$0")/.."
for arm in wg start; do
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    .venv/Scripts/python -I studies/sdk_v2_val.py run $arm > studies/sdk_v2_val_run.tmp 2>&1; rc=$?
    grep -E "^(wg|start)|Error" studies/sdk_v2_val_run.tmp >> studies/sdk_v2_val_log.txt
    [ $rc -eq 0 ] && break
    sleep 20
  done
done
.venv/Scripts/python -I studies/sdk_v2_val.py table >> studies/sdk_v2_val_log.txt 2>&1
rm -f studies/sdk_v2_val_run.tmp
