#!/bin/sh
# Gap round, CPU chain (one job at a time): ground-truth diagnostics on test_all.
cd /d/Perception
for n in nd_modes nd_slip_acc nd_cover nd_pieces; do
  ND_SPLIT=test_all .venv/Scripts/python.exe -I studies/$n.py > studies/${n}_test_all_log.txt 2>&1
done
echo CPU_CHAIN_DONE
