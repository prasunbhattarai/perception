#!/bin/sh
# SDK work queue, lane B (one heavy job at a time).
cd /d/Perception
.venv/Scripts/python.exe -I studies/sdk_gpuupdate.py run vr_start > studies/sdk_gpuupdate_start_log.txt 2>&1
.venv/Scripts/python.exe -I studies/sdk_ensemble.py test vr_start > studies/sdk_ensemble_start_log.txt 2>&1
.venv/Scripts/python.exe -I examples/sdk_rgbench_demo.py > studies/sdk_demo_log.txt 2>&1
echo LANE_B_DONE
