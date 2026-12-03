#!/bin/sh
# SDK work queue, lane A (one heavy job at a time). Every step is resumable / cached.
cd /d/Perception
.venv/Scripts/python.exe -I -m tests.acceptance quick > studies/sdk_acceptance_log.txt 2>&1 || .venv/Scripts/python.exe -I tests/acceptance.py quick > studies/sdk_acceptance_log.txt 2>&1
.venv/Scripts/python.exe -I studies/sdk_gpuupdate.py run vr_mid > studies/sdk_gpuupdate_mid_log.txt 2>&1
.venv/Scripts/python.exe -I studies/sdk_ensemble.py test vr_mid > studies/sdk_ensemble_mid_log.txt 2>&1
.venv/Scripts/python.exe -I studies/sdk_ensemble.py corr > studies/sdk_ensemble_corr_log.txt 2>&1
echo LANE_A_DONE
