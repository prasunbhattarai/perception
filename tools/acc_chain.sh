#!/bin/bash
# 8 Dec accuracy plan, run strictly ONE heavy job at a time (parallel render + tracker runs exhausted 15 GB RAM).
# Every step resumes from its saved state, so this script can simply be re-run after any interruption.
cd /d/Perception
P=.venv/Scripts/python.exe; L=studies/acc_plan_log.txt
echo "=== chain start $(date '+%m-%d %H:%M') ===" >> $L
# 1. R0 verdict on test_fold2 (+ benchmark numbers)
if ! $P -I -c "import json,sys; d=json.load(open('studies/results/acc_plan.json')); sys.exit(0 if 'R0' in d.get('rule',{}) else 1)" 2>/dev/null; then
  $P -I studies/acc_plan.py verdict R0 2>&1 | grep --line-buffered -v "Warning\|self.enc" >> $L
fi
# 2. A1 data: real TAPNext++ outputs on 300 training garments (resumes per garment; retries on MemoryError)
T=studies/a1_tracks_log.txt; export STEP2_SPLIT=train_a1_subset STEP2_TEXTURES=pattern
if ! $P -I -c "import numpy as np,os,sys; n=[str(x) for x in np.load('experiments/vr/train_a1_subset.npz')['names']]; f=set(os.listdir('studies/results/step2')); sys.exit(0 if all(f'tapnextpp__{g}__pattern__{p}_obs.npz' in f for g in n for p in ('mid','start')) else 1)"; then
  for i in $(seq 1 40); do if $P -I studies/step2_trackers.py run tapnextpp 300 >> $T 2>&1; then break; fi; echo "retry $i" >> $T; sleep 90; done
  # obs (back-projection) can also hit MemoryError: retry until every garment has both protocols (8 Dec fix)
  for i in $(seq 1 20); do
    $P -I studies/step2_trackers.py obs >> $T 2>&1
    if $P -I -c "import numpy as np,os,sys; n=[str(x) for x in np.load('experiments/vr/train_a1_subset.npz')['names']]; f=set(os.listdir('studies/results/step2')); sys.exit(0 if all(f'tapnextpp__{g}__pattern__{p}_obs.npz' in f for g in n for p in ('mid','start')) else 1)"; then break; fi
    echo "obs retry $i" >> $T; sleep 60
  done
  echo "=== A1 tracks done $(date '+%m-%d %H:%M') ===" >> $T
fi
unset STEP2_SPLIT STEP2_TEXTURES
# 3. train A1, 4. verdict A1, 5. benchmark table
$P -I studies/acc_plan.py train A1 2>&1 | grep --line-buffered -v "Warning\|self.enc" >> $L
$P -I studies/acc_plan.py verdict A1 2>&1 | grep --line-buffered -v "Warning\|self.enc" >> $L
$P -I studies/acc_plan.py bench >> $L 2>&1
echo "=== chain end $(date '+%m-%d %H:%M') ===" >> $L
