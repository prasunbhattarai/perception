#!/bin/sh
# Gap round, GPU chain (one job at a time): model rollouts on test_all, then Tops (first 70).
cd /d/Perception
for s in test_all; do
  ND_SPLIT=$s .venv/Scripts/python.exe -I studies/nd_shrink.py > studies/nd_shrink_${s}_log.txt 2>&1
  ND_SPLIT=$s .venv/Scripts/python.exe -I studies/nd_revealed.py > studies/nd_revealed_${s}_log.txt 2>&1
  ND_SPLIT=$s .venv/Scripts/python.exe -I studies/nd_task.py > studies/nd_task_${s}_log.txt 2>&1
done
ND_SPLIT=train_top .venv/Scripts/python.exe -I studies/nd_shrink.py 70 > studies/nd_shrink_train_top_log.txt 2>&1
ND_SPLIT=train_top .venv/Scripts/python.exe -I studies/nd_revealed.py 70 > studies/nd_revealed_train_top_log.txt 2>&1
echo GPU_CHAIN_DONE
