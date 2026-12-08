cd /d/Perception
until grep -q "test_fold2 tracks done" studies/test_fold2_tracks_log.txt 2>/dev/null; do sleep 60; done
L=studies/a1_tracks_log.txt; export STEP2_SPLIT=train_a1_subset STEP2_TEXTURES=pattern
echo "=== TAPNext++ on 300 training garments (A1) $(date '+%m-%d %H:%M') ===" >> $L
for i in $(seq 1 40); do if .venv/Scripts/python.exe -I studies/step2_trackers.py run tapnextpp 300 >> $L 2>&1; then break; fi; echo "retry $i" >> $L; sleep 90; done
.venv/Scripts/python.exe -I studies/step2_trackers.py obs >> $L 2>&1
echo "=== A1 tracks done $(date '+%m-%d %H:%M') ===" >> $L
