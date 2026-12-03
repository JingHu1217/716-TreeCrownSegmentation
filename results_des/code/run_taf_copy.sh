# Capacity control (2026-12-02). Temporal Affinity decoder TRAINED with Sept 2 fed twice
# (second date = a copy of Sept 2), same recipe as P_taf (run_points.sh). Finished runs are skipped; rerun to resume.
cd /d/QuebecTrees
PY=./venv/Scripts/python.exe; LOG=results/paper_runs.log
for s in 0 1 2; do
  name=P_taf_copy_s$s
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done" >> $LOG; continue; fi
  echo "=== $name start $(date '+%m-%d %T') ===" >> $LOG
  "$PY" -X utf8 -u tools/train_fusion_points.py --root "D:\QuebecTrees" --name "$name" --prompt point --fusion taf --main sept02 --second sept02 --seed $s > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ===" >> $LOG
done
