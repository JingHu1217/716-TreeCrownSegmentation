# Oct 7 gate follow-up (2026-12-01): seed 0 was close, so seeds 1-2 of the point Temporal Affinity head with Oct 7
# (the only head where Oct 7 lowered spill below Sept 28's by more than the seed spread). Resumable: rerun to continue.
cd /d/QuebecTrees
LOG=results/oct07_chain.log
PY=./venv/Scripts/python.exe
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
for s in 1 2; do
  name=P07_taf_s$s
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done" >> $LOG; continue; fi
  echo "=== $name start $(date '+%m-%d %T') ===" >> $LOG
  "$PY" -X utf8 -u tools/train_fusion_points.py --root "D:\QuebecTrees" --name "$name" --prompt point --fusion taf --second oct07 --seed $s > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ===" >> $LOG
done
"$PY" -X utf8 -u tools/boundary_scoring.py "$REPO" --points --only_runs --splits val --runs P07_taf_s1,P07_taf_s2 > results/boundary_scoring_oct07_seeds_console.log 2>&1
echo "=== seed scoring exit $? at $(date '+%m-%d %T') ===" >> $LOG
