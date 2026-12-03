# Box-prompt runs of Jing's Part A methods with her unchanged train_fusion.py (2026-11-19), so they can get
# touching-crown scores (her trained heads are not on this laptop). Finished runs are skipped; rerun to resume.
cd /d/QuebecTrees
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
PY=./venv/Scripts/python.exe
run() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date '+%m-%d %T') ==="
  "$PY" -X utf8 -u "$REPO/code/train_fusion.py" --root "D:\QuebecTrees" --name "$name" "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ==="; }
run F6_taf_s0    --fusion taf --seed 0
run F3_concat_s0 --fusion concat --seed 0
run F4_diff_s0   --fusion diff --seed 0
run F2_avg_s0    --fusion avg --seed 0
echo "=== scoring start $(date '+%m-%d %T') ==="
"$PY" -X utf8 -u tools/boundary_scoring.py "$REPO" --only_runs --runs F6_taf_s0,F3_concat_s0,F4_diff_s0,F2_avg_s0 --splits test,val > results/boundary_scoring_partA_console.log 2>&1
echo "=== scoring exit $? at $(date '+%m-%d %T') ==="
