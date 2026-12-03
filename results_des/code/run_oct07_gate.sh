# Oct 7 as the second date, Step 1 gate, seed 0 (2026-12-01).
# Box runs: Jing's unchanged code/train_fusion.py with --second oct07. Point runs: tools/train_fusion_points.py (same as the Sept 28 runs).
# Then validation scoring (whole crown, touching crowns, copy test) of the new heads. Finished runs are skipped; rerun to resume.
cd /d/QuebecTrees
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
PY=./venv/Scripts/python.exe
box() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date '+%m-%d %T') ==="
  "$PY" -X utf8 -u "$REPO/code/train_fusion.py" --root "D:\QuebecTrees" --name "$name" "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ==="; }
pt() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date '+%m-%d %T') ==="
  "$PY" -X utf8 -u tools/train_fusion_points.py --root "D:\QuebecTrees" --name "$name" --prompt point "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ==="; }
pt  P07_taf_s0     --fusion taf    --second oct07 --seed 0
box B07_attn_s0    --fusion attn   --second oct07 --seed 0
box B07_taf_s0     --fusion taf    --second oct07 --seed 0
pt  P07_attn_s0    --fusion attn   --second oct07 --seed 0
pt  P07_taf_ms_s0  --fusion taf_ms --second oct07 --seed 0
pt  P_oct07_s0     --fusion none   --main oct07   --seed 0
echo "=== scoring start $(date '+%m-%d %T') ==="
"$PY" -X utf8 -u tools/boundary_scoring.py "$REPO" --points --only_runs --splits val \
  --runs P_sept02_s0,P_oct07_s0,P07_taf_s0,P07_attn_s0,P07_taf_ms_s0 > results/boundary_scoring_oct07_points_console.log 2>&1
echo "=== point scoring exit $? at $(date '+%m-%d %T') ==="
"$PY" -X utf8 -u tools/boundary_scoring.py "$REPO" --only_runs --splits val \
  --runs B07_attn_s0,B07_taf_s0 > results/boundary_scoring_oct07_box_console.log 2>&1
echo "=== box scoring exit $? at $(date '+%m-%d %T') ==="
