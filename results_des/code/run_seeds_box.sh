# Box-prompt seed runs with Jing's unchanged train_fusion.py (2026-11-18). Finished runs are skipped; rerun to resume.
# Purpose: is attention's gain over Sept 2 alone larger than the spread between training runs?
cd /d/QuebecTrees
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
PY=./venv/Scripts/python.exe
run() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date +%T) ==="
  "$PY" -X utf8 -u "$REPO/code/train_fusion.py" --root "D:\QuebecTrees" --name "$name" "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date +%T) ==="; }
run B1_sept02_s0 --fusion none --seed 0
run F5_attn_s1 --fusion attn --seed 1
run B1_sept02_s1 --fusion none --seed 1
run F5_attn_s2 --fusion attn --seed 2
run B1_sept02_s2 --fusion none --seed 2
