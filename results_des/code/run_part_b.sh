#!/bin/bash
# Part B training runs (same commands as PART_B_GROUPMATE.bat, local paths). Skips a run whose summary.csv exists.
cd /d/QuebecTrees
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
PY=./venv/Scripts/python.exe
run() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date +%T) ==="
  "$PY" -X utf8 -u "$REPO/code/train_fusion.py" --root "D:\QuebecTrees" --name "$name" "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date +%T) ==="; }
run F5_attn --fusion attn
run F6b_taf_aux --fusion taf --aux 0.1
run F7_taf_ms --fusion taf_ms
