# Point-prompt training, all methods x 3 seeds (2026-11-18). Finished runs are skipped; rerun to resume.
# Trainer: tools/train_fusion_points.py (generated from Jing's train_fusion.py; only change is --prompt point).
cd /d/QuebecTrees
PY=./venv/Scripts/python.exe
run() { name=$1; shift
  if [ -f "results/$name/summary.csv" ]; then echo "$name: already done"; return; fi
  echo "=== $name start $(date '+%m-%d %T') ==="
  "$PY" -X utf8 -u tools/train_fusion_points.py --root "D:\QuebecTrees" --name "$name" --prompt point "$@" > "results/${name}_console.log" 2>&1
  echo "=== $name exit $? at $(date '+%m-%d %T') ==="; }
for s in 0 1 2; do
  run P_sept02_s$s  --fusion none --seed $s
  run P_attn_s$s    --fusion attn --seed $s
  run P_taf_aux_s$s --fusion taf --aux 0.1 --seed $s
  run P_taf_s$s     --fusion taf --seed $s
  run P_taf_ms_s$s  --fusion taf_ms --seed $s
  run P_concat_s$s  --fusion concat --seed $s
  run P_diff_s$s    --fusion diff --seed $s
  run P_avg_s$s     --fusion avg --seed $s
  run P_sept28_s$s  --fusion none --main sept28 --seed $s
done
