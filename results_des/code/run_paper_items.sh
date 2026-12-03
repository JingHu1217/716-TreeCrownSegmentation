# Controls and comparisons for the paper (2026-12-02).
# Waits for the Sept-2-twice training (run_taf_copy.sh), then automatic mode (outlines saved; scored on Jing's list):
#  1b  P_taf_copy (Temporal Affinity trained on Sept 2 twice), test + val
#  3   fusion methods on TEST (average, join, difference, attention, teaching loss, multi-scale)
#  4a  late fusion (P_sept02 + P_sept28 outputs averaged per click), val + test
#  4b  plain SAM decoder, Jing's tool/auto_cues.py run R0 unchanged: thresholds tuned on val, test once (1.6 m)
# then rescoring (tools/rescore_auto.py) for both splits. Finished pieces are skipped; rerun to resume.
cd /d/QuebecTrees
PY=./venv/Scripts/python.exe; REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"; LOG=results/paper_runs.log
runs() { for s in 0 1 2; do for h in "$@"; do printf "%s_s%s," "$h" "$s"; done; done | sed 's/,$//'; }
until [ -f results/P_taf_copy_s0/summary.csv ] && [ -f results/P_taf_copy_s1/summary.csv ] && [ -f results/P_taf_copy_s2/summary.csv ]; do
  if grep -q "P_taf_copy_s2 exit" $LOG 2>/dev/null; then echo "training ended without all summaries, stopping $(date '+%m-%d %T')" >> $LOG; exit 1; fi
  sleep 60; done
ad() { echo "=== auto $* start $(date '+%m-%d %T') ===" >> $LOG
  "$PY" -X utf8 -u tools/auto_dates.py "$REPO" "$@" 2>&1 | grep -v Warning >> $LOG
  echo "=== auto exit at $(date '+%m-%d %T') ===" >> $LOG; }
ad --split test --runs "$(runs P_taf_copy)" --grids 32,16 --variants normal
ad --split val  --runs "$(runs P_taf_copy)" --grids 32,16 --variants normal
ad --split test --runs "$(runs P_avg P_concat P_diff P_attn P_taf_aux P_taf_ms)" --grids 32,16 --variants normal
ad --split val  --runs "$(runs L_late)" --grids 32,16 --variants normal
ad --split test --runs "$(runs L_late)" --grids 32,16 --variants normal
if [ ! -f results/auto_cues/test_summary.csv ]; then
  echo "=== plain SAM (Jing's auto_cues.py R0, tuned on val, test once) start $(date '+%m-%d %T') ===" >> $LOG
  PYTHONPATH="$REPO/code" "$PY" -X utf8 -u jing_main/auto_cues.py --root "D:\QuebecTrees" --runs R0 2>&1 | grep -v Warning >> $LOG
  echo "=== plain SAM exit at $(date '+%m-%d %T') ===" >> $LOG; fi
for s in val test; do "$PY" -X utf8 -u tools/rescore_auto.py --split $s >> $LOG 2>&1; echo "=== rescore $s exit $? $(date '+%m-%d %T') ===" >> $LOG; done
echo "=== all done $(date '+%m-%d %T') ===" >> $LOG
