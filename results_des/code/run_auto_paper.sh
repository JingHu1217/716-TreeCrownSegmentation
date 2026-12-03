# Automatic mode for the paper (2026-12-02). Resumable: finished files are skipped; rerun to continue.
# 1) TEST tiles, once, fixed settings (tau 0.5 / stability 0.7, as validated): Sept 2 alone, Sept 28 alone, Sept 2 + Sept 28
#    (Temporal Affinity; copy test and another tile's Sept 28), 3 seeds, clicks every 1.6 m and 0.8 m.
# 2) VALIDATION: the other fusion methods (average, join, difference, attention, multi-scale, teaching loss), 3 seeds, both spacings.
cd /d/QuebecTrees
PY=./venv/Scripts/python.exe; REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"; LOG=results/auto_paper.log
runs() { for s in 0 1 2; do for h in "$@"; do printf "%s_s%s," "$h" "$s"; done; done | sed 's/,$//'; }
echo "=== test start $(date '+%m-%d %T') ===" >> $LOG
"$PY" -X utf8 -u tools/auto_dates.py "$REPO" --split test --runs "$(runs P_sept02 P_taf P_sept28)" --grids 32,16 --variants normal,dup,other 2>&1 | grep -v Warning >> $LOG
echo "=== test exit at $(date '+%m-%d %T') ===" >> $LOG
"$PY" -X utf8 -u tools/auto_dates.py "$REPO" --split val --runs "$(runs P_avg P_concat P_diff P_attn P_taf_ms P_taf_aux P_sept28)" --grids 32,16 --variants normal 2>&1 | grep -v Warning >> $LOG
echo "=== val methods exit at $(date '+%m-%d %T') ===" >> $LOG
