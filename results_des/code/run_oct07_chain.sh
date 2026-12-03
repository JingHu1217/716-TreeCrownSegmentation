# Waits for the Oct 7 download to finish cleanly, then: tiles + alignment + features + plain SAM + figure (add_date.py),
# then the Step 1 gate queue (run_oct07_gate.sh). 2026-12-01. Everything is resumable: rerun this script.
cd /d/QuebecTrees
LOG=results/oct07_chain.log
REPO="${TREECROWN_REPO:?set TREECROWN_REPO to the repository folder}"
until grep -q "^exit " raw/download_2021-10-07.log 2>/dev/null; do sleep 60; done
if ! grep -q "^exit 0" raw/download_2021-10-07.log; then echo "download failed, stopping $(date '+%m-%d %T')" >> $LOG; exit 1; fi
echo "=== add_date start $(date '+%m-%d %T') ===" >> $LOG
./venv/Scripts/python.exe -X utf8 -u tools/add_date.py "$REPO" 2021-10-07 oct07 > results/add_date_oct07_console.log 2>&1
rc=$?; echo "=== add_date exit $rc at $(date '+%m-%d %T') ===" >> $LOG
[ $rc -eq 0 ] || exit 1
# stop rule (task step 0): Oct 7 shift against Sept 2 much larger than Sept 28's, or Oct 7 missing on some tile
./venv/Scripts/python.exe -c "
import pandas as pd, sys
a = pd.read_csv(r'results\date_oct07\alignment.csv'); m = a.groupby('zone').oct07_shift_cm.median(); low = int((a.valid_frac_new < 0.9).sum())
print('median shift cm per zone', m.round(1).to_dict(), '| tiles with <90% Oct 7 pixels', low)
sys.exit(0 if (m <= 20).all() and low == 0 else 3)" >> $LOG 2>&1
if [ $? -ne 0 ]; then echo "STOP: alignment or coverage check failed, gate not started (tell Des) $(date '+%m-%d %T')" >> $LOG; exit 1; fi
bash tools/run_oct07_gate.sh >> $LOG 2>&1
echo "=== chain done $(date '+%m-%d %T') ===" >> $LOG
