#!/bin/bash
# Retraining and evaluation with alternative labels (Lminus, Lplus).
# The training and evaluation scripts are used unchanged; only the work directory (slim.pkl) differs.
# Usage: rev1_ret_run_labels.sh <variant> [<variant> ...]   (worker processes: 11 while a rev1_det_* or rev1_acc_* job runs, otherwise 15)
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs; mkdir -p $LOG
EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"
np() { if [ "$(pgrep -fc 'rev1_det_|rev1_acc_')" = "0" ]; then echo 15; else echo 11; fi; }
if [ ! -f $R/smoke/v3_log_smoke.csv ]; then      # unchanged scripts on the original labels, two units: must reproduce the stored logs
  mkdir -p $R/smoke; $PY scripts/run_v3.py work $R/smoke 8 smoke > $LOG/smoke_v3.log 2>&1; $PY scripts/run_sota.py work $R/smoke 8 smoke > $LOG/smoke_sota.log 2>&1
  $PY scripts/rev1_ret_check_smoke.py work $R/smoke > $LOG/smoke_check.log 2>&1; echo "$(date +%T) smoke check: $(tail -1 $LOG/smoke_check.log)"
fi
for v in "$@"; do
  V=$R/labels/$v; n=$(np); echo "$(date +%T) $v: run_v3 with $n workers"
  $PY scripts/run_v3.py $V $V/v3 $n > $LOG/${v}_v3.log 2>&1; echo "$(date +%T) $v: $(tail -1 $LOG/${v}_v3.log)"
  n=$(np); echo "$(date +%T) $v: run_sota with $n workers"
  $PY scripts/run_sota.py $V $V/sota $n > $LOG/${v}_sota.log 2>&1; echo "$(date +%T) $v: $(tail -1 $LOG/${v}_sota.log)"
  DROP=$($PY scripts/rev1_ret_droplist.py $V $V/v3); echo "$DROP" > $V/drop_r1.txt; echo "$(date +%T) $v: rule R1 excludes $DROP"
  TAG=_r1 DROP=$DROP $PY scripts/eval_v3_acc.py $V $V/v3 > $LOG/${v}_eval_v3acc.log 2>&1
  TAG=_r1 SELTAG=_r1 DROP=$DROP $PY scripts/eval_sota_acc.py $V $V/v3 $V/sota > $LOG/${v}_eval_acc.log 2>&1
  TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$DROP $PY scripts/eval_sota_det.py $V $V/v3 $V/sota 10 > $LOG/${v}_eval_det.log 2>&1
  TAG=_r1 SELTAG=_r1 DROP=$DROP $PY scripts/eval_v3_det.py $V $V/v3 10 > $LOG/${v}_eval_v3det.log 2>&1
  TAG=_r1 $PY scripts/eval_v3_det_summary.py $V/v3 > $LOG/${v}_eval_v3det_summary.log 2>&1
  $PY scripts/abl_fold_ci.py $V/v3 _r1 > $LOG/${v}_eval_abl.log 2>&1
  echo "$(date +%T) $v: evaluation done ($(tail -1 $LOG/${v}_eval_det.log); $(ls $V/v3/*_r1.csv $V/sota/*_r1.csv 2>/dev/null | wc -l) result files)"
done
echo "$(date +%T) LABELS ALL DONE"
