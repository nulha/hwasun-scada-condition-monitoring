#!/bin/bash
# Label variants Lminus and Lplus - reproduction check of the training script
# on the original labels (fold 1), training of both variants in one pool, check of the restricted evaluation chain on the stored
# results, evaluation of both variants under rule R1.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs
EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"
np() { if [ "$(pgrep -fc 'rev1_det_|rev1_acc_')" = "0" ]; then echo 15; else echo 11; fi; }
say() { echo "$(date +%T) $*"; }
if ! grep -qs "CHECK OK" $LOG/labels_check.log; then
  say "R2 check: fold 1 on the original labels"
  FOLDS=1 LIGHT=1 OUT=$R/labels/check $PY scripts/rev1_ret_labels_train.py 15 orig=work > $LOG/labels_check_train.log 2>&1
  $PY scripts/rev1_ret_check_labels.py work $R/labels/check/orig > $LOG/labels_check.log 2>&1
  say "R2 check: $(tail -2 $LOG/labels_check.log | tr '\n' ' ')"
  grep -q "CHECK OK" $LOG/labels_check.log || { say "R2 check failed: training not started"; exit 1; }
fi
say "R2 training (Lminus and Lplus in one pool)"
$PY scripts/rev1_ret_labels_train.py 15 Lminus=$R/labels/Lminus Lplus=$R/labels/Lplus > $LOG/labels_train.log 2>&1
say "R2 training: $(tail -1 $LOG/labels_train.log)"
$PY scripts/rev1_ret_evalcheck_make.py work $R/labels/evalcheck > $LOG/evalcheck_make.log 2>&1
n=5; [ "$(np)" = "11" ] && n=3
ev() { v=$1; V=$R/labels/$v
  DROP=$($PY scripts/rev1_ret_droplist.py $V $V/v3); echo "$DROP" > $V/drop_r1.txt
  TAG=_r1 DROP=$DROP $PY scripts/rev1_ret_evalx.py scripts/eval_v3_acc.py $V $V/v3 > $LOG/${v}_eval_v3acc.log 2>&1
  TAG=_r1 SELTAG=_r1 DROP=$DROP $PY scripts/rev1_ret_evalx.py scripts/eval_sota_acc.py $V $V/v3 $V/sota > $LOG/${v}_eval_acc.log 2>&1
  TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$DROP $PY scripts/eval_sota_det.py $V $V/v3 $V/sota $n > $LOG/${v}_eval_det.log 2>&1
  TAG=_r1 SELTAG=_r1 DROP=$DROP $PY scripts/eval_v3_det.py $V $V/v3 $n > $LOG/${v}_eval_v3det.log 2>&1
  TAG=_r1 $PY scripts/eval_v3_det_summary.py $V/v3 > $LOG/${v}_eval_v3det_summary.log 2>&1
  $PY scripts/abl_fold_ci.py $V/v3 _r1 > $LOG/${v}_eval_abl.log 2>&1
  say "$v: evaluation done, rule R1 excludes [$DROP]; $(ls $V/v3/*_r1.csv $V/sota/*_r1.csv 2>/dev/null | wc -l) result files"; }
say "R2 evaluation with $n processes per directory (evalcheck, Lminus, Lplus)"
ev evalcheck & ev Lminus & ev Lplus & wait
$PY scripts/rev1_ret_evalcheck_cmp.py work $R/labels/evalcheck > $LOG/evalcheck_cmp.log 2>&1; say "evaluation check: $(tail -1 $LOG/evalcheck_cmp.log)"
say "R2 done"
