#!/bin/bash
# Accuracy and detection under the candidate unit-exclusion rules (r0 existing rule, r1 no operating hours in the training
# window, r2 earlier sensitivity, r3 without turbine T5, r4 r1 plus units without operating hours in the validation quarter) and the
# sensitivity of the matched threshold to the turbine-quarters with sustained field events (EVQ).
cd "$(dirname "$0")/../.." || exit 1
A=$1; LOG=$A/logs; mkdir -p $LOG; PY="${PYTHON:-python} -I"
EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"
TAG=_r0 $PY scripts/eval_v3_acc.py work work/v3 > $LOG/v3acc_r0.log 2>&1 &
for r in r1 r3 r4; do TAG=_$r DROP=$(cat $A/drop_$r.txt) $PY scripts/eval_v3_acc.py work work/v3 > $LOG/v3acc_$r.log 2>&1 & done
wait; echo "step 1 done $(date +%T)"
TAG=_r0 $PY scripts/eval_sota_acc.py work work/v3 work/sota > $LOG/acc_r0.log 2>&1 &
TAG=_r2 DROP=$(cat $A/drop_r2.txt) $PY scripts/eval_sota_acc.py work work/v3 work/sota > $LOG/acc_r2.log 2>&1 &
for r in r1 r3 r4; do TAG=_$r SELTAG=_$r DROP=$(cat $A/drop_$r.txt) $PY scripts/eval_sota_acc.py work work/v3 work/sota > $LOG/acc_$r.log 2>&1 & done
wait; echo "step 2 done $(date +%T)"
TAG=_r0 EVQ=$EVQ $PY scripts/eval_sota_det.py work work/v3 work/sota 8 > $LOG/det_r0.log 2>&1 &
TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$(cat $A/drop_r1.txt) $PY scripts/eval_sota_det.py work work/v3 work/sota 8 > $LOG/det_r1.log 2>&1 &
wait; echo "step 3 done $(date +%T)"
TAG=_r3 SELTAG=_r3 EVQ=$EVQ DROP=$(cat $A/drop_r3.txt) $PY scripts/eval_sota_det.py work work/v3 work/sota 8 > $LOG/det_r3.log 2>&1 &
TAG=_r4 SELTAG=_r4 EVQ=$EVQ DROP=$(cat $A/drop_r4.txt) $PY scripts/eval_sota_det.py work work/v3 work/sota 8 > $LOG/det_r4.log 2>&1 &
wait; echo "step 4 done $(date +%T)"
TAG=_r0 $PY scripts/eval_v3_det.py work work/v3 8 > $LOG/v3det_r0.log 2>&1 &
TAG=_r1 SELTAG=_r1 DROP=$(cat $A/drop_r1.txt) $PY scripts/eval_v3_det.py work work/v3 8 > $LOG/v3det_r1.log 2>&1 &
wait
$PY scripts/abl_fold_ci.py work/v3 _r0 > $LOG/abl_r0.log 2>&1; $PY scripts/abl_fold_ci.py work/v3 _r1 > $LOG/abl_r1.log 2>&1
echo "all done $(date +%T)"
