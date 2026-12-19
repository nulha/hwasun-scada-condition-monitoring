#!/bin/bash
# Final evaluation of the tuned methods: merge (LSTM and GP from this machine if they were tuned here,
# otherwise from the directory work/rev1/ret/tune_remote, where the results of the second machine are kept), in-run checks, detection benchmark with all methods, tables.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs; T=$R/tune; RM=work/rev1/ret/tune_remote
EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"; DROP0=$(cat results/reanalysis_A/drop_r1.txt); say() { echo "$(date +%T) $*"; }
say "stage B evaluation: merge, checks, detection, tables"
$PY scripts/rev1_ret_tuned_merge.py work $T $T/eval $RM > $LOG/tuned_merge_b.log 2>&1; cat $LOG/tuned_merge_b.log
$PY scripts/rev1_ret_check_tuned.py work $T $RM > $LOG/tuned_check_inrun.log 2>&1; cat $LOG/tuned_check_inrun.log
TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$DROP0 $PY scripts/rev1_ret_det.py work work/v3 $T/eval $T/eval/det 10 > $LOG/tuned_det_b.log 2>&1; say "detection: $(tail -1 $LOG/tuned_det_b.log)"
DROP=$DROP0 SELTAG=_r1 $PY scripts/rev1_ret_tab_tuned.py work $T/eval $T $T/tables > $LOG/tuned_tables_b.log 2>&1; say "tables: $(tail -1 $LOG/tuned_tables_b.log | cut -c1-80)"
say "stage B evaluation done"
