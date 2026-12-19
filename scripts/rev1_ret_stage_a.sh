#!/bin/bash
# Stage A: tuned gradient boosting, network and deep ensemble - merge, detection benchmark, tables.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs; T=$R/tune
EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"; DROP0=$(cat results/reanalysis_A/drop_r1.txt)
say() { echo "$(date +%T) $*"; }
M="IEC:M1:binned,GBM:GBM:binned,NN:NN:binned,DE:DE:binned,DE-sigma:DE:learned,DE-slope:DE:physics,NN-slope:NN:physics,PINN:PINN-sel:physics,NN-t:NN-tuned:binned,NN-t-slope:NN-tuned:physics"
say "stage A: tuned GBM, NN, DE - merge, detection, tables"
$PY scripts/rev1_ret_tuned_merge.py work $T $T/eval > $LOG/tuned_merge_a.log 2>&1; say "merge: $(tail -1 $LOG/tuned_merge_a.log)"
RET_METHODS=$M TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$DROP0 $PY scripts/rev1_ret_det.py work work/v3 $T/eval $T/eval/det 10 > $LOG/tuned_det_a.log 2>&1; say "detection: $(tail -1 $LOG/tuned_det_a.log)"
DROP=$DROP0 SELTAG=_r1 $PY scripts/rev1_ret_tab_tuned.py work $T/eval $T $T/tables > $LOG/tuned_tables_a.log 2>&1; say "tables: $(tail -1 $LOG/tuned_tables_a.log | cut -c1-80)"
say "stage A done"
