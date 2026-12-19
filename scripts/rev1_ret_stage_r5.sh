#!/bin/bash
# Constraint settings with one month of data.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs; DROP0=$(cat results/reanalysis_A/drop_r1.txt); say() { echo "$(date +%T) $*"; }
say "R5: constraint settings, one month"
$PY scripts/rev1_ret_r5.py work $R/r5 15 > $LOG/r5_train.log 2>&1; say "R5 training: $(tail -2 $LOG/r5_train.log | tr '\n' ' ')"
DROP=$DROP0 $PY scripts/rev1_ret_tab_r5.py work $R/r5 > $LOG/r5_tables.log 2>&1; say "R5 done: $(tail -1 $LOG/r5_tables.log | cut -c1-100)"
