#!/bin/bash
# Tuning, part A: waits for the running tuning of gradient boosting,
# then tunes the network and the deep ensemble. LSTM and GP follow after the label variants (rev1_ret_run_tune_b.sh).
# Worker processes: 11 while a rev1_det_* or rev1_acc_* job runs, otherwise 15.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; O=work/rev1/ret/tune; LOG=work/rev1/ret/logs; mkdir -p $O $LOG
np() { if [ "$(pgrep -fc 'rev1_det_|rev1_acc_')" = "0" ]; then echo 15; else echo 11; fi; }
run() { n=$(np); echo "$(date +%T) start $1 ($2) with $n workers"; $PY scripts/rev1_ret_tune.py work $O $n $1 "$2" > $LOG/tune_$1.log 2>&1; echo "$(date +%T) end $1: $(tail -1 $LOG/tune_$1.log)"; }
[ -n "$1" ] && { echo "$(date +%T) waiting for process $1 (GBM)"; tail --pid=$1 -f /dev/null; echo "$(date +%T) end GBM: $(tail -1 $LOG/tune_GBM.log)"; }
run NN ""
run DE ""
echo "$(date +%T) TUNE PART A DONE"
