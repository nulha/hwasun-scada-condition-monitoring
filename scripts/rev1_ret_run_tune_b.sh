#!/bin/bash
# Tuning, part B: LSTM and GP for the six histories (after the label variants).
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; O=work/rev1/ret/tune; LOG=work/rev1/ret/logs; mkdir -p $O $LOG
np() { if [ "$(pgrep -fc 'rev1_det_|rev1_acc_')" = "0" ]; then echo 15; else echo 11; fi; }
SIX="w2,m1,m3,m6,m12,full"
run() { n=$(np); echo "$(date +%T) start $1 ($2) with $n workers"; $PY scripts/rev1_ret_tune.py work $O $n $1 "$2" > $LOG/tune_$1.log 2>&1; echo "$(date +%T) end $1: $(tail -1 $LOG/tune_$1.log)"; }
[ -n "$1" ] && { echo "$(date +%T) waiting for process $1"; tail --pid=$1 -f /dev/null; }
run LSTM "$SIX"
run GP "$SIX"
echo "$(date +%T) TUNE PART B DONE"
