#!/bin/bash
# Chain of the stages: tuned GBM/NN/DE -> label variants -> LSTM and GP tuning
# (local unless the marker work/rev1/ret/tune/REMOTE_LSTM_GP exists) -> seed variation -> constraint settings.
# Usage: rev1_ret_chain.sh [pid to wait for]. The stage scripts are read when their turn comes.
cd "$(dirname "$0")/.." || exit 1
T=work/rev1/ret/tune; say() { echo "$(date +%T) $*"; }
[ -n "$1" ] && { say "chain: waiting for process $1"; tail --pid=$1 -f /dev/null; }
bash scripts/rev1_ret_stage_a.sh
bash scripts/rev1_ret_stage_r2.sh
if [ -e $T/REMOTE_LSTM_GP ]; then say "marker REMOTE_LSTM_GP exists: LSTM and GP are tuned on the second machine, not here"
else say "no marker REMOTE_LSTM_GP: LSTM and GP are tuned here"; bash scripts/rev1_ret_run_tune_b.sh; fi
for st in r4 r5; do
  if [ -f scripts/rev1_ret_stage_$st.sh ]; then bash scripts/rev1_ret_stage_$st.sh; else say "stage $st: no script"; fi
done
say "CHAIN DONE"
