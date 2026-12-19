#!/bin/bash
# Seed-to-seed variation of the detection rate (NN and selected PINN; one month, three months, 24 months).
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"; R=work/rev1/ret; LOG=$R/logs; EVQ="2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7"; DROP0=$(cat results/reanalysis_A/drop_r1.txt)
say() { echo "$(date +%T) $*"; }
say "R4: single-seed predictions"
$PY scripts/rev1_ret_seedpreds.py work $R/seed 15 > $LOG/seed_train.log 2>&1; say "R4 training: $(tail -2 $LOG/seed_train.log | tr '\n' ' ')"
M="NN:NN:binned,NN-slope:NN:physics,PINN:PINN-sel:physics"; for s in 41 42 43 44 45; do M="$M,NN-B@$s:NN@s$s:binned,NN-S@$s:NN@s$s:physics,PINN-S@$s:PSEL@s$s:physics"; done
RET_METHODS=$M RET_SCEN=m1,m3,full RET_PREDS=$R/seed/seed_preds.pkl TAG=_r1 SELTAG=_r1 EVQ=$EVQ DROP=$DROP0 $PY scripts/rev1_ret_det.py work work/v3 work/sota $R/seed/det 10 > $LOG/seed_det.log 2>&1
say "R4 detection: $(tail -1 $LOG/seed_det.log)"
$PY scripts/rev1_ret_tab_seed.py $R/seed/det work $R/seed > $LOG/seed_tables.log 2>&1; say "R4 done: $(tail -1 $LOG/seed_tables.log | cut -c1-100)"
