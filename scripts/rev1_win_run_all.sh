#!/bin/bash
# D11: detection runs with the anemometer faults injected into the wind-speed input (rev1_win_run.py), all jobs in sequence
cd "$(dirname "$0")/.." || exit 1
for job in main d9 d10 att charts half compare; do
  echo "=== $job $(date +%H:%M:%S)"
  ${PYTHON:-python} -I scripts/rev1_win_run.py work work/v3 work/sota 10 work/rev1/win/det $job work/rev1/win work/rev1/det 2>&1 | grep -v "Warning\|errstate\|nanmedian\|^  "
  echo "=== $job exit ${PIPESTATUS[0]} $(date +%H:%M:%S)"
done
echo ALL DONE
