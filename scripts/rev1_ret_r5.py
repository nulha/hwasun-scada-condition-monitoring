"""Sensitivity of the one-month result to the settings of the constraints.
Settings (one changed at a time): boundaries of the partial-load and rated regions 9/13 and 10/14 m/s instead of 10/13; weight of the Betz
term 0.03 and 0.3 instead of 0.1; kappa of the monotonicity term 0.02 and 0.1 instead of 0.05 (the term is <relu(-dp/dv)>/kappa, so that
kappa enters as the weight 0.05/kappa of the unchanged term). For each setting the four beta are retrained with the unchanged job function
of run_v3.py (5 seeds, and the 2-seed runs of the envelope selection); the network without constraints does not depend on the settings and
is taken from the stored runs. The setting "default" is run for fold 1 only, as the reproduction check against work/v3/v3_log.csv.
Usage: python -I rev1_ret_r5.py <work_dir> <out_dir> <cap>      (environment: SCEN, default m1)      -> <out_dir>/r5_log.csv, r5_check.csv
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv; W, OUT, CAP = Path(argv[1]), Path(argv[2]), int(argv[3]); sys.argv = [argv[0], argv[1], "unused", argv[3]]
import pirm_lib as L, run_v3 as V3, rev1_ret_pool as RP
sys.argv = argv; assert "rev1/ret" in str(OUT.resolve()); SCEN = os.environ.get("SCEN", "m1")
PU0, RL0 = L.PARTIAL_UPPER, L.RATED_LOWER; assert (PU0, RL0) == (10., 13.)
SET = {"default": (10., 13., None), "bound9_13": (9., 13., None), "bound10_14": (10., 14., None), "betz0.03": (10., 13., {"betz": .03}), "betz0.3": (10., 13., {"betz": .3}),
       "kappa0.02": (10., 13., {"mono": .05 / .02}), "kappa0.1": (10., 13., {"mono": .05 / .1})}
for name, (pu, rl, wts) in SET.items():
    for b in V3.BETAS: V3.SPEC[f"{V3.bn(b)}|{name}"] = dict(variant="PINNspec", beta=b, **({"wts": wts} if wts else {}))

def job(a):
    setting, f, t, b, kind = a; L.PARTIAL_UPPER, L.RATED_LOWER = SET[setting][:2]
    try: lg, _ = V3.job((f, t, SCEN, f"{V3.bn(b)}|{setting}", kind))
    finally: L.PARTIAL_UPPER, L.RATED_LOWER = PU0, RL0
    return lg | dict(setting=setting, config=V3.bn(b))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    jobs = [(st, f, t, b, k) for st in SET for f in range(1, 11) for t in range(1, 9) for b in V3.BETAS for k in ("main", "sel") if st != "default" or f == 1]
    R = pd.DataFrame(list(RP.run(job, jobs, V3.init, cap=CAP, low=min(11, CAP), every=500))); R.to_csv(OUT / "r5_log.csv", index=False)
    k = ["fold", "turbine_id", "scenario", "config", "kind"]; m = R[R.setting == "default"].merge(pd.read_csv(W / "v3/v3_log.csv"), on=k, suffixes=("", "_stored"))
    C = pd.DataFrame([dict(jobs=len(m), skipped_differs=int((m.skipped.astype(bool) != m.skipped_stored.astype(bool)).sum()),
                           max_diff_test_nmae_pp=float((m.test_nmae - m.test_nmae_stored).abs().max()), max_diff_hold_abs=float((m.hold_abs - m.hold_abs_stored).abs().max()))])
    C.to_csv(OUT / "r5_check.csv", index=False); print("default setting, fold 1, against the stored log:", C.to_dict("records")[0])
    print("finished", len(R), "jobs in", round(time.time() - t0), "s", flush=True)
