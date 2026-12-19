"""Compares a smoke run of the unchanged run_v3.py / run_sota.py (two units) with the stored logs.
Usage: python -I rev1_ret_check_smoke.py <work_dir> <smoke_dir>"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, C = Path(sys.argv[1]), Path(sys.argv[2]); rows = []
for name, sub in (("v3", "v3"), ("sota", "sota")):
    a = pd.read_csv(C / f"{name}_log_smoke.csv"); b = pd.read_csv(W / sub / f"{name}_log.csv"); k = ["fold", "turbine_id", "scenario", "config", "kind"]
    m = a.merge(b, on=k, suffixes=("", "_stored")); m = m[~m.skipped.astype(bool)]; x = m.dropna(subset=["test_nmae", "test_nmae_stored"])
    P = pickle.load(open(C / f"{name}_preds_smoke.pkl", "rb")); Q = pickle.load(open(W / sub / f"{name}_preds.pkl", "rb"))
    rows.append(dict(run=name, jobs=len(m), with_test_nmae=len(x), max_abs_diff_test_nmae_pp=float((x.test_nmae - x.test_nmae_stored).abs().max()),
                     max_abs_diff_prediction_kw=max(float(np.nanmax(np.abs(P[q][1] - Q[q][1]))) for q in P if q in Q), sel_hold_abs_diff=float((m.hold_abs - m.hold_abs_stored).abs().max()) if "hold_abs" in m else np.nan))
R = pd.DataFrame(rows); R.to_csv(C / "check_smoke.csv", index=False); print(R.to_string(index=False)); print("SMOKE", "OK" if (R.max_abs_diff_prediction_kw < 1e-3).all() else "MISMATCH", R.max_abs_diff_prediction_kw.max())
