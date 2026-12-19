"""Compares a run of rev1_ret_tune.py made with CHECK=1 (default configurations) with the stored results.
Usage: python -I rev1_ret_check_default.py <work_dir> <check_dir> <methods, comma-separated>"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, C = Path(sys.argv[1]), Path(sys.argv[2])
v = pd.read_csv(W / "v3/v3_log.csv"); s = pd.read_csv(W / "sota/sota_log.csv"); Q = pickle.load(open(W / "v3/v3_preds.pkl", "rb")); Q.update(pickle.load(open(W / "sota/sota_preds.pkl", "rb")))
rows = []
for m in sys.argv[3].split(","):
    a = pd.read_csv(C / f"{m}_log.csv"); ref = v[(v.config == "NN") & (v.kind == "main")] if m == "NN" else s[s.config == m]
    x = a.merge(ref[["fold", "turbine_id", "scenario", "test_nmae", "skipped"]], on=["fold", "turbine_id", "scenario"], suffixes=("", "_stored"))
    same_skip = bool((x.skipped.astype(bool) == x.skipped_stored.astype(bool)).all()); x = x[~x.skipped.astype(bool)]
    P = pickle.load(open(C / f"{m}_preds.pkl", "rb")); d = max(float(np.abs(P[k][1] - Q[k[:3] + (m,)][1]).max()) for k in P)
    rows.append(dict(method=m, units=len(x), scenarios=",".join(sorted(x.scenario.unique())), max_abs_diff_test_nmae_pp=float((x.test_nmae - x.test_nmae_stored).abs().max()), max_abs_diff_prediction_kw=d, skipped_equal=same_skip))
R = pd.DataFrame(rows); R.to_csv(C / "check_default.csv", index=False); print(R.to_string(index=False))
