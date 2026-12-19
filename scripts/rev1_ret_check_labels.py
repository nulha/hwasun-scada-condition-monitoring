"""Reproduction check of rev1_ret_labels_train.py. A run on the ORIGINAL labels (one fold) is compared
with the stored logs and predictions of the submitted results (work/v3, work/sota).
Usage: python -I rev1_ret_check_labels.py <work_dir> <check_root>      -> <check_root>/check_labels.csv, last line CHECK OK / CHECK MISMATCH"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, C = Path(sys.argv[1]), Path(sys.argv[2]); rows = []; k = ["fold", "turbine_id", "scenario", "config", "kind"]
for name in ("v3", "sota"):
    a = pd.read_csv(C / name / f"{name}_log.csv"); b = pd.read_csv(W / name / f"{name}_log.csv"); m = a.merge(b, on=k, how="left", suffixes=("", "_stored"), indicator=True)
    P = pickle.load(open(C / name / f"{name}_preds.pkl", "rb")); Q = pickle.load(open(W / name / f"{name}_preds.pkl", "rb"))
    for (cfg, kind), g in m.groupby(["config", "kind"]):
        run = g[~g.skipped.astype(bool)]; keys = [q for q in P if q[3] == cfg and kind == "main"]
        def dmax(j):                                   # largest absolute difference of array j over the predictions of this configuration (NaN where both are NaN)
            v = [np.abs(np.asarray(P[q][j], float) - np.asarray(Q[q][j], float)) for q in keys if q in Q and len(P[q]) > j]; v = np.concatenate(v) if v else np.array([np.nan])
            return float(np.nanmax(v)) if np.isfinite(v).any() else np.nan
        rows.append(dict(run=name, config=cfg, kind=kind, jobs=len(g), not_in_stored=int((g._merge != "both").sum()), skipped=int(g.skipped.astype(bool).sum()),
                         skipped_differs=int((g.skipped.astype(bool) != g.skipped_stored.astype(bool)).sum()),
                         max_diff_test_nmae_pp=float((run.test_nmae - run.test_nmae_stored).abs().max()) if "test_nmae" in run else np.nan,
                         max_diff_hold_abs=float((run.hold_abs - run.hold_abs_stored).abs().max()) if "hold_abs" in run else np.nan,
                         preds=len(keys), preds_missing_in_stored=sum(q not in Q for q in keys), max_diff_prediction=dmax(1), max_diff_slope_or_error=dmax(2), max_diff_scale=dmax(3)))
R = pd.DataFrame(rows); R.to_csv(C / "check_labels.csv", index=False); pd.set_option("display.width", 250); print(R.to_string(index=False))
num = R[["max_diff_test_nmae_pp", "max_diff_hold_abs", "max_diff_prediction", "max_diff_slope_or_error", "max_diff_scale"]].max().max()
bad = R.not_in_stored.sum() + R.skipped_differs.sum() + R.preds_missing_in_stored.sum()
print(f"jobs {R.jobs.sum()}, predictions {R.preds.sum()}, largest difference of any compared number {num:.3g}, structural mismatches {bad}")
print("CHECK OK" if num < 1e-3 and bad == 0 else "CHECK MISMATCH")
