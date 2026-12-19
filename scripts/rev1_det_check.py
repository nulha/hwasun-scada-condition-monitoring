"""Reproduction check of the detection engine (rev1_det_lib.py) against the result files of the first version (rule R1).
Usage: python -I rev1_det_check.py <v3_dir> <sota_dir> <det_out_dir>   -> prints the largest absolute differences, writes repro_check.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
V, O, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); pd.set_option("display.width", 250)
M = pd.read_csv(OUT / "main_rows.csv"); A = pd.read_csv(OUT / "abl_rows.csv"); folds = sorted(M.fold.unique())
REF = pd.read_csv(O / "det_sota_r1.csv"); REF = REF[REF.fold.isin(folds)]
NAME = {"IEC+B": "IEC", "GBM+B": "GBM", "NN+B": "NN", "NN+S": "NN-slope", "PINN+S": "PINN", "PINN+B": "PINN-bin", "PINN+BW": "PINN-bin-w"}
COLS = {"det_@1": "det1", "det_cal": "det_cal", "det_@2": "det2", "far_cal": "far_cal", "det_@1_ne": "det1_ne", "det_@1x_ne": "det1x_ne", "n_win": "n_win", "hours": "hours", "h_@1": "h1", "h_@1x": "h1x"}
out = []
for mine, ref in NAME.items():
    a = M[M.method == mine].set_index(["fold", "scenario", "fault"]); b = REF[REF.method == ref].set_index(["fold", "scenario", "fault"])
    common = a.index.intersection(b.index)
    for ca, cb in COLS.items():
        d = (a.loc[common, ca] - b.loc[common, cb]).abs(); out.append(dict(file="det_sota_r1.csv", method=mine, column=cb, rows=len(common), rows_ref=len(b), max_abs_diff=d.max()))
R2 = pd.read_csv(V / "abl_v3_r1.csv"); R2 = R2[R2.fold.isin(folds)]; R2["variant"] = R2.score + "+" + R2.temporal
a = A.set_index(["fold", "scenario", "variant", "fault"]); b = R2.set_index(["fold", "scenario", "variant", "fault"]); common = a.index.intersection(b.index)
for ca, cb in (("det_@1", "det1"), ("det_cal", "det_cal"), ("det_@2", "det2"), ("far_cal", "far_cal"), ("n_win", "n_win")):
    out.append(dict(file="abl_v3_r1.csv", method="PINN+S, six variants", column=cb, rows=len(common), rows_ref=len(b), max_abs_diff=(a.loc[common, ca] - b.loc[common, cb]).abs().max()))
if (OUT / "preq.csv").exists() and len(folds) == 10:
    P = pd.read_csv(OUT / "preq.csv"); RP = pd.read_csv(O / "preq_sota_r1.csv")
    for mine, ref in NAME.items():
        a = P[P.method == mine].set_index(["fold", "scenario", "threshold"]); b = RP[RP.method == ref].set_index(["fold", "scenario", "threshold"]); common = a.index.intersection(b.index)
        for c in ("h", "episodes", "hours", "det5"): out.append(dict(file="preq_sota_r1.csv", method=mine, column=c, rows=len(common), rows_ref=len(b), max_abs_diff=(a.loc[common, c] - b.loc[common, c]).abs().max()))
C = pd.DataFrame(out); C.to_csv(OUT / "repro_check.csv", index=False)
print(C.groupby(["file", "method"]).agg(rows=("rows", "first"), rows_ref=("rows_ref", "first"), max_abs_diff=("max_abs_diff", "max")).to_string())
print("largest difference overall:", C.max_abs_diff.max())
I = pd.read_csv(OUT / "iec_check.csv"); print("IEC curve recomputed against the stored predictions: largest difference", I.max_abs_diff_kw.max(), "kW over", int(I.hours.sum()), "hours")
