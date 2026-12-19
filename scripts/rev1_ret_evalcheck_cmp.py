"""Compares the result files of the restricted evaluation chain on the stored results (directory made by
rev1_ret_evalcheck_make.py) with the files of the submitted paper (rule R1), for the rows that both contain.
Usage: python -I rev1_ret_evalcheck_cmp.py <work_dir> <check_dir>   -> <check_dir>/evalcheck.csv"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, C = Path(sys.argv[1]), Path(sys.argv[2]); rows = []
FILES = [("sota", "sota_acc_r1.csv", ["scenario", "config"]), ("sota", "sota_acc_paired_r1.csv", ["scenario", "config", "ref"]), ("sota", "det_sota_r1.csv", ["fold", "scenario", "method", "fault"]),
         ("sota", "det_sota_paired_r1.csv", ["scenario", "fault", "method"]), ("sota", "preq_sota_r1.csv", ["fold", "scenario", "method", "threshold"]),
         ("v3", "acc_v3_r1.csv", ["scenario", "config"]), ("v3", "sel_choice_r1.csv", ["scenario", "fold"]), ("v3", "det_v3_r1.csv", ["fold", "scenario", "config", "scale", "score", "temporal", "fault"]),
         ("v3", "abl_v3_r1.csv", ["fold", "scenario", "config", "scale", "score", "temporal", "fault"]), ("v3", "farm_v3_r1.csv", ["fold", "scenario", "config", "scale", "score", "temporal"]),
         ("v3", "det_v3_paired_r1.csv", ["scenario", "ref", "metric"]), ("v3", "abl_v3_paired_r1.csv", ["scenario", "compare", "fault"]), ("v3", "abl_v3_paired_fold_r1.csv", ["compare", "fault"])]
for sub, name, keys in FILES:
    if not (C / sub / name).exists(): rows.append(dict(file=name, rows_check=0, note="missing")); continue
    a = pd.read_csv(C / sub / name); b = pd.read_csv(W / sub / name); m = a.merge(b, on=keys, suffixes=("", "_stored")); worst, col, txt = 0., "", 0
    for c in a.columns:
        if c in keys or c + "_stored" not in m: continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = m[c].to_numpy(float), m[c + "_stored"].to_numpy(float); d = np.where(np.isnan(x) & np.isnan(y), 0., np.abs(x - y)); d = np.where(np.isnan(d), np.inf, d)
            if len(d) and d.max() > worst: worst, col = float(d.max()), c
        else: txt += int((m[c].astype(str) != m[c + "_stored"].astype(str)).sum())
    rows.append(dict(file=name, rows_check=len(a), rows_stored=len(b), rows_matched=len(m), max_abs_diff=worst, column=col, text_mismatches=txt))
a = pickle.load(open(C / "v3/sel_map_r1.pkl", "rb"))["envelope"]; b = pickle.load(open(W / "v3/sel_map_r1.pkl", "rb"))["envelope"]
rows.append(dict(file="sel_map_r1.pkl", rows_check=len(a), rows_stored=len(b), rows_matched=sum(k in b for k in a), max_abs_diff=0., text_mismatches=sum(a[k] != b.get(k) for k in a)))
a = (C / "drop_r1.txt").read_text().strip(); b = (W.parent / "results/reanalysis_A/drop_r1.txt").read_text().strip()
rows.append(dict(file="drop_r1.txt", rows_check=1, rows_stored=1, rows_matched=1, max_abs_diff=0., text_mismatches=int(a != b)))
R = pd.DataFrame(rows); R.to_csv(C / "evalcheck.csv", index=False); pd.set_option("display.width", 250); print(R.to_string(index=False))
ok = (R.rows_matched == R.rows_check).all() and (R.text_mismatches == 0).all()
print("EVALCHECK", "structure OK" if ok else "STRUCTURE MISMATCH", "| largest numeric difference", R.max_abs_diff.max())
