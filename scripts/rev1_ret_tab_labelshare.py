"""Which hours change their label in the variants (by split and wind-speed range).
Usage: python -I rev1_ret_tab_labelshare.py <work_dir> <labels_dir>   -> <labels_dir>/label_change_by_wind.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
W, D = Path(sys.argv[1]), Path(sys.argv[2]); S = pd.read_pickle(W / "slim.pkl"); k = ["fold", "turbine_id", "datetime", "split"]; rows = []
bins = [0, 3.5, 6, 9, 12, 25.0001]; lab = ["0-3.5", "3.5-6", "6-9", "9-12", "12-25"]
for name in ("Lminus", "Lplus"):
    V = pd.read_pickle(D / name / "slim.pkl"); assert (V[k].to_numpy() == S[k].to_numpy()).all(); b = pd.cut(S.wind_speed_mps, bins, labels=lab, right=False)
    add = (~S.is_normal & V.is_normal).to_numpy(); rem = (S.is_normal & ~V.is_normal).to_numpy()
    for sp in ("train", "validation", "test"):
        for w in lab + ["all"]:
            m = ((S.split == sp) & ((b == w) if w != "all" else True)).to_numpy(); n0 = int((m & S.is_normal.to_numpy()).sum())
            rows.append(dict(labels=name, split=sp, wind_range=w, hours=int(m.sum()), normal_original=n0, normal_variant=int((m & V.is_normal.to_numpy()).sum()), added=int((m & add).sum()), removed=int((m & rem).sum()),
                             added_pct_of_original_normal=round((m & add).sum() / max(n0, 1) * 100, 2), removed_pct_of_original_normal=round((m & rem).sum() / max(n0, 1) * 100, 2)))
R = pd.DataFrame(rows); R.to_csv(D / "label_change_by_wind.csv", index=False); pd.set_option("display.width", 250); print(R[R.split != "validation"].to_string(index=False))
