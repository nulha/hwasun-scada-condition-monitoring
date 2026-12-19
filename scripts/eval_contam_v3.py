"""Visibility of an unlabelled training-period fault. Usage: python -I eval_contam_v3.py <work_dir> <v3_dir>
visibility = sum[(y_f - p_contam) - (y - p_clean)] / sum(y_f - y) on the clean test quarter, where p_clean is the same model
family trained on clean data (v3 full-scenario 5-seed ensemble). 1 = the fault remains fully visible in the residual,
0 = the contaminated model has absorbed it as normal behaviour. Units need >= 30 affected hours in the region.
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, V = Path(sys.argv[1]), Path(sys.argv[2]); R = 2000.; rng = np.random.default_rng(0); pd.set_option("display.width", 220)
S = pd.read_pickle(W / "slim.pkl"); C = pickle.load(open(V / "contam_v3_preds.pkl", "rb")); P = pickle.load(open(V / "v3_preds.pkl", "rb"))
FAULT = {"cap90": lambda p: np.minimum(p, .9 * R), "derate5": lambda p: p * .95}
rows = []
for (f, t, k, fl, mdl), (dt, pc) in C.items():
    cl = P.get((f, t, "full", mdl))
    if cl is None: continue
    te = S[(S.fold == f) & (S.turbine_id == t) & (S.split == "test")].drop_duplicates("datetime").set_index("datetime").loc[pd.DatetimeIndex(dt)]
    pcl = pd.Series(cl[1], index=pd.DatetimeIndex(cl[0])); pcl = pcl[~pcl.index.duplicated()].reindex(te.index).to_numpy()
    y = te.power_kw.to_numpy(); yf = FAULT[fl](y); v = te.wind_speed_mps.to_numpy(); ok = np.isfinite(pcl)
    for reg, m in (("all", ok), ("rated v>11", ok & (v > 11)), ("partial v<=10", ok & (v <= 10))):
        aff = m & (y != yf)
        if aff.sum() < 30: continue
        vis = ((yf[m] - pc[m]) - (y[m] - pcl[m])).sum() / (yf[m] - y[m]).sum()
        rows.append(dict(fold=f, turbine=t, months=k, fault=fl, model=mdl, region=reg, visibility=vis,
                         nmae_clean_test_contam=np.abs(y[m] - pc[m]).mean() / R * 100, nmae_clean_test_clean=np.abs(y[m] - pcl[m]).mean() / R * 100))
D = pd.DataFrame(rows); D.to_csv(V / "contam_v3_rows.csv", index=False)
print(D.pivot_table(index=["fault", "region", "months"], columns="model", values="visibility").round(3).to_string())
out = []
for (fl, reg, k), x in D.groupby(["fault", "region", "months"]):
    pv = x.pivot_table(index=["fold", "turbine"], columns="model", values="visibility")
    for mdl in ("PINNspec(b=0.1)", "PINNspec(b=1)"):
        d = (pv[mdl] - pv["NN"]).dropna().to_numpy(); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        out.append(dict(fault=fl, region=reg, months=k, model=mdl, NN=pv["NN"].mean(), value=pv[mdl].mean(), delta=d.mean(),
                        lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), units=len(d)))
O = pd.DataFrame(out); O.to_csv(V / "contam_v3_paired.csv", index=False); print(O.round(3).to_string(index=False))
