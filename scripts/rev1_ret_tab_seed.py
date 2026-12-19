"""Seed-to-seed variation of the detection rate (table). Reads the detection file of the single-seed
models (rev1_ret_det.py with the methods NN-B@seed, NN-S@seed, PINN-S@seed and the ensembles NN, NN-slope, PINN).
Usage: python -I rev1_ret_tab_seed.py <det_dir> <work_dir> <out_dir>  -> seed_det.csv, seed_det_diff.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
D = pd.read_csv(Path(sys.argv[1]) / "det_r1.csv"); W, OUT = Path(sys.argv[2]), Path(sys.argv[3]); pd.set_option("display.width", 250); rng = np.random.default_rng(0)
S0 = pd.read_csv(W / "sota/det_sota_r1.csv"); SCEN = [s for s in ("w2", "m1", "m3", "m6", "m12", "full") if s in set(D.scenario)]; SEEDS = (41, 42, 43, 44, 45)
ENS = {"NN-B": "NN", "NN-S": "NN-slope", "PINN-S": "PINN"}; rows, diff = [], []
def fm(X, s, method, fault):                       # det1 per fold (derate5, or the mean of the eleven faults)
    x = X[(X.scenario == s) & (X.method == method)]; x = x if fault == "all11" else x[x.fault == fault]; return x.groupby("fold").det1.mean()
for s in SCEN:
    for fault in ("derate5", "all11"):
        per = {}
        for k, e in ENS.items():
            seeds = [fm(D, s, f"{k}@{sd}", fault) for sd in SEEDS]; v = np.array([x.mean() for x in seeds]); per[k] = seeds
            rows.append(dict(scenario=s, fault=fault, method=k, ensemble_submitted=fm(S0, s, e, fault).mean(), ensemble_this_run=fm(D, s, e, fault).mean(),
                             seed_mean=v.mean(), seed_sd=v.std(ddof=1), seed_min=v.min(), seed_max=v.max(), **{f"s{sd}": x for sd, x in zip(SEEDS, v)}))
        for a, b in (("PINN-S", "NN-S"), ("NN-S", "NN-B"), ("PINN-S", "NN-B")):
            d = np.array([(x - y).mean() for x, y in zip(per[a], per[b])]); e = (fm(D, s, ENS[a], fault) - fm(D, s, ENS[b], fault)).dropna()
            bt = [rng.choice(e.to_numpy(), len(e)).mean() for _ in range(4000)]
            diff.append(dict(scenario=s, fault=fault, compare=f"{a} - {b}", ensemble=e.mean(), ens_lo_fold=np.quantile(bt, .025), ens_hi_fold=np.quantile(bt, .975), ens_sd_between_folds=e.std(ddof=1),
                             seed_mean=d.mean(), seed_sd=d.std(ddof=1), seed_min=d.min(), seed_max=d.max(), seeds_positive=int((d > 0).sum()), **{f"s{sd}": x for sd, x in zip(SEEDS, d)}))
A, B = pd.DataFrame(rows), pd.DataFrame(diff); OUT.mkdir(parents=True, exist_ok=True); A.to_csv(OUT / "seed_det.csv", index=False); B.to_csv(OUT / "seed_det_diff.csv", index=False)
print("=== detection rate at 1 episode / 1000 h: ensemble of five seeds and single seeds"); print(A.round(3).to_string(index=False))
print("=== differences: ensemble (interval from the ten fold means) and single seeds"); print(B.round(3).to_string(index=False))
