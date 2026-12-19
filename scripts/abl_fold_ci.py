"""Fold-level confidence intervals for the ablation of score and accumulation pooled over the training histories.

The paired differences are averaged over the six histories within each fold and the ten fold means are resampled, which matches
the statement of the manuscript that detection rates are compared over the folds (the rows of one fold share the test quarter).
Usage: python abl_fold_ci.py <v3_dir> [tag]   ->  <v3_dir>/abl_v3_paired_fold[tag].csv
"""
import sys, pathlib
import numpy as np, pandas as pd

V = pathlib.Path(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else ""; rng = np.random.default_rng(0)

def boot(d, n=4000):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975), int((d > 0).sum()), len(d)

A = pd.read_csv(V / f"abl_v3{TAG}.csv"); A["variant"] = A.score + "+" + A.temporal
out = []
for va, vb in (("cross+EWMA", "cross+INST"), ("cross+EWMA", "own+EWMA"), ("cross+CUSUM", "cross+EWMA"), ("cross+EWMA", "own+INST")):
    for fl in ("derate3", "derate5", "derate10"):
        a = A[(A.variant == va) & (A.fault == fl)].set_index(["scenario", "fold"]).det1; b = A[(A.variant == vb) & (A.fault == fl)].set_index(["scenario", "fold"]).det1
        d = (a - b).dropna(); f = d.groupby("fold").mean(); m, lo, hi, nb, n = boot(f)
        out.append(dict(compare=f"{va} vs {vb}", fault=fl, a=a.mean(), b=b.mean(), delta=d.mean(), delta_fold_mean=m, lo=lo, hi=hi, folds_better=nb, n_folds=n, rows=len(d)))
R = pd.DataFrame(out); R.to_csv(V / f"abl_v3_paired_fold{TAG}.csv", index=False); print(R.round(3).to_string(index=False))
