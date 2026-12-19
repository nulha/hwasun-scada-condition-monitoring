"""D10: the summary tables recomputed from the stored rows without the intermediate rounding.
rev1_det_d10.py and rev1_win_run.py store d10_table.csv and d10_diff.csv rounded to four decimals; printed with three or two
decimals, a value such as 0.39946 became 0.3995 and then 0.400. This script repeats the two summaries from d10_rows.csv with the
unchanged definitions (mean over the folds within a history, mean of the six histories, fold-block bootstrap with seed 0) and
writes them unrounded next to the old files. Condition: rounded to four decimals, they equal the old files.
Usage: python -I rev1_det_d10_exact.py <det_dir> [<det_dir> ...]   -> d10_table_exact.csv, d10_diff_exact.csv in each directory"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

SCEN = ("w2", "m1", "m3", "m6", "m12", "full"); DER = (.05, .10); EPS = (-.02, -.01, -.005, 0., .005, .01, .02)

def six(P, idx=None):                                    # mean over folds within a history, then over the six histories
    A = P if idx is None else P[idx]; return np.nanmean(np.nanmean(A, axis=0))

for d in sys.argv[1:]:
    OUT = Path(d); X = pd.read_csv(OUT / "d10_rows.csv")
    T = X.groupby(["method", "fault", "scenario"])["det_@1"].mean().unstack()[list(SCEN)]; T["six"] = T.mean(axis=1)
    rng = np.random.default_rng(0); out = []
    cube = {(m, fl): g.pivot(index="fold", columns="scenario", values="det_@1").reindex(index=range(1, 11), columns=list(SCEN)).to_numpy() for (m, fl), g in X.groupby(["method", "fault"])}
    BI = rng.integers(0, 10, (10000, 10))
    def ci(a, b):
        dd = six(a) - six(b); bs = np.array([six(a, i) - six(b, i) for i in BI]); pos = int(sum(np.nanmean(a[k]) > np.nanmean(b[k]) for k in range(10)))
        return dict(delta=dd, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), folds_positive=pos)
    for dv in DER:
        z = f"d{int(dv * 100)}_eps+0"
        for e in EPS:
            fl = f"d{int(dv * 100)}_eps{e * 100:+g}"
            for m in ("PINN+S", "GBM+B", "IEC+B", "NN+S"):
                if e != 0: out.append(dict(derating=dv, eps=e, compare=f"{m}: eps minus 0", a=six(cube[(m, fl)]), b=six(cube[(m, z)]), **ci(cube[(m, fl)], cube[(m, z)])))
            for m in ("GBM+B", "IEC+B", "NN+S"):
                out.append(dict(derating=dv, eps=e, compare=f"PINN+S minus {m}", a=six(cube[("PINN+S", fl)]), b=six(cube[(m, fl)]), **ci(cube[("PINN+S", fl)], cube[(m, fl)])))
    Dn = pd.DataFrame(out)
    # condition: the old files are the rounded versions of the new ones
    To = pd.read_csv(OUT / "d10_table.csv").set_index(["method", "fault"]); Tn = T.copy(); Tn.index.names = ["method", "fault"]
    dT = float((Tn.loc[To.index, To.columns].round(4) - To).abs().max().max())
    Do = pd.read_csv(OUT / "d10_diff.csv"); num = ["a", "b", "delta", "lo", "hi"]
    assert (Do[["derating", "eps", "compare"]].to_numpy() == Dn[["derating", "eps", "compare"]].round(4).to_numpy()).all()
    dD = float((Dn[num].round(4) - Do[num]).abs().to_numpy().max()); assert (Dn.folds_positive.to_numpy() == Do.folds_positive.to_numpy()).all()
    assert dT < 1e-9 and dD < 1e-9, (dT, dD)
    T.to_csv(OUT / "d10_table_exact.csv"); Dn.to_csv(OUT / "d10_diff_exact.csv", index=False)
    # what the double rounding changed at the printed precisions
    f = lambda x, nd: f"{x:.{nd}f}"
    for nd in (3, 2):
        ch = [(i, c, f(To.loc[i, c], nd), f(Tn.loc[i, c], nd)) for i in To.index for c in To.columns if f(To.loc[i, c], nd) != f(Tn.loc[i, c], nd)]
        print(f"{OUT}: d10_table, {nd} decimals: {len(ch)} of {To.size} cells differ between the rounded and the unrounded source")
        for r in ch: print("    ", r)
        chd = [(Do.loc[k, 'compare'], Do.loc[k, 'derating'], Do.loc[k, 'eps'], c, f(Do.loc[k, c], nd), f(Dn.loc[k, c], nd)) for k in Do.index for c in num if f(Do.loc[k, c], nd) != f(Dn.loc[k, c], nd)]
        print(f"{OUT}: d10_diff, {nd} decimals: {len(chd)} of {len(Do) * len(num)} values differ")
        for r in chd: print("    ", r)
    print(f"{OUT}: old files reproduced after rounding to four decimals (largest difference {max(dT, dD):.1e}); wrote d10_table_exact.csv, d10_diff_exact.csv")
