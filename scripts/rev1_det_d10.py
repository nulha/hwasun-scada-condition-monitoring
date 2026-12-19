"""D10: derating with an assumed change of the nacelle wind-speed reading.
Usage: python -I rev1_det_d10.py <work_dir> <v3_dir> <sota_dir> <n_proc> <out_dir>
Writes d10_rows.csv (one row per fold, scenario, method and fault), d10_size.csv (mean change of the injected power implied by eps),
d10_table.csv, d10_diff.csv and d10_check.csv (eps = 0 against main_rows.csv of package DET) into <out_dir>."""
import sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.argv = sys.argv[:6] + ["d10"]                       # rev1_det_run reads argv[5] and argv[6] at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_lib as D
E, L, WIN, SCEN = D.E, D.L, D.WIN, D.SCEN
OUT = Path(sys.argv[5]); NPROC = int(sys.argv[4]); R = E.R
EPS = (-.02, -.01, -.005, 0., .005, .01, .02); DER = (.05, .10)
METHODS = [("PINN", "S"), ("PINN", "B"), ("NN", "S"), ("NN", "B"), ("GBM", "B"), ("IEC", "B")]
FAULTS = [(f"d{int(d * 100)}_eps{e * 100:+g}", "derate-wind", (d, e)) for d in DER for e in EPS]
_inject = D.inject
def inject(kind, mag, P0, v, rho, pc):
    if kind != "derate-wind": return _inject(kind, mag, P0, v, rho, pc)
    d, e = mag
    if e == 0: return _inject("derate", d, P0, v, rho, pc)
    return np.clip((1 - d) * (P0 + pc(v / (1 + e), rho) - pc(v, rho)), 0, R)
D.inject = inject

def run(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); rows, size = [], []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in METHODS:
            sc = B.get(model, scale)
            if sc is None: continue
            rows += D.chain(sc, ws, T_, PC, FAULTS, ev, dict(fold=f, scenario=s, method=f"{model}+{scale}", variant="cross+EWMA"))[0]
    for e in EPS:                                        # size of the assumption on the hours of the windows (operating range, normal)
        num = den = n = 0.
        for (i, s0) in ws:
            w = slice(s0, s0 + WIN); ok = okT0[i, w]; v = T_["v"][i, w][ok]; rho = T_["rho"][i, w][ok]
            a = PC[i + 1](v / (1 + e), rho) - PC[i + 1](v, rho); num += a.sum(); den += PC[i + 1](v, rho).sum(); n += ok.sum()
        size.append(dict(fold=f, eps=e, sum_change_kw=num, sum_curve_kw=den, hours=n))
    print("fold", f, "done", flush=True); return rows, size

def six(P, idx=None):                                    # mean over folds within a history, then over the six histories
    A = P if idx is None else P[idx]; return np.nanmean(np.nanmean(A, axis=0))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(min(NPROC, 10), initializer=D.init) as pool: res = pool.map(run, range(1, 11), chunksize=1)
    X = pd.DataFrame([r for x in res for r in x[0]]); X.to_csv(OUT / "d10_rows.csv", index=False)
    S = pd.DataFrame([r for x in res for r in x[1]]).groupby("eps")[["sum_change_kw", "sum_curve_kw", "hours"]].sum()
    S["change_pct_of_rated"] = S.sum_change_kw / S.hours / R * 100; S["change_pct_of_power"] = S.sum_change_kw / S.sum_curve_kw * 100; S.to_csv(OUT / "d10_size.csv")
    # reproduction: eps = 0 against the derating of package DET
    M = pd.read_csv(OUT / "main_rows.csv"); M = M[(M.variant == "cross+EWMA") & M.fault.isin(["derate5", "derate10"])]
    Z = X[X.fault.isin(["d5_eps+0", "d10_eps+0"])].assign(fault=lambda x: x.fault.map({"d5_eps+0": "derate5", "d10_eps+0": "derate10"}))
    C = Z.merge(M, on=["fold", "scenario", "method", "fault"], suffixes=("", "_main")); C["diff"] = (C["det_@1"] - C["det_@1_main"]).abs()
    pd.DataFrame([dict(rows=len(C), rows_d10=len(Z), max_abs_diff=C["diff"].max())]).to_csv(OUT / "d10_check.csv", index=False)
    print("check eps = 0:", len(C), "of", len(Z), "rows compared, largest difference", C["diff"].max())
    # tables
    T = X.groupby(["method", "fault", "scenario"])["det_@1"].mean().unstack()[list(SCEN)]; T["six"] = T.mean(axis=1); T.round(4).to_csv(OUT / "d10_table.csv")
    rng = np.random.default_rng(0); out = []
    cube = {(m, fl): g.pivot(index="fold", columns="scenario", values="det_@1").reindex(index=range(1, 11), columns=list(SCEN)).to_numpy() for (m, fl), g in X.groupby(["method", "fault"])}
    BI = rng.integers(0, 10, (10000, 10))
    def ci(a, b):
        d = six(a) - six(b); bs = np.array([six(a, i) - six(b, i) for i in BI]); pos = int(sum(np.nanmean(a[k]) > np.nanmean(b[k]) for k in range(10)))
        return dict(delta=d, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), folds_positive=pos)
    for d in DER:
        z = f"d{int(d * 100)}_eps+0"
        for e in EPS:
            fl = f"d{int(d * 100)}_eps{e * 100:+g}"
            for m in ("PINN+S", "GBM+B", "IEC+B", "NN+S"):
                if e != 0: out.append(dict(derating=d, eps=e, compare=f"{m}: eps minus 0", a=six(cube[(m, fl)]), b=six(cube[(m, z)]), **ci(cube[(m, fl)], cube[(m, z)])))
            for m in ("GBM+B", "IEC+B", "NN+S"):
                out.append(dict(derating=d, eps=e, compare=f"PINN+S minus {m}", a=six(cube[("PINN+S", fl)]), b=six(cube[(m, fl)]), **ci(cube[("PINN+S", fl)], cube[(m, fl)])))
    pd.DataFrame(out).round(4).to_csv(OUT / "d10_diff.csv", index=False); print("finished")
