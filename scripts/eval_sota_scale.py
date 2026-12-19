"""Calibration of the residual scales on the test quarter: robust standard deviation of the standardised residual by wind-speed bin
(median over fold-turbine units, as in fig 5 of make_paper_figs.py), overall, and the share of hours with |z| > 3.
Usage: python -I eval_sota_scale.py <work_dir> <v3_dir> <sota_dir>
Scales: binned, slope-based and slope-based with curvature or turbulence term for the proposed model; predictive scale of the deep ensemble and of the
Gaussian process. Writes scale_sota.csv and scale_sota_pars.csv into <sota_dir>.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import eval_sota_det as D
E, L, O = D.E, D.L, D.O
VAR = [("PINN binned", "PINN-sel", "binned"), ("PINN slope", "PINN-sel", "physics"), ("PINN slope+curvature", "PINN-sel", "physics2"),
       ("PINN slope+turbulence", "PINN-sel", "physics3"), ("DE predictive", "DE", "learned"), ("GP predictive", "GP", "learned")]
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

if __name__ == "__main__":
    D.init(); rows, pars = [], []
    for s in ("m1", "full"):
        for f in range(1, 11):
            G = E.fold_grids(f); T_ = G["test"]
            for name, cfg, kind in VAR:
                g = lambda k, sp: E.pgrid(f, s, cfg, G[sp]["times"], k); PV, PT = g(1, "validation"), g(1, "test")
                if kind == "learned": sc = D.Learned(G, PV, PT, g(3, "validation"), g(3, "test"))
                elif kind in ("physics2", "physics3"): sc = D.Curved(G, PV, PT, g(2, "validation"), g(2, "test"), 2 * (kind == "physics3"))
                else: sc = E.Scorer(G, PV, PT, g(2, "validation"), g(2, "test"), kind)
                for i in range(8):
                    m = sc.okT[i]; rows.append(pd.DataFrame({"scenario": s, "scale": name, "fold": f, "turbine": i + 1, "v": T_["v"][i][m], "z": sc.zT[i][m]}))
                if kind in ("physics2", "physics3"): pars += [dict(scenario=s, scale=name, fold=f, turbine=i + 1, a=sc.par[i, 1], b=sc.par[i, 2], c=sc.par[i, 3]) for i in range(8)]
    Z = pd.concat(rows, ignore_index=True); Z["b"] = np.floor(Z.v).clip(upper=14); pd.set_option("display.width", 250); out = []
    for s, zs in Z.groupby("scenario"):
        u = zs.groupby(["scale", "fold", "turbine", "b"]).z.agg(n="size", sd=rs); u = u[u.n >= 30]
        g = u.groupby(["scale", "b"]).sd.agg(units="size", sd="median"); g = g[g.units >= 10].sd.unstack("b")
        tot = zs.groupby(["scale", "fold", "turbine"]).z.agg(n="size", sd=rs); tot = tot[tot.n >= 100].groupby("scale").sd.median()
        tail = zs.groupby("scale").z.apply(lambda x: (x.abs() > 3).mean() * 100)
        g["all"], g["tail3_pct"] = tot, tail; g = g.loc[[v[0] for v in VAR]]; print("===", s); print(g.round(2).to_string()); out.append(g.assign(scenario=s).reset_index())
    pd.concat(out).to_csv(O / "scale_sota.csv", index=False); PR = pd.DataFrame(pars); PR.to_csv(O / "scale_sota_pars.csv", index=False)
    print("=== fitted parameters (median over folds and turbines; share with c = 0)"); print(PR.groupby(["scenario", "scale"]).agg(a=("a", "median"), b=("b", "median"), c=("c", "median"), c0=("c", lambda x: (x == 0).mean())).round(4).to_string())
