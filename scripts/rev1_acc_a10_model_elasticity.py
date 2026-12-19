"""Elasticity of the predicted power with respect to air density for the models trained on 24 months (rev1_acc_a5_elasticity.py is a
regression on the observed hours).
The trained models were not saved. The unconstrained network (NN), the selected constrained configuration of each fold (envelope
selection under rule R1) and gradient boosting (benchmark settings) are fitted again with the unchanged training code (seeds 41-45,
random_state 0), as in rev1_win_preds.py, and evaluated at the stored density multiplied by 1 +- h; the wind speed and the five context
inputs are left as stored. The IEC curve is added as a reference whose dependence on density is fixed by its density normalization.
  e = [ln P(rho (1 + h)) - ln P(rho (1 - h))] / [ln(1 + h) - ln(1 - h)],  P: seed average; hours with P < 20 kW at either density left out
Hours: normal hours with 3.5 <= v <= 25 m/s of the test quarter (primary) and of the 24-month training window (secondary).
Usage: python -I rev1_acc_a10_model_elasticity.py <work_dir> <out_dir> <cap>
Writes <out_dir>/a10_model_elasticity.csv (ranges of A5; fold-block bootstrap), a10_model_elasticity_by_bin.csv (bins of 0.5 m/s),
a10_check.csv (predictions at the stored density against work/v3/v3_preds.pkl and work/sota/sota_preds.pkl) and a10_hours.pkl."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv; W, OUT, CAP = Path(argv[1]), Path(argv[2]), int(argv[3]); sys.argv = [argv[0], argv[1], "unused", argv[3]]
import pirm_lib as L, run_v3 as V3, run_sota as RS, rev1_ret_pool as RP
sys.argv = argv
SELMAP = pickle.load(open(W / "v3/sel_map_r1.pkl", "rb"))["envelope"]; f32 = lambda x: np.asarray(x, np.float32)
HS = (.01, .02, .05); FAC = {"base": 1.}
for _h in HS: FAC[f"p{_h:g}"] = 1 + _h; FAC[f"m{_h:g}"] = 1 - _h
RANGES = [("4-8", 4, 8), ("8-10", 8, 10), ("10-11.5", 10, 11.5), ("11.5-13", 11.5, 13), ("13-16", 13, 16)]; PMIN = 20.; B = 10000

def job(a):
    fold, tid, name = a; d = V3.DATA[(fold, tid)]; tr, va = V3.subset(d, "full")
    if len(tr) < 150 or len(va) < 30: return a, None
    chk = d[d.split.isin(["validation", "test"])]                                                    # rows of the stored predictions
    ev = d[d.is_normal & d.wind_speed_mps.between(3.5, 25) & d.split.isin(["train", "test"])]
    evs = {k: ev.assign(air_density_kgm3=ev.air_density_kgm3 * f) for k, f in FAC.items()}
    if name == "IEC":
        P = {k: f32(L.iec_curve_predict(tr, x)) for k, x in evs.items()}; pc = f32(L.iec_curve_predict(tr, chk))
    elif name == "GBM":                                                                             # run_sota.gbm without the monotonicity constraint, as in rev1_win_preds.py
        from sklearn.ensemble import HistGradientBoostingRegressor
        fit = pd.concat([tr, va]); m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, min_samples_leaf=20, monotonic_cst=None,
                                                                     random_state=0).fit(RS.FEAT(fit), fit.power_kw / L.R)
        f = lambda x: np.clip(m.predict(RS.FEAT(x)), 0, 1.05) * RS.GATE(x.wind_speed_mps.to_numpy()) * L.R
        P = {k: f32(f(x)) for k, x in evs.items()}; pc = f32(f(chk))
    else:
        sp = V3.SPEC[name]; pp = {k: [] for k in FAC}; pcs = []
        for seed in V3.SEEDS:
            m, _ = V3.fit(tr, va, sp, seed)
            for k, x in evs.items(): pp[k].append(L.predict(m, x)[0])
            pcs.append(L.predict(m, chk)[0])
        P = {k: f32(np.mean(v, 0)) for k, v in pp.items()}; pc = f32(np.mean(pcs, 0))
    return a, dict(dt=ev.datetime.to_numpy(), split=ev.split.to_numpy(), v=f32(ev.wind_speed_mps), rho=f32(ev.air_density_kgm3), P=P, chk_dt=chk.datetime.to_numpy(), chk_p=pc)

def elast(P, h):
    """hourly elasticity and the mask of the hours with at least PMIN kW at both densities"""
    a, b = P[f"p{h:g}"].astype(float), P[f"m{h:g}"].astype(float); ok = (a >= PMIN) & (b >= PMIN)
    with np.errstate(divide="ignore", invalid="ignore"): e = (np.log(a) - np.log(b)) / (np.log(1 + h) - np.log(1 - h))
    return np.where(ok, e, np.nan), ok

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    U = pd.read_csv(W / "rev1/acc/a3_unit_table.csv"); U = U[(U.scenario == "full") & U.reason.isna()]; units = {(int(f), int(t)) for f, t in zip(U.fold, U.turbine)}
    assert len(units) == 69 and int(U.test_eval_h.sum()) == 86253                                   # units and hours of the 24-month row of the accuracy table
    jobs = [(f, t, c) for f in range(1, 11) for c in sorted({"NN", SELMAP.get(("full", f), "NN"), "GBM", "IEC"}) for t in range(1, 9) if (f, t) in units]
    Q = pickle.load(open(W / "v3/v3_preds.pkl", "rb")); Q.update(pickle.load(open(W / "sota/sota_preds.pkl", "rb")))
    rows, chk = [], []
    for (f, t, c), res in RP.run(job, jobs, V3.init, cap=CAP, low=CAP, every=50):
        assert res is not None, (f, t, c)
        name = c if c in ("NN", "GBM", "IEC") else "PINN"; q = Q.get((f, t, "full", "M1" if c == "IEC" else c))
        ok = q is not None and len(q[1]) == len(res["chk_p"]) and (q[0] == res["chk_dt"]).all()
        chk.append(dict(fold=f, turbine=t, config=c, model=name, stored=bool(ok), max_diff_kw=float(np.nanmax(np.abs(res["chk_p"] - q[1]))) if ok else np.nan))
        x = pd.DataFrame(dict(fold=f, turbine=t, model=name, datetime=res["dt"], split=res["split"], v=res["v"], rho=res["rho"], base=res["P"]["base"]))
        for h in HS: x[f"p{h:g}"] = res["P"][f"p{h:g}"]; x[f"m{h:g}"] = res["P"][f"m{h:g}"]; x[f"e{h:g}"] = elast(res["P"], h)[0].astype(np.float32)
        x["split"] = pd.Categorical(x.split, categories=["train", "test"]); x["model"] = pd.Categorical(x.model, categories=["NN", "PINN", "GBM", "IEC"])
        rows.append(x)
    H = pd.concat(rows, ignore_index=True); C = pd.DataFrame(chk).sort_values(["model", "fold", "turbine"]); C.to_csv(OUT / "a10_check.csv", index=False)
    H.to_pickle(OUT / "a10_hours.pkl")
    print(f"fitted {len(jobs)} models in {time.time() - t0:.0f} s; hours: test {int((H[H.model == 'NN'].split == 'test').sum())}, training {int((H[H.model == 'NN'].split == 'train').sum())}")
    assert int((H[H.model == "NN"].split == "test").sum()) == 86253
    for m, g in C.groupby("model"): print(f"  {m}: {len(g)} units, {int(g.stored.sum())} with stored predictions, largest difference at the stored density {g.max_diff_kw.max():.3g} kW")

    rng = np.random.default_rng(20261218); draws = rng.integers(0, 10, size=(B, 10)); out, bins = [], []
    def summ(g, col):
        """pooled mean of the hourly elasticities, fold-block bootstrap interval, range over folds and turbines"""
        g = g[np.isfinite(g[col])]
        if len(g) == 0: return None
        s = g.groupby("fold")[col].agg(["sum", "size"]).reindex(range(1, 11)).fillna(0); S_, N_ = s["sum"].to_numpy(), s["size"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"): bs = S_[draws].sum(1) / N_[draws].sum(1)
        ft = g.groupby("fold")[col].mean(); tt = g.groupby("turbine")[col].mean()
        return dict(n=len(g), mean=g[col].mean(), lo=np.nanquantile(bs, .025), hi=np.nanquantile(bs, .975), fold_min=ft.min(), fold_max=ft.max(), folds=len(ft), turbine_min=tt.min(), turbine_max=tt.max())
    for (m, sp), g in H.groupby(["model", "split"], observed=True):
        for lab, lo, hi in RANGES:
            r = g[(g.v >= lo) & (g.v < hi)]
            for h in HS:
                s = summ(r, f"e{h:g}")
                if s is None: continue
                k = np.isfinite(r[f"e{h:g}"]); a, b = r.loc[k, f"p{h:g}"].astype(float).sum(), r.loc[k, f"m{h:g}"].astype(float).sum()
                out.append(dict(model=m, hours="test" if sp == "test" else "training", h=h, v_range=lab, hours_in_range=len(r), **s, energy_weighted=(np.log(a) - np.log(b)) / (np.log(1 + h) - np.log(1 - h))))
        gb = g.assign(bin=np.floor(g.v * 2) / 2); gb = gb[(gb.bin >= 3.5) & (gb.bin < 16)]
        for b, r in gb.groupby("bin"):
            s = summ(r, "e0.02")
            if s is not None: bins.append(dict(model=m, hours="test" if sp == "test" else "training", v_lo=b, v_hi=b + .5, **s))
    R = pd.DataFrame(out); R.to_csv(OUT / "a10_model_elasticity.csv", index=False); pd.DataFrame(bins).to_csv(OUT / "a10_model_elasticity_by_bin.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    for hrs in ("test", "training"):
        x = R[(R.hours == hrs) & (R.h == .02)]
        print(f"\n=== elasticity of the predicted power with respect to density, h = 0.02, {hrs} hours: mean [fold-block 95 % interval]")
        print(x.assign(cell=[f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(x["mean"], x.lo, x.hi)]).pivot(index="v_range", columns="model", values="cell").reindex([r[0] for r in RANGES]).to_string())
    x = R[(R.hours == "test")]; print("\n=== sensitivity to h (test hours, mean) and energy-weighted version (h = 0.02)")
    print(x.pivot_table(index=["model", "v_range"], columns="h", values="mean").round(3).join(x[x.h == .02].set_index(["model", "v_range"]).energy_weighted.round(3)).to_string())
    print("\n=== range over the turbines and over the folds (test hours, h = 0.02)")
    print(R[(R.hours == "test") & (R.h == .02)][["model", "v_range", "n", "turbine_min", "turbine_max", "fold_min", "fold_max", "folds"]].round(2).to_string(index=False))
