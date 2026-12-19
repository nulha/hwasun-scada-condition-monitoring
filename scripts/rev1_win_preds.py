"""D11: predictions at a changed wind-speed input.
The trained models of the submitted runs were not saved. The network (NN), the selected constrained configuration (envelope
selection under rule R1) and gradient boosting (GBM) are therefore fitted again with the unchanged training code (seeds 41-45 for
the networks, random_state 0 for gradient boosting) and evaluated on the validation and test quarters at the stored wind speed
("base") and at the changed wind speeds of rev1_win_pert.py; the other six inputs are left as stored.
Usage: python -I rev1_win_preds.py <work_dir> <out_dir> <cap>      (environment: SCEN, FOLDS)
Writes <out_dir>/win_preds_f<fold>.pkl {(turbine, scenario, "NN" | "PINN" | "GBM"): dict(dt, P={key: kW}, S={key: kW per m/s})},
win_preds_log.csv and win_preds_check.csv (prediction and slope at the stored wind speed against work/v3/v3_preds.pkl and
work/sota/sota_preds.pkl).
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv; W, OUT, CAP = Path(argv[1]), Path(argv[2]), int(argv[3]); sys.argv = [argv[0], argv[1], "unused", argv[3]]
import pirm_lib as L, run_v3 as V3, run_sota as RS, rev1_ret_pool as RP
from rev1_win_pert import VFUN, KEYS
sys.argv = argv; assert "rev1/win" in str(OUT.resolve())
SCEN = os.environ.get("SCEN", "w2,m1,m3,m6,m12,full").split(","); FOLDS = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]
SELMAP = pickle.load(open(W / "v3/sel_map_r1.pkl", "rb"))["envelope"]; f32 = lambda x: np.asarray(x, np.float32)

def job(a):
    fold, tid, scen, name = a; d = V3.DATA[(fold, tid)]; tr, va = V3.subset(d, scen)
    if len(tr) < 150 or len(va) < 30: return a, None
    ev = d[d.split.isin(["validation", "test"])]; evs = {k: ev.assign(wind_speed_mps=f(ev.wind_speed_mps)) for k, f in VFUN.items()}
    if name == "GBM":                                                     # run_sota.gbm (no monotonicity constraint), keeping the fitted model
        from sklearn.ensemble import HistGradientBoostingRegressor
        fit = pd.concat([tr, va]); m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, min_samples_leaf=20, monotonic_cst=None,
                                                                     random_state=0).fit(RS.FEAT(fit), fit.power_kw / L.R)
        f = lambda x: np.clip(m.predict(RS.FEAT(x)), 0, 1.05) * RS.GATE(x.wind_speed_mps.to_numpy()) * L.R
        P = {k: f32(f(x)) for k, x in evs.items()}; S = {k: f32(RS.fd_slope(f, x)) for k, x in evs.items()}
    else:
        sp = V3.SPEC[name]; pp = {k: [] for k in KEYS}; ss = {k: [] for k in KEYS}
        for seed in V3.SEEDS:
            m, _ = V3.fit(tr, va, sp, seed)
            for k, x in evs.items(): p, s = L.predict(m, x); pp[k].append(p); ss[k].append(s)
        P = {k: f32(np.mean(v, 0)) for k, v in pp.items()}; S = {k: f32(np.mean(v, 0)) for k, v in ss.items()}
    return a, dict(dt=ev.datetime.to_numpy(), P=P, S=S)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); heavy = {"full": 0, "m12": 1, "m6": 2, "m3": 3, "m1": 4, "w2": 5}
    jobs = sorted([(f, t, s, c) for s in SCEN for f in FOLDS for c in sorted({"NN", SELMAP.get((s, f), "NN"), "GBM"}) for t in range(1, 9)], key=lambda j: (heavy[j[2]], j[3] == "GBM"))
    store = {f: {} for f in FOLDS}; logs, chk, t0 = [], [], time.time(); Q = pickle.load(open(W / "v3/v3_preds.pkl", "rb")); Q.update(pickle.load(open(W / "sota/sota_preds.pkl", "rb")))
    for (f, t, s, c), res in RP.run(job, jobs, V3.init, cap=CAP, low=min(11, CAP), every=200):
        if res is None: logs.append(dict(fold=f, turbine_id=t, scenario=s, config=c, skipped=True)); continue
        for n in ["GBM"] * (c == "GBM") + ["NN"] * (c == "NN") + ["PINN"] * (c == SELMAP.get((s, f), "NN")): store[f][(t, s, n)] = res
        logs.append(dict(fold=f, turbine_id=t, scenario=s, config=c, skipped=False, rows=len(res["dt"]))); q = Q.get((f, t, s, c)); ok = q is not None and len(q[1]) == len(res["dt"])
        chk.append(dict(fold=f, turbine_id=t, scenario=s, config=c, stored=bool(ok), max_diff_prediction_kw=float(np.nanmax(np.abs(res["P"]["base"] - q[1]))) if ok else np.nan,
                        max_diff_slope=float(np.nanmax(np.abs(res["S"]["base"] - q[2]))) if ok else np.nan, same_hours=bool(ok and (res["dt"] == q[0]).all())))
    for f in FOLDS: pickle.dump(store[f], open(OUT / f"win_preds_f{f}.pkl", "wb"))
    pd.DataFrame(logs).to_csv(OUT / "win_preds_log.csv", index=False); C = pd.DataFrame(chk); C.to_csv(OUT / "win_preds_check.csv", index=False)
    for c, g in C.groupby(C.config.where(C.config.isin(["NN", "GBM"]), "constrained")):
        print(f"{c}: {len(g)} units, {int(g.stored.sum())} stored, same hours {int(g.same_hours.sum())}, largest difference at the stored wind speed: prediction {g.max_diff_prediction_kw.max():.3g} kW, slope {g.max_diff_slope.max():.3g} kW per m/s")
    print("finished", sum(len(v) for v in store.values()), "prediction sets in", round(time.time() - t0), "s", flush=True)
