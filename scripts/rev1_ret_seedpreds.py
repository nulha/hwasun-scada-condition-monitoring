"""Predictions of the single seeds. The network (NN) and the selected constrained model (the configuration
of the envelope selection under rule R1 for each scenario and fold) are retrained with the unchanged training function for the seeds
41-45, and the prediction and slope of every seed are stored (the submitted runs stored the mean over the five seeds only).
Usage: python -I rev1_ret_seedpreds.py <work_dir> <out_dir> <cap>      (environment: SCEN, default m1,m3,full; FOLDS)
Writes <out_dir>/seed_preds.pkl {(fold, turbine, scenario, "NN@s41" | "PSEL@s41" | ...): (datetime, P, dP/dv)}, seed_log.csv and
seed_check.csv (mean over the seeds against the stored ensemble predictions of work/v3/v3_preds.pkl).
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv; W, OUT, CAP = Path(argv[1]), Path(argv[2]), int(argv[3]); sys.argv = [argv[0], argv[1], "unused", argv[3]]
import pirm_lib as L, run_v3 as V3, rev1_ret_pool as RP
sys.argv = argv; assert "rev1/ret" in str(OUT.resolve())
SCEN = os.environ.get("SCEN", "m1,m3,full").split(","); FOLDS = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]
SELMAP = pickle.load(open(W / "v3/sel_map_r1.pkl", "rb"))["envelope"]

def job(a):
    fold, tid, scen, name = a; sp = V3.SPEC[name]; d = V3.DATA[(fold, tid)]; tr, va = V3.subset(d, scen)
    if len(tr) < 150 or len(va) < 30: return a, None
    ev = d[d.split.isin(["validation", "test"])]; em = V3.eval_mask(ev, scen); y = ev.power_kw.to_numpy(); P, S = [], []
    for seed in V3.SEEDS:
        m, _ = V3.fit(tr, va, sp, seed); p, s = L.predict(m, ev); P.append(p); S.append(s)
    nm = [float(np.abs(y[em] - p[em]).mean() / L.R * 100) if em.sum() else np.nan for p in P]
    f32 = lambda x: np.asarray(x, np.float32)
    return a, (ev.datetime.to_numpy(), [f32(p) for p in P], [f32(s) for s in S], f32(np.mean(P, 0)), f32(np.mean(S, 0)), nm)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); heavy = {"full": 0, "m12": 1, "m6": 2, "m3": 3, "m1": 4, "w2": 5}
    jobs = sorted([(f, t, s, c) for s in SCEN for f in FOLDS for c in sorted({"NN", SELMAP.get((s, f), "NN")}) for t in range(1, 9)], key=lambda j: heavy[j[2]])
    store, logs, chk, t0 = {}, [], [], time.time(); Q = pickle.load(open(W / "v3/v3_preds.pkl", "rb"))
    for (f, t, s, c), res in RP.run(job, jobs, V3.init, cap=CAP, low=min(11, CAP), every=100):
        if res is None: logs.append(dict(fold=f, turbine_id=t, scenario=s, config=c, skipped=True)); continue
        dt, P, S, Pm, Sm, nm = res; names = ["NN"] * (c == "NN") + ["PSEL"] * (c == SELMAP.get((s, f), "NN"))
        for n in names:
            for seed, p, sl in zip(V3.SEEDS, P, S): store[(f, t, s, f"{n}@s{seed}")] = (dt, p, sl)
        logs.append(dict(fold=f, turbine_id=t, scenario=s, config=c, skipped=False, **{f"test_nmae_s{sd}": v for sd, v in zip(V3.SEEDS, nm)}))
        q = Q.get((f, t, s, c))
        chk.append(dict(fold=f, turbine_id=t, scenario=s, config=c, stored=q is not None, max_diff_prediction_kw=float(np.nanmax(np.abs(Pm - q[1]))) if q is not None else np.nan,
                        max_diff_slope=float(np.nanmax(np.abs(Sm - q[2]))) if q is not None else np.nan))
    pickle.dump(store, open(OUT / "seed_preds.pkl", "wb")); pd.DataFrame(logs).to_csv(OUT / "seed_log.csv", index=False); C = pd.DataFrame(chk); C.to_csv(OUT / "seed_check.csv", index=False)
    print(f"mean over the seeds against the stored ensemble: {len(C)} units, {int(C.stored.sum())} stored, largest difference prediction {C.max_diff_prediction_kw.max():.3g} kW, slope {C.max_diff_slope.max():.3g}")
    print("finished", len(store), "seed predictions in", round(time.time() - t0), "s", flush=True)
