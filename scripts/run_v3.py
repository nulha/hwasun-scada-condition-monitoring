"""v3 experiments (paper runs). Usage: python -I run_v3.py <work_dir> <out_dir> [n_proc] [smoke]
main : 5 seeds (41-45), ensemble-mean prediction + dP/dv on validation+test; per-seed test NMAE logged
       scenarios w2 m1 m3 m6 m12 full lowwind summer x {NN, M1, PINNspec b in 0.03/0.1/0.3/1}
       short scenarios (w2 m1 m3): + IEC-anchored NN and IEC-anchored PINNspec(b=0.1)
       m1, lowwind: controls (NN weight decay x10/x100, monotonicity-only, monotone GBM) and PINNspec(b=0.1) term ablations
sel  : envelope-holdout selection. The training subset is split into a core (central 80 %) and an envelope holdout
       (wind > q90 or density < q05 or > q95); NN and each beta are trained on the core (2 seeds) and scored on the holdout.
"""
import sys, os, time, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L

W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 15
SMOKE = len(sys.argv) > 4
SEEDS, SEL_SEEDS, BETAS = (41, 42, 43, 44, 45), (41, 42), (.03, .1, .3, 1.)
SCEN = ("w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer")
bn = lambda b: f"PINNspec(b={b:g})"
SPEC = {"NN": dict(variant="NN", beta=0.), "M1": dict(variant="M1"), "GBM-mono": dict(variant="GBM"),
        "PINNspec-IEC(b=0.1)": dict(variant="PINNspec", beta=.1, anchor=True), "NN-IEC": dict(variant="NN", beta=0., anchor=True),
        "NN_wd1e-3": dict(variant="NN", beta=0., wd=1e-3), "NN_wd1e-2": dict(variant="NN", beta=0., wd=1e-2),
        "MONO(b=0.1)": dict(variant="MONO", beta=.1),
        "spec-density": dict(variant="PINNspec", beta=.1, wts={"density": 0.}), "spec-rated": dict(variant="PINNspec", beta=.1, wts={"rated": 0.}),
        "spec-mono": dict(variant="PINNspec", beta=.1, wts={"mono": 0.}), "spec-betz": dict(variant="PINNspec", beta=.1, wts={"betz": 0.}),
        "spec-level": dict(variant="PINNspec", beta=.1, wts={"level": 0.}),
        "spec_levelonly": dict(variant="PINNspec", beta=.1, wts={"density": 0., "rated": 0., "mono": 0., "betz": 0.}),
        "spec_densityonly": dict(variant="PINNspec", beta=.1, wts={"rated": 0., "mono": 0., "betz": 0., "level": 0.})}
for b in BETAS: SPEC[bn(b)] = dict(variant="PINNspec", beta=b)
DATA = {}

def init():
    import torch; torch.set_num_threads(1)
    d = pd.read_pickle(W / "slim.pkl")
    for k, g in d.groupby(["fold", "turbine_id"]): DATA[k] = g.sort_values("datetime").reset_index(drop=True)

def last20(x): return x.iloc[:int(len(x) * .8)], x.iloc[int(len(x) * .8):]

def subset(d, scen):
    tr = d[d.split == "train"]; vq = d[d.split == "validation"]; end = tr.datetime.max()
    if scen == "full":
        t, v = tr[tr.is_normal], vq[vq.is_normal]
        return last20(t) if len(v) < 200 else (t, v)
    if scen == "w2": return last20(tr[tr.is_normal & (tr.datetime > end - pd.Timedelta(days=14))])
    if scen in ("m1", "m3", "m6", "m12"): return last20(tr[tr.is_normal & (tr.datetime > end - pd.DateOffset(months=int(scen[1:])))])
    if scen == "summer": return last20(tr[tr.is_normal & tr.datetime.dt.month.between(5, 10)])
    if scen == "lowwind": return last20(tr[tr.is_normal & (tr.wind_speed_mps <= 10)])
    raise ValueError(scen)

def envelope_split(tr, va):
    pool = pd.concat([tr, va]).sort_values("datetime"); v, r = pool.wind_speed_mps, pool.air_density_kgm3
    h = (v > v.quantile(.9)) | (r < r.quantile(.05)) | (r > r.quantile(.95))
    ctr, cva = last20(pool[~h]); return ctr, cva, pool[h & v.between(3.5, 25)]

def eval_mask(ev, scen):
    m = (ev.split == "test") & ev.is_normal & ev.wind_speed_mps.between(3.5, 25)
    if scen == "summer": m &= ev.datetime.dt.month.isin([12, 1, 2, 3])
    if scen == "lowwind": m &= ev.wind_speed_mps > 10
    return m.to_numpy()

def gbm(tr, ev):
    from sklearn.ensemble import HistGradientBoostingRegressor
    X = lambda x: np.c_[x.wind_speed_mps, x.air_density_kgm3, x[L.CTX].to_numpy()]
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, min_samples_leaf=20,
                                      monotonic_cst=[1, 0, 0, 0, 0, 0, 0], random_state=0).fit(X(tr), tr.power_kw / L.R)
    gate = lambda v: 1 / (1 + np.exp(-(v - L.CUTIN) / L.TAU)) / (1 + np.exp(-(L.CUTOUT - v) / L.TAU))
    f = lambda x: np.clip(m.predict(X(x)), 0, 1.05) * gate(x.wind_speed_mps.to_numpy()) * L.R
    return f(ev), (f(ev.assign(wind_speed_mps=ev.wind_speed_mps + .1)) - f(ev.assign(wind_speed_mps=ev.wind_speed_mps - .1))) / .2

def fit(tr, va, sp, seed):
    anc = L.iec_anchor(tr) if sp.get("anchor") else None
    return L.train_nbm(tr, va, sp["variant"], sp["beta"], seed, wd=sp.get("wd", 1e-4), wts=sp.get("wts"), anchor=anc)

def job(a):
    fold, tid, scen, name, kind = a; sp = SPEC[name]; d = DATA[(fold, tid)]; tr, va = subset(d, scen)
    base = dict(fold=fold, turbine_id=tid, scenario=scen, config=name, kind=kind, n_train=len(tr))
    if len(tr) < 150 or len(va) < 30: return base | dict(skipped=True), None
    t0 = time.time()
    if kind == "sel":
        ctr, cva, hold = envelope_split(tr, va)
        if len(ctr) < 120 or len(cva) < 25 or len(hold) < 30: return base | dict(skipped=True), None
        p = np.mean([L.predict(fit(ctr, cva, sp, s)[0], hold)[0] for s in SEL_SEEDS], 0)
        return base | dict(skipped=False, hold_abs=float(np.abs(hold.power_kw.to_numpy() - p).sum()), hold_n=len(hold), secs=time.time() - t0), None
    ev = d[d.split.isin(["validation", "test"])]; em = eval_mask(ev, scen); y = ev.power_kw.to_numpy(); dt = ev.datetime.to_numpy()
    nm = lambda p: float(np.abs(y[em] - p[em]).mean() / L.R * 100) if em.sum() else np.nan
    if sp["variant"] == "M1":
        p = L.iec_curve_predict(tr, ev); return base | dict(skipped=False, test_nmae=nm(p)), (dt, p.astype(np.float32), np.full(len(ev), np.nan, np.float32))
    if sp["variant"] == "GBM":
        p, s = gbm(pd.concat([tr, va]), ev); return base | dict(skipped=False, test_nmae=nm(p)), (dt, p.astype(np.float32), s.astype(np.float32))
    preds, slopes, logs = [], [], []
    for seed in SEEDS:
        m, lg = fit(tr, va, sp, seed); p, s = L.predict(m, ev); preds.append(p); slopes.append(s); logs.append(lg)
    lg = {k: float(np.mean([x[k] for x in logs])) for k in logs[0]}; P = np.mean(preds, 0)
    seed_nm = {f"test_nmae_s{sd}": nm(p) for sd, p in zip(SEEDS, preds)}
    return base | dict(skipped=False, secs=time.time() - t0, test_nmae=nm(P), **seed_nm, **lg), (dt, P.astype(np.float32), np.mean(slopes, 0).astype(np.float32))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = [(s, c, "main") for s in SCEN for c in ["NN", "M1"] + [bn(b) for b in BETAS]]
    cfgs += [(s, c, "main") for s in ("w2", "m1", "m3") for c in ("NN-IEC", "PINNspec-IEC(b=0.1)")]
    cfgs += [(s, c, "main") for s in ("m1", "lowwind") for c in ("NN_wd1e-3", "NN_wd1e-2", "MONO(b=0.1)", "GBM-mono", "spec-density", "spec-rated",
                                                               "spec-mono", "spec-betz", "spec-level", "spec_levelonly", "spec_densityonly")]
    cfgs += [(s, c, "sel") for s in SCEN for c in ["NN"] + [bn(b) for b in BETAS]]
    units = [(1, 1), (5, 3)] if SMOKE else [(f, t) for f in range(1, 11) for t in range(1, 9)]
    if SMOKE: cfgs = [c for c in cfgs if c[0] in ("w2", "m1")]
    heavy = {"full": 0, "lowwind": 1, "m12": 2, "summer": 3, "m6": 4, "m3": 5, "m1": 6, "w2": 7}
    jobs = sorted([(f, t, s, c, k) for (s, c, k) in cfgs for (f, t) in units], key=lambda j: (heavy[j[2]], j[3] in ("M1", "GBM-mono")))
    logs, store, t0 = [], {}, time.time()
    with Pool(NPROC, initializer=init) as pool:
        for i, (lg, res) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            logs.append(lg)
            if res is not None: store[(lg["fold"], lg["turbine_id"], lg["scenario"], lg["config"])] = res
            if (i + 1) % 250 == 0: print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    sfx = "_smoke" if SMOKE else ""
    pd.DataFrame(logs).to_csv(OUT / f"v3_log{sfx}.csv", index=False)
    with open(OUT / f"v3_preds{sfx}.pkl", "wb") as f: pickle.dump(store, f)
    print("finished", len(store), "results in", round(time.time() - t0), "s", flush=True)
