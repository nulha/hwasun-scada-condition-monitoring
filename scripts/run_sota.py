"""State-of-the-art comparison runs: same folds, turbines, scenarios, training subsets and evaluation rows as run_v3.py.
Usage: python -I run_sota.py <work_dir> <out_dir> [n_proc] [smoke]
  GP       : exact Gaussian-process regression (ARD squared-exponential kernel + white noise), at most NGP training hours (random draw)
  GBM      : histogram gradient boosting with absolute loss; GBM-mono: the same with a monotonicity constraint in wind speed
  DE       : deep ensemble of 5 heteroscedastic networks (Laplace likelihood): ensemble mean, dP/dv and predictive scale
  LSTM     : recurrent network on the last SEQ hourly input vectors, 5 seeds, ensemble mean and dP/dv (current hour)
  AE       : autoencoder on (inputs, power), 5 seeds; for the detection benchmark (w2 ... full) -> models are stored
Networks use the optimiser, batch size, epochs and early stopping of pirm_lib.train_nbm.
Writes sota_log.csv, sota_preds.pkl {(fold, turbine, scenario, config): (datetime, P, dP/dv[, scale])} and sota_models.pkl (AE).
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L, run_v3 as V3

W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 15
SMOKE = len(sys.argv) > 4
SEEDS, NGP, SEQ, SMIN, AE_DIM = (41, 42, 43, 44, 45), 2000, 6, 2.5e-3, 6
DET_SCEN = ("w2", "m1", "m3", "m6", "m12", "full")
FEAT = lambda x: np.c_[x.wind_speed_mps.to_numpy(), x.air_density_kgm3.to_numpy(), x[L.CTX].to_numpy()].astype(np.float64)
GATE = lambda v: 1 / (1 + np.exp(-(v - L.CUTIN) / L.TAU)) / (1 + np.exp(-(L.CUTOUT - v) / L.TAU))
f32 = lambda x: np.asarray(x, np.float32)

def fd_slope(f, ev): return (f(ev.assign(wind_speed_mps=ev.wind_speed_mps + .1)) - f(ev.assign(wind_speed_mps=ev.wind_speed_mps - .1))) / .2

def gbm(tr, ev, mono):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, min_samples_leaf=20,
                                      monotonic_cst=[1, 0, 0, 0, 0, 0, 0] if mono else None, random_state=0).fit(FEAT(tr), tr.power_kw / L.R)
    f = lambda x: np.clip(m.predict(FEAT(x)), 0, 1.05) * GATE(x.wind_speed_mps.to_numpy()) * L.R
    return f(ev), fd_slope(f, ev)

def gp(tr, ev):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    sub = tr.sample(NGP, random_state=0) if len(tr) > NGP else tr
    mu, sd = FEAT(sub).mean(0), np.maximum(FEAT(sub).std(0), 1e-6); X = lambda x: (FEAT(x) - mu) / sd
    k = ConstantKernel(1., (1e-2, 1e2)) * RBF(np.full(7, 2.), (1e-1, 1e3)) + WhiteKernel(.05, (1e-5, 1.))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); m = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(X(sub), sub.power_kw.to_numpy() / L.R)
    f = lambda x: np.clip(m.predict(X(x)), 0, 1.05) * GATE(x.wind_speed_mps.to_numpy()) * L.R
    return f(ev), fd_slope(f, ev), m.predict(X(ev), return_std=True)[1] * L.R, len(sub)

def train(m, loss, Xtr, Xva, seed, epochs=150, patience=20, batch=512, wd=1e-4):
    """Optimiser, batch size and early stopping as in pirm_lib.train_nbm; loss(m, tensors) -> scalar."""
    g = torch.Generator().manual_seed(seed + 7); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    best, bad, state, n, ep = 1e9, 0, {k: x.clone() for k, x in m.state_dict().items()}, len(Xtr[0]), 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            ix = perm[i:i + batch]; l = loss(m, [x[ix] for x in Xtr])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step()
        m.eval()
        with torch.no_grad(): val = float(loss(m, Xva))
        if val < best - 1e-5: best, bad, state = val, 0, {k: x.clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); m.eval(); return m, best, ep + 1

class HNet(L.MLP2):
    """MLP2 with a second output: Laplace scale of the normalised power."""
    def __init__(s, vm, vs):
        super().__init__(vm, vs); s.net[-1] = nn.Linear(32, 2)
    def forward(s, v, rho, ctx):
        o = s.net(torch.cat([torch.stack([(v - s.vm) / s.vs, (rho - 1.225) / .15], -1), ctx], -1))
        return torch.sigmoid(o[..., 0]), F.softplus(o[..., 1]) + SMIN

def de_loss(m, X):
    v, r, c, y = X; mu, b = m(v, r, c); return (torch.log(b) + (mu * L.gate_t(v) - y).abs() / b).mean()

class SeqNet(nn.Module):
    def __init__(s, vm, vs):
        super().__init__(); s.rnn = nn.LSTM(7, 32, batch_first=True); s.out = nn.Linear(32, 1); s.vm, s.vs = float(vm), float(max(vs, .5))
    def forward(s, v, rho, ctx):                                    # (n, SEQ), (n, SEQ), (n, SEQ, 5); oldest hour first
        z = torch.cat([torch.stack([(v - s.vm) / s.vs, (rho - 1.225) / .15], -1), ctx], -1)
        return torch.sigmoid(s.out(s.rnn(z)[0][:, -1]).squeeze(-1))

def seq_loss(m, X):
    v, r, c, y = X; return (m(v, r, c) * L.gate_t(v[:, -1]) - y).abs().mean()

def seq_index(d):
    """Row positions of the SEQ hours ending at each row (oldest first); a missing hour repeats the nearest later one."""
    pos = pd.Series(np.arange(len(d)), index=d.datetime.to_numpy()); pos = pos[~pos.index.duplicated()]; cols = [np.arange(len(d))]
    for k in range(1, SEQ):
        p = pos.reindex(d.datetime.to_numpy() - np.timedelta64(k, "h")).to_numpy(); cols.append(np.where(np.isfinite(p), p, cols[-1]).astype(int))
    return np.stack(cols[::-1], 1)

class AE(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, AE_DIM)); s.dec = nn.Sequential(nn.Linear(AE_DIM, 16), nn.SiLU(), nn.Linear(16, 8))
    def forward(s, x): return s.dec(s.enc(x))

def ae_features(x, P=None): return np.c_[FEAT(x), (x.power_kw.to_numpy() if P is None else P) / L.R]

def ae_apply(mod, X8):
    """Mean squared reconstruction error (standardised features) and reconstructed power (kW), averaged over the seeds."""
    x = torch.tensor(((X8 - mod["mu"]) / mod["sd"]).astype(np.float32)); e, p = [], []
    for st in mod["states"]:
        m = AE(); m.load_state_dict(st); m.eval()
        with torch.no_grad(): xr = m(x)
        e.append(((xr - x) ** 2).mean(1).numpy()); p.append((xr[:, 7].numpy() * mod["sd"][7] + mod["mu"][7]) * L.R)
    return np.mean(e, 0), np.mean(p, 0)

def job(a):
    fold, tid, scen, name = a; d = V3.DATA[(fold, tid)]; tr, va = V3.subset(d, scen)
    base = dict(fold=fold, turbine_id=tid, scenario=scen, config=name, kind="main", n_train=len(tr))
    if len(tr) < 150 or len(va) < 30: return base | dict(skipped=True), None, None
    t0 = time.time(); evm = d.split.isin(["validation", "test"]).to_numpy(); ev = d[evm]; em = V3.eval_mask(ev, scen); y = ev.power_kw.to_numpy(); dt = ev.datetime.to_numpy()
    nm = lambda p: float(np.abs(y[em] - p[em]).mean() / L.R * 100) if em.sum() else np.nan
    done = lambda p, **kw: base | dict(skipped=False, secs=time.time() - t0, test_nmae=nm(p), **kw)
    if name in ("GBM", "GBM-mono"):
        p, s = gbm(pd.concat([tr, va]), ev, name == "GBM-mono"); return done(p), (dt, f32(p), f32(s)), None
    if name == "GP":
        p, s, sd, n = gp(pd.concat([tr, va]), ev); return done(p, n_fit=n), (dt, f32(p), f32(s), f32(sd)), None
    vm, vs = tr.wind_speed_mps.mean(), tr.wind_speed_mps.std(); preds, slopes, extra, vals = [], [], [], []
    if name == "DE":
        Xtr, Xva = L.tensors(tr), L.tensors(va); v, r, c, _ = L.tensors(ev)
        for seed in SEEDS:
            torch.manual_seed(seed); m, val, _ = train(HNet(vm, vs), de_loss, Xtr, Xva, seed); vv = v.clone().requires_grad_(True)
            mu, b = m(vv, r, c); p = mu * L.gate_t(vv) * L.R; dv, = torch.autograd.grad(p.sum(), vv)
            preds.append(p.detach().numpy()); slopes.append(dv.numpy()); extra.append(b.detach().numpy() * L.R); vals.append(val)
        P = np.mean(preds, 0); sd = np.sqrt(np.mean([2 * b ** 2 for b in extra], 0) + np.var(preds, 0))      # sd of the Laplace mixture
        seed_nm = {f"test_nmae_s{sd_}": nm(p) for sd_, p in zip(SEEDS, preds)}
        return done(P, val_loss=float(np.mean(vals)), **seed_nm), (dt, f32(P), f32(np.mean(slopes, 0)), f32(sd)), None
    if name == "LSTM":
        ix = seq_index(d); Fa = FEAT(d).astype(np.float32); ya = (d.power_kw.to_numpy() / L.R).astype(np.float32)
        def T(rows):
            x = torch.tensor(Fa[ix[rows]]); return x[..., 0], x[..., 1], x[..., 2:], torch.tensor(ya[rows])
        Xtr, Xva = T(tr.index.to_numpy()), T(va.index.to_numpy()); v, r, c, _ = T(np.flatnonzero(evm))
        for seed in SEEDS:
            torch.manual_seed(seed); m, val, _ = train(SeqNet(vm, vs), seq_loss, Xtr, Xva, seed); vv = v.clone().requires_grad_(True)
            p = m(vv, r, c) * L.gate_t(vv[:, -1]) * L.R; dv, = torch.autograd.grad(p.sum(), vv)
            preds.append(p.detach().numpy()); slopes.append(dv[:, -1].numpy()); vals.append(val)
        P = np.mean(preds, 0); seed_nm = {f"test_nmae_s{sd_}": nm(p) for sd_, p in zip(SEEDS, preds)}
        return done(P, val_nmae=float(np.mean(vals)) * 100, **seed_nm), (dt, f32(P), f32(np.mean(slopes, 0))), None
    if name == "AE":
        Ztr = ae_features(tr); mod = dict(mu=Ztr.mean(0), sd=np.maximum(Ztr.std(0), 1e-6), states=[]); Z = lambda x: (torch.tensor(((ae_features(x) - mod["mu"]) / mod["sd"]).astype(np.float32)),)
        for seed in SEEDS:
            torch.manual_seed(seed); m, val, _ = train(AE(), lambda m, X: ((m(X[0]) - X[0]) ** 2).mean(), Z(tr), Z(va), seed); mod["states"].append(m.state_dict()); vals.append(val)
        e, p = ae_apply(mod, ae_features(ev))
        return done(p, val_loss=float(np.mean(vals))), (dt, f32(p), f32(e)), mod                                   # third entry: reconstruction error
    raise ValueError(name)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = [(s, c) for s in V3.SCEN for c in ("GP", "GBM", "GBM-mono", "DE", "LSTM")] + [(s, "AE") for s in DET_SCEN]
    units = [(1, 1), (5, 3)] if SMOKE else [(f, t) for f in range(1, 11) for t in range(1, 9)]
    if SMOKE: cfgs = [c for c in cfgs if c[0] in ("w2", "m1") or (c[0] == "full" and c[1] != "AE")]
    heavy = {"full": 0, "lowwind": 1, "m12": 2, "summer": 3, "m6": 4, "m3": 5, "m1": 6, "w2": 7}
    jobs = sorted([(f, t, s, c) for (s, c) in cfgs for (f, t) in units], key=lambda j: (j[3] != "GP", heavy[j[2]]))
    logs, store, models, t0 = [], {}, {}, time.time()
    with Pool(NPROC, initializer=V3.init) as pool:
        for i, (lg, res, mod) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            logs.append(lg); key = (lg["fold"], lg["turbine_id"], lg["scenario"], lg["config"])
            if res is not None: store[key] = res
            if mod is not None: models[key] = mod
            if (i + 1) % 250 == 0: print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    sfx = "_smoke" if SMOKE else ""
    pd.DataFrame(logs).to_csv(OUT / f"sota_log{sfx}.csv", index=False)
    with open(OUT / f"sota_preds{sfx}.pkl", "wb") as f: pickle.dump(store, f)
    with open(OUT / f"sota_models{sfx}.pkl", "wb") as f: pickle.dump(models, f)
    print("finished", len(store), "results in", round(time.time() - t0), "s", flush=True)
