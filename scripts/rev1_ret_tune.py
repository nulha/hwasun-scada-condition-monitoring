"""Benchmark methods with hyperparameters chosen per fold, turbine and scenario.

Selection uses the last 20 % of the training subset only (the split of the early stopping; for the 24-month scenario, whose early
stopping uses the validation quarter, the last 20 % of the 24-month training window), never the validation or the test quarter.
The chosen configuration is then fitted with the protocol of the submitted runs (run_v3.py / run_sota.py), so that the default
configuration reproduces the stored predictions. The first entry of every grid is the default of the submitted runs; ties go to it.
  GBM  : max_iter {300, 100, 1000} x learning_rate {0.05, 0.02, 0.1} x min_samples_leaf {20, 50}
  NN   : width {32, 64} x weight decay {1e-4, 1e-3};  DE: the same grid for the heteroscedastic networks
  LSTM : sequence length {6, 24} x hidden units {32, 64}
  GP   : training subsample {2000, 5000}; the kernel hyperparameters are estimated on the 2000-hour subsample and the larger
         subsample is only conditioned on (an exact refit with 5000 hours takes about half an hour per unit)
Networks: selection with seeds 41 and 42 (mean of the best early-stopping loss), final models with seeds 41-45.
Usage: python -I rev1_ret_tune.py <work_dir> <out_dir> <n_proc> <method> [scenarios, comma-separated] [folds, comma-separated]
Environment: CHECK=1 restricts every grid to the default configuration (check that the stored results are reproduced).
Writes <out_dir>/<method>_log.csv, <method>_sel.csv (score of every candidate) and <method>_preds.pkl
{(fold, turbine, scenario, method): (datetime, P, dP/dv[, scale])} for the validation and test quarters.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle, warnings, itertools
argv = sys.argv; sys.argv = argv[:4]
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L, run_v3 as V3, run_sota as RS
sys.argv = argv
W, OUT, NPROC, METHOD = Path(argv[1]), Path(argv[2]), int(argv[3]), argv[4]
SCEN = argv[5].split(",") if len(argv) > 5 and argv[5] else list(V3.SCEN)
FOLDS = [int(x) for x in argv[6].split(",")] if len(argv) > 6 and argv[6] else list(range(1, 11))
SEEDS, SEL_SEEDS = (41, 42, 43, 44, 45), (41, 42)
GRID = {"GBM": [dict(max_iter=a, learning_rate=b, min_samples_leaf=c) for a in (300, 100, 1000) for b in (.05, .02, .1) for c in (20, 50)],
        "NN": [dict(width=a, wd=b) for a in (32, 64) for b in (1e-4, 1e-3)], "DE": [dict(width=a, wd=b) for a in (32, 64) for b in (1e-4, 1e-3)],
        "LSTM": [dict(seq=a, hidden=b) for a in (6, 24) for b in (32, 64)], "GP": [dict(n=2000), dict(n=5000)]}
if os.environ.get("CHECK"): GRID = {k: v[:1] for k, v in GRID.items()}      # reproduction check: default configuration only
BASE_MLP2 = L.MLP2; f32 = RS.f32
name_of = lambda c: "/".join(f"{v:g}" for v in c.values())

def splits(d, scen):
    """(fit, early stopping) as in the submitted runs, and the split used for the selection."""
    tr, va = V3.subset(d, scen)
    valq = len(va) > 0 and va.split.iloc[0] == "validation"          # 24-month scenario: early stopping on the validation quarter
    itr, iva = V3.last20(tr) if valq else (tr, va)
    return tr, va, itr, iva, valq

def mlp_cls(width):
    if width == 32: return BASE_MLP2
    class M(BASE_MLP2):
        def __init__(s, vm, vs):
            nn.Module.__init__(s)
            s.net = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)); s.vm, s.vs = float(vm), float(max(vs, .5))
    return M

def hnet_cls(width):
    if width == 32: return RS.HNet
    class H(mlp_cls(width)):
        def __init__(s, vm, vs): super().__init__(vm, vs); s.net[-1] = nn.Linear(width, 2)
        def forward(s, v, rho, ctx):
            o = s.net(torch.cat([torch.stack([(v - s.vm) / s.vs, (rho - 1.225) / .15], -1), ctx], -1))
            return torch.sigmoid(o[..., 0]), F.softplus(o[..., 1]) + RS.SMIN
    return H

def seq_cls(hidden):
    if hidden == 32: return RS.SeqNet
    class Sq(nn.Module):
        def __init__(s, vm, vs):
            super().__init__(); s.rnn = nn.LSTM(7, hidden, batch_first=True); s.out = nn.Linear(hidden, 1); s.vm, s.vs = float(vm), float(max(vs, .5))
        forward = RS.SeqNet.forward
    return Sq

def gbm_model(tr, c):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(loss="absolute_error", monotonic_cst=None, random_state=0, **c).fit(RS.FEAT(tr), tr.power_kw / L.R)
    return lambda x: np.clip(m.predict(RS.FEAT(x)), 0, 1.05) * RS.GATE(x.wind_speed_mps.to_numpy()) * L.R

def nn_train(tr, va, c, seed):
    L.MLP2 = mlp_cls(c["width"])
    try: return L.train_nbm(tr, va, "NN", 0., seed, wd=c["wd"])
    finally: L.MLP2 = BASE_MLP2

def de_train(tr, va, c, seed):
    torch.manual_seed(seed); return RS.train(hnet_cls(c["width"])(tr.wind_speed_mps.mean(), tr.wind_speed_mps.std()), RS.de_loss, L.tensors(tr), L.tensors(va), seed, wd=c["wd"])[:2]

def gp_fit(tr):
    """Default Gaussian process of run_sota.gp on at most 2000 hours; returns the fitted model, the subsample and the standardisation."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    sub = tr.sample(RS.NGP, random_state=0) if len(tr) > RS.NGP else tr
    mu, sd = RS.FEAT(sub).mean(0), np.maximum(RS.FEAT(sub).std(0), 1e-6); X = lambda x: (RS.FEAT(x) - mu) / sd
    k = ConstantKernel(1., (1e-2, 1e2)) * RBF(np.full(7, 2.), (1e-1, 1e3)) + WhiteKernel(.05, (1e-5, 1.))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); m = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(X(sub), sub.power_kw.to_numpy() / L.R)
    return m, X

def gp_cond(m, X, tr, n):
    """The same kernel conditioned on a subsample of n hours (no new estimation of the hyperparameters)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    if n <= RS.NGP or len(tr) <= RS.NGP: return m
    sub = tr.sample(min(n, len(tr)), random_state=0)
    return GaussianProcessRegressor(m.kernel_, optimizer=None, normalize_y=True, random_state=0).fit(X(sub), sub.power_kw.to_numpy() / L.R)

def gp_pred(m, X): return lambda x: np.clip(m.predict(X(x)), 0, 1.05) * RS.GATE(x.wind_speed_mps.to_numpy()) * L.R

def job(a):
    fold, tid, scen = a; d = V3.DATA[(fold, tid)]; tr, va, itr, iva, valq = splits(d, scen); grid = GRID[METHOD]
    base = dict(fold=fold, turbine_id=tid, scenario=scen, config=METHOD, kind="main", n_train=len(tr))
    if len(tr) < 150 or len(va) < 30 or len(itr) < 120 or len(iva) < 25: return base | dict(skipped=True), None, []
    t0 = time.time(); evm = d.split.isin(["validation", "test"]).to_numpy(); ev = d[evm]; em = V3.eval_mask(ev, scen); y = ev.power_kw.to_numpy(); dt = ev.datetime.to_numpy()
    nm = lambda p: float(np.abs(y[em] - p[em]).mean() / L.R * 100) if em.sum() else np.nan
    mae = lambda p, x: float(np.abs(x.power_kw.to_numpy() - p).mean() / L.R * 100)
    sel, keep = [], {}
    def choose(scores):
        k = int(np.argmin(scores))                                   # the first minimum: ties go to the default
        for c, s in zip(grid, scores): sel.append(dict(fold=fold, turbine_id=tid, scenario=scen, method=METHOD, cand=name_of(c), score=s, chosen=c is grid[k]))
        return grid[k]
    done = lambda p, c, **kw: base | dict(skipped=False, secs=time.time() - t0, test_nmae=nm(p), chosen=name_of(c), is_default=c is grid[0], n_sel_fit=len(itr), n_sel_val=len(iva), **kw)
    if METHOD == "GBM":
        c = choose([mae(gbm_model(itr, c)(iva), iva) for c in grid]); full = pd.concat([tr, va])
        f = gbm_model(full, c); p = f(ev); f0 = f if c is grid[0] else gbm_model(full, grid[0])
        return done(p, c, test_nmae_default=nm(f0(ev))), (dt, f32(p), f32(RS.fd_slope(f, ev))), sel
    if METHOD == "GP":
        full = pd.concat([tr, va]); m, X = gp_fit(itr); sc = [mae(gp_pred(gp_cond(m, X, itr, c["n"]), X)(iva), iva) for c in grid]; c = choose(sc)
        m, X = gp_fit(full); p0 = gp_pred(m, X)(ev); mc = gp_cond(m, X, full, c["n"]); f = gp_pred(mc, X); p = f(ev)
        return done(p, c, test_nmae_default=nm(p0), n_fit=min(c["n"], len(full))), (dt, f32(p), f32(RS.fd_slope(f, ev)), f32(mc.predict(X(ev), return_std=True)[1] * L.R)), sel
    if METHOD == "NN":
        for c in grid:
            for seed in SEL_SEEDS: keep[(name_of(c), seed)] = nn_train(itr, iva, c, seed)
        c = choose([float(np.mean([keep[(name_of(c), s)][1]["val_nmae"] for s in SEL_SEEDS])) for c in grid]); preds, slopes = [], []
        for seed in SEEDS:
            m = keep[(name_of(c), seed)][0] if (not valq and seed in SEL_SEEDS) else nn_train(tr, va, c, seed)[0]
            p, s = L.predict(m, ev); preds.append(p); slopes.append(s)
        P = np.mean(preds, 0)
        return done(P, c, **{f"test_nmae_s{sd}": nm(p) for sd, p in zip(SEEDS, preds)}), (dt, f32(P), f32(np.mean(slopes, 0))), sel
    if METHOD == "DE":
        for c in grid:
            for seed in SEL_SEEDS: keep[(name_of(c), seed)] = de_train(itr, iva, c, seed)
        c = choose([float(np.mean([keep[(name_of(c), s)][1] for s in SEL_SEEDS])) for c in grid]); v, r, cx, _ = L.tensors(ev); preds, slopes, extra = [], [], []
        for seed in SEEDS:
            m = keep[(name_of(c), seed)][0] if (not valq and seed in SEL_SEEDS) else de_train(tr, va, c, seed)[0]; vv = v.clone().requires_grad_(True)
            mu, b = m(vv, r, cx); p = mu * L.gate_t(vv) * L.R; dv, = torch.autograd.grad(p.sum(), vv)
            preds.append(p.detach().numpy()); slopes.append(dv.numpy()); extra.append(b.detach().numpy() * L.R)
        P = np.mean(preds, 0); sd = np.sqrt(np.mean([2 * b ** 2 for b in extra], 0) + np.var(preds, 0))
        return done(P, c, **{f"test_nmae_s{sd_}": nm(p) for sd_, p in zip(SEEDS, preds)}), (dt, f32(P), f32(np.mean(slopes, 0)), f32(sd)), sel
    if METHOD == "LSTM":
        Fa = RS.FEAT(d).astype(np.float32); ya = (d.power_kw.to_numpy() / L.R).astype(np.float32); vm, vs = tr.wind_speed_mps.mean(), tr.wind_speed_mps.std()
        def tens(seq):
            RS.SEQ = seq; ix = RS.seq_index(d); RS.SEQ = 6
            def T(rows):
                x = torch.tensor(Fa[ix[rows]]); return x[..., 0], x[..., 1], x[..., 2:], torch.tensor(ya[rows])
            return T
        def fit(c, a_, b_, seed):
            T = tens(c["seq"]); torch.manual_seed(seed)
            return RS.train(seq_cls(c["hidden"])(vm, vs), RS.seq_loss, T(a_.index.to_numpy()), T(b_.index.to_numpy()), seed)[:2]
        for c in grid:
            for seed in SEL_SEEDS: keep[(name_of(c), seed)] = fit(c, itr, iva, seed)
        c = choose([float(np.mean([keep[(name_of(c), s)][1] for s in SEL_SEEDS])) * 100 for c in grid]); v, r, cx, _ = tens(c["seq"])(np.flatnonzero(evm)); preds, slopes = [], []
        for seed in SEEDS:
            m = keep[(name_of(c), seed)][0] if (not valq and seed in SEL_SEEDS) else fit(c, tr, va, seed)[0]; vv = v.clone().requires_grad_(True)
            p = m(vv, r, cx) * L.gate_t(vv[:, -1]) * L.R; dv, = torch.autograd.grad(p.sum(), vv)
            preds.append(p.detach().numpy()); slopes.append(dv[:, -1].numpy())
        P = np.mean(preds, 0)
        return done(P, c, **{f"test_nmae_s{sd_}": nm(p) for sd_, p in zip(SEEDS, preds)}), (dt, f32(P), f32(np.mean(slopes, 0))), sel
    raise ValueError(METHOD)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    heavy = {"full": 0, "lowwind": 1, "m12": 2, "summer": 3, "m6": 4, "m3": 5, "m1": 6, "w2": 7}
    jobs = sorted([(f, t, s) for s in SCEN for f in FOLDS for t in range(1, 9)], key=lambda j: heavy[j[2]])
    logs, store, sels, t0 = [], {}, [], time.time()
    with Pool(NPROC, initializer=V3.init) as pool:
        for i, (lg, res, sel) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            logs.append(lg); sels += sel
            if res is not None: store[(lg["fold"], lg["turbine_id"], lg["scenario"], METHOD)] = res
            if (i + 1) % 80 == 0: print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(logs).to_csv(OUT / f"{METHOD}_log.csv", index=False); pd.DataFrame(sels).to_csv(OUT / f"{METHOD}_sel.csv", index=False)
    with open(OUT / f"{METHOD}_preds.pkl", "wb") as f: pickle.dump(store, f)
    print("finished", METHOD, len(store), "results in", round(time.time() - t0), "s", flush=True)
