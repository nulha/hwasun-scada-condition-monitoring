"""Detection, fault attribution and temporal / cross-turbine ablation for the v3 runs.
Usage: python -I eval_v3_det.py <work_dir> <v3_dir> [n_proc]
For each fold, scenario (w2 m1 m3 m6 m12 full) and monitoring configuration, synthetic faults are injected into 14-day windows
of the clean test quarter (identical windows for all configurations):
  derate 3/5/10 %, cap 85/90/95 % rated, anemometer over-reading +0.3/+0.5/+1.0 m/s, yaw misalignment 10/20 deg.
Wind-side faults are injected on the power side through an independent 24-month IEC curve of the same turbine.
Detection: cross-turbine EWMA statistic, threshold set so test FAR = 1 or 2 episodes / 1000 h (power), or calibrated on the
validation quarter (deployable). Attribution: robust L1 fit of the window residual to four signatures
(derate -a*P_hat, wind offset -b*dP/dv, wind gain -g*v*dP/dv, cap -max(0, P_hat - cR)).
Ablation (main configuration only): own vs cross-turbine score x INST / EWMA / CUSUM, and farm-wide 5 % derate.
Environment: FOLDS (comma-separated), TAG (suffix of the output files), DROP (units that are not scored, as fold:turbine:scenario+scenario,
comma-separated), SELTAG (suffix of the selection map sel_map.pkl), EVQ (turbine-quarters with a sustained field event, as fold:turbine,
comma-separated; adds det1_ne, the rate on the windows outside these turbine-quarters, and det1x_ne, the same with the threshold matched without them).
"""
import sys, os, math, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L
W, V = Path(sys.argv[1]), Path(sys.argv[2]); NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 10
R = L.R; NORM = math.sqrt(L.LAM / (2 - L.LAM)); WIN = L.WIN_H
SCEN = ("w2", "m1", "m3", "m6", "m12", "full")
CONFIGS = [("NN", "binned"), ("NN", "physics"), ("M1", "binned"), ("PINN-sel", "physics"), ("PINNspec(b=0.1)", "physics")]
SLOPE_CFG = ("NN", "PINN-sel", "PINNspec(b=0.1)")
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}
EVQ = {(int(x.split(":")[0]), int(x.split(":")[1])) for x in os.environ.get("EVQ", "").split(",") if x}
FAULTS = [("derate3", "derate", .03), ("derate5", "derate", .05), ("derate10", "derate", .10), ("cap95", "cap", .95), ("cap90", "cap", .90),
          ("cap85", "cap", .85), ("anemo0.3", "wind-offset", .3), ("anemo0.5", "wind-offset", .5), ("anemo1.0", "wind-offset", 1.),
          ("yaw10", "wind-gain", 10.), ("yaw20", "wind-gain", 20.)]
S = P = SELMAP = None

def init():
    global S, P, SELMAP
    S = pd.read_pickle(W / "slim.pkl"); P = pickle.load(open(V / "v3_preds.pkl", "rb")); SELMAP = pickle.load(open(V / f"sel_map{os.environ.get('SELTAG', '')}.pkl", "rb"))["envelope"]

def curve(tr):
    vr = tr.wind_speed_mps * (tr.air_density_kgm3 / 1.225) ** (1 / 3)
    s = tr.assign(vr=vr).groupby(np.floor(vr / .5)).power_kw.agg(["mean", "size"]); s = s[s["size"] >= 5]
    x = np.r_[0, (s.index.to_numpy() + .5) * .5]; y = np.r_[0, s["mean"].to_numpy()]
    return lambda v, rho: np.clip(np.interp(v * (rho / 1.225) ** (1 / 3), x, y), 0, R)

def inject(kind, mag, P0, v, rho, pc):
    if kind == "derate": return P0 * (1 - mag)
    if kind == "cap": return np.minimum(P0, mag * R)
    if kind == "wind-offset": return np.clip(P0 + pc(v - mag, rho) - pc(v, rho), 0, R)
    k = math.cos(math.radians(mag)) ** (2 / 3); return np.clip(P0 + pc(v * k, rho) - pc(v, rho), 0, R)

def run_stat(x, kind, st0=None):
    n, T = x.shape; ok = np.isfinite(x); x0 = np.nan_to_num(x)
    if kind == "INST": return np.abs(x0), ()
    if kind == "EWMA":
        e = np.zeros(n) if st0 is None else st0[0].copy(); h = np.empty((n, T))
        for t in range(T): e = np.where(ok[:, t], L.LAM * x0[:, t] + (1 - L.LAM) * e, e); h[:, t] = e
        return np.abs(h) / NORM, (h,)
    sp = np.zeros(n) if st0 is None else st0[0].copy(); sn = np.zeros(n) if st0 is None else st0[1].copy(); hp = np.empty((n, T)); hn = np.empty((n, T))
    for t in range(T):
        sp = np.where(ok[:, t], np.maximum(0, sp + x0[:, t] - L.K_CUSUM), sp); sn = np.where(ok[:, t], np.maximum(0, sn - x0[:, t] - L.K_CUSUM), sn)
        hp[:, t] = sp; hn[:, t] = sn
    return np.maximum(hp, hn), (hp, hn)

L1A = np.linspace(0, .3, 121); L1B = np.linspace(0, 2., 101); L1G = np.linspace(0, .15, 76); L1C = np.arange(.70, .995, .01)
def attribute(r, ph, sl, v):
    f = lambda pred: np.abs(r[None, :] - pred).sum(1); s = np.abs(sl)
    la, lb, lg = f(-L1A[:, None] * ph), f(-L1B[:, None] * s), f(-L1G[:, None] * v * s); lc = f(-np.maximum(0, ph[None, :] - L1C[:, None] * R))
    best = {"derate": la.min(), "wind-offset": lb.min(), "wind-gain": lg.min(), "cap": lc.min()}
    return min(best, key=best.get), L1A[la.argmin()], L1B[lb.argmin()], L1G[lg.argmin()], L1C[lc.argmin()]

def fold_grids(f):
    out = {}
    for split in ("validation", "test"):
        d = S[(S.fold == f) & (S.split == split)]; times = pd.date_range(d.datetime.min(), d.datetime.max(), freq="h")
        out[split] = dict(times=times, v=L.grid(d, "wind_speed_mps", times), P=L.grid(d, "power_kw", times), rho=L.grid(d, "air_density_kgm3", times),
                          normal=L.grid(d.assign(n=d.is_normal.astype(float)), "n", times) == 1)
    return out

def pgrid(f, s, cfg, times, k):
    c = SELMAP.get((s, f), "NN") if cfg == "PINN-sel" else cfg; g = np.full((8, len(times)), np.nan)
    for t in range(1, 9):
        r = P.get((f, t, s, c))
        if r is None: continue
        a = pd.Series(r[k], index=pd.DatetimeIndex(r[0])); g[t - 1] = a[~a.index.duplicated()].reindex(times).to_numpy()
    return g

class Scorer:
    def __init__(s, G, PV, PT, SV, ST, scale):
        V_, T_ = G["validation"], G["test"]; s.T = T_; s.PT, s.ST, s.scale = PT, ST, scale
        s.okV = V_["normal"] & (V_["v"] >= 3.5) & (V_["v"] <= 25) & np.isfinite(PV)
        s.okT = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25) & np.isfinite(PT)
        if scale == "physics": s.okV &= np.isfinite(SV); s.okT &= np.isfinite(ST)
        rV = V_["P"] - PV
        if scale == "binned": s.mu, s.sg = L.binned_scales(rV, V_["v"], s.okV)
        else: s.pars = np.array(L.fit_physics_scale(rV, SV, s.okV), dtype=float)
        s.bT = np.clip(np.digitize(np.nan_to_num(T_["v"]), L.EDGES) - 1, 0, len(L.EDGES) - 2)
        s.mu_off, _ = L.binned_scales(rV, V_["v"], s.okV)                 # residual centring used for attribution
        s.zV = s.z(rV, V_["v"], SV, s.okV, np.clip(np.digitize(np.nan_to_num(V_["v"]), L.EDGES) - 1, 0, len(L.EDGES) - 2), slice(None))
        s.zT = s.z(T_["P"] - PT, T_["v"], ST, s.okT, s.bT, slice(None)); s.peersT = L.loo_median(s.zT)
    def z(s, r, v, sl, ok, b, rows):
        if s.scale == "binned":
            z = (r - np.take_along_axis(s.mu[rows], b, 1)) / np.take_along_axis(s.sg[rows], b, 1)
        else:
            pr = s.pars[rows]; z = (r - pr[:, :1]) / (1.4826 * np.log(2) * np.sqrt(pr[:, 1:2] ** 2 + (pr[:, 2:3] * np.abs(np.nan_to_num(sl))) ** 2))
        return np.where(ok, np.clip(z, -10, 10), np.nan)
    def zwin(s, i, w, Pw):
        rows = slice(i, i + 1); return s.z((Pw - s.PT[i, w])[None], s.T["v"][i:i + 1, w], s.ST[i:i + 1, w], s.okT[i:i + 1, w], s.bT[i:i + 1, w], rows)[0]

def far_grid(base, ok, hours):
    grid = np.unique(np.quantile(base[ok], np.linspace(.95, .99999, 160)))
    return grid, np.array([L.episodes(base > h) / hours * 1000 for h in grid])

def h_at(grid, fars, tgt):
    k = np.flatnonzero(fars <= tgt); return grid[k[0]] if len(k) else grid[-1]

def run_fold(f):
    G = fold_grids(f); T_ = G["test"]; out_det, out_att, out_abl, out_farm = [], [], [], []
    trf = S[(S.fold == f) & (S.split == "train") & S.is_normal]; PC = {t: curve(g) for t, g in trf.groupby("turbine_id")}
    okT0 = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25); wr = np.random.default_rng(100 + f); ws = []
    ev = np.array([(f, t) in EVQ for t in range(1, 9)]) if EVQ else None
    for _ in range(8):
        for i in range(8):
            for _ in range(50):
                s0 = int(wr.integers(5 * 24, max(5 * 24 + 1, okT0.shape[1] - WIN - 48)))
                if okT0[i, s0:s0 + WIN].sum() >= 150: ws.append((i, s0)); break
    for s in SCEN:
        for cfg, scale in CONFIGS:
            PV, PT = pgrid(f, s, cfg, G["validation"]["times"], 1), pgrid(f, s, cfg, T_["times"], 1)
            dr = [t - 1 for (ff, t, ss) in DROP if ff == f and ss == s]; PV[dr] = np.nan; PT[dr] = np.nan
            if np.isfinite(PT).sum() == 0: continue
            SV, ST = pgrid(f, s, cfg, G["validation"]["times"], 2), pgrid(f, s, cfg, T_["times"], 2)
            sc = Scorer(G, PV, PT, SV, ST, scale); hours = sc.okT.sum()
            main = (cfg == "PINN-sel" and scale == "physics")
            variants = [(sk, tk) for sk in ("own", "cross") for tk in ("INST", "EWMA", "CUSUM")] if main else [("cross", "EWMA")]
            valid = [(i, s0) for (i, s0) in ws if sc.okT[i, s0:s0 + WIN].sum() >= 100]
            # injected window z (shared by all variants)
            zinj = {}
            for name, kind, mag in FAULTS:
                if not main and name not in ("derate3", "derate5", "derate10") and cfg not in SLOPE_CFG: continue
                zinj[name] = [sc.zwin(i, slice(s0, s0 + WIN), inject(kind, mag, T_["P"][i, s0:s0 + WIN], T_["v"][i, s0:s0 + WIN], T_["rho"][i, s0:s0 + WIN], PC[i + 1])) for (i, s0) in valid]
            for sk, tk in variants:
                if sk == "cross":
                    relV = sc.zV - L.loo_median(sc.zV); sd = 1.4826 * np.nanmedian(np.abs(relV - np.nanmedian(relV))); xV = relV / sd
                    xT = (sc.zT - sc.peersT) / sd
                else:
                    sd = 1.4826 * np.nanmedian(np.abs(sc.zV - np.nanmedian(sc.zV))); xV = sc.zV / sd; xT = sc.zT / sd
                hV = L.pick_threshold(run_stat(xV, tk)[0], np.isfinite(xV))
                base, hist = run_stat(xT, tk); grid, fars = far_grid(base, sc.okT, hours)
                hs = {"cal": hV, "@1": h_at(grid, fars, 1.), "@2": h_at(grid, fars, 2.)}
                if ev is not None:                                        # threshold matched without the turbines with a sustained field event in this quarter
                    ne = ~ev; hne = sc.okT[ne].sum(); hs["@1x"] = h_at(*far_grid(base[ne], sc.okT[ne], hne), 1.) if ev.any() and hne else hs["@1"]
                    wne = np.array([ne[i] for (i, s0) in valid], dtype=bool)
                balarm = {k: base > h for k, h in hs.items()}
                row0 = dict(fold=f, scenario=s, config=cfg, scale=scale, score=sk, temporal=tk, far_cal=L.episodes(balarm["cal"]) / hours * 1000)
                detected = {}
                for name in zinj:
                    xs = np.array([(z - sc.peersT[i, s0:s0 + WIN]) / sd if sk == "cross" else z / sd for z, (i, s0) in zip(zinj[name], valid)])
                    st0 = tuple(np.array([hh[i, s0 - 1] for (i, s0) in valid]) for hh in hist)
                    stw = run_stat(xs, tk, st0 if st0 else None)[0]
                    res = {}
                    for k, h in hs.items():
                        hit = np.array([((stw[j] > h) & ~balarm[k][i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(valid)]); res[k] = hit
                    detected[name] = res["@1"]
                    row = row0 | dict(fault=name, n_win=len(valid), det_cal=res["cal"].mean(), det1=res["@1"].mean(), det2=res["@2"].mean())
                    if ev is not None: row |= dict(n_win_ne=int(wne.sum()), det1_ne=res["@1"][wne].mean() if wne.any() else np.nan, det1x_ne=res["@1x"][wne].mean() if wne.any() else np.nan)
                    (out_abl if main else out_det).append(row)
                    if main and (sk, tk) == ("cross", "EWMA"): out_det.append(row)
                # farm-wide 5 % derate (main configuration only): turbine-channel alarm share and farm-channel detection
                if main:
                    fzV = np.where(np.isfinite(sc.zV).sum(0) >= 3, np.nanmedian(sc.zV, 0), np.nan); sdf = 1.4826 * np.nanmedian(np.abs(fzV - np.nanmedian(fzV)))
                    fzT = np.where(np.isfinite(sc.zT).sum(0) >= 3, np.nanmedian(sc.zT, 0), np.nan)
                    fb, fh = run_stat((fzT / sdf)[None], tk); fok = np.isfinite(fzT)[None]; fg, ff = far_grid(fb, fok, fok.sum()); hf = h_at(fg, ff, 1.); fal = fb[0] > hf
                    shares, fhits = [], []
                    for (i0, s0) in valid[::4]:
                        w = slice(s0, s0 + WIN); zall = np.array([sc.zwin(i, w, T_["P"][i, w] * .95) for i in range(8)])
                        if sk == "cross":
                            xs = (zall - L.loo_median(zall)) / sd
                        else: xs = zall / sd
                        stw = run_stat(xs, tk, tuple(hh[:, s0 - 1] for hh in hist) if hist else None)[0]
                        al = [((stw[i] > hs["@1"]) & ~balarm["@1"][i, w]).any() for i in range(8) if sc.okT[i, w].sum() >= 100]
                        shares.append(np.mean(al) if al else np.nan)
                        fz = np.where(np.isfinite(zall).sum(0) >= 3, np.nanmedian(zall, 0), np.nan)
                        fs = run_stat((fz / sdf)[None], tk, tuple(hh[:, s0 - 1] for hh in fh) if fh else None)[0][0]
                        fhits.append(((fs > hf) & ~fal[w]).any())
                    out_farm.append(row0 | dict(turbine_alarm_share=np.nanmean(shares), farm_channel_det=np.mean(fhits), n_win=len(shares)))
                # attribution (slope configurations, physics scale, main variant)
                if cfg in SLOPE_CFG and scale == "physics" and (sk, tk) == ("cross", "EWMA"):
                    for name, kind, mag in FAULTS:
                        for j, (i, s0) in enumerate(valid):
                            w = slice(s0, s0 + WIN); m = sc.okT[i, w]
                            P1 = inject(kind, mag, T_["P"][i, w], T_["v"][i, w], T_["rho"][i, w], PC[i + 1])
                            r = (P1 - PT[i, w] - np.take_along_axis(sc.mu_off[i:i + 1], sc.bT[i:i + 1, w], 1)[0])[m]
                            cls, a, b, g, c = attribute(r, PT[i, w][m], ST[i, w][m], T_["v"][i, w][m])
                            out_att.append(dict(fold=f, scenario=s, config=cfg, fault=name, truth=kind, magnitude=mag, pred=cls, a=a, b=b, g=g, c=c, detected=bool(detected[name][j])))
        print("fold", f, "scenario", s, "done", flush=True)
    return out_det, out_att, out_abl, out_farm

if __name__ == "__main__":
    folds = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]
    with Pool(min(NPROC, len(folds)), initializer=init) as pool: res = pool.map(run_fold, folds)
    tag = os.environ.get("TAG", "")
    for k, name in enumerate(("det", "att", "abl", "farm")):
        pd.DataFrame([r for x in res for r in x[k]]).to_csv(V / f"{name}_v3{tag}.csv", index=False)
    print("finished")
