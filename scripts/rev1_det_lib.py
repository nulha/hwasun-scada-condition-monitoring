"""Engine of the detection analyses of the revision (D1 to D10). Saved predictions only, nothing is retrained.

The scorers, the fault injection, the windows and the thresholds are those of eval_v3_det.py and eval_sota_det.py; this module adds
  scales     C0 (one robust scale per turbine, no wind-speed bins), BW (binned scale times P_hat / P_rated, class Weighted of
             eval_sota_det.py), SI (scale of Equation (4) with the slope of the binned IEC curve of the same training subset),
             S for gradient boosting (finite-difference slope stored with the predictions) and for the IEC curve (its own slope)
  faults     ramp (derating that grows linearly from zero to the given value over the window)
  charts     EWMA weight and CUSUM reference value as arguments, merging gap of alarm episodes as argument
  thresholds matched to several false alarm rates (rule "top", see h_top), time from onset to first alarm per window
The command line of every script that imports this module starts with <work_dir> <v3_dir> <sota_dir> <n_proc>.
"""
import sys, os, math, pickle
os.environ["SELTAG"] = "_r1"                                              # selection map of exclusion rule R1
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sota_det as ES
E, L, V3 = ES.E, ES.L, ES.V3
ROOT = Path(__file__).resolve().parent.parent; O = ES.O; WIN = L.WIN_H; SCEN = E.SCEN
drop_txt = (ROOT / "results/reanalysis_A/drop_r1.txt").read_text().strip()
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in drop_txt.split(",") if x for sc in x.split(":")[2].split("+")}
EVQ = {(int(x.split(":")[0]), int(x.split(":")[1])) for x in "2:2,2:7,3:1,3:2,6:7,7:3,7:7,8:3,10:5,10:7".split(",")}
CFG = {"NN": "NN", "PINN": "PINN-sel", "GBM": "GBM", "IEC": "M1"}
Q_PUB = np.linspace(.95, .99999, 160); Q_EXT = np.r_[np.linspace(.5, .95, 181)[:-1], Q_PUB]
CURVES = {}

def init():
    E.init(); E.P.update(pickle.load(open(O / "sota_preds.pkl", "rb"))); V3.init()

# charts, episodes, thresholds
def run_stat(x, kind, lam=L.LAM, k=L.K_CUSUM, st0=None):
    """eval_v3_det.run_stat with the EWMA weight and the CUSUM reference value as arguments."""
    n, T = x.shape; ok = np.isfinite(x); x0 = np.nan_to_num(x)
    if kind == "INST": return np.abs(x0), ()
    if kind == "EWMA":
        e = np.zeros(n) if st0 is None else st0[0].copy(); h = np.empty((n, T))
        for t in range(T): e = np.where(ok[:, t], lam * x0[:, t] + (1 - lam) * e, e); h[:, t] = e
        return np.abs(h) / math.sqrt(lam / (2 - lam)), (h,)
    sp = np.zeros(n) if st0 is None else st0[0].copy(); sn = np.zeros(n) if st0 is None else st0[1].copy(); hp = np.empty((n, T)); hn = np.empty((n, T))
    for t in range(T):
        sp = np.where(ok[:, t], np.maximum(0, sp + x0[:, t] - k), sp); sn = np.where(ok[:, t], np.maximum(0, sn - x0[:, t] - k), sn)
        hp[:, t] = sp; hn[:, t] = sn
    return np.maximum(hp, hn), (hp, hn)

def episodes(alarm, gap=L.MERGE_GAP):
    n = 0
    for a in alarm:
        idx = np.flatnonzero(a)
        if len(idx): n += 1 + int((np.diff(idx) > gap).sum())
    return n

def far_grid(base, ok, hours, gap=L.MERGE_GAP, qs=Q_PUB):
    grid = np.unique(np.quantile(base[ok], qs))
    return grid, np.array([episodes(base > h, gap) / hours * 1000 for h in grid])

def h_first(grid, fars, tgt):
    """Rule of the submitted results: lowest threshold of the grid (from the 95 % quantile upwards) with a rate of at most tgt."""
    k = np.flatnonzero(fars <= tgt); return grid[k[0]] if len(k) else grid[-1]

def h_top(grid, fars, tgt):
    """Lowest threshold h such that the rate is at most tgt for every threshold of the grid from h upwards. Needed for the
    extended grid: the episode rate is not monotone, far below the usual thresholds the alarms merge into few long episodes."""
    k = len(grid) - 1
    while k > 0 and fars[k] <= tgt and fars[k - 1] <= tgt: k -= 1
    return grid[k]

def pick_threshold(stat, scorable, gap=L.MERGE_GAP, tgt=L.TARGET_FAR):
    hours = scorable.sum(); cands = np.unique(np.quantile(stat[scorable], np.linspace(.90, .99999, 300)))
    for h in cands:
        if episodes(stat > h, gap) / hours * 1000 <= tgt: return h
    return cands[-1]

# faults and windows
def inject(kind, mag, P0, v, rho, pc):
    if kind == "ramp": return P0 * (1 - mag * np.arange(len(P0)) / len(P0))
    return E.inject(kind, mag, P0, v, rho, pc)

def windows(ok0, f, win=WIN, seed0=100, need=150):
    """Windows of eval_v3_det.run_fold (seed0 = 100, 14 days); other seeds and lengths for the additional window sets."""
    wr = np.random.default_rng(seed0 + f); ws = []
    for _ in range(8):
        for i in range(8):
            for _ in range(50):
                s0 = int(wr.integers(5 * 24, max(5 * 24 + 1, ok0.shape[1] - win - 48)))
                if ok0[i, s0:s0 + win].sum() >= need: ws.append((i, s0)); break
    return ws

# IEC curve of the training subset and its slope
def iec_curve(f, t, s):
    if (f, t, s) not in CURVES:
        d = V3.DATA.get((f, t)); c = None
        if d is not None:
            tr, va = V3.subset(d, s)
            if len(tr) >= 150 and len(va) >= 30:                          # same units as run_v3.py
                vr = tr.wind_speed_mps * (tr.air_density_kgm3 / 1.225) ** (1 / 3)
                g = tr.assign(vr=vr).groupby(np.floor(vr / .5)).power_kw.agg(["mean", "size"]); g = g[g["size"] >= 5]
                x = np.r_[0, (g.index.to_numpy() + .5) * .5]; y = np.r_[0, g["mean"].to_numpy()]
                c = lambda v, rho, x=x, y=y: np.clip(np.interp(v * (rho / 1.225) ** (1 / 3), x, y), 0, L.R)
        CURVES[(f, t, s)] = c
    return CURVES[(f, t, s)]

def iec_grids(f, s, G, dr):
    """Prediction and finite-difference slope (kW per m/s, step 0.1 m/s as for gradient boosting) of the IEC curve on both quarters."""
    out = {}
    for sp in ("validation", "test"):
        v, rho = G[sp]["v"], G[sp]["rho"]; Pg = np.full(v.shape, np.nan); Sg = np.full(v.shape, np.nan)
        for t in range(1, 9):
            c = None if t - 1 in dr else iec_curve(f, t, s)
            if c is None: continue
            Pg[t - 1] = c(v[t - 1], rho[t - 1]); Sg[t - 1] = (c(v[t - 1] + .1, rho[t - 1]) - c(v[t - 1] - .1, rho[t - 1])) / .2
        out[sp] = (Pg, Sg)
    return out

# scorers
class Const:
    """Control (a): one robust location and scale per turbine from the validation quarter, no wind-speed bins (floor 5 kW as for the bins)."""
    def __init__(s, G, PV, PT):
        V_, T_ = G["validation"], G["test"]; s.T, s.PT = T_, PT; s.okV, s.okT = ES.base_ok(V_, PV), ES.base_ok(T_, PT)
        s.par = ES.per_turbine(V_["P"] - PV, s.okV); s.par[:, 1] = np.maximum(s.par[:, 1], 5.)
        s.zV = s.z(V_["P"] - PV, s.okV, slice(None)); s.zT = s.z(T_["P"] - PT, s.okT, slice(None)); s.peersT = L.loo_median(s.zT)
    def z(s, r, ok, rows): return np.where(ok, np.clip((r - s.par[rows, :1]) / s.par[rows, 1:2], -10, 10), np.nan)
    def zwin(s, i, w, Pw): return s.z((Pw - s.PT[i, w])[None], s.okT[i:i + 1, w], slice(i, i + 1))[0]

class Builder:
    """Scorers of one fold and scenario; predictions of dropped units are removed as in eval_sota_det.run_fold."""
    def __init__(s, f, scen, G):
        s.f, s.scen, s.G = f, scen, G; s.dr = [t - 1 for (ff, t, ss) in DROP if ff == f and ss == scen]; s.cache = {}; s.iec = None; s.pred = {}
    def preds(s, model):
        if model not in s.pred:
            g = lambda k, sp: E.pgrid(s.f, s.scen, CFG[model], s.G[sp]["times"], k)
            PV, PT = g(1, "validation").copy(), g(1, "test").copy(); PV[s.dr] = np.nan; PT[s.dr] = np.nan
            if model == "IEC": SV, ST = s.iec_slopes()
            else: SV, ST = g(2, "validation"), g(2, "test")
            s.pred[model] = (PV, PT, SV, ST)
        return s.pred[model]
    def iec_slopes(s):
        if s.iec is None: s.iec = iec_grids(s.f, s.scen, s.G, s.dr)
        return s.iec["validation"][1], s.iec["test"][1]
    def get(s, model, scale):
        if (model, scale) not in s.cache:
            PV, PT, SV, ST = s.preds(model); sc = None
            if np.isfinite(PT).sum():
                if scale == "B": sc = E.Scorer(s.G, PV, PT, SV, ST, "binned")
                elif scale == "S": sc = E.Scorer(s.G, PV, PT, SV, ST, "physics")
                elif scale == "C0": sc = Const(s.G, PV, PT)
                elif scale == "BW": sc = ES.Weighted(s.get(model, "B"), PV, PT)
                elif scale == "SI": sc = E.Scorer(s.G, PV, PT, *s.iec_slopes(), "physics")
                else: raise ValueError(scale)
            s.cache[(model, scale)] = sc
        return s.cache[(model, scale)]

# chain
def chain(sc, ws, T_, PC, faults, ev, row0, acc=("EWMA", L.LAM, L.K_CUSUM), score="cross", gap=L.MERGE_GAP, targets=(), win=WIN, keep=None):
    """Cross-turbine (or own) score, chart, thresholds, injected windows. Returns summary rows (one per fault), window records and,
    for keep = name of a fault, the arrays needed for the prequential threshold.
    Thresholds: cal (validation quarter), @1 and @2 (matched on the test quarter, rule of the submitted results), @1x (matched without
    the turbines of the event turbine-quarters), t<rate> (matched to further rates on the extended grid, rule h_top)."""
    kind, lam, kc = acc; hours = sc.okT.sum(); need = 100 * win // WIN
    valid = [(i, s0) for (i, s0) in ws if sc.okT[i, s0:s0 + win].sum() >= need]
    if not valid: return [], [], None
    if score == "cross":
        relV = sc.zV - L.loo_median(sc.zV); sd = 1.4826 * np.nanmedian(np.abs(relV - np.nanmedian(relV))); xV = relV / sd; xT = (sc.zT - sc.peersT) / sd
    else:
        sd = 1.4826 * np.nanmedian(np.abs(sc.zV - np.nanmedian(sc.zV))); xV = sc.zV / sd; xT = sc.zT / sd
    hV = pick_threshold(run_stat(xV, kind, lam, kc)[0], np.isfinite(xV), gap)
    base, hist = run_stat(xT, kind, lam, kc); grid, fars = far_grid(base, sc.okT, hours, gap)
    hs = {"cal": hV, "@1": h_first(grid, fars, 1.), "@2": h_first(grid, fars, 2.)}
    wne = np.ones(len(valid), bool)
    if ev is not None:
        ne = ~ev; hne = sc.okT[ne].sum(); wne = np.array([ne[i] for (i, s0) in valid], dtype=bool)
        hs["@1x"] = h_first(*far_grid(base[ne], sc.okT[ne], hne, gap), 1.) if ev.any() and hne else hs["@1"]
    if targets:
        ge, fe = far_grid(base, sc.okT, hours, gap, Q_EXT)
        for tg in targets: hs[f"t{tg:g}"] = h_top(ge, fe, tg)
    balarm = {k: base > h for k, h in hs.items()}
    row0 = row0 | dict(hours=int(hours), n_win=len(valid), n_win_ne=int(wne.sum()))
    for k, h in hs.items(): row0 |= {f"h_{k}": float(h), f"far_{k}": episodes(balarm[k], gap) / hours * 1000, f"share_{k}": float(balarm[k][sc.okT].mean())}
    st0 = tuple(np.array([hh[i, s0 - 1] for (i, s0) in valid]) for hh in hist); rows, wins, kept = [], [], None
    ti = np.array([i for (i, s0) in valid]); ts = np.array([s0 for (i, s0) in valid])
    for name, kf, mag in faults:
        zs = [sc.zwin(i, slice(s0, s0 + win), inject(kf, mag, T_["P"][i, s0:s0 + win], T_["v"][i, s0:s0 + win], T_["rho"][i, s0:s0 + win], PC[i + 1])) for (i, s0) in valid]
        xs = np.array([(z - sc.peersT[i, s0:s0 + win]) / sd if score == "cross" else z / sd for z, (i, s0) in zip(zs, valid)])
        stw = run_stat(xs, kind, lam, kc, st0 if st0 else None)[0]; row = row0 | dict(fault=name); rec = dict(turbine=ti + 1, s0=ts, ne=wne)
        for k, h in hs.items():
            new = (stw > h) & ~np.array([balarm[k][i, s0:s0 + win] for (i, s0) in valid]); hit = new.any(1)
            row[f"det_{k}"] = hit.mean(); rec[f"hit_{k}"] = hit
            if k in ("@1", "cal"): rec[f"delay_{k}"] = np.where(hit, new.argmax(1), np.nan).astype(np.float32)
        row["det_@1_ne"] = rec["hit_@1"][wne].mean() if wne.any() else np.nan
        if "@1x" in hs: row["det_@1x_ne"] = rec["hit_@1x"][wne].mean() if wne.any() else np.nan
        rows.append(row); wins.append(pd.DataFrame(rec).assign(fault=name, **{k: v for k, v in row0.items() if k in ("fold", "scenario", "method", "variant")}))
        if name == keep: kept = dict(base=base.astype(np.float32), ok=sc.okT, valid=valid, stw=stw.astype(np.float32), hV=float(hV))
    return rows, wins, kept

def fold_context(f):
    G = E.fold_grids(f); T_ = G["test"]
    trf = E.S[(E.S.fold == f) & (E.S.split == "train") & E.S.is_normal]; PC = {t: E.curve(g) for t, g in trf.groupby("turbine_id")}
    okT0 = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25); ev = np.array([(f, t) in EVQ for t in range(1, 9)])
    return G, T_, PC, okT0, ev
