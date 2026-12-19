"""Detection benchmark of the state-of-the-art baselines and of calibration variants, on the injected windows and with the chain of
eval_v3_det.py (cross-turbine score, EWMA, thresholds matched at 1 episode / 1000 h or calibrated on the validation quarter).
Usage: python -I eval_sota_det.py <work_dir> <v3_dir> <sota_dir> [n_proc]
  normal-power models with a residual scale : binned (per turbine and wind-speed bin), physics (slope-based), learned (predictive scale
      of the model, recentred and rescaled per turbine), physics2 (slope-based with an additional curvature term), physics3 (slope-based
      with a turbulence term, curvature times squared wind speed); the suffix +w weights the standardised residual by the predicted power
  detectors that see the measured power     : AE-P (power reconstruction residual of the autoencoder), AE (log reconstruction error),
      IF (isolation forest score); standardised per turbine and wind-speed bin like a residual
Calibration variants: threshold of the validation quarter ("cal") against a prequential threshold from the test statistics of the up to
four preceding folds (one year of out-of-sample scores).
Writes det_sota.csv, det_sota_paired.csv, far_sota_units.csv, preq_sota.csv, preq_sota_units.csv into <sota_dir>.
Environment: FOLDS (comma-separated), TAG (suffix of the output files), DROP (sensitivity analysis: units that are not scored, as
fold:turbine:scenario+scenario, comma-separated, e.g. 10:5:m1+m3+m6+m12), SELTAG (suffix of the selection map), EVQ (sensitivity analysis:
turbine-quarters with a sustained field event, as fold:turbine, comma-separated; adds the threshold matched without these turbines and the
detection rates on the windows of the other turbines with both thresholds, and writes preq_sota_evq.csv).
"""
import sys, os, pickle
argv = sys.argv; sys.argv = argv[:3]
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L, eval_v3_det as E, run_sota as RS
V3 = RS.V3; sys.argv = argv
W, V, O = Path(argv[1]), Path(argv[2]), Path(argv[3]); NPROC = int(argv[4]) if len(argv) > 4 else 10
WIN = L.WIN_H; SCEN = E.SCEN
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}
EVQ = {(int(x.split(":")[0]), int(x.split(":")[1])) for x in os.environ.get("EVQ", "").split(",") if x}
METHODS = [("IEC", "M1", "binned"), ("GP", "GP", "binned"), ("GP-sigma", "GP", "learned"), ("GBM", "GBM", "binned"), ("NN", "NN", "binned"),
           ("LSTM", "LSTM", "binned"), ("LSTM-slope", "LSTM", "physics"), ("DE", "DE", "binned"), ("DE-sigma", "DE", "learned"), ("DE-slope", "DE", "physics"),
           ("AE-P", "AE", "ae-p"), ("AE", "AE", "ae"), ("IF", None, "if"),
           ("NN-slope", "NN", "physics"), ("PINN", "PINN-sel", "physics"), ("PINN-curv", "PINN-sel", "physics2"),
           ("PINN-bin", "PINN-sel", "binned"), ("PINN-turb", "PINN-sel", "physics3"), ("PINN-bin-w", "PINN-sel", "binned+w"), ("PINN-turb-w", "PINN-sel", "physics3+w")]
MODELS = {}

def init():
    E.init(); E.P.update(pickle.load(open(O / "sota_preds.pkl", "rb"))); MODELS.update(pickle.load(open(O / "sota_models.pkl", "rb"))); V3.init()

def base_ok(G, *arrs):
    ok = G["normal"] & (G["v"] >= 3.5) & (G["v"] <= 25)
    for a in arrs: ok = ok & np.isfinite(a)
    return ok

def per_turbine(u, ok, min_n=50):
    """median and robust sd per turbine; turbines with fewer than min_n hours take the medians of the others"""
    par = [(np.median(u[i][ok[i]]), 1.4826 * np.median(np.abs(u[i][ok[i]] - np.median(u[i][ok[i]])))) if ok[i].sum() >= min_n else None for i in range(8)]
    good = [p for p in par if p is not None]; fb = tuple(np.median(np.array(good), 0)) if good else (0., 1.)
    return np.array([p if p is not None else fb for p in par])

class Learned:
    """Residual divided by the predictive scale of the model, recentred and rescaled per turbine on the validation quarter."""
    def __init__(s, G, PV, PT, QV, QT):
        V_, T_ = G["validation"], G["test"]; s.T, s.PT, s.QT = T_, PT, np.maximum(QT, 1.)
        s.okV, s.okT = base_ok(V_, PV, QV), base_ok(T_, PT, QT); s.par = per_turbine((V_["P"] - PV) / np.maximum(QV, 1.), s.okV)
        s.zV = s.z((V_["P"] - PV) / np.maximum(QV, 1.), s.okV, slice(None)); s.zT = s.z((T_["P"] - PT) / s.QT, s.okT, slice(None)); s.peersT = L.loo_median(s.zT)
    def z(s, u, ok, rows): return np.where(ok, np.clip((u - s.par[rows, :1]) / s.par[rows, 1:2], -10, 10), np.nan)
    def zwin(s, i, w, Pw): return s.z(((Pw - s.PT[i, w]) / s.QT[i, w])[None], s.okT[i:i + 1, w], slice(i, i + 1))[0]

CGRID = np.r_[0., np.geomspace(.05, 5., 12)]
class Curved:
    """Slope-based scale with a second-order term of the hourly averaging: sigma^2 = a^2 + (b dP/dv)^2 + (c v^vpow d2P/dv2)^2.
    vpow = 0: plain curvature term; vpow = 2: turbulence term (the within-hour variance of the wind speed is I^2 v^2, so that the scatter of
    the turbulence intensity I between hours gives a power scatter of 0.5 |d2P/dv2| v^2 sd(I^2)).
    The curvature is the derivative of the median slope per 0.5 m/s bin of the validation quarter."""
    def __init__(s, G, PV, PT, SV, ST, vpow=0):
        V_, T_ = G["validation"], G["test"]; s.T, s.PT, s.ST, s.vpow = T_, PT, ST, vpow; s.okV, s.okT = base_ok(V_, PV, SV), base_ok(T_, PT, ST)
        ctr = np.arange(3.75, 25, .5); bins = lambda v: np.clip(((np.nan_to_num(v) - 3.5) / .5).astype(int), 0, len(ctr) - 1)
        pool = pd.Series(SV[s.okV]).groupby(bins(V_["v"][s.okV])).median().reindex(range(len(ctr))).interpolate(limit_direction="both").to_numpy(); s.curv = []
        for i in range(8):
            g = pd.Series(SV[i][s.okV[i]]).groupby(bins(V_["v"][i][s.okV[i]])).agg(["median", "size"]).reindex(range(len(ctr)))
            m = np.where(g["size"].to_numpy() >= 5, g["median"].to_numpy(), pool); s.curv.append(np.abs(np.gradient(m, ctr)))
        s.ctr = ctr; kV = s.kappa(V_["v"], slice(None)); rV = V_["P"] - PV; par = []
        for i in range(8):
            ok = s.okV[i]
            if ok.sum() < 50: par.append(None); continue
            x = rV[i][ok]; med = np.median(x); e = np.abs(x - med); sl2 = SV[i][ok] ** 2; k2 = kV[i][ok] ** 2; best = None
            for a in np.geomspace(5, 200, 30):
                for b in np.geomspace(.02, 2., 40):
                    q = a * a + b * b * sl2
                    for c in CGRID / 11. ** vpow:
                        sig = np.sqrt(q + c * c * k2); nll = np.mean(np.log(sig) + e / sig)
                        if best is None or nll < best[0]: best = (nll, a, b, c)
            par.append((med,) + best[1:])
        good = [p for p in par if p is not None]; fb = tuple(np.median(np.array(good), 0)) if good else (0., 50., .5, 0.)
        s.par = np.array([p if p is not None else fb for p in par])
        s.zV = s.z(rV, SV, kV, s.okV, slice(None)); s.zT = s.z(T_["P"] - PT, ST, s.kappa(T_["v"], slice(None)), s.okT, slice(None)); s.peersT = L.loo_median(s.zT)
    def kappa(s, v, rows): return np.array([np.interp(np.nan_to_num(vi), s.ctr, k) * np.nan_to_num(vi) ** s.vpow for vi, k in zip(v, s.curv[rows])])
    def z(s, r, sl, k, ok, rows):
        p = s.par[rows]; sig = np.sqrt(p[:, 1:2] ** 2 + (p[:, 2:3] * np.nan_to_num(sl)) ** 2 + (p[:, 3:4] * k) ** 2)
        return np.where(ok, np.clip((r - p[:, :1]) / (1.4826 * np.log(2) * sig), -10, 10), np.nan)
    def zwin(s, i, w, Pw):
        r = slice(i, i + 1); return s.z((Pw - s.PT[i, w])[None], s.ST[r, w], s.kappa(s.T["v"][r, w], r), s.okT[r, w], r)[0]

class Weighted:
    """Standardised residual of another scorer times the predicted power relative to rated power (matched to losses proportional to power)."""
    def __init__(s, sc, PV, PT):
        s.sc, s.okV, s.okT = sc, sc.okV, sc.okT; s.wT = np.clip(np.nan_to_num(PT) / L.R, .02, 1.); s.zV, s.zT = sc.zV * np.clip(np.nan_to_num(PV) / L.R, .02, 1.), sc.zT * s.wT
        s.peersT = L.loo_median(s.zT)
    def zwin(s, i, w, Pw): return s.sc.zwin(i, w, Pw) * s.wT[i, w]

class Direct:
    """Detector that sees the measured power: fn(i, grids, hours, power) -> hourly score, standardised per turbine and wind-speed bin."""
    def __init__(s, G, fn):
        V_, T_ = G["validation"], G["test"]; s.T, s.fn = T_, fn
        sV = np.array([fn(i, V_, slice(None), V_["P"][i]) for i in range(8)]); sT = np.array([fn(i, T_, slice(None), T_["P"][i]) for i in range(8)])
        s.okV, s.okT = base_ok(V_, sV), base_ok(T_, sT)
        s.k = 1000. / max(1.4826 * np.median(np.abs(sV[s.okV] - np.median(sV[s.okV]))), 1e-12)       # unit in which the floor of binned_scales is negligible
        s.mu, s.sg = L.binned_scales(s.k * sV, V_["v"], s.okV)
        s.zV = L.z_binned(s.k * sV, V_["v"], s.okV, s.mu, s.sg); s.zT = L.z_binned(s.k * sT, T_["v"], s.okT, s.mu, s.sg); s.peersT = L.loo_median(s.zT)
    def zwin(s, i, w, Pw):
        r = slice(i, i + 1); return L.z_binned(s.k * s.fn(i, s.T, w, Pw)[None], s.T["v"][r, w], s.okT[r, w], s.mu[r], s.sg[r])[0]

def features(Gs, i, w, Pw): return np.c_[Gs["v"][i, w], Gs["rho"][i, w], Gs["ctx"][i, w], Pw / L.R]

def ae_fn(f, s, which):
    mods = [MODELS.get((f, t, s, "AE")) for t in range(1, 9)]
    def fn(i, Gs, w, Pw):
        out = np.full(len(Pw), np.nan); X = features(Gs, i, w, Pw); m = np.isfinite(X).all(1)
        if mods[i] is not None and m.any():
            e, p = RS.ae_apply(mods[i], X[m]); out[m] = np.log(e + 1e-8) if which == "ae" else Pw[m] - p
        return out
    return fn

def if_fn(f, s):
    from sklearn.ensemble import IsolationForest
    mods = []
    for t in range(1, 9):
        tr, va = V3.subset(V3.DATA[(f, t)], s) if (f, t) in V3.DATA else ([], [])
        if len(tr) < 150 or len(va) < 30: mods.append(None); continue
        X = RS.ae_features(pd.concat([tr, va])); mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
        mods.append((mu, sd, IsolationForest(n_estimators=200, max_samples=256, random_state=0).fit((X - mu) / sd)))
    def fn(i, Gs, w, Pw):
        out = np.full(len(Pw), np.nan); X = features(Gs, i, w, Pw); m = np.isfinite(X).all(1)
        if mods[i] is not None and m.any(): out[m] = -mods[i][2].score_samples((X[m] - mods[i][0]) / mods[i][1])
        return out
    return fn

def chain(sc, ws, T_, PC, row0, ev=None):
    hours = sc.okT.sum(); valid = [(i, s0) for (i, s0) in ws if sc.okT[i, s0:s0 + WIN].sum() >= 100]
    if not valid: return [], None
    relV = sc.zV - L.loo_median(sc.zV); sd = 1.4826 * np.nanmedian(np.abs(relV - np.nanmedian(relV))); xV = relV / sd; xT = (sc.zT - sc.peersT) / sd
    statV = E.run_stat(xV, "EWMA")[0]; hV = L.pick_threshold(statV, np.isfinite(xV))
    base, hist = E.run_stat(xT, "EWMA"); grid, fars = E.far_grid(base, sc.okT, hours)
    hs = {"cal": hV, "@1": E.h_at(grid, fars, 1.), "@2": E.h_at(grid, fars, 2.)}
    if ev is not None:                                                # threshold matched without the turbines with a sustained field event in this quarter
        ne = ~ev; hne = sc.okT[ne].sum(); hs["@1x"] = E.h_at(*E.far_grid(base[ne], sc.okT[ne], hne), 1.) if ev.any() and hne else hs["@1"]
        wne = np.array([ne[i] for (i, s0) in valid]); far = lambda m: L.episodes(base[m] > hs["@1"]) / max(sc.okT[m].sum(), 1) * 1000
        row0 = row0 | dict(n_win_ne=int(wne.sum()), hours_ne=int(hne), h1=hs["@1"], h1x=hs["@1x"], far1_ne=far(ne), far1_ev=far(ev) if ev.any() else np.nan)
    balarm = {k: base > h for k, h in hs.items()}
    row0 = row0 | dict(hours=int(hours), far_cal=L.episodes(balarm["cal"]) / hours * 1000, n_win=len(valid)); rows, keep = [], {}
    st0 = (np.array([hist[0][i, s0 - 1] for (i, s0) in valid]),)
    for name, kind, mag in E.FAULTS:
        zs = [sc.zwin(i, slice(s0, s0 + WIN), E.inject(kind, mag, T_["P"][i, s0:s0 + WIN], T_["v"][i, s0:s0 + WIN], T_["rho"][i, s0:s0 + WIN], PC[i + 1])) for (i, s0) in valid]
        stw = E.run_stat(np.array([(z - sc.peersT[i, s0:s0 + WIN]) / sd for z, (i, s0) in zip(zs, valid)]), "EWMA", st0)[0]
        hit = {k: np.array([((stw[j] > h) & ~balarm[k][i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(valid)]) for k, h in hs.items()}
        row = row0 | dict(fault=name, det_cal=hit["cal"].mean(), det1=hit["@1"].mean(), det2=hit["@2"].mean())
        if ev is not None: row |= dict(det1_ne=hit["@1"][wne].mean() if wne.any() else np.nan, det1x_ne=hit["@1x"][wne].mean() if wne.any() else np.nan)
        rows.append(row)
        if name == "derate5": keep = stw.astype(np.float32)
    return rows, dict(base=base.astype(np.float32), ok=sc.okT, valid=valid, stw=keep, hV=float(hV),
                      epi=[L.episodes(balarm["cal"][i:i + 1]) for i in range(8)], hrs=sc.okT.sum(1))

def run_fold(f):
    G = E.fold_grids(f); T_ = G["test"]; rows, keep = [], {}
    for split in ("validation", "test"):
        d = E.S[(E.S.fold == f) & (E.S.split == split)]; G[split]["ctx"] = np.stack([L.grid(d, c, G[split]["times"]) for c in L.CTX], -1)
    trf = E.S[(E.S.fold == f) & (E.S.split == "train") & E.S.is_normal]; PC = {t: E.curve(g) for t, g in trf.groupby("turbine_id")}
    okT0 = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25); wr = np.random.default_rng(100 + f); ws = []
    for _ in range(8):                                                # identical windows to eval_v3_det.run_fold
        for i in range(8):
            for _ in range(50):
                s0 = int(wr.integers(5 * 24, max(5 * 24 + 1, okT0.shape[1] - WIN - 48)))
                if okT0[i, s0:s0 + WIN].sum() >= 150: ws.append((i, s0)); break
    ev = np.array([(f, t) in EVQ for t in range(1, 9)]) if EVQ else None
    for s in SCEN:
        dr = [t - 1 for (ff, t, ss) in DROP if ff == f and ss == s]
        nodrop = lambda fn: (lambda i, Gs, w, Pw: np.full(len(Pw), np.nan) if i in dr else fn(i, Gs, w, Pw))
        for name, cfg, kind in METHODS:
            if kind == "if": sc = Direct(G, nodrop(if_fn(f, s)))
            elif kind in ("ae", "ae-p"): sc = Direct(G, nodrop(ae_fn(f, s, kind)))
            else:
                g = lambda k, sp: E.pgrid(f, s, cfg, G[sp]["times"], k); PV, PT = g(1, "validation").copy(), g(1, "test").copy(); PV[dr] = np.nan; PT[dr] = np.nan
                if np.isfinite(PT).sum() == 0: continue
                base = kind.split("+")[0]
                if base == "learned": sc = Learned(G, PV, PT, g(3, "validation"), g(3, "test"))
                elif base in ("physics2", "physics3"): sc = Curved(G, PV, PT, g(2, "validation"), g(2, "test"), 2 * (base == "physics3"))
                else: sc = E.Scorer(G, PV, PT, g(2, "validation"), g(2, "test"), base)
                if kind.endswith("+w"): sc = Weighted(sc, PV, PT)
            r, k = chain(sc, ws, T_, PC, dict(fold=f, scenario=s, method=name), ev); rows += r
            if k is not None: keep[(s, name)] = k
        print("fold", f, "scenario", s, "done", flush=True)
    return rows, keep

def boot(d, rng, n=4000):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975)

if __name__ == "__main__":
    folds = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]; tag = os.environ.get("TAG", "")
    with Pool(min(NPROC, len(folds)), initializer=init) as pool: res = pool.map(run_fold, folds)
    D = pd.DataFrame([r for x in res for r in x[0]]); D.to_csv(O / f"det_sota{tag}.csv", index=False); K = {f: x[1] for f, x in zip(folds, res)}
    pd.set_option("display.width", 250); names = [m[0] for m in METHODS]; rng = np.random.default_rng(0)
    for fl in ("derate3", "derate5", "derate10", "cap90", "anemo0.5", "yaw10"):
        print(f"=== detection rate at 1 episode / 1000 h: {fl}"); print(D[D.fault == fl].pivot_table(index="method", columns="scenario", values="det1").reindex(names)[list(SCEN)].round(3).to_string())
    print("=== mean over the eleven faults"); print(D.pivot_table(index="method", columns="scenario", values="det1").reindex(names)[list(SCEN)].round(3).to_string())
    print("=== realised false-alarm rate with the threshold of the validation quarter (fold mean)")
    print(D[D.fault == "derate5"].pivot_table(index="method", columns="scenario", values="far_cal").reindex(names)[list(SCEN)].round(2).to_string())
    out = []
    for s in SCEN:
        for fl in sorted(D.fault.unique()) + ["all"]:
            x = D[D.scenario == s] if fl == "all" else D[(D.scenario == s) & (D.fault == fl)]; pv = x.pivot_table(index="fold", columns="method", values="det1")
            for m in names:
                if m == "PINN" or m not in pv: continue
                d, lo, hi = boot((pv[m] - pv["PINN"]).dropna(), rng); out.append(dict(scenario=s, fault=fl, method=m, det=pv[m].mean(), ref=pv["PINN"].mean(), delta=d, lo=lo, hi=hi))
    pd.DataFrame(out).to_csv(O / f"det_sota_paired{tag}.csv", index=False)
    # false alarms per fold-turbine unit (for the exclusion of quarters with sustained field events)
    pd.DataFrame([dict(fold=f, scenario=s, method=m, turbine=i + 1, episodes=k["epi"][i], hours=int(k["hrs"][i])) for f in folds for (s, m), k in K[f].items() for i in range(8)]
                 ).to_csv(O / f"far_sota_units{tag}.csv", index=False)
    # prequential threshold: test statistics of the up to four preceding folds
    out = []; units = []; HP = {}
    for f in folds:
        for (s, m), k in K[f].items():
            prev = [K[g][(s, m)] for g in range(max(1, f - 4), f) if g in K and (s, m) in K[g]]; h = k["hV"]
            if prev:
                allv = np.concatenate([p["base"][p["ok"]] for p in prev]); hours = sum(p["ok"].sum() for p in prev)
                for h in np.unique(np.quantile(allv, np.linspace(.90, .99999, 300))):
                    if sum(L.episodes(p["base"] > h) for p in prev) / hours * 1000 <= L.TARGET_FAR: break
                HP[(f, s, m)] = h
            for lab, hh in (("cal", k["hV"]), ("preq", h)):
                al = k["base"] > hh; det = np.mean([((k["stw"][j] > hh) & ~al[i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(k["valid"])])
                out.append(dict(fold=f, scenario=s, method=m, threshold=lab, n_prev=len(prev), h=hh, episodes=L.episodes(al), hours=int(k["ok"].sum()), det5=det))
                units += [dict(fold=f, scenario=s, method=m, threshold=lab, turbine=i + 1, episodes=L.episodes(al[i:i + 1]), hours=int(k["ok"][i].sum())) for i in range(8)]
    PQ = pd.DataFrame(out); PQ.to_csv(O / f"preq_sota{tag}.csv", index=False); pd.DataFrame(units).to_csv(O / f"preq_sota_units{tag}.csv", index=False)
    if EVQ:                                                           # the same thresholds on the turbines without a sustained field event; "preqx" is calibrated without the event turbine-quarters
        out = []; nev = lambda g: np.array([(g, t) not in EVQ for t in range(1, 9)])
        for f in folds:
            for (s, m), k in K[f].items():
                hx = {"cal": k["hV"]}; prev = [(g, K[g][(s, m)]) for g in range(max(1, f - 4), f) if g in K and (s, m) in K[g]]
                if prev:
                    hx["preq"] = HP[(f, s, m)]; allv = np.concatenate([p["base"][nev(g)][p["ok"][nev(g)]] for g, p in prev]); hours = sum(p["ok"][nev(g)].sum() for g, p in prev)
                    for h in np.unique(np.quantile(allv, np.linspace(.90, .99999, 300))):
                        if sum(L.episodes(p["base"][nev(g)] > h) for g, p in prev) / hours * 1000 <= L.TARGET_FAR: break
                    hx["preqx"] = h
                ne = nev(f); wne = np.array([ne[i] for (i, s0) in k["valid"]])
                for lab, hh in hx.items():
                    al = k["base"] > hh; hit = np.array([((k["stw"][j] > hh) & ~al[i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(k["valid"])])
                    out.append(dict(fold=f, scenario=s, method=m, threshold=lab, n_prev=len(prev), h=hh, episodes=L.episodes(al), hours=int(k["ok"].sum()), det5=hit.mean(),
                                    episodes_ne=L.episodes(al[ne]), hours_ne=int(k["ok"][ne].sum()), det5_ne=hit[wne].mean() if wne.any() else np.nan, n_win=len(wne), n_win_ne=int(wne.sum())))
        pd.DataFrame(out).to_csv(O / f"preq_sota_evq{tag}.csv", index=False)
    for lo_f in (2, 5):
        x = PQ[PQ.fold >= lo_f].groupby(["method", "threshold", "scenario"]).apply(lambda g: g.episodes.sum() / g.hours.sum() * 1000, include_groups=False).unstack()[list(SCEN)]
        show = [m for m in ("IEC", "GBM", "NN", "NN-slope", "DE-sigma", "PINN", "PINN-curv", "PINN-bin", "PINN-turb", "PINN-bin-w", "PINN-turb-w") if m in x.index.get_level_values(0)]
        print(f"=== pooled realised false-alarm rate, folds >= {lo_f}"); print(x.loc[show].round(2).to_string())
        y = PQ[PQ.fold >= lo_f].pivot_table(index=["method", "threshold"], columns="scenario", values="det5")[list(SCEN)]
        print("    detection of 5 % derating at these thresholds"); print(y.loc[show].round(3).to_string())
    print("finished")
