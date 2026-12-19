"""D11: the detection runs of package DET (rev1_det_run.py) repeated with the
anemometer faults injected into the wind-speed input instead of the measured power.
Usage: python -I rev1_win_run.py <work_dir> <v3_dir> <sota_dir> <n_proc> <out_dir> <job> <pred_dir> [<det_dir>]
  main    rev1_det_run.run_main      -> main_rows.csv, main_win.pkl, main_rows42.csv, main_win42.pkl, abl_rows.csv, abl_win.pkl, preq.csv, iec_check.csv
  charts  rev1_det_run.run_charts    -> charts_rows.csv, charts_win.pkl, charts_val.csv
  half    rev1_det_run.run_half      -> half_rows.csv
  d9      rev1_det_d9 (phases 1, 2)  -> d9_thresholds.csv, d9_rows.csv
  d10     derating with a changed reading, injected into the input (item D10 repeated) -> d10_*.csv
  att     attribution of the fault class for NN and the selected constrained model with the slope-based scale -> att_rows.csv
  compare every number that should not have changed against <det_dir> (the runs of package DET) -> compare.csv
The functions of rev1_det_run.py and rev1_det_d9.py are used as they are. Three things are replaced before they run:
  the fault list     anemo0.3 / 0.5 / 1.0 are injected into the input (kind "anemo-in"); the power-side versions of package DET are
                     computed in the same run under the names anemo0.3_pw / 0.5_pw / 1.0_pw and written to separate files with the
                     prefix pw_, so that every output file holds the same eleven settings as before; main also carries a check fault
                     (5 % derating through the new code path with an unchanged input), which is compared with the derating and dropped
  D.inject           returns, for the new kinds, the power of the window (unchanged, or derated) together with the key of the changed input
  D.Builder          returns scorers that score such a window at the changed input: prediction and slope of the model, wind-speed bin
                     of the binned scale, weight of BW, IEC slope of SI and the operating range (3.5-25 m/s) are taken at the changed
                     wind speed; scale parameters, labels, reference of the other turbines, chart state and thresholds are untouched
Predictions at the changed input: rev1_win_preds.py (NN, selected constrained model, GBM); the IEC curve is evaluated directly.
"""
import sys, os, shutil, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_lib as D
import rev1_det_run as RUN
import rev1_det_d9 as D9
from rev1_win_pert import VFUN, DELTA, EPS, dkey, ekey
E, L, ES, WIN, SCEN = D.E, D.L, D.ES, D.WIN, D.SCEN; R = L.R
OUT, JOB, PRED = Path(sys.argv[5]), sys.argv[6], Path(sys.argv[7]); DET = Path(sys.argv[8]) if len(sys.argv) > 8 else None; NPROC = int(sys.argv[4])
assert "rev1/win" in str(OUT.resolve())

# fault list
ANEMO = [x for x in E.FAULTS if x[1] == "wind-offset"]; CHK = "derate5_inchk"
STEP = [x for x in E.FAULTS if x[1] != "wind-offset"] + [(n, "anemo-in", m) for (n, k, m) in ANEMO] + [(n + "_pw", k, m) for (n, k, m) in ANEMO]
RUN.STEP = STEP + ([(CHK, "derate-in", (.05, 0.))] if JOB == "main" else []); D9.STEP = STEP
TRUTH = {"anemo-in": "wind-offset"}

class Pert:
    """Fault window: power of the window and key of the changed wind-speed input (rev1_win_pert.VFUN)."""
    def __init__(s, P, key): s.P, s.key = P, key

_inject = D.inject
def inject(kind, mag, P0, v, rho, pc):
    if kind == "anemo-in": return Pert(P0, dkey(mag))                     # power as measured, reading v + delta
    if kind == "derate-in": return Pert(P0 * (1 - mag[0]), ekey(mag[1]))  # derated power, reading v (1 + eps)
    return _inject(kind, mag, P0, v, rho, pc)
D.inject = inject

# scorers at the changed input
_PRED = {}
def preds(f):
    if f not in _PRED: _PRED[f] = pickle.load(open(PRED / f"win_preds_f{f}.pkl", "rb"))
    return _PRED[f]

def bins(v): return np.clip(np.digitize(np.nan_to_num(v), L.EDGES) - 1, 0, len(L.EDGES) - 2)

class Direct:
    """A scorer of rev1_det_lib.Builder; zwin scores a window of class Pert at the changed input and everything else as before."""
    def __init__(s, sc, B, model, scale): s.sc, s.B, s.model, s.scale = sc, B, model, scale
    def __getattr__(s, k): return getattr(s.sc, k)
    def parts(s, i, w, key):
        T_ = s.B.G["test"]; Pg, Sg = s.B.pgrid(s.model, key); v2 = VFUN[key](T_["v"][i, w])
        return v2, Pg[i, w], Sg[i, w], T_["normal"][i, w] & (v2 >= 3.5) & (v2 <= 25) & np.isfinite(Pg[i, w])
    def zwin(s, i, w, Pw):
        if not isinstance(Pw, Pert): return s.sc.zwin(i, w, Pw)
        if s.scale == "BW": return s.sc.sc.zwin(i, w, Pw) * np.clip(np.nan_to_num(s.B.pgrid(s.model, Pw.key)[0][i, w]) / R, .02, 1.)
        v2, p2, s2, ok = s.parts(i, w, Pw.key); r = (Pw.P - p2)[None]; rows = slice(i, i + 1)
        if s.scale == "C0": return s.sc.z(r, ok[None], rows)[0]
        if s.scale == "SI": s2 = s.B.pgrid("IEC", Pw.key)[1][i, w]
        if s.scale in ("S", "SI"): ok = ok & np.isfinite(s2)
        return s.sc.z(r, v2[None], s2[None], ok[None], bins(v2)[None], rows)[0]

class Builder(D.Builder):
    def __init__(s, f, scen, G): super().__init__(f, scen, G); s.pp = {}; s.px = {}
    def pgrid(s, model, key):
        """Prediction and slope of a model on the test grid at the changed wind speed; rows of units that are not scored stay empty."""
        if (model, key) not in s.pp:
            T_ = s.G["test"]; times = T_["times"]; v2 = VFUN[key](T_["v"]); Pg = np.full(v2.shape, np.nan); Sg = np.full(v2.shape, np.nan)
            for t in range(1, 9):
                if t - 1 in s.dr: continue
                if model == "IEC":
                    c = D.iec_curve(s.f, t, s.scen)
                    if c is None: continue
                    rho = T_["rho"][t - 1]; Pg[t - 1] = c(v2[t - 1], rho).astype(np.float32); Sg[t - 1] = (c(v2[t - 1] + .1, rho) - c(v2[t - 1] - .1, rho)) / .2
                else:
                    r = preds(s.f).get((t, s.scen, model))
                    if r is None: continue
                    ix = pd.DatetimeIndex(r["dt"]); keep = ~ix.duplicated()
                    for g, a in ((Pg, r["P"][key]), (Sg, r["S"][key])): g[t - 1] = pd.Series(a[keep], index=ix[keep]).reindex(times).to_numpy()
            s.pp[(model, key)] = (Pg, Sg)
        return s.pp[(model, key)]
    def get(s, model, scale):
        if (model, scale) not in s.px:
            sc = super().get(model, scale); s.px[(model, scale)] = None if sc is None else Direct(sc, s, model, scale)
        return s.px[(model, scale)]
D.Builder = Builder

# D10 with the changed reading in the input
METH10 = [("PINN", "S"), ("PINN", "B"), ("NN", "S"), ("NN", "B"), ("GBM", "B"), ("IEC", "B")]; DER = (.05, .10)
F10 = [(f"d{int(d * 100)}_eps{e * 100:+g}", "derate-in", (d, e)) for d in DER for e in EPS]
def run_d10(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); rows, size = [], []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in METH10:
            sc = B.get(model, scale)
            if sc is None: continue
            rows += D.chain(sc, ws, T_, PC, F10, ev, dict(fold=f, scenario=s, method=f"{model}+{scale}", variant="cross+EWMA"))[0]
    for e in EPS:                                        # size of the assumption: reference curve at the changed against the stored reading
        num = den = n = 0.
        for (i, s0) in ws:
            w = slice(s0, s0 + WIN); ok = okT0[i, w]; v = T_["v"][i, w][ok]; rho = T_["rho"][i, w][ok]
            num += (PC[i + 1](v * (1 + e), rho) - PC[i + 1](v, rho)).sum(); den += PC[i + 1](v, rho).sum(); n += ok.sum()
        size.append(dict(fold=f, eps=e, sum_change_kw=num, sum_curve_kw=den, hours=n))
    print("fold", f, "done", flush=True); return rows, size

def six(P, idx=None): A = P if idx is None else P[idx]; return np.nanmean(np.nanmean(A, axis=0))

def d10_tables(res):
    X = pd.DataFrame([r for x in res for r in x[0]]); X.to_csv(OUT / "d10_rows.csv", index=False)
    S = pd.DataFrame([r for x in res for r in x[1]]).groupby("eps")[["sum_change_kw", "sum_curve_kw", "hours"]].sum()
    S["change_pct_of_rated"] = S.sum_change_kw / S.hours / R * 100; S["change_pct_of_power"] = S.sum_change_kw / S.sum_curve_kw * 100; S.to_csv(OUT / "d10_size.csv")
    M = pd.read_csv(DET / "main_rows.csv"); M = M[(M.variant == "cross+EWMA") & M.fault.isin(["derate5", "derate10"])]
    Z = X[X.fault.isin(["d5_eps+0", "d10_eps+0"])].assign(fault=lambda x: x.fault.map({"d5_eps+0": "derate5", "d10_eps+0": "derate10"}))
    C = Z.merge(M, on=["fold", "scenario", "method", "fault"], suffixes=("", "_main")); C["diff"] = (C["det_@1"] - C["det_@1_main"]).abs()
    pd.DataFrame([dict(rows=len(C), rows_d10=len(Z), max_abs_diff=C["diff"].max())]).to_csv(OUT / "d10_check.csv", index=False)
    print("check eps = 0 (new code path against the derating of package DET):", len(C), "of", len(Z), "rows compared, largest difference", C["diff"].max())
    T = X.groupby(["method", "fault", "scenario"])["det_@1"].mean().unstack()[list(SCEN)]; T["six"] = T.mean(axis=1); T.round(4).to_csv(OUT / "d10_table.csv")
    rng = np.random.default_rng(0); out = []; BI = rng.integers(0, 10, (10000, 10))
    cube = {(m, fl): g.pivot(index="fold", columns="scenario", values="det_@1").reindex(index=range(1, 11), columns=list(SCEN)).to_numpy() for (m, fl), g in X.groupby(["method", "fault"])}
    def ci(a, b):
        d = six(a) - six(b); bs = np.array([six(a, i) - six(b, i) for i in BI]); pos = int(sum(np.nanmean(a[k]) > np.nanmean(b[k]) for k in range(10)))
        return dict(delta=d, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), folds_positive=pos)
    for d in DER:
        z = f"d{int(d * 100)}_eps+0"
        for e in EPS:
            fl = f"d{int(d * 100)}_eps{e * 100:+g}"
            for m in ("PINN+S", "GBM+B", "IEC+B", "NN+S"):
                if e != 0: out.append(dict(derating=d, eps=e, compare=f"{m}: eps minus 0", a=six(cube[(m, fl)]), b=six(cube[(m, z)]), **ci(cube[(m, fl)], cube[(m, z)])))
            for m in ("GBM+B", "IEC+B", "NN+S"):
                out.append(dict(derating=d, eps=e, compare=f"PINN+S minus {m}", a=six(cube[("PINN+S", fl)]), b=six(cube[(m, fl)]), **ci(cube[("PINN+S", fl)], cube[(m, fl)])))
    pd.DataFrame(out).round(4).to_csv(OUT / "d10_diff.csv", index=False)

# attribution of the fault class (eval_v3_det.run_fold, slope-based scale)
def run_att(f):
    G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); out = []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model in ("NN", "PINN"):
            sc = B.get(model, "S")
            if sc is None: continue
            rows, wins, _ = D.chain(sc, ws, T_, PC, STEP, ev, dict(fold=f, scenario=s, method=f"{model}+S", variant="cross+EWMA"))
            if not rows: continue
            hit = {w.fault.iloc[0]: w["hit_@1"].to_numpy() for w in wins}; valid = [(i, s0) for (i, s0) in ws if sc.okT[i, s0:s0 + WIN].sum() >= 100]
            _, PT, _, ST = B.preds(model); off = lambda i, b: np.take_along_axis(sc.mu_off[i:i + 1], b[None], 1)[0]
            for name, kind, mag in STEP:
                for j, (i, s0) in enumerate(valid):
                    w = slice(s0, s0 + WIN); x = D.inject(kind, mag, T_["P"][i, w], T_["v"][i, w], T_["rho"][i, w], PC[i + 1])
                    if isinstance(x, Pert):
                        v2, p2, s2, m = sc.parts(i, w, x.key); m = m & np.isfinite(s2); res = E.attribute((x.P - p2 - off(i, bins(v2)))[m], p2[m], s2[m], v2[m])
                    else:
                        m = sc.okT[i, w]; res = E.attribute((x - PT[i, w] - off(i, sc.bT[i, w]))[m], PT[i, w][m], ST[i, w][m], T_["v"][i, w][m])
                    out.append(dict(fold=f, scenario=s, config=D.CFG[model], fault=name, truth=TRUTH.get(kind, kind), magnitude=mag, pred=res[0], a=res[1], b=res[2], g=res[3], c=res[4],
                                    detected=bool(hit[name][j]), hours=int(m.sum())))
        print("fold", f, "scenario", s, "attribution done", flush=True)
    return out

# comparison with the runs of package DET
def compare():
    out = []; ren = {n + "_pw": n for (n, k, m) in ANEMO}; new = {n for (n, k, m) in ANEMO}
    def both(name, loader):
        a = loader(OUT / name)
        if "fault" in a.columns and (OUT / ("pw_" + name)).exists(): a = pd.concat([a[~a.fault.isin(new)], loader(OUT / ("pw_" + name)).assign(fault=lambda x: x.fault.astype(str).replace(ren))], ignore_index=True)
        return a
    def cmp(name, key, loader=pd.read_csv):
        a, b = both(name, loader), loader(DET / name)
        num = [c for c in a.columns if c not in key and pd.api.types.is_numeric_dtype(a[c]) and c in b.columns]
        if key is None:
            same = len(a) == len(b); d = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if same and num else np.nan; j = len(a)
        else:
            x = a.set_index(key)[num].astype(float); y = b.set_index(key)[num].astype(float); assert x.index.is_unique and y.index.is_unique, name
            same = len(x) == len(y) and x.index.sort_values().equals(y.index.sort_values()); y = y.reindex(x.index); j = int(y.notna().any(axis=1).sum())
            d = float(np.nanmax(np.abs(x.to_numpy() - y.to_numpy()))) if j else np.nan
            same = same and bool((x.isna() == y.isna()).to_numpy().all())
        out.append(dict(file=name, rows_new=len(a), rows_det=len(b), rows_compared=j, same_rows=bool(same), columns=len(num), max_abs_diff=d))
    k4 = ["fold", "scenario", "method", "variant", "fault"]
    for name, key in (("main_rows.csv", k4), ("main_rows42.csv", k4), ("abl_rows.csv", k4), ("charts_rows.csv", k4), ("half_rows.csv", k4), ("charts_val.csv", ["fold", "scenario", "method", "variant"]),
                      ("preq.csv", ["fold", "scenario", "method", "threshold"]), ("iec_check.csv", ["fold", "scenario"]), ("d9_thresholds.csv", ["fold", "scenario", "method"]),
                      ("d9_rows.csv", ["fold", "scenario", "method", "rule", "fault"])):
        if (OUT / name).exists(): cmp(name, key)
    for name in ("main_win.pkl", "main_win42.pkl", "abl_win.pkl", "charts_win.pkl"):
        if (OUT / name).exists():
            srt = lambda p: pd.read_pickle(p).assign(fault=lambda x: x.fault.astype(str)).sort_values(["fold", "scenario", "method", "variant", "fault", "turbine", "s0"], kind="stable").reset_index(drop=True)
            a = both(name, pd.read_pickle).assign(fault=lambda x: x.fault.astype(str)).sort_values(["fold", "scenario", "method", "variant", "fault", "turbine", "s0"], kind="stable").reset_index(drop=True)
            b = srt(DET / name); cols = [c for c in a.columns if c.startswith(("hit_", "delay_"))]; same = len(a) == len(b)
            d = float(np.nanmax(np.abs(a[cols].to_numpy(float) - b[cols].to_numpy(float)))) if same else np.nan
            out.append(dict(file=name, rows_new=len(a), rows_det=len(b), rows_compared=len(a) if same else 0, same_rows=bool(same), columns=len(cols), max_abs_diff=d))
    C = pd.DataFrame(out); C.to_csv(OUT / "compare.csv", index=False); print(C.to_string(index=False))

def save(X, name):
    """Rows of the eleven settings into <name>, the power-side anemometer rows into pw_<name>."""
    pw = X.fault.astype(str).str.endswith("_pw"); a, b = X[~pw].reset_index(drop=True), X[pw].reset_index(drop=True)
    if name.endswith(".pkl"): a.to_pickle(OUT / name); b.to_pickle(OUT / ("pw_" + name))
    else: a.to_csv(OUT / name, index=False); b.to_csv(OUT / ("pw_" + name), index=False)

if __name__ == "__main__":
    folds = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]; OUT.mkdir(parents=True, exist_ok=True)
    if JOB == "compare": compare(); sys.exit()
    with Pool(min(NPROC, 10), initializer=D.init) as pool:
        if JOB == "d9":
            K = dict(zip(folds, pool.map(D9.phase1, folds, chunksize=1))); TH, meta = D9.thresholds(K); meta.to_csv(OUT / "d9_thresholds.csv", index=False); del K
            res = pool.map(D9.phase2, [(f, TH[f]) for f in D9.EVAL if f in folds], chunksize=1); save(pd.DataFrame([r for x in res for r in x]), "d9_rows.csv"); print("finished"); sys.exit()
        res = pool.map(dict(main=RUN.run_main, charts=RUN.run_charts, half=RUN.run_half, d10=run_d10, att=run_att)[JOB], folds, chunksize=1)
    cat = lambda k: pd.DataFrame([r for x in res for r in x[k]]); catw = lambda k: pd.concat([w for x in res for w in x[k]], ignore_index=True)
    if JOB == "half": save(pd.DataFrame([r for x in res for r in x]), "half_rows.csv")
    elif JOB == "att": pd.DataFrame([r for x in res for r in x]).to_csv(OUT / "att_rows.csv", index=False)
    elif JOB == "d10": d10_tables(res)
    elif JOB == "charts": save(cat(0), "charts_rows.csv"); save(catw(1), "charts_win.pkl"); cat(2).to_csv(OUT / "charts_val.csv", index=False)
    else:
        M, A, Wm, Wa = cat(0), cat(4), catw(1), catw(5); key = ["fold", "scenario", "method", "variant"]; chk = []
        for lab, X in (("main_rows", M), ("abl_rows", A)):                # new code path with an unchanged input against the power-side derating
            a = X[X.fault == CHK].set_index(key); b = X[X.fault == "derate5"].set_index(key).reindex(a.index); cols = [c for c in a.columns if c.startswith("det_")]
            dd = a.assign(d=(a[cols] - b[cols]).abs().max(axis=1))
            chk.append(dict(file=lab, rows=len(a), by_scale=str(dd.groupby(lambda i: i[2].split("+")[1]).d.max().round(6).to_dict()), by_scenario=str(dd.groupby(level="scenario").d.max().round(6).to_dict()),
                            max_abs_diff=float(dd.d.max()), same_windows=bool((a.n_win == b.n_win).all())))
        pd.DataFrame(chk).to_csv(OUT / "inchk.csv", index=False); print(pd.DataFrame(chk).to_string(index=False))
        drop = lambda X: X[X.fault != CHK].reset_index(drop=True)
        save(drop(M), "main_rows.csv"); save(drop(Wm), "main_win.pkl"); cat(2).to_csv(OUT / "main_rows42.csv", index=False); catw(3).to_pickle(OUT / "main_win42.pkl")
        save(drop(A), "abl_rows.csv"); save(drop(Wa), "abl_win.pkl"); cat(7).to_csv(OUT / "iec_check.csv", index=False)
        RUN.preq({f: x[6] for f, x in zip(folds, res)}, folds).to_csv(OUT / "preq.csv", index=False)
        if DET is not None and (DET / "preqx.csv").exists(): shutil.copy(DET / "preqx.csv", OUT / "preqx.csv")       # 5 % derating only: no wind-speed fault enters
    print("finished")
