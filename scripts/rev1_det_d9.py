"""D9: residual scales under deployable thresholds. Post hoc: decided after the results of D1-D8 had been seen; not part of the
pre-specified analyses.
Question: with the thresholds an operator can set (prequential, validation quarter; folds 5-10 as in the table of deployable thresholds), how do the
residual scales B, S, C0, BW and SI compare for the IEC curve, GBM, NN and PINN?
Usage: python -I rev1_det_d9.py <work_dir> <v3_dir> <sota_dir> <n_proc> <det_out_dir> <job>
  run    : phase 1 (all folds): test statistic of every method and history; thresholds of folds 5-10 in the main process;
           phase 2 (folds 5-10): the eleven injected faults at these thresholds                      -> d9_rows.csv, d9_thresholds.csv
  tables : checks against the earlier outputs, tables/d9_*.csv
Threshold rules (same code path as the prequential table of rev1_det_run.py: statistics in single precision):
  preq      prequential: test statistics of the up to four preceding folds, at most one episode per 1000 h there
  cal       threshold of the validation quarter
  matched   matched in the test quarter itself (definition of the detection table), for reference on the same six folds
  *_eq1     the fold thresholds times one factor per method and history, so that the rate of false alarm episodes pooled over folds 5-10 is
            at most 1.0 per 1000 h (lowest factor of the grid from which on this holds): the same realized rate for every method
"""
import sys, os, re, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_det_lib as D
import rev1_det_stats as ST
E, L, WIN, SCEN = D.E, D.L, D.WIN, D.SCEN
OUT = Path(sys.argv[5]); JOB = sys.argv[6]; NPROC = min(int(sys.argv[4]), 2); T = OUT / "tables"
MODELS = ["IEC", "GBM", "NN", "PINN"]; SCALES = ["B", "S", "C0", "BW", "SI"]
COMBOS = [(m, s) for m in MODELS for s in SCALES if not (m == "IEC" and s == "SI")]; ORDER = [f"{m}+{s}" for m, s in COMBOS]
STEP = list(E.FAULTS); F11 = [x[0] for x in STEP]; EVAL = list(range(5, 11)); ACC = ("EWMA", L.LAM, L.K_CUSUM)
RULES = ["preq", "preq_eq1", "cal", "cal_eq1", "matched"]

def score(sc):
    """Cross-turbine score of the validation and the test quarter, as in rev1_det_lib.chain."""
    relV = sc.zV - L.loo_median(sc.zV); sd = 1.4826 * np.nanmedian(np.abs(relV - np.nanmedian(relV)))
    return relV / sd, (sc.zT - sc.peersT) / sd, sd

def phase1(f):
    G, T_, PC, okT0, ev = D.fold_context(f); out = {}
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in COMBOS:
            sc = B.get(model, scale)
            if sc is None: continue
            xV, xT, sd = score(sc); hV = D.pick_threshold(D.run_stat(xV, *ACC)[0], np.isfinite(xV)); base = D.run_stat(xT, *ACC)[0]
            out[(s, f"{model}+{scale}")] = dict(base=base.astype(np.float32), ok=sc.okT, hV=float(hV))
    print("phase 1, fold", f, flush=True); return out

def phase2(args):
    f, TH = args; G, T_, PC, okT0, ev = D.fold_context(f); ws = D.windows(okT0, f); rows = []
    for s in SCEN:
        B = D.Builder(f, s, G)
        for model, scale in COMBOS:
            name = f"{model}+{scale}"; sc = B.get(model, scale)
            if sc is None or (s, name) not in TH: continue
            xV, xT, sd = score(sc); base, hist = D.run_stat(xT, *ACC); b32 = base.astype(np.float32)
            valid = [(i, s0) for (i, s0) in ws if sc.okT[i, s0:s0 + WIN].sum() >= 100]
            if not valid: continue
            st0 = tuple(np.array([hh[i, s0 - 1] for (i, s0) in valid]) for hh in hist); al = {r: b32 > h for r, h in TH[(s, name)].items()}
            for fname, kf, mag in STEP:
                zs = [sc.zwin(i, slice(s0, s0 + WIN), D.inject(kf, mag, T_["P"][i, s0:s0 + WIN], T_["v"][i, s0:s0 + WIN], T_["rho"][i, s0:s0 + WIN], PC[i + 1])) for (i, s0) in valid]
                xs = np.array([(z - sc.peersT[i, s0:s0 + WIN]) / sd for z, (i, s0) in zip(zs, valid)])
                stw = D.run_stat(xs, *ACC, st0 if st0 else None)[0].astype(np.float32)
                for r, h in TH[(s, name)].items():
                    det = float(np.mean([((stw[j] > h) & ~al[r][i, s0:s0 + WIN]).any() for j, (i, s0) in enumerate(valid)]))
                    rows.append(dict(fold=f, scenario=s, method=name, rule=r, fault=fname, h=h, det=det, episodes=L.episodes(al[r]), hours=int(sc.okT.sum()), n_win=len(valid)))
    print("phase 2, fold", f, flush=True); return rows

def thresholds(K):
    """Thresholds of folds 5-10 per method and history; prequential rule and factor grid as in rev1_det_run.preqx."""
    CG = np.exp(np.linspace(np.log(.45), np.log(2.5), 180)); TH = {f: {} for f in EVAL}; meta = []
    for (s, m) in sorted({key for f in K for key in K[f]}):
        ff = [f for f in EVAL if (s, m) in K[f]]; H = {}
        for f in ff:
            k = K[f][(s, m)]; prev = [K[g][(s, m)] for g in range(max(1, f - 4), f) if g in K and (s, m) in K[g]]; h = k["hV"]
            if prev:
                allv = np.concatenate([p["base"][p["ok"]] for p in prev]); hours = sum(p["ok"].sum() for p in prev)
                for h in np.unique(np.quantile(allv, np.linspace(.90, .99999, 300))):
                    if sum(L.episodes(p["base"] > h) for p in prev) / hours * 1000 <= L.TARGET_FAR: break
            H[f] = dict(preq=float(h), cal=k["hV"], matched=float(D.h_first(*D.far_grid(k["base"], k["ok"], k["ok"].sum()), 1.)), n_prev=len(prev))
        hours = sum(K[f][(s, m)]["ok"].sum() for f in ff); c = {}
        for b in ("preq", "cal"):
            far = np.array([sum(L.episodes(K[f][(s, m)]["base"] > x * H[f][b]) for f in ff) / hours * 1000 for x in CG]); c[b] = float(D.h_top(CG, far, 1.))
        for f in ff:
            TH[f][(s, m)] = {"preq": H[f]["preq"], "preq_eq1": c["preq"] * H[f]["preq"], "cal": H[f]["cal"], "cal_eq1": c["cal"] * H[f]["cal"], "matched": H[f]["matched"]}
            meta.append(dict(fold=f, scenario=s, method=m, n_prev=H[f]["n_prev"], factor_preq=c["preq"], factor_cal=c["cal"]) | {f"h_{r}": v for r, v in TH[f][(s, m)].items()})
    return TH, pd.DataFrame(meta)

# tables
SC = ["w2", "m1", "m3", "m6", "m12", "full"]; SN = {"w2": "2주", "m1": "1개월", "m3": "3개월", "m6": "6개월", "m12": "12개월", "full": "24개월"}
SETS = [([s], SN[s]) for s in SC] + [(SC, "6개 이력"), (["m6", "m12", "full"], "6~24개월"), (["w2", "m1", "m3"], "2주~3개월")]
RN = {"preq": "사전순차", "preq_eq1": "사전순차, 합산 1.0건", "cal": "검증 분기", "cal_eq1": "검증 분기, 합산 1.0건", "matched": "분기별 맞춤(표 2 정의)"}
FNM = {"derate5": "5 % 저감", "mean11": "11개 결함 평균"}; PAIRS = [("S", "B"), ("S", "BW"), ("S", "C0"), ("BW", "B")]

def fmt(x, nd=3):
    if isinstance(x, (float, np.floating)): return "" if np.isnan(x) else f"{x:.{nd}f}"
    return str(x)
def mdt(d, nd=3):
    return "\n".join(["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "|".join("---" for _ in d.columns) + "|"] + ["| " + " | ".join(fmt(x, nd) for x in r) + " |" for r in d.itertuples(index=False)])

def tables():
    R = pd.read_csv(OUT / "d9_rows.csv"); chk = []
    # checks against the earlier outputs
    X = pd.read_csv(OUT / "preqx.csv"); key = ["fold", "scenario", "method"]
    for r, (b, rule) in {"preq": ("preq", "as_is"), "preq_eq1": ("preq", "pooled_1"), "cal": ("cal", "as_is"), "cal_eq1": ("cal", "pooled_1"), "matched": ("matched", "as_is")}.items():
        a = R[(R.rule == r) & (R.fault == "derate5")].set_index(key); x = X[(X.base == b) & (X.rule == rule)].set_index(key); j = a.join(x, how="inner", rsuffix="_x")
        chk.append(dict(check=f"5 % derating, rule {r}, against preqx.csv", rows=len(j), max_abs_det=float((j.det - j.det5).abs().max()), max_abs_threshold=float((j.h - j.h_x).abs().max()), max_abs_episodes=float((j.episodes - j.episodes_x).abs().max())))
    M = pd.read_csv(OUT / "main_rows.csv"); M = M[M.fold.isin(EVAL) & M.fault.isin(F11)].set_index(key + ["fault"])
    for r, col in (("matched", "det_@1"), ("cal", "det_cal")):
        a = R[R.rule == r].set_index(key + ["fault"]); j = a.join(M[[col]], how="inner")
        chk.append(dict(check=f"eleven faults, 19 methods, rule {r}, against main_rows.csv {col} (double precision there)", rows=len(j), max_abs_det=float((j.det - j[col]).abs().max()), max_abs_threshold=np.nan, max_abs_episodes=np.nan))
    chk = pd.DataFrame(chk); chk.to_csv(T / "d9_check.csv", index=False); print(chk.to_string(index=False))
    # detection rates and realized false alarm rates
    A = pd.concat([R[R.fault == "derate5"].assign(fault="derate5"), R.groupby(["fold", "scenario", "method", "rule"], as_index=False).agg(det=("det", "mean")).assign(fault="mean11")])
    W = {}
    for r in RULES:
        g = R[(R.rule == r) & (R.fault == "derate5")].groupby(["method", "scenario"])[["episodes", "hours"]].sum(); far = (g.episodes / g.hours * 1000).unstack().reindex(ORDER)[SC].rename(columns=SN)
        far.to_csv(T / f"d9_far_{r}.csv"); W[("far", r)] = far
        for fl in FNM:
            x = A[(A.rule == r) & (A.fault == fl)].pivot_table(index="method", columns="scenario", values="det").reindex(ORDER)[SC].rename(columns=SN)
            x["6개 이력"] = x[[SN[s] for s in SC]].mean(axis=1); x["6~24개월"] = x[["6개월", "12개월", "24개월"]].mean(axis=1); x["2주~3개월"] = x[["2주", "1개월", "3개월"]].mean(axis=1)
            x.to_csv(T / f"d9_det_{r}_{fl}.csv"); W[("det", r, fl)] = x
    # paired differences over the six folds
    rows = []; frows = []; cellA = {k: g.set_index(["fold", "scenario"]).det for k, g in A.groupby(["rule", "fault", "method"])}
    cellF = {k: g.set_index(["fold", "scenario"])[["episodes", "hours"]] for k, g in R[R.fault == "derate5"].groupby(["rule", "method"])}
    for r in RULES:
        for fl in FNM:
            for model in MODELS:
                for sa, sb in PAIRS:
                    a, b = cellA[(r, fl, f"{model}+{sa}")], cellA[(r, fl, f"{model}+{sb}")]
                    for scens, hl in SETS:
                        qa, qb = a[a.index.get_level_values("scenario").isin(scens)], b[b.index.get_level_values("scenario").isin(scens)]; d = (qa - qb).dropna(); df = d.groupby("fold").mean()
                        frows += [dict(rule=r, fault=fl, model=model, comparison=f"{sa} - {sb}", history=hl, fold=int(k), delta=float(v)) for k, v in df.items()] if len(scens) > 1 else []
                        m, lo, hi, _ = ST.fold_ci(df); far = lambda k: (lambda q: q.episodes.sum() / q.hours.sum() * 1000)(cellF[(r, k)][cellF[(r, k)].index.get_level_values("scenario").isin(scens)])
                        rows.append(dict(rule=r, fault=fl, model=model, comparison=f"{sa} - {sb}", history=hl, a=qa.reindex(d.index).mean(), b=qb.reindex(d.index).mean(), delta=m, lo=lo, hi=hi, p_t=ST.ttest(df),
                                         p_sign=ST.signflip(df), folds_pos=int((df > 0).sum()), folds=len(df), far_a=far(f"{model}+{sa}"), far_b=far(f"{model}+{sb}")))
    Dd = pd.DataFrame(rows); Dd["sig95"] = np.where((Dd.lo > 0) | (Dd.hi < 0), "*", ""); Dd.to_csv(T / "d9_diffs.csv", index=False)
    Fd = pd.DataFrame(frows); Fd.to_csv(T / "d9_fold_diffs.csv", index=False)
    # why the rules differ: false alarm rate per fold and scale, and how well a threshold of earlier quarters fits the test quarter
    q = R[R.fault == "derate5"].assign(scale=lambda d: d.method.str.split("+").str[1])
    Ff = q.groupby(["rule", "scale", "fold"])[["episodes", "hours"]].sum(); Ff = (Ff.episodes / Ff.hours * 1000).unstack().reindex(SCALES, level="scale"); Ff.to_csv(T / "d9_far_by_fold.csv")
    M = pd.read_csv(OUT / "d9_thresholds.csv"); M["scale"] = M.method.str.split("+").str[1]; M["model"] = M.method.str.split("+").str[0]
    M["l_preq"] = np.log(M.h_preq / M.h_matched); M["l_cal"] = np.log(M.h_cal / M.h_matched); M["l_m"] = np.log(M.h_matched); g = M.groupby(["model", "scale", "scenario"])
    st = pd.DataFrame(dict(ratio_preq=g.l_preq.mean(), sd_preq=g.l_preq.std(), ratio_cal=g.l_cal.mean(), sd_cal=g.l_cal.std(), sd_matched=g.l_m.std())).reset_index()
    def agg(d): return pd.Series(dict(ratio_preq=np.exp(d.ratio_preq.mean()), sd_log_ratio_preq=d.sd_preq.mean(), ratio_cal=np.exp(d.ratio_cal.mean()), sd_log_ratio_cal=d.sd_cal.mean(), sd_log_matched=d.sd_matched.mean()))
    Sb = pd.concat([st.groupby("scale")[st.columns.tolist()].apply(agg).reindex(SCALES).reset_index().assign(model="4개 모델"),
                    st.groupby(["model", "scale"])[st.columns.tolist()].apply(agg).reset_index()])[["model", "scale", "ratio_preq", "sd_log_ratio_preq", "ratio_cal", "sd_log_ratio_cal", "sd_log_matched"]]
    Sb.to_csv(T / "d9_threshold_stability.csv", index=False)
    return R, chk, W, Dd, dict(fold_diffs=Fd, far_by_fold=Ff, stability=Sb)

if __name__ == "__main__":
    if JOB == "run":
        with Pool(NPROC, initializer=D.init) as pool:
            folds = list(range(1, 11)); K = dict(zip(folds, pool.map(phase1, folds, chunksize=1)))
            TH, meta = thresholds(K); meta.to_csv(OUT / "d9_thresholds.csv", index=False); del K
            res = pool.map(phase2, [(f, TH[f]) for f in EVAL], chunksize=1)
        pd.DataFrame([r for x in res for r in x]).to_csv(OUT / "d9_rows.csv", index=False); print("finished")
    else:
        R, chk, W, Dd, EX = tables()
        print("written", OUT / "tables")
