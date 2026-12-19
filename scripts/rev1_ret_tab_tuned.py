"""Tables for the tuned benchmark methods next to the submitted (default) values.
Accuracy as in eval_sota_acc.py: pooled test NMAE on the units common to all models of the accuracy table under the exclusion list
DROP, paired differences per unit; intervals from resampling the units (as submitted) and from resampling the ten folds as blocks
(NBOOT replicates, default 20000; every comparison has its own random stream).
Usage: python -I rev1_ret_tab_tuned.py <work_dir> <tuned_eval_dir> <tune_dir> <out_dir>      (environment: DROP, SELTAG)
The tuned results are read from <tuned_eval_dir>/sota_log.csv (written by rev1_ret_tuned_merge.py).
Writes tuned_acc.csv, tuned_acc_paired.csv, tuned_choice.csv and, if <tuned_eval_dir>/det/det_r1.csv exists, tuned_det.csv, tuned_det_paired.csv.
"""
import sys, os, pickle, zlib
from pathlib import Path
import numpy as np, pandas as pd
W, O, T, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250)
V = W / "v3"; SELMAP = pickle.load(open(V / f"sel_map{os.environ.get('SELTAG', '_r1')}.pkl", "rb"))["envelope"]
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}
SCEN = ["w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer"]; SHOW = ["M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM", "PINN-sel"]; TUNED = ["GBM", "NN", "DE", "LSTM", "GP"]
S = pd.read_pickle(W / "slim.pkl"); Tst = S[(S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]; cnt = {}
for (f, t), g in Tst.groupby(["fold", "turbine_id"]):
    cnt[(f, t, "summer")] = int(g.datetime.dt.month.isin([12, 1, 2, 3]).sum()); cnt[(f, t, "lowwind")] = int((g.wind_speed_mps > 10).sum())
    for s in SCEN[:6]: cnt[(f, t, s)] = len(g)
def units(log):
    m = log[(log.kind == "main") & ~log.skipped.astype(bool)].copy(); m = m[[(f, t, s) not in DROP for f, t, s in zip(m.fold, m.turbine_id, m.scenario)]]
    m["n_eval"] = [cnt.get((f, t, s), 0) for f, t, s in zip(m.fold, m.turbine_id, m.scenario)]; return m[m.n_eval > 0]
M0 = units(pd.concat([pd.read_csv(V / "v3_log.csv").query("config != 'GBM-mono'"), pd.read_csv(W / "sota/sota_log.csv")], ignore_index=True))
U = M0.pivot_table(index=["scenario", "fold", "turbine_id"], columns="config", values="test_nmae")
U["PINN-sel"] = [U.at[k, SELMAP.get((k[0], k[1]), "NN")] if np.isfinite(U.at[k, SELMAP.get((k[0], k[1]), "NN")]) else U.at[k, "NN"] for k in U.index]
C = U[U[SHOW].notna().all(axis=1)][SHOW].copy(); w = M0.groupby(["scenario", "fold", "turbine_id"]).n_eval.first().reindex(C.index); choice = []
ML = pd.read_csv(O / "sota_log.csv"); ML = ML[ML.chosen.notna()] if "chosen" in ML else ML.iloc[:0]          # merged log: rows of tuned runs only
for m in TUNED:
    lg = ML[ML.config == ("NN-tuned" if m == "NN" else m)]
    if not len(lg): continue
    x = units(lg).set_index(["scenario", "fold", "turbine_id"]); C[m + "-t"] = x.test_nmae.reindex(C.index)
    for s, g in x[x.index.isin(C.index)].groupby(level=0):
        vc = g.chosen.value_counts(); choice.append(dict(method=m, scenario=s, units=len(g), default_pct=round(g.is_default.mean() * 100, 1), most_frequent=vc.index[0], most_frequent_pct=round(vc.iloc[0] / len(g) * 100, 1),
                                                         configurations_used=len(vc)))
pd.DataFrame(choice).to_csv(OUT / "tuned_choice.csv", index=False)
def pooled(col, idx): return float((C.loc[idx, col] * w[idx]).sum() / w[idx].sum())
NB = int(os.environ.get("NBOOT", 20000))
def boots(d, key, nb=None, rep=0):
    """mean difference with the interval from resampling units (as submitted) and from resampling folds as blocks.
    Each comparison has its own random stream (seeded by its name), so that the intervals do not depend on which other comparisons are in the table."""
    nb = nb or NB; r = np.random.default_rng([zlib.crc32(key.encode()), rep]); d = d.dropna(); x = d.to_numpy(); n = len(x)
    fo = d.index.get_level_values("fold").to_numpy(); fs = np.unique(fo); sm = np.array([x[fo == f].sum() for f in fs]); ct = np.array([(fo == f).sum() for f in fs]); bu, bf = [], []
    for k in range(0, nb, 2000):                                            # in pieces of 2000 replicates
        m = min(2000, nb - k); bu.append(x[r.integers(0, n, (m, n))].mean(1)); pk = r.integers(0, len(fs), (m, len(fs))); bf.append(sm[pk].sum(1) / ct[pk].sum(1))
    bu, bf = np.concatenate(bu), np.concatenate(bf)
    return dict(units=n, folds=len(fs), delta=x.mean(), lo_unit=np.quantile(bu, .025), hi_unit=np.quantile(bu, .975), lo_fold=np.quantile(bf, .025), hi_fold=np.quantile(bf, .975))
acc, pair = [], []
for s in SCEN:
    g = C.loc[s]; idx = C.index[C.index.get_level_values(0) == s]; row = dict(scenario=s, units=len(g))
    for c in SHOW: row[c] = pooled(c, idx)
    for m in TUNED:
        c = m + "-t"
        if c not in C or not g[c].notna().all(): continue
        row[c] = pooled(c, idx)
        pair.append(dict(scenario=s, a=c, b="PINN-sel", a_nmae=row[c], b_nmae=row["PINN-sel"], **boots(g[c] - g["PINN-sel"], f"{s}|{c}|PINN-sel")))
        pair.append(dict(scenario=s, a=c, b=m, a_nmae=row[c], b_nmae=row[m], **boots(g[c] - g[m], f"{s}|{c}|{m}")))
        pair.append(dict(scenario=s, a=m, b="PINN-sel", a_nmae=row[m], b_nmae=row["PINN-sel"], **boots(g[m] - g["PINN-sel"], f"{s}|{m}|PINN-sel")))
    cand = {k: v for k, v in row.items() if k not in ("scenario", "units")}; row["lowest"] = min(cand, key=cand.get); row["lowest_submitted"] = min(SHOW, key=lambda k: row[k]); acc.append(row)
A = pd.DataFrame(acc); A.to_csv(OUT / "tuned_acc.csv", index=False); PA = pd.DataFrame(pair); PA.to_csv(OUT / "tuned_acc_paired.csv", index=False)
mc = []                                                                     # Monte Carlo error of the interval ends: 20 repetitions with 2000 and with NB replicates, one month, against the PINN
for c in [x for x in ["GBM", "GBM-t", "NN-t", "DE-t", "LSTM-t", "GP-t"] if x in C]:
    d = C.loc["m1", c] - C.loc["m1", "PINN-sel"]
    for nb in (2000, NB):
        e = pd.DataFrame([boots(d, f"mc|{c}", nb, rep) for rep in range(1, 21)]); mc.append(dict(scenario="m1", a=c, b="PINN-sel", replicates=nb, **{f"sd_{k}": e[k].std() for k in ("lo_unit", "hi_unit", "lo_fold", "hi_fold")}))
MC = pd.DataFrame(mc); MC.to_csv(OUT / "tuned_acc_paired_mc.csv", index=False); print("=== Monte Carlo sd of the interval ends over 20 repetitions (percentage points)"); print(MC.round(3).to_string(index=False))
print("=== pooled test NMAE (%), submitted defaults and tuned (-t)"); print(A.round(2).to_string(index=False))
sig = lambda r: f"{r.delta:+.2f} [{r.lo_unit:+.2f},{r.hi_unit:+.2f}]{'*' if r.lo_unit > 0 or r.hi_unit < 0 else ' '} fold[{r.lo_fold:+.2f},{r.hi_fold:+.2f}]{'*' if r.lo_fold > 0 or r.hi_fold < 0 else ' '}"
print("=== paired differences a - b (percentage points; unit resampling, then fold-block resampling; * = interval excludes zero)")
print(PA.assign(t=PA.apply(sig, axis=1)).pivot(index=["a", "b"], columns="scenario", values="t").reindex(columns=SCEN).to_string())
print("=== chosen configurations"); print(pd.DataFrame(choice).to_string(index=False))
dfile = O / "det" / "det_r1.csv"
if dfile.exists():
    D1 = pd.read_csv(dfile); D0 = pd.read_csv(W / "sota/det_sota_r1.csv"); sc = SCEN[:6]; out = []
    for lab, sub in (("derate5", lambda x: x[x.fault == "derate5"]), ("all11", lambda x: x)):
        a = sub(D0).pivot_table(index="method", columns="scenario", values="det1")[sc]; b = sub(D1).pivot_table(index="method", columns="scenario", values="det1")[sc]
        for m in b.index:
            for s in sc: out.append(dict(fault=lab, method=m, scenario=s, submitted=a.at[m, s] if m in a.index else np.nan, tuned_run=b.at[m, s]))
    X = pd.DataFrame(out); X.to_csv(OUT / "tuned_det.csv", index=False)
    for lab in ("derate5", "all11"):
        x = X[X.fault == lab]; print(f"=== detection rate ({lab}): submitted | run with tuned methods")
        print(pd.concat([x.pivot(index="method", columns="scenario", values="submitted")[sc].round(3), x.pivot(index="method", columns="scenario", values="tuned_run")[sc].round(3)], axis=1, keys=["submitted", "tuned"]).to_string())
    P1 = pd.read_csv(O / "det" / "det_paired_r1.csv"); P1[P1.fault.isin(["derate5", "all"])].to_csv(OUT / "tuned_det_paired.csv", index=False)
    x = P1[P1.fault == "derate5"].assign(t=lambda d: d.delta.map("{:+.3f}".format) + np.where((d.lo > 0) | (d.hi < 0), "*", " "))
    print("=== 5 % derating: method minus PINN + S (fold means resampled; * = interval excludes zero)"); print(x.pivot(index="method", columns="scenario", values="t")[sc].to_string())
