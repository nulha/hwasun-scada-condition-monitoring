"""Accuracy of the state-of-the-art baselines against the models of the v3 runs (same units, same evaluation rows).
Usage: python -I eval_sota_acc.py <work_dir> <v3_dir> <sota_dir>
Writes (sota_dir): sota_acc.csv (pooled test NMAE on the units common to all models), sota_acc_paired.csv (unit-level paired bootstrap
against PINN-sel and NN), sota_env_rows.csv / sota_env.csv (training-envelope groups as in eval_v3_acc.py).
Environment: TAG (suffix of the output files), DROP (sensitivity analysis: units that are left out, as fold:turbine:scenario+scenario,
comma-separated, e.g. 10:5:m1+m3+m6+m12), SELTAG (suffix of the selection map sel_map.pkl).
"""
import sys, os, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L
W, V, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); pd.set_option("display.width", 250); rng = np.random.default_rng(0)
S = pd.read_pickle(W / "slim.pkl"); SELMAP = pickle.load(open(V / f"sel_map{os.environ.get('SELTAG', '')}.pkl", "rb"))["envelope"]
LOG = pd.concat([pd.read_csv(V / "v3_log.csv").query("config != 'GBM-mono'"), pd.read_csv(O / "sota_log.csv")], ignore_index=True)
P = pickle.load(open(V / "v3_preds.pkl", "rb")); P.update(pickle.load(open(O / "sota_preds.pkl", "rb")))
SCEN = ["w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer"]
SHOW = ["M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM", "PINN-sel"]
TAG = os.environ.get("TAG", "")
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}

def boot(x, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)

T = S[(S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]; cnt = {}
for (f, t), g in T.groupby(["fold", "turbine_id"]):
    cnt[(f, t, "summer")] = int(g.datetime.dt.month.isin([12, 1, 2, 3]).sum()); cnt[(f, t, "lowwind")] = int((g.wind_speed_mps > 10).sum())
    for s in ("w2", "m1", "m3", "m6", "m12", "full"): cnt[(f, t, s)] = len(g)
MAIN = LOG[(LOG.kind == "main") & ~LOG.skipped.astype(bool)].copy()
MAIN = MAIN[[(f, t, s) not in DROP for f, t, s in zip(MAIN.fold, MAIN.turbine_id, MAIN.scenario)]]
MAIN["n_eval"] = [cnt.get((f, t, s), 0) for f, t, s in zip(MAIN.fold, MAIN.turbine_id, MAIN.scenario)]; MAIN = MAIN[MAIN.n_eval > 0]
U = MAIN.pivot_table(index=["scenario", "fold", "turbine_id"], columns="config", values="test_nmae")
U["PINN-sel"] = [U.at[k, SELMAP.get((k[0], k[1]), "NN")] if np.isfinite(U.at[k, SELMAP.get((k[0], k[1]), "NN")]) else U.at[k, "NN"] for k in U.index]
U = U[SHOW + ["PINNspec(b=0.1)"]]; n_eval = MAIN.groupby(["scenario", "fold", "turbine_id"]).n_eval.first().reindex(U.index)
print("units per scenario (all models present / any):"); print(pd.DataFrame({"common": U[SHOW].notna().all(axis=1).groupby(level=0).sum(), "any": U.notna().any(axis=1).groupby(level=0).sum()}).reindex(SCEN).T.to_string())
C = U[U[SHOW].notna().all(axis=1)]; w = n_eval.reindex(C.index)
acc = C.mul(w, axis=0).groupby(level=0).sum().div(w.groupby(level=0).sum(), axis=0).reindex(SCEN)
acc.stack().rename("nmae").reset_index().to_csv(O / f"sota_acc{TAG}.csv", index=False)
print("=== pooled test NMAE % on common units"); print(acc.T.round(2).to_string())
SEEDC = [c for c in MAIN.columns if c.startswith("test_nmae_s")]
ss = MAIN[MAIN.config.isin(["NN", "DE", "LSTM", "PINNspec(b=0.1)"])].groupby(["scenario", "config"]).apply(
    lambda x: np.std([(x[c] * x.n_eval).sum() / x.n_eval.sum() for c in SEEDC], ddof=1), include_groups=False).unstack(0).reindex(columns=SCEN)
print("=== sd of the pooled single-seed NMAE over the 5 seeds"); print(ss.round(3).to_string())
out = []
for s in SCEN:
    g = C.loc[s]
    for c in SHOW:
        for ref in ("PINN-sel", "NN"):
            if c == ref: continue
            d = (g[c] - g[ref]).dropna(); m, lo, hi = boot(d); out.append(dict(scenario=s, config=c, ref=ref, units=len(d), delta=m, lo=lo, hi=hi, win=(d < 0).mean()))
PA = pd.DataFrame(out); PA.to_csv(O / f"sota_acc_paired{TAG}.csv", index=False)
for ref in ("PINN-sel", "NN"):
    x = PA[PA.ref == ref].assign(t=lambda d: d.delta.map("{:+.2f}".format) + np.where((d.lo > 0) | (d.hi < 0), "*", " "))
    print(f"=== paired difference to {ref} (percentage points, * = 95 % interval excludes zero)"); print(x.pivot(index="config", columns="scenario", values="t").reindex(SHOW)[SCEN].to_string())

# training-envelope groups
def subset_rows(d, s):
    tr = d[d.split == "train"]; end = tr.datetime.max()
    if s == "w2": return tr[tr.is_normal & (tr.datetime > end - pd.Timedelta(days=14))]
    return tr[tr.is_normal & (tr.datetime > end - pd.DateOffset(months=int(s[1:])))]
rows = []
for (f, t), d in S.groupby(["fold", "turbine_id"]):
    te = d[(d.split == "test") & d.is_normal & d.wind_speed_mps.between(3.5, 25)]
    for s in ("w2", "m1", "m3", "m6", "m12"):
        sub = subset_rows(d, s)
        if len(sub) < 190 or (f, t, s) in DROP: continue
        grp = np.where(te.wind_speed_mps > sub.wind_speed_mps.max(), "wind_out",
                       np.where((te.air_density_kgm3 < sub.air_density_kgm3.min()) | (te.air_density_kgm3 > sub.air_density_kgm3.max()), "rho_out", "inside"))
        for c in SHOW:
            key = (f, t, s, SELMAP.get((s, f), "NN") if c == "PINN-sel" else c)
            if key not in P: continue
            pr = pd.Series(P[key][1], index=pd.DatetimeIndex(P[key][0])); pr = pr[~pr.index.duplicated()].reindex(te.datetime).to_numpy()
            e = np.abs(te.power_kw.to_numpy() - pr)
            for gname in ("inside", "rho_out", "wind_out"):
                m = (grp == gname) & np.isfinite(e); rows.append(dict(fold=f, turbine=t, scenario=s, config=c, group=gname, n=int(m.sum()), abs_sum=e[m].sum()))
EX = pd.DataFrame(rows); EX.to_csv(O / f"sota_env_rows{TAG}.csv", index=False)
tab = EX.groupby(["scenario", "group", "config"]).apply(lambda g: g.abs_sum.sum() / max(g.n.sum(), 1) / L.R * 100, include_groups=False).unstack()[SHOW]
print("=== NMAE % by envelope group"); print(tab.round(2).to_string()); print(EX[EX.config == "NN"].groupby(["scenario", "group"]).n.sum().unstack().to_string())
out = []
for (s, gname), x in EX[EX.n >= 20].groupby(["scenario", "group"]):
    q = x.assign(nm=x.abs_sum / x.n / L.R * 100).pivot_table(index=["fold", "turbine"], columns="config", values="nm")
    for c in SHOW[:-1]:
        d = (q[c] - q["PINN-sel"]).dropna()
        if len(d) < 3: continue
        m, lo, hi = boot(d); out.append(dict(scenario=s, group=gname, config=c, units=len(d), delta_vs_PINN=m, lo=lo, hi=hi))
EP = pd.DataFrame(out); EP.to_csv(O / f"sota_env{TAG}.csv", index=False); print(EP[EP.group == "wind_out"].round(2).to_string(index=False))
