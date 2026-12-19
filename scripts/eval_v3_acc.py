"""Accuracy-side evaluation of the v3 runs. Usage: python -I eval_v3_acc.py <work_dir> <v3_dir>
Writes (v3_dir): acc_v3.csv (pooled NMAE + seed sd), acc_v3_paired.csv, sel_v3.csv (selection strategies), sel_choice.csv,
sel_map.pkl (chosen config per fold x scenario for downstream), ctrl_v3.csv, extrap_v3.csv
Environment: TAG (suffix of the output files), DROP (units that are left out, as fold:turbine:scenario+scenario, comma-separated).
"""
import sys, os, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L
W, V = Path(sys.argv[1]), Path(sys.argv[2]); pd.set_option("display.width", 250); rng = np.random.default_rng(0)
S = pd.read_pickle(W / "slim.pkl"); LOG = pd.read_csv(V / "v3_log.csv"); P = pickle.load(open(V / "v3_preds.pkl", "rb"))
MAIN = LOG[(LOG.kind == "main") & ~LOG.skipped.astype(bool)].copy(); SEL = LOG[(LOG.kind == "sel") & ~LOG.skipped.astype(bool)].copy()
TAG = os.environ.get("TAG", ""); DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}
MAIN = MAIN[[(f, t, s) not in DROP for f, t, s in zip(MAIN.fold, MAIN.turbine_id, MAIN.scenario)]]; SEL = SEL[[(f, t, s) not in DROP for f, t, s in zip(SEL.fold, SEL.turbine_id, SEL.scenario)]]
GRID = ["NN", "PINNspec(b=0.03)", "PINNspec(b=0.1)", "PINNspec(b=0.3)", "PINNspec(b=1)"]
SCEN = ["w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer"]; SEEDC = [c for c in LOG.columns if c.startswith("test_nmae_s")]

def boot(x, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)

# eval-row counts per unit (pooled NMAE weights)
T = S[(S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]
cnt = {}
for (f, t), g in T.groupby(["fold", "turbine_id"]):
    cnt[(f, t, "summer")] = int(g.datetime.dt.month.isin([12, 1, 2, 3]).sum()); cnt[(f, t, "lowwind")] = int((g.wind_speed_mps > 10).sum())
    for s in ("w2", "m1", "m3", "m6", "m12", "full"): cnt[(f, t, s)] = len(g)
MAIN["n_eval"] = [cnt.get((f, t, s), 0) for f, t, s in zip(MAIN.fold, MAIN.turbine_id, MAIN.scenario)]
MAIN = MAIN[MAIN.n_eval > 0]

# selection strategies
def farm_pick(df, val, keys=("scenario", "fold")):
    df = df[df.config.isin(GRID)]; full = df.groupby(list(keys) + ["turbine_id"]).config.nunique(); full = full[full == len(GRID)].reset_index()[list(keys) + ["turbine_id"]]
    df = df.merge(full, on=list(keys) + ["turbine_id"]); g = df.groupby(list(keys) + ["config"]).apply(val, include_groups=False)
    return g.groupby(level=list(range(len(keys)))).idxmin().map(lambda x: x[-1])
env_farm = farm_pick(SEL, lambda g: g.hold_abs.sum() / g.hold_n.sum())
inr_farm = farm_pick(MAIN, lambda g: g.val_nmae.mean())
orc_farm = farm_pick(MAIN, lambda g: (g.test_nmae * g.n_eval).sum() / g.n_eval.sum())
selt = SEL[SEL.config.isin(GRID)].assign(sc=lambda x: x.hold_abs / x.hold_n)
env_turb = selt.loc[selt.groupby(["scenario", "fold", "turbine_id"]).sc.idxmin()].set_index(["scenario", "fold", "turbine_id"]).config
mg = MAIN[MAIN.config.isin(GRID)]; inr_turb = mg.loc[mg.groupby(["scenario", "fold", "turbine_id"]).val_nmae.idxmin()].set_index(["scenario", "fold", "turbine_id"]).config
TN = MAIN.set_index(["scenario", "fold", "turbine_id", "config"])
strategies = {"NN": lambda s, f, t: "NN", "PINNspec(b=0.1) fixed": lambda s, f, t: "PINNspec(b=0.1)",
              "envelope, farm": lambda s, f, t: env_farm.get((s, f), "NN"), "envelope, turbine": lambda s, f, t: env_turb.get((s, f, t), "NN"),
              "in-range, farm": lambda s, f, t: inr_farm.get((s, f), "NN"), "in-range, turbine": lambda s, f, t: inr_turb.get((s, f, t), "NN"),
              "oracle, farm": lambda s, f, t: orc_farm.get((s, f), "NN")}
rows = []
for (s, f, t), g in MAIN[MAIN.config == "NN"].groupby(["scenario", "fold", "turbine_id"]):
    for name, fn in strategies.items():
        c = fn(s, f, t); c = c if (s, f, t, c) in TN.index else "NN"; r = TN.loc[(s, f, t, c)]
        rows.append(dict(scenario=s, fold=f, turbine=t, strategy=name, chosen=c, nmae=r.test_nmae, n=r.n_eval))
SR = pd.DataFrame(rows); out = []
for (s, name), x in SR.groupby(["scenario", "strategy"]):
    nn = SR[(SR.scenario == s) & (SR.strategy == "NN")].set_index(["fold", "turbine"]).nmae; d = x.set_index(["fold", "turbine"]).nmae - nn
    m, lo, hi = boot(d); out.append(dict(scenario=s, strategy=name, nmae=(x.nmae * x.n).sum() / x.n.sum(), delta_vs_NN=m, lo=lo, hi=hi))
SV = pd.DataFrame(out); SV.to_csv(V / f"sel_v3{TAG}.csv", index=False)
print("=== selection strategies (pooled test NMAE %, paired delta vs NN over units)")
print(SV.pivot(index="strategy", columns="scenario", values="nmae")[SCEN].round(2).to_string())
print(SV[SV.strategy.str.startswith(("envelope, farm", "in-range, farm", "PINN"))].round(3).to_string(index=False))
ch = pd.DataFrame({"envelope": env_farm, "in-range": inr_farm, "oracle": orc_farm}).reset_index().rename(columns={"level_0": "scenario", "level_1": "fold"})
ch.to_csv(V / f"sel_choice{TAG}.csv", index=False)
print("=== chosen configuration counts over folds (farm level)")
for k in ("envelope", "in-range", "oracle"): print(k); print(ch.groupby("scenario")[k].value_counts().unstack(fill_value=0).reindex(SCEN).to_string())
pickle.dump({"envelope": env_farm.to_dict(), "in-range": inr_farm.to_dict()}, open(V / f"sel_map{TAG}.pkl", "wb"))

# accuracy (pooled) + seed variability + paired vs NN
SELROWS = SR[SR.strategy == "envelope, farm"].assign(config="PINN-sel")
units = MAIN.groupby(["scenario", "fold", "turbine_id"]).config.apply(set)
acc = []
for (s, c), x in MAIN.groupby(["scenario", "config"]):
    row = dict(scenario=s, config=c, units=len(x), nmae=(x.test_nmae * x.n_eval).sum() / x.n_eval.sum())
    if x[SEEDC].notna().all(axis=None):
        per_seed = [(x[sc] * x.n_eval).sum() / x.n_eval.sum() for sc in SEEDC]; row.update(seed_mean=np.mean(per_seed), seed_sd=np.std(per_seed, ddof=1))
    acc.append(row)
for s, x in SELROWS.groupby("scenario"): acc.append(dict(scenario=s, config="PINN-sel", units=len(x), nmae=(x.nmae * x.n).sum() / x.n.sum()))
ACC = pd.DataFrame(acc); ACC.to_csv(V / f"acc_v3{TAG}.csv", index=False)
show = ["NN", "M1", "PINN-sel", "PINNspec(b=0.03)", "PINNspec(b=0.1)", "PINNspec(b=0.3)", "PINNspec(b=1)", "NN-IEC", "PINNspec-IEC(b=0.1)"]
print("=== pooled test NMAE % (5-seed ensembles)"); print(ACC.pivot(index="config", columns="scenario", values="nmae").reindex(show)[SCEN].round(2).to_string())
print("=== single-seed NMAE: mean (sd over 5 seeds)")
print(ACC.assign(t=lambda d: d.seed_mean.round(2).astype(str) + " (" + d.seed_sd.round(3).astype(str) + ")").pivot(index="config", columns="scenario", values="t").reindex(show[:1] + show[3:])[SCEN].to_string())
pv = pd.concat([MAIN[["scenario", "fold", "turbine_id", "config", "test_nmae"]], SELROWS.rename(columns={"turbine": "turbine_id", "nmae": "test_nmae"})[["scenario", "fold", "turbine_id", "config", "test_nmae"]]])
pv = pv.pivot_table(index=["scenario", "fold", "turbine_id"], columns="config", values="test_nmae")
out = []
for s in SCEN:
    g = pv.loc[s]
    for c in g.columns:
        for ref in ("NN", "M1", "PINNspec(b=0.1)"):
            if c == ref or ref not in g: continue
            d = (g[c] - g[ref]).dropna()
            if len(d) < 10: continue
            m, lo, hi = boot(d); out.append(dict(scenario=s, config=c, ref=ref, units=len(d), delta=m, lo=lo, hi=hi, win=(d < 0).mean()))
PA = pd.DataFrame(out); PA.to_csv(V / f"acc_v3_paired{TAG}.csv", index=False)
print("=== paired delta vs NN (main)"); print(PA[(PA.ref == "NN") & PA.config.isin(show)].round(3).to_string(index=False))
print("=== controls / ablations (m1, lowwind) vs PINNspec(b=0.1) and vs NN")
CT = PA[PA.scenario.isin(["m1", "lowwind"]) & ~PA.config.isin(show[3:] + ["PINN-sel"]) | (PA.scenario.isin(["m1", "lowwind"]) & (PA.config == "M1"))]
CT = CT[CT.ref.isin(["NN", "PINNspec(b=0.1)"])]; CT.to_csv(V / f"ctrl_v3{TAG}.csv", index=False); print(CT.round(3).to_string(index=False))
print("=== short-data anchors vs M1"); print(PA[PA.scenario.isin(["w2", "m1", "m3"]) & (PA.ref == "M1")].round(3).to_string(index=False))

# natural extrapolation (training-envelope groups)
def subset_rows(d, s):
    tr = d[d.split == "train"]; end = tr.datetime.max()
    if s == "w2": return tr[tr.is_normal & (tr.datetime > end - pd.Timedelta(days=14))]
    return tr[tr.is_normal & (tr.datetime > end - pd.DateOffset(months=int(s[1:])))]
rows = []; envmap = env_farm.to_dict()
for (f, t), d in S.groupby(["fold", "turbine_id"]):
    te = d[(d.split == "test") & d.is_normal & d.wind_speed_mps.between(3.5, 25)]
    for s in ("w2", "m1", "m3", "m6", "m12"):
        sub = subset_rows(d, s)
        if len(sub) < 190 or (f, t, s) in DROP: continue
        grp = np.where(te.wind_speed_mps > sub.wind_speed_mps.max(), "wind_out",
                       np.where((te.air_density_kgm3 < sub.air_density_kgm3.min()) | (te.air_density_kgm3 > sub.air_density_kgm3.max()), "rho_out", "inside"))
        for c in ("NN", "M1", "PINNspec(b=0.1)", "PINNspec-IEC(b=0.1)", "PINN-sel"):
            key = (f, t, s, envmap.get((s, f), "NN") if c == "PINN-sel" else c)
            if key not in P: continue
            dt, p, _ = P[key]; pr = pd.Series(p, index=pd.DatetimeIndex(dt)); pr = pr[~pr.index.duplicated()].reindex(te.datetime).to_numpy()
            e = np.abs(te.power_kw.to_numpy() - pr)
            for gname in ("inside", "rho_out", "wind_out"):
                m = (grp == gname) & np.isfinite(e); rows.append(dict(fold=f, turbine=t, scenario=s, config=c, group=gname, n=int(m.sum()), abs_sum=e[m].sum()))
EX = pd.DataFrame(rows); EX.to_csv(V / f"extrap_rows_v3{TAG}.csv", index=False)
sh = EX[EX.config == "NN"].groupby(["scenario", "group"]).n.sum().unstack(); print("=== share of test hours by envelope group %"); print((sh.div(sh.sum(1), axis=0) * 100).round(1).to_string())
tab = EX.groupby(["scenario", "group", "config"]).apply(lambda g: g.abs_sum.sum() / max(g.n.sum(), 1) / L.R * 100, include_groups=False).unstack()
print("=== NMAE % by envelope group"); print(tab.round(2).to_string())
out = []
for (s, gname), x in EX[EX.n >= 20].groupby(["scenario", "group"]):
    q = x.assign(nm=x.abs_sum / x.n / L.R * 100).pivot_table(index=["fold", "turbine"], columns="config", values="nm")
    for c in ("PINN-sel", "PINNspec(b=0.1)", "M1", "PINNspec-IEC(b=0.1)"):
        if c not in q: continue
        d = (q[c] - q["NN"]).dropna()
        if len(d) < 3: continue
        m, lo, hi = boot(d); out.append(dict(scenario=s, group=gname, config=c, units=len(d), delta_vs_NN=m, lo=lo, hi=hi))
EP = pd.DataFrame(out); EP.to_csv(V / f"extrap_v3{TAG}.csv", index=False); print(EP.round(3).to_string(index=False))
