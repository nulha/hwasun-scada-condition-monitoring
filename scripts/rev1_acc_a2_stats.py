"""Reproduction of the accuracy table and its paired comparisons with block resampling and Holm adjustment,
and seed-to-seed variation. Usage: python -I rev1_acc_a2_stats.py
Writes work/rev1/acc/a2_*.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
S = A.slim(); MAIN, SEL = A.logs(); cnt = A.eval_counts(S)
selmap = A.envelope_pick(SEL, A.DROP_R1)
import pickle; stored = pickle.load(open(A.V / "sel_map_r1.pkl", "rb"))["envelope"]
print("selection map recomputed under R1 identical to the stored one:", selmap == dict(stored), f"({len(selmap)} entries)")
U = A.unit_table(MAIN, selmap, cnt, A.DROP_R1); P = A.pooled(U).reindex(A.SCEN8)
ref = pd.read_csv(A.O / "sota_acc_r1.csv").pivot(index="scenario", columns="config", values="nmae").reindex(A.SCEN8)[A.T1]
print("units per scenario:", U[U.common].groupby(level=0).size().reindex(A.SCEN8).to_dict())
print("pooled NMAE (%):"); print(P.round(2).to_string()); print("largest absolute deviation from work/sota/sota_acc_r1.csv:", float((P - ref).abs().max().max()))
P.round(4).to_csv(A.OUT / "a2_table1_reproduced.csv")

# paired differences to the PINN, four ways of resampling
rows = []
for s in A.SCEN8:
    g = U[U.common].loc[s]; f = g.index.get_level_values("fold").to_numpy(); t = g.index.get_level_values("turbine_id").to_numpy()
    for c in [m for m in A.T1 if m != "PINN-sel"]:
        d = (g[c] - g["PINN-sel"]).to_numpy(); r = dict(scenario=s, model=A.LAB[c], units=len(d), delta=d.mean(), folds_pos=int((pd.Series(d).groupby(f).mean() > 0).sum()))
        for how in ("unit", "fold", "turbine", "fold2"):
            m, lo, hi, p = A.ci(d, f, t, how); r |= {f"lo_{how}": lo, f"hi_{how}": hi, f"p_{how}": p}
        rows.append(r)
PA = pd.DataFrame(rows)
for how in ("unit", "fold", "turbine", "fold2"):
    PA[f"sig_{how}"] = (PA[f"lo_{how}"] > 0) | (PA[f"hi_{how}"] < 0); PA[f"holm_{how}"] = A.holm(PA[f"p_{how}"]); PA[f"sigH_{how}"] = PA[f"holm_{how}"] < .05
PA.to_csv(A.OUT / "a2_paired_vs_pinn.csv", index=False)
print("\n=== difference model - PINN (percentage points); mark: u = unit-level interval excludes zero (as submitted), f = fold blocks, t = turbine blocks, 2 = two-fold blocks, H = fold blocks after Holm (48 comparisons)")
def cell(r): return f"{r.delta:+.2f} " + "".join(k if r[f"sig_{h}"] else "-" for k, h in (("u", "unit"), ("f", "fold"), ("t", "turbine"), ("2", "fold2"))) + ("H" if r.sigH_fold else "-")
print(PA.assign(c=PA.apply(cell, axis=1)).pivot(index="scenario", columns="model", values="c").reindex(A.SCEN8)[[A.LAB[c] for c in A.T1 if c != "PINN-sel"]].to_string())
print("\nnumber of comparisons significant: " + ", ".join(f"{h} {int(PA[f'sig_{h}'].sum())}" for h in ("unit", "fold", "turbine", "fold2")) + f", fold after Holm {int(PA.sigH_fold.sum())}, unit after Holm {int(PA.sigH_unit.sum())} (of {len(PA)})")
print("\n=== NN - PINN with fold-block intervals"); x = PA[PA.model == "NN"]
print(x.assign(unit=[A.fmt_ci(r.delta, r.lo_unit, r.hi_unit) for r in x.itertuples()], fold=[A.fmt_ci(r.delta, r.lo_fold, r.hi_fold) for r in x.itertuples()],
               turbine=[A.fmt_ci(r.delta, r.lo_turbine, r.hi_turbine) for r in x.itertuples()], fold2=[A.fmt_ci(r.delta, r.lo_fold2, r.hi_fold2) for r in x.itertuples()])[
          ["scenario", "units", "folds_pos", "unit", "fold", "turbine", "fold2", "p_fold", "holm_fold"]].to_string(index=False))

# seed-to-seed variation (single-seed models; the tables use the mean prediction of five seeds)
SEEDC = [c for c in MAIN.columns if c.startswith("test_nmae_s")]; M = A.undrop(MAIN, A.DROP_R1).set_index(["scenario", "fold", "turbine_id", "config"])
rows = []
for s in A.SCEN8:
    g = U[U.common].loc[s]; w = g.n_eval.to_numpy(); keys = list(g.index)
    per = {}
    for c in ("NN", "PINN-sel", "DE", "LSTM"):
        cfg = [selmap.get((s, f), "NN") if c == "PINN-sel" else c for f, t in keys]
        v = np.array([[M.at[(s, f, t, cf), sc] if (s, f, t, cf) in M.index else np.nan for sc in SEEDC] for (f, t), cf in zip(keys, cfg)])     # units x seeds
        per[c] = v
    r = dict(scenario=s, units=len(keys))
    for c, v in per.items():
        pooled = (v * w[:, None]).sum(0) / w.sum(); r[f"{c}_single_mean"] = pooled.mean(); r[f"{c}_single_sd"] = pooled.std(ddof=1); r[f"{c}_ensemble"] = (g[c] * g.n_eval).sum() / g.n_eval.sum()
    d = per["NN"] - per["PINN-sel"]; du = d.mean(0); dp = (d * w[:, None]).sum(0) / w.sum()
    r |= dict(gain_pooled_mean=dp.mean(), gain_pooled_sd=dp.std(ddof=1), gain_pooled_min=dp.min(), gain_pooled_max=dp.max(), gain_unit_mean=du.mean(), gain_unit_sd=du.std(ddof=1),
              gain_ensemble_pooled=r["NN_ensemble"] - r["PINN-sel_ensemble"])
    rows.append(r)
SD = pd.DataFrame(rows); SD.to_csv(A.OUT / "a2_seed_variation.csv", index=False)
print("\n=== single-seed models: pooled NMAE (mean and sd over the five seeds) against the five-seed ensemble; gain = NN - PINN")
print(SD.round(3).to_string(index=False))
