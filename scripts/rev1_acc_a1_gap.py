"""Accuracy by time since the end of the training data.
Usage: python -I rev1_acc_a1_gap.py
The saved predictions cover the validation quarter (months 1-3 after the end of the 24-month window, at whose end every short history
ends) and the test quarter (months 4-6). For the histories of two weeks to 12 months no model has seen the validation quarter: networks
are trained on the first 80 % of the history and stopped early on its last 20 %, GBM and GP are fitted on the whole history, the IEC
curve on its first 80 %, and the constraint weight is chosen on an envelope hold-out inside the history. With 24 months the validation
quarter is the early-stopping set of the networks and part of the training data of GBM and GP, so months 1-3 are not reported for it.
Units and exclusion rule as in the accuracy table (rule R1, all models available). Writes work/rev1/acc/a1_*.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
S = A.slim(); MAIN, SEL = A.logs(); cnt = A.eval_counts(S); selmap = A.envelope_pick(SEL, A.DROP_R1); U = A.unit_table(MAIN, selmap, cnt, A.DROP_R1); P = A.preds()
E = S[S.split.isin(["validation", "test"]) & S.is_normal & S.wind_speed_mps.between(3.5, 25)]
TR = S[(S.split == "train") & S.is_normal]
rows = []
for (f, t), g in E.groupby(["fold", "turbine_id"]):
    g = g.set_index("datetime"); v0 = S[(S.fold == f) & (S.split == "validation")].datetime.min(); tr = TR[(TR.fold == f) & (TR.turbine_id == t)]; end = S[(S.fold == f) & (S.split == "train")].datetime.max()
    month = (g.index.year - v0.year) * 12 + g.index.month - v0.month + 1
    for s in A.SCEN6:
        if (s, f, t) not in U.index or not U.at[(s, f, t), "common"]: continue
        d = pd.DataFrame(dict(fold=f, turbine=t, scenario=s, split=g.split.to_numpy(), month=month, y=g.power_kw.to_numpy()), index=g.index)
        for c in A.T1:
            r = P.get((f, t, s, selmap.get((s, f), "NN") if c == "PINN-sel" else c))
            if r is None and c == "PINN-sel": r = P.get((f, t, s, "NN"))
            a = pd.Series(r[1], index=pd.DatetimeIndex(r[0])); d[c] = (d.y - a[~a.index.duplicated()].reindex(g.index)).abs().to_numpy() / A.R * 100
        if s != "full":                                                                  # envelope of the training subset
            sub = tr[tr.datetime > (end - (pd.Timedelta(days=14) if s == "w2" else pd.DateOffset(months=int(s[1:]))))]
            d["rho_out"] = ((g.air_density_kgm3 < sub.air_density_kgm3.min()) | (g.air_density_kgm3 > sub.air_density_kgm3.max())).to_numpy()
            d["wind_out"] = (g.wind_speed_mps > sub.wind_speed_mps.max()).to_numpy()
        rows.append(d.reset_index(drop=True))
D = pd.concat(rows, ignore_index=True); D = D[~((D.scenario == "full") & (D.split == "validation"))]
# check: the test part reproduces the accuracy table
chk = D[D.split == "test"].groupby("scenario")[A.T1].mean().reindex(A.SCEN6); ref = A.pooled(U).reindex(A.SCEN6)
print("test quarter from the hourly predictions against Table 1, largest absolute deviation:", float((chk - ref).abs().max().max()))

# (a) pooled NMAE by quarter after the end of training
a = D.groupby(["scenario", "split"])[A.T1].mean(); a["hours"] = D.groupby(["scenario", "split"]).size(); a["units"] = D.groupby(["scenario", "split"]).apply(lambda x: x[["fold", "turbine"]].drop_duplicates().shape[0], include_groups=False)
a = a.reindex([(s, q) for s in A.SCEN6 for q in ("validation", "test") if (s, q) in a.index]).rename(columns=A.LAB)
a.round(5).to_csv(A.OUT / "a1_nmae_by_quarter.csv"); print("\n=== pooled NMAE (%): months 1-3 (validation quarter) and months 4-6 (test quarter) after the end of the training data"); print(a.round(2).to_string())

# (b) by month
b = D.groupby(["scenario", "month"])[A.T1].mean().rename(columns=A.LAB); b["gain_NN_minus_PINN"] = b.NN - b.PINN; b["hours"] = D.groupby(["scenario", "month"]).size()
x = D[D.scenario != "full"].groupby(["scenario", "month"])[["rho_out", "wind_out"]].mean() * 100; b = b.join(x.rename(columns={"rho_out": "density_outside_pct", "wind_out": "wind_above_pct"}))
b = b.reindex([(s, m) for s in A.SCEN6 for m in range(1, 7) if (s, m) in b.index]); b.round(5).to_csv(A.OUT / "a1_nmae_by_month.csv")
print("\n=== by month after the end of the training data: NMAE of NN, PINN, GBM, IEC, gain NN - PINN, share of hours with a density outside the training range")
print(b[["IEC", "GBM", "NN", "PINN", "gain_NN_minus_PINN", "density_outside_pct", "wind_above_pct", "hours"]].round(2).to_string())

# (c) paired differences per unit with block intervals
def paired(sub, label):
    out = []
    for s, g in sub.groupby("scenario"):
        u = g.groupby(["fold", "turbine"])[A.T1].mean(); f = u.index.get_level_values(0).to_numpy(); t = u.index.get_level_values(1).to_numpy()
        for c in [m for m in A.T1 if m != "PINN-sel"]:
            d = (u[c] - u["PINN-sel"]).to_numpy(); r = dict(period=label, scenario=s, model=A.LAB[c], units=len(d), delta=np.nanmean(d), folds_pos=int((pd.Series(d).groupby(f).mean() > 0).sum()), folds=len(np.unique(f)))
            for how in ("unit", "fold", "turbine", "fold2"):
                m, lo, hi, p = A.ci(d, f, t, how); r |= {f"lo_{how}": lo, f"hi_{how}": hi, f"p_{how}": p}
            out.append(r)
    return out
PA = pd.DataFrame(paired(D[D.split == "validation"], "months 1-3") + paired(D[D.split == "test"], "months 4-6") + paired(D[D.month == 1], "month 1") + paired(D[D.month.isin([1, 2])], "months 1-2"))
PA.to_csv(A.OUT / "a1_paired_by_period.csv", index=False)
def show(model):
    x = PA[PA.model == model].copy(); x["fold-block interval"] = [A.fmt_ci(r.delta, r.lo_fold, r.hi_fold) for r in x.itertuples()]; x["unit-level interval"] = [A.fmt_ci(r.delta, r.lo_unit, r.hi_unit) for r in x.itertuples()]
    x["scenario"] = pd.Categorical(x.scenario, A.SCEN6); print(x.sort_values(["scenario", "period"])[["scenario", "period", "units", "folds_pos", "folds", "unit-level interval", "fold-block interval", "p_fold"]].to_string(index=False))
for m in ("NN", "GBM", "IEC"): print(f"\n=== {m} - PINN, mean of unit differences (percentage points)"); show(m)

# (d) is the one-month gain tied to hours outside the density range?
g = D[D.scenario == "m1"].assign(grp=lambda x: np.where(x.wind_out, "wind above", np.where(x.rho_out, "density outside", "inside")))
e = g.groupby(["split", "grp"]).apply(lambda x: pd.Series(dict(hours=len(x), NN=x.NN.mean(), PINN=x["PINN-sel"].mean(), GBM=x.GBM.mean(), IEC=x.M1.mean())), include_groups=False); e["gain"] = e.NN - e.PINN
e["share_pct"] = e.hours / e.groupby(level=0).hours.transform("sum") * 100; e.round(5).to_csv(A.OUT / "a1_m1_envelope_by_quarter.csv")
print("\n=== one month of training data: NMAE inside and outside the envelope of the training data, by quarter"); print(e.round(2).to_string())
