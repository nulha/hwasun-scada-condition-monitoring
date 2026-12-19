"""Multiplicity for the detection and accuracy tables as printed (Holm adjustment).
Usage: python -I rev1_s1_holm.py [<det_tables_dir>]        (default work/rev1/det/tables; nothing is recomputed except the adjustments)
Detection table (5 % derating): the 14 methods of the first version (d6_table2_det5.csv) and the two rows added in the revision, GBM + S
and PINN + B (d6_proposed_vs_grid.csv), each against the proposed combination for six histories: 96 comparisons. Holm over the 96 with
the p-values of the paired t test on the ten fold differences, and with the exact sign-flip test for comparison.
Accuracy table: 48 comparisons with the constrained network. Holm with the p-values of the fold-block bootstrap (as before) and with a
paired t test on the fold means of the unit differences.
The detection comparisons are repeated without the ten event turbine-quarters (thresholds matched again without them).
Writes work/rev1/s1/s1_det_cells.csv, s1_det_cells_ne.csv, s1_acc_cells.csv and s1_summary.csv.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
import rev1_det_stats as ST
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
T = Path(sys.argv[1]) if len(sys.argv) > 1 else A.W / "rev1/det/tables"; OUT = A.W / "rev1/s1"; OUT.mkdir(parents=True, exist_ok=True)
HN = {"2주": "w2", "1개월": "m1", "3개월": "m3", "6개월": "m6", "12개월": "m12", "24개월": "full"}; SC = list(HN.values()); summ = []

# detection table
t2 = pd.read_csv(T / "d6_table2_det5.csv"); g = pd.read_csv(T / "d6_proposed_vs_grid.csv")
g = g[g.comparison.isin(["PINN+S - GBM+S", "PINN+S - PINN+B"]) & g.history.isin(HN)]
cols = ["comparison", "history", "a", "b", "delta", "lo", "hi", "adj_lo", "adj_hi", "p_t", "p_sign", "p_boot", "folds_pos", "folds"]
Dt = pd.concat([t2[cols].assign(row="first version"), g[cols].assign(row="added")], ignore_index=True); Dt["scenario"] = Dt.history.map(HN); Dt["method"] = Dt.comparison.str.replace("PINN+S - ", "", regex=False)
assert len(Dt) == 96 and Dt.scenario.notna().all() and Dt.groupby("method").size().eq(6).all()
old = Dt.row == "first version"; assert np.allclose(ST.holm(Dt.loc[old, "p_t"]), t2.holm_table)                     # the 84 comparisons of the first version give the stored adjustment
Dt["mark95"] = (Dt.lo > 0) | (Dt.hi < 0); Dt["holm84"] = np.nan; Dt.loc[old, "holm84"] = ST.holm(Dt.loc[old, "p_t"])
Dt["holm96"] = ST.holm(Dt.p_t); Dt["holm96_sign"] = ST.holm(Dt.p_sign); Dt["holm96_boot"] = ST.holm(Dt.p_boot.clip(lower=1e-4)); Dt["markH"] = Dt.mark95 & (Dt.holm96 < .05)
Dt["direction"] = np.where(Dt.delta > 0, "proposed higher", "proposed lower")
Dt.drop(columns=["history"]).to_csv(OUT / "s1_det_cells.csv", index=False)
print("=== detection table, 96 comparisons with the proposed combination (5 % derating)")
print("marks (95 % fold-block interval excludes zero):", int(Dt.mark95.sum()), "| of the first-version rows:", int(Dt.mark95[old].sum()), "| of the added rows:", int(Dt.mark95[~old].sum()))
print("Holm over 84 (first-version rows, t test), p < .05:", int((Dt.holm84 < .05).sum()), "| Holm over 96 (t test):", int((Dt.holm96 < .05).sum()), "| marked and Holm over 96:", int(Dt.markH.sum()))
print("Holm over 96 with the exact sign-flip p-values:", int((Dt.holm96_sign < .05).sum()), "(smallest possible p with ten folds 2/1024 = 0.00195; times 96 it is above 0.05)")
print("Holm over 96 with the fold-bootstrap p-values (floor 1e-4):", int((Dt.holm96_boot < .05).sum()))
print("smallest t-test p-values:"); print(Dt.sort_values("p_t")[["method", "scenario", "delta", "lo", "hi", "p_t", "holm84", "holm96", "folds_pos"]].head(16).round(5).to_string(index=False))
cell = lambda r: f"{r.b:.2f}" + (" **" if r.markH else " *" if r.mark95 else "")
print(Dt.assign(c=Dt.apply(cell, axis=1)).pivot(index="method", columns="scenario", values="c")[SC].to_string())
print("rows with a difference that remains after Holm over 96:", sorted(Dt[Dt.markH].method.unique()), "| direction:", Dt[Dt.markH].direction.value_counts().to_dict())
summ.append(dict(table="detection (5 % derating)", comparisons=96, marked=int(Dt.mark95.sum()), holm_t=int(Dt.markH.sum()), holm_boot=int((Dt.mark95 & (Dt.holm96_boot < .05)).sum()), holm_signflip=int((Dt.holm96_sign < .05).sum()),
                 note=f"first-version rows: {int(Dt.mark95[old].sum())} marked, {int((Dt.holm84 < .05).sum())} after Holm over 84, {int((Dt.markH & old).sum())} after Holm over 96; added rows: {int(Dt.mark95[~old].sum())} marked, {int((Dt.markH & ~old).sum())} after Holm over 96"))

# detection table without the event turbine-quarters (same 96 comparisons)
# fold rates: the 14 methods of the first version from work/sota/det_sota_r1.csv (det1x_ne), the two added rows from main_rows.csv (det_@1x_ne)
DS = pd.read_csv(A.W / "sota/det_sota_r1.csv"); DS = DS[DS.fault == "derate5"]; MR = pd.read_csv(T.parent / "main_rows.csv"); MR = MR[MR.fault == "derate5"]
xs = DS.groupby(["fold", "scenario", "method"]).det1x_ne.mean().unstack("method"); xm = MR.groupby(["fold", "scenario", "method"])["det_@1x_ne"].mean().unstack("method")
print("\n=== without the event turbine-quarters: proposed combination in the two sources, largest difference", float((xs["PINN"] - xm["PINN+S"]).abs().max()))
assert np.allclose(xs["PINN"], xm["PINN+S"].reindex(xs.index), equal_nan=True)
rows = []
for m in Dt.method.unique():
    src, ref, col = (xm, "PINN+S", m) if m in ("GBM+S", "PINN+B") else (xs, "PINN", m)
    for sc in SC:
        d = (src[ref] - src[col]).xs(sc, level="scenario").dropna(); mm, lo, hi, pb = ST.fold_ci(d)
        rows.append(dict(method=m, scenario=sc, row="added" if m in ("GBM+S", "PINN+B") else "first version", a=src[ref].xs(sc, level="scenario").mean(), b=src[col].xs(sc, level="scenario").mean(),
                         delta=mm, lo=lo, hi=hi, p_t=ST.ttest(d), p_sign=ST.signflip(d), p_boot=pb, folds_pos=int((d > 0).sum()), folds=len(d)))
Dn = pd.DataFrame(rows); assert len(Dn) == 96
Dn["mark95"] = (Dn.lo > 0) | (Dn.hi < 0); Dn["holm96"] = ST.holm(Dn.p_t); Dn["holm96_sign"] = ST.holm(Dn.p_sign); Dn["markH"] = Dn.mark95 & (Dn.holm96 < .05)
Dn["direction"] = np.where(Dn.delta > 0, "proposed higher", "proposed lower"); Dn.to_csv(OUT / "s1_det_cells_ne.csv", index=False)
print("marks:", int(Dn.mark95.sum()), "| of the first-version rows:", int(Dn.mark95[Dn.row == "first version"].sum()), "| marked and Holm over 96 (t test):", int(Dn.markH.sum()), "| with the sign-flip test:", int((Dn.holm96_sign < .05).sum()))
print(Dn.assign(c=Dn.apply(cell, axis=1)).pivot(index="method", columns="scenario", values="c")[SC].to_string())
print("proposed combination:", xs["PINN"].groupby("scenario").mean().reindex(SC).round(3).to_dict())
print("rows that remain:", sorted(Dn[Dn.markH].method.unique()), "| direction:", Dn[Dn.markH].direction.value_counts().to_dict())
print("marked with the proposed combination lower:"); print(Dn[Dn.mark95 & (Dn.delta < 0)][["method", "scenario", "a", "b", "delta", "lo", "hi", "p_t", "holm96"]].round(4).to_string(index=False))
summ.append(dict(table="detection without the event turbine-quarters", comparisons=96, marked=int(Dn.mark95.sum()), holm_t=int(Dn.markH.sum()), holm_boot=np.nan, holm_signflip=int((Dn.holm96_sign < .05).sum()),
                 note=f"first-version rows: {int(Dn.mark95[Dn.row == 'first version'].sum())} marked; added rows: {int(Dn.mark95[Dn.row == 'added'].sum())} marked; proposed lower among the marked: {int((Dn.mark95 & (Dn.delta < 0)).sum())}"))

# accuracy table
import pickle
S = A.slim(); MAIN, SEL = A.logs(); cnt = A.eval_counts(S); selmap = dict(pickle.load(open(A.V / "sel_map_r1.pkl", "rb"))["envelope"]); U = A.unit_table(MAIN, selmap, cnt, A.DROP_R1)
PA = pd.read_csv(A.OUT / "a2_paired_vs_pinn.csv"); rows = []
for s in A.SCEN8:
    gU = U[U.common].loc[s]; f = gU.index.get_level_values("fold").to_numpy()
    for c in [m for m in A.T1 if m != "PINN-sel"]:
        d = (gU[c] - gU["PINN-sel"]); fm = d.groupby(f).mean(); rows.append(dict(scenario=s, model=A.LAB[c], delta_units=d.mean(), delta_fold_means=fm.mean(), folds=len(fm), p_t=ST.ttest(fm), p_sign=ST.signflip(fm)))
At = PA[["scenario", "model", "units", "delta", "folds_pos", "lo_fold", "hi_fold", "p_fold", "sig_fold", "holm_fold", "sigH_fold"]].merge(pd.DataFrame(rows), on=["scenario", "model"])
assert len(At) == 48 and np.allclose(At.delta, At.delta_units)
At["holm48_t"] = ST.holm(At.p_t); At["holm48_sign"] = ST.holm(At.p_sign); At["markH_boot"] = At.sig_fold & At.sigH_fold; At["markH_t"] = At.sig_fold & (At.holm48_t < .05); At["markH"] = At.markH_boot & At.markH_t
At.to_csv(OUT / "s1_acc_cells.csv", index=False)
print("\n=== accuracy table, 48 comparisons with the constrained network")
print("marks (95 % fold-block interval excludes zero):", int(At.sig_fold.sum()), "| Holm with bootstrap p:", int(At.markH_boot.sum()), "| Holm with the paired t test on fold means:", int(At.markH_t.sum()), "| both:", int(At.markH.sum()))
print("bootstrap p-values at the floor 1/B = 0.0001:", int((At.p_fold <= 1e-4).sum()), "| Holm with the sign-flip test:", int((At.holm48_sign < .05).sum()))
cell = lambda r: f"{r.delta:+.2f}" + (" **" if r.markH else " *" if r.sig_fold else "") + ("(b)" if r.markH_boot and not r.markH_t else "")
print(At.assign(c=At.apply(cell, axis=1)).pivot(index="scenario", columns="model", values="c").reindex(A.SCEN8)[[A.LAB[c] for c in A.T1 if c != "PINN-sel"]].to_string())
print("(b): remains after Holm with the bootstrap p-value but not with the t test")
x = At[(At.scenario == "m1")]; print("one month:"); print(x[["model", "delta", "lo_fold", "hi_fold", "p_fold", "holm_fold", "p_t", "holm48_t", "p_sign", "folds_pos"]].round(4).to_string(index=False))
summ.append(dict(table="accuracy", comparisons=48, marked=int(At.sig_fold.sum()), holm_t=int(At.markH_t.sum()), holm_boot=int(At.markH_boot.sum()), holm_signflip=int((At.holm48_sign < .05).sum()),
                 note=f"both tests: {int(At.markH.sum())}; bootstrap only: {int((At.markH_boot & ~At.markH_t).sum())}; t test only: {int((At.markH_t & ~At.markH_boot).sum())}"))
pd.DataFrame(summ).to_csv(OUT / "s1_summary.csv", index=False); print(); print(pd.DataFrame(summ).to_string(index=False))
