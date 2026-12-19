"""Table of the units, reasons for exclusion and minimum operating hours.
Usage: python -I rev1_acc_a3_units.py
A unit is (scenario, fold, turbine): 8 scenarios x 10 folds x 8 turbines. "Normal operating hours" are hours labeled normal with a
nacelle wind speed of at least 3.5 m/s (such hours all have positive power). Rules compared: R0 (no rule), R1 (at least one normal
operating hour in the training subset; rule of the paper), and at least 100, 180 and 300 h. The 180 h are the minimum
database of the power performance standard and were fixed before these results were computed.
For every rule the constraint weight is selected again without the excluded units. Writes work/rev1/acc/a3_*.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
S = A.slim(); MAIN, SEL = A.logs(); cnt = A.eval_counts(S)

def subset(d, s):
    tr = d[d.split == "train"]; end = tr.datetime.max(); n = tr[tr.is_normal]
    if s == "full": return n
    if s == "summer": return n[n.datetime.dt.month.between(5, 10)]
    if s == "lowwind": return n[n.wind_speed_mps <= 10]
    return n[n.datetime > (end - (pd.Timedelta(days=14) if s == "w2" else pd.DateOffset(months=int(s[1:]))))]

trained = {(r.scenario, r.fold, r.turbine_id): r.n_train for r in MAIN[MAIN.config == "NN"].itertuples()}
have = MAIN.groupby(["scenario", "fold", "turbine_id"]).config.apply(set).to_dict(); need = {"M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM"}
rows = []
for (f, t), d in S.groupby(["fold", "turbine_id"]):
    va = d[d.split == "validation"]; te = d[d.split == "test"]; op = lambda x: int((x.is_normal & x.wind_speed_mps.between(3.5, 25)).sum())
    for s in A.SCEN8:
        x = subset(d, s); k = (s, f, t); miss = sorted(need - have.get(k, set()))
        r = dict(scenario=s, fold=f, turbine=t, train_normal_h=len(x), train_normal_op_h=int((x.wind_speed_mps >= 3.5).sum()), first_normal_op=x[x.wind_speed_mps >= 3.5].datetime.min(),
                 last_normal_op=x[x.wind_speed_mps >= 3.5].datetime.max(), val_normal_h=int(va.is_normal.sum()), val_normal_op_h=op(va), test_normal_h=int(te.is_normal.sum()),
                 test_eval_h=cnt.get((f, t, s), 0), trained=k in trained, models_missing=",".join(miss))
        r["reason"] = ("not trained: fewer than 150 normal hours for fitting or 30 for early stopping" if not r["trained"] else
                       "no evaluation hours in the test quarter" if r["test_eval_h"] == 0 else
                       "R1: no normal operating hour in the training subset" if r["train_normal_op_h"] == 0 else
                       "benchmark model not available: " + r["models_missing"] if miss else "")
        rows.append(r)
UT = pd.DataFrame(rows); UT.to_csv(A.OUT / "a3_unit_table.csv", index=False)
# checks against the stored files
old = pd.read_csv(A.W / "paper/unit_ophours.csv").set_index(["scenario", "fold", "turbine"]); new = UT[UT.scenario.isin(A.SCEN6)].set_index(["scenario", "fold", "turbine"])
print("work/paper/unit_ophours.csv verified: normal hours identical", bool((old.n_normal == new.train_normal_h.reindex(old.index)).all()), "| operating hours identical", bool((old.train_op == new.train_normal_op_h.reindex(old.index)).all()),
      "| test hours identical", bool((old.test_eval == new.test_eval_h.reindex(old.index)).all()))
r1 = {(r.fold, r.turbine, r.scenario) for r in UT.itertuples() if r.trained and r.train_normal_op_h == 0}
print("units trained but without a normal operating hour:", len(r1), "| identical to the R1 list of the submitted analysis:", r1 == A.DROP_R1)
print("\n=== from 80 units to the units of Table 1 (rule R1)")
UT["step"] = np.where(~UT.trained, "1 not trained (too few normal hours)", np.where(UT.test_eval_h == 0, "2 no evaluation hours in the test quarter", np.where(UT.train_normal_op_h == 0, "3 R1: no operating hours in training",
                      np.where(UT.models_missing != "", "4 a benchmark model missing", "5 in Table 1"))))
c = UT.groupby(["scenario", "step"]).size().unstack(fill_value=0).reindex(A.SCEN8); c.insert(0, "all", 80); c.to_csv(A.OUT / "a3_unit_counts.csv"); print(c.to_string())
print("\nwhich turbines the exclusions concern (six histories):"); x = UT[UT.scenario.isin(A.SCEN6) & (UT.step != "5 in Table 1")]
print(x.groupby(["step", "turbine"]).size().unstack(fill_value=0).to_string())
print("\ndistribution of the normal operating hours in the training subset, units of Table 1:")
q = UT[UT.step == "5 in Table 1"].groupby("scenario").train_normal_op_h.describe(percentiles=[.05, .25, .5]).reindex(A.SCEN8)[["count", "min", "5%", "25%", "50%", "max"]]; print(q.round(0).to_string())
q.to_csv(A.OUT / "a3_ophours_distribution.csv")
print("\nunits of Table 1 with fewer than 300 normal operating hours, histories of 6 months and more:")
print(UT[(UT.step == "5 in Table 1") & UT.scenario.isin(["m6", "m12", "full", "lowwind", "summer"]) & (UT.train_normal_op_h < 300)][["scenario", "fold", "turbine", "train_normal_h", "train_normal_op_h", "first_normal_op", "last_normal_op", "test_eval_h"]].to_string(index=False))

# accuracy table and NN - PINN under the rules
ophrs = {(r.fold, r.turbine, r.scenario): r.train_normal_op_h for r in UT.itertuples()}
RULES = {"R0": 0, "R1": 1, "100 h": 100, "180 h": 180, "300 h": 300}; tabs, pairs, sels = [], [], {}
for name, thr in RULES.items():
    drop = {k for k, h in ophrs.items() if h < thr}; selmap = A.envelope_pick(SEL, drop); sels[name] = selmap; U = A.unit_table(MAIN, selmap, cnt, drop); C = U[U.common]
    P = A.pooled(U).reindex(A.SCEN8).rename(columns=A.LAB); P.insert(0, "units", C.groupby(level=0).size().reindex(A.SCEN8)); P.insert(0, "rule", name); tabs.append(P.reset_index())
    for s in A.SCEN8:
        g = C.loc[s]; f = g.index.get_level_values("fold").to_numpy(); t = g.index.get_level_values("turbine_id").to_numpy()
        for c in [m for m in A.T1 if m != "PINN-sel"]:
            d = (g[c] - g["PINN-sel"]).to_numpy(); m, lo, hi, p = A.ci(d, f, t, "unit"); m2, lo2, hi2, p2 = A.ci(d, f, t, "fold")
            pairs.append(dict(rule=name, scenario=s, model=A.LAB[c], units=len(d), delta=m, lo_unit=lo, hi_unit=hi, lo_fold=lo2, hi_fold=hi2, p_fold=p2, folds_pos=int((pd.Series(d).groupby(f).mean() > 0).sum())))
TB = pd.concat(tabs, ignore_index=True); TB.round(4).to_csv(A.OUT / "a3_table1_by_rule.csv", index=False); PR = pd.DataFrame(pairs); PR.to_csv(A.OUT / "a3_paired_by_rule.csv", index=False)
print("\n=== units per scenario under the rules"); print(TB.pivot(index="rule", columns="scenario", values="units").reindex(RULES)[A.SCEN8].to_string())
for s in A.SCEN8:
    print(f"\n=== {A.NAME[s]}: pooled NMAE (%)"); print(TB[TB.scenario == s].set_index("rule").drop(columns="scenario").round(2).to_string())
print("\n=== NN - PINN (mean of unit differences): unit-level interval | fold-block interval")
x = PR[PR.model == "NN"].assign(c=lambda d: [f"{r.delta:+.2f} [{r.lo_unit:+.2f},{r.hi_unit:+.2f}] | [{r.lo_fold:+.2f},{r.hi_fold:+.2f}]" for r in d.itertuples()])
print(x.pivot(index="scenario", columns="rule", values="c").reindex(A.SCEN8)[list(RULES)].to_string())
print("\n=== 12 months: model - PINN with fold-block intervals under the rules (negative: the model is more accurate than the PINN)")
x = PR[PR.scenario == "m12"].assign(c=lambda d: [f"{r.delta:+.2f} [{r.lo_fold:+.2f},{r.hi_fold:+.2f}]" + ("*" if r.lo_fold > 0 or r.hi_fold < 0 else "") for r in d.itertuples()])
print(x.pivot(index="model", columns="rule", values="c")[list(RULES)].to_string())
print("\n=== 1 month: model - PINN with fold-block intervals under the rules")
x = PR[PR.scenario == "m1"].assign(c=lambda d: [f"{r.delta:+.2f} [{r.lo_fold:+.2f},{r.hi_fold:+.2f}]" + ("*" if r.lo_fold > 0 or r.hi_fold < 0 else "") for r in d.itertuples()])
print(x.pivot(index="model", columns="rule", values="c")[list(RULES)].to_string())
ch = pd.DataFrame({n: pd.Series(m) for n, m in sels.items()}); ch.index.names = ["scenario", "fold"]; diff = ch[(ch.nunique(axis=1) > 1)]
print("\nconstraint weight selections that differ between the rules:"); print(diff.to_string() if len(diff) else "none")
# the unit that changes the 12-month comparison
U = A.unit_table(MAIN, sels["R1"], cnt, A.DROP_R1); k = ("m12", 10, 5)
print("\nunit (12 months, fold 10, T5; 134 normal operating hours, all in the first half of July 2024): test NMAE (%)"); print(U.loc[k, A.T1 + ["n_eval"]].round(2).to_string())
g = U[U.common].loc["m12"]; g2 = g.drop(index=(10, 5)); print("12 months pooled without this unit:", ((g2[A.T1].mul(g2.n_eval, axis=0)).sum() / g2.n_eval.sum()).round(3).to_dict())
