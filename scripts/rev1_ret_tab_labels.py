"""Tables for the label variants next to the submitted values (rule R1 throughout).
Usage: python -I rev1_ret_tab_labels.py <work_dir> <out_dir> <name>=<variant_dir> [...]
Reads the result files of the evaluation chain (<dir>/v3/*_r1.csv, <dir>/sota/*_r1.csv; for the submitted results <work_dir>/v3, /sota):
  labels_table1.csv        pooled test NMAE (%) on the common units of each label set, evaluated on its own normal hours (as submitted)
  labels_table1_same.csv   the same models on the ORIGINAL evaluation hours and on the units common to the original and the variant,
                           so that the columns differ only by the labels used for training, selection and residual statistics
  labels_acc_paired.csv    paired differences to PINN-sel and NN (unit bootstrap of the evaluation scripts)
  labels_table2.csv        detection rate at 1 episode / 1000 h: 5 % derating and mean of the eleven faults
  labels_contrib.csv       constraint contribution (PINN + S minus NN + S, NN + B) and component contributions (accumulation, cross-turbine)
  labels_units.csv         units per scenario and the exclusion list of rule R1 for each label set
"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); VAR = {"submitted": W} | {a.split("=", 1)[0]: Path(a.split("=", 1)[1]) for a in sys.argv[3:]}; pd.set_option("display.width", 260)
SCEN = ["w2", "m1", "m3", "m6", "m12", "full"]; SHOW = ["M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM", "PINN-sel"]; R_KW = 2000.
t1, t2, pa, co, un = [], [], [], [], []
for name, d in VAR.items():
    a = pd.read_csv(d / "sota/sota_acc_r1.csv"); a = a[a.scenario.isin(SCEN)]; t1.append(a.assign(labels=name))
    p = pd.read_csv(d / "sota/sota_acc_paired_r1.csv"); p = p[p.scenario.isin(SCEN)]; pa.append(p.assign(labels=name))
    drop = (d / "drop_r1.txt").read_text().strip() if (d / "drop_r1.txt").exists() else (W.parent / "results/reanalysis_A/drop_r1.txt").read_text().strip()
    un.append(dict(labels=name, **p[p.ref == "NN"].groupby("scenario").units.first().reindex(SCEN).to_dict(), excluded_units_rule_R1=drop))
    D = pd.read_csv(d / "sota/det_sota_r1.csv")
    for lab, x in (("derate5", D[D.fault == "derate5"]), ("all11", D)):
        t2.append(x.groupby(["method", "scenario"]).det1.mean().unstack()[SCEN].reset_index().assign(labels=name, fault=lab))
    q = pd.read_csv(d / "v3/det_v3_paired_r1.csv"); q = q[q.metric == "det1:derate5"]
    for r in q.itertuples(): co.append(dict(labels=name, quantity=f"PINN+S minus {r.ref.replace('+physics', '+S').replace('+binned', '+B')}", scenario=r.scenario, a=r.a, b=r.b, delta=r.delta, lo=r.lo, hi=r.hi, folds_better=r.folds_better))
    q = pd.read_csv(d / "v3/abl_v3_paired_fold_r1.csv"); q = q[q.fault == "derate5"]
    for r in q.itertuples(): co.append(dict(labels=name, quantity=r.compare, scenario="six histories pooled", a=r.a, b=r.b, delta=r.delta_fold_mean, lo=r.lo, hi=r.hi, folds_better=r.folds_better))
T1 = pd.concat(t1).pivot(index=["labels", "config"], columns="scenario", values="nmae")[SCEN].reindex([(n, c) for n in VAR for c in SHOW]); T1.to_csv(OUT / "labels_table1.csv")
PA = pd.concat(pa); PA.to_csv(OUT / "labels_acc_paired.csv", index=False); T2 = pd.concat(t2).set_index(["fault", "labels", "method"])[SCEN]; T2.to_csv(OUT / "labels_table2.csv")
CO = pd.DataFrame(co); CO.to_csv(OUT / "labels_contrib.csv", index=False); UN = pd.DataFrame(un); UN.to_csv(OUT / "labels_units.csv", index=False)

# the same evaluation hours (original labels) and the same units for all label sets
def load(d):
    P = pickle.load(open(d / "v3/v3_preds.pkl", "rb")); P.update(pickle.load(open(d / "sota/sota_preds.pkl", "rb"))); sel = pickle.load(open(d / "v3/sel_map_r1.pkl", "rb"))["envelope"]
    lg = pd.concat([pd.read_csv(d / "v3/v3_log.csv").query("config != 'GBM-mono'"), pd.read_csv(d / "sota/sota_log.csv")]); lg = lg[(lg.kind == "main") & ~lg.skipped.astype(bool) & lg.scenario.isin(SCEN)]
    drop = (d / "drop_r1.txt").read_text().strip() if (d / "drop_r1.txt").exists() else (W.parent / "results/reanalysis_A/drop_r1.txt").read_text().strip()
    DR = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in drop.split(",") if x for sc in x.split(":")[2].split("+")}
    have = lg.groupby(["scenario", "fold", "turbine_id"]).config.apply(set); ok = {k for k, v in have.items() if set(SHOW[:-1]) <= v and (k[1], k[2], k[0]) not in DR}
    return P, sel, ok
S0 = pd.read_pickle(W / "slim.pkl"); TE = {k: g for k, g in S0[(S0.split == "test") & S0.is_normal & S0.wind_speed_mps.between(3.5, 25)].groupby(["fold", "turbine_id"])}
L0 = load(W); rows = []
for name, d in VAR.items():
    P, sel, ok = L0 if name == "submitted" else load(d)
    for ref_name, (P0, sel0, ok0) in ((name, (P, sel, ok)),) if name == "submitted" else ((name, (P, sel, ok)), (f"submitted, units of {name}", L0)):
        for s in SCEN:
            units = sorted(k for k in (ok & L0[2]) if k[0] == s and (k[1], k[2]) in TE)
            for c in SHOW:
                num = den = 0.
                for (_, f, t) in units:
                    te = TE[(f, t)]; cfg = sel0.get((s, f), "NN") if c == "PINN-sel" else c; r = P0.get((f, t, s, cfg)) or P0[(f, t, s, "NN")]
                    pr = pd.Series(r[1], index=pd.DatetimeIndex(r[0])); pr = pr[~pr.index.duplicated()].reindex(te.datetime).to_numpy(); e = np.abs(te.power_kw.to_numpy() - pr); m = np.isfinite(e); num += e[m].sum(); den += m.sum()
                rows.append(dict(labels=ref_name, scenario=s, config=c, units=len(units), hours=int(den), nmae=num / max(den, 1) / R_KW * 100))
SM = pd.DataFrame(rows); SM.to_csv(OUT / "labels_table1_same.csv", index=False)
print("=== Table 1 as submitted: pooled test NMAE (%) on the label set's own normal hours and common units"); print(T1.round(2).to_string()); print(UN.to_string(index=False))
print("=== the same models on the original evaluation hours and common units"); print(SM.pivot(index=["labels", "config"], columns="scenario", values="nmae")[SCEN].reindex([(n, c) for n in SM.labels.unique() for c in SHOW]).round(2).to_string())
print(SM.groupby(["labels", "scenario"]).agg(units=("units", "first"), hours=("hours", "first")).unstack()[["units"]].to_string())
x = PA[(PA.ref == "PINN-sel")].assign(t=lambda d: d.delta.map("{:+.2f}".format) + " [" + d.lo.map("{:+.2f}".format) + "," + d.hi.map("{:+.2f}".format) + "]")
print("=== paired difference to PINN-sel (percentage points, unit bootstrap)"); print(x.pivot(index=["labels", "config"], columns="scenario", values="t")[SCEN].reindex([(n, c) for n in VAR for c in SHOW[:-1]]).to_string())
print("=== Table 2: detection rate at 1 episode / 1000 h"); print(T2.round(3).to_string())
print("=== contributions (5 % derating; intervals from the ten fold means)"); print(CO.round(3).to_string(index=False))
