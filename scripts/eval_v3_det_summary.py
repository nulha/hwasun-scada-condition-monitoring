"""Summaries + fold-paired bootstrap for detection / ablation / farm / attribution outputs. Usage: python -I eval_v3_det_summary.py <v3_dir>
Environment: TAG (suffix of the input and output files, i.e., the exclusion rule of the evaluation; default: none)."""
import os, sys, math
from pathlib import Path
import numpy as np, pandas as pd
V = Path(sys.argv[1]); TAG = os.environ.get("TAG", ""); rng = np.random.default_rng(0); pd.set_option("display.width", 250)
SCEN = ["w2", "m1", "m3", "m6", "m12", "full"]
def boot(d, n=4000):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: return np.nan, np.nan, np.nan, 0, 0
    b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975), int((d > 0).sum()), len(d)

D = pd.read_csv(V / f"det_v3{TAG}.csv"); D["method"] = D.config + "+" + D.scale
print("=== detection @ FAR 1/1000h (fold mean); calibrated FAR")
for fl in ("derate3", "derate5", "derate10"):
    print(fl); print(D[D.fault == fl].pivot_table(index="method", columns="scenario", values="det1").reindex(columns=SCEN).round(3).to_string())
print("far_cal"); print(D[D.fault == "derate5"].pivot_table(index="method", columns="scenario", values="far_cal").reindex(columns=SCEN).round(2).to_string())
out = []
for s in SCEN:
    x = D[D.scenario == s]
    for ref in ("NN+binned", "NN+physics", "M1+binned"):
        for met, fl in (("det1", "derate3"), ("det1", "derate5"), ("det1", "derate10"), ("det2", "derate5"), ("det_cal", "derate5"), ("far_cal", "derate5")):
            a = x[(x.method == "PINN-sel+physics") & (x.fault == fl)].set_index("fold")[met]; b = x[(x.method == ref) & (x.fault == fl)].set_index("fold")[met]
            m, lo, hi, nb, n = boot((a - b).dropna()); out.append(dict(scenario=s, ref=ref, metric=f"{met}:{fl}", a=a.mean(), b=b.mean(), delta=m, lo=lo, hi=hi, folds_better=nb, n=n))
DP = pd.DataFrame(out); DP.to_csv(V / f"det_v3_paired{TAG}.csv", index=False); print(DP.round(3).to_string(index=False))
print("=== detection by fault type @1 (NN+binned vs PINN-sel+physics)")
print(D[D.method.isin(["NN+binned", "PINN-sel+physics"])].pivot_table(index=["scenario", "method"], columns="fault", values="det1").reindex(SCEN, level=0).round(3).to_string())

A = pd.read_csv(V / f"abl_v3{TAG}.csv"); A["variant"] = A.score + "+" + A.temporal
print("=== temporal / cross ablation (main config) det@1")
for fl in ("derate3", "derate5", "derate10"):
    print(fl); print(A[A.fault == fl].pivot_table(index="variant", columns="scenario", values="det1").reindex(columns=SCEN).round(3).to_string())
print("far_cal"); print(A[A.fault == "derate5"].pivot_table(index="variant", columns="scenario", values="far_cal").reindex(columns=SCEN).round(2).to_string())
out = []
for s in SCEN + ["all"]:
    x = A if s == "all" else A[A.scenario == s]
    for (va, vb) in (("cross+EWMA", "cross+INST"), ("cross+EWMA", "own+EWMA"), ("cross+CUSUM", "cross+EWMA"), ("cross+EWMA", "own+INST")):
        for fl in ("derate3", "derate5", "derate10"):
            a = x[(x.variant == va) & (x.fault == fl)].set_index(["scenario", "fold"]).det1; b = x[(x.variant == vb) & (x.fault == fl)].set_index(["scenario", "fold"]).det1
            m, lo, hi, nb, n = boot((a - b).dropna()); out.append(dict(scenario=s, compare=f"{va} vs {vb}", fault=fl, a=a.mean(), b=b.mean(), delta=m, lo=lo, hi=hi, better=nb, n=n))
AP = pd.DataFrame(out); AP.to_csv(V / f"abl_v3_paired{TAG}.csv", index=False); print(AP[AP.scenario.isin(["all", "full", "m3"])].round(3).to_string(index=False))

F = pd.read_csv(V / f"farm_v3{TAG}.csv"); F["variant"] = F.score + "+" + F.temporal
print("=== farm-wide 5% derate: share of turbines alarming on the turbine channel / farm-channel detection")
print(F.pivot_table(index="variant", columns="scenario", values="turbine_alarm_share").reindex(columns=SCEN).round(3).to_string())
print(F.pivot_table(index="variant", columns="scenario", values="farm_channel_det").reindex(columns=SCEN).round(3).to_string())

T = pd.read_csv(V / f"att_v3{TAG}.csv"); T["truth3"] = T.truth.replace({"wind-offset": "wind", "wind-gain": "wind"}); T["pred3"] = T.pred.replace({"wind-offset": "wind", "wind-gain": "wind"})
T["ok3"] = T.truth3 == T.pred3; T["ok4"] = T.truth == T.pred
print("=== attribution accuracy (3-class: derate / cap / wind-side)")
print(T.pivot_table(index=["scenario", "config"], columns="fault", values="ok3").reindex(SCEN, level=0).round(3).to_string())
print(T.groupby(["scenario", "config"])[["ok3", "ok4"]].mean().unstack().reindex(SCEN).round(3).to_string())
print("detected windows only"); print(T[T.detected].groupby(["scenario", "config"]).ok3.mean().unstack().reindex(SCEN).round(3).to_string())
out = []
for s in SCEN + ["all"]:
    x = T if s == "all" else T[T.scenario == s]
    for ref in ("NN", "PINNspec(b=0.1)"):
        for sub, xx in (("all windows", x), ("detected", x[x.detected])):
            pv = xx.groupby(["scenario", "fold", "config"]).ok3.mean().unstack()
            if ref not in pv or "PINN-sel" not in pv: continue
            m, lo, hi, nb, n = boot((pv["PINN-sel"] - pv[ref]).dropna()); out.append(dict(scenario=s, ref=ref, subset=sub, sel=pv["PINN-sel"].mean(), refv=pv[ref].mean(), delta=m, lo=lo, hi=hi, better=nb, n=n))
TP = pd.DataFrame(out); TP.to_csv(V / f"att_v3_paired{TAG}.csv", index=False); print(TP.round(3).to_string(index=False))
print("=== confusion (all scenarios, PINN-sel vs NN), rows = truth")
for c in ("NN", "PINN-sel"): print(c); print(pd.crosstab(T[T.config == c].truth, T[T.config == c].pred, normalize="index").round(2).to_string())
k = {10.: 1 - math.cos(math.radians(10)) ** (2 / 3), 20.: 1 - math.cos(math.radians(20)) ** (2 / 3)}
mag = []
for (s, c, fl), x in T.groupby(["scenario", "config", "fault"]):
    tr = x.truth.iloc[0]; mg = x.magnitude.iloc[0]
    est, true = {"derate": (x.a, mg), "wind-offset": (x.b, mg), "wind-gain": (x.g, k.get(mg, np.nan)), "cap": (x.c, mg)}[tr]
    mag.append(dict(scenario=s, config=c, fault=fl, true=true, median_est=est.median(), mape=(np.abs(est - true) / true).median()))
M = pd.DataFrame(mag); M.to_csv(V / f"att_v3_magnitude{TAG}.csv", index=False)
print("=== magnitude estimate: median absolute relative error"); print(M.pivot_table(index=["scenario", "config"], columns="fault", values="mape").reindex(SCEN, level=0).round(2).to_string())
