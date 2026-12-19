"""D11: the anemometer faults injected into the
wind-speed input against the power-side construction of package DET.
Usage: python -I rev1_win_tables.py <win_det_dir>
Writes <win_det_dir>/tables/d11_anemo.csv (detection rate by method, setting and history, both injections), d11_summary.csv (largest
differences), d11_scale.csv (slope-based minus binned scale for the three settings, fold-block intervals) and d11_mean11.csv.
"""
import sys, os
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_det_stats as ST
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
OUT = Path(sys.argv[1]); T = OUT / "tables"; SC = ["w2", "m1", "m3", "m6", "m12", "full"]; AN = ["anemo0.3", "anemo0.5", "anemo1.0"]
MODELS = ["IEC", "GBM", "NN", "PINN"]; SCALES = ["B", "S", "C0", "BW", "SI"]; ORDER = [f"{m}+{s}" for m in MODELS for s in SCALES if not (m == "IEC" and s == "SI")]
F11 = ["derate3", "derate5", "derate10", "cap95", "cap90", "cap85"] + AN + ["yaw10", "yaw20"]
M = pd.read_csv(OUT / "main_rows.csv"); P = pd.read_csv(OUT / "pw_main_rows.csv").assign(fault=lambda d: d.fault.str.replace("_pw", "")); M = M[M.variant == "cross+EWMA"]; P = P[P.variant == "cross+EWMA"]
key = ["fold", "scenario", "method", "fault"]; J = M[M.fault.isin(AN)].set_index(key)[["det_@1", "det_@1x_ne", "det_cal"]].join(P.set_index(key)[["det_@1", "det_@1x_ne", "det_cal"]], rsuffix="_pw").reset_index()
assert len(J) == len(P) and J["det_@1_pw"].notna().all()
# detection rate by method, setting and history
A = J.groupby(["method", "fault", "scenario"])[["det_@1", "det_@1_pw"]].mean().reset_index(); six = A.groupby(["method", "fault"])[["det_@1", "det_@1_pw"]].mean().reset_index().assign(scenario="six")
A = pd.concat([A, six], ignore_index=True).rename(columns={"det_@1": "input", "det_@1_pw": "power_side"}); A["diff"] = A.input - A.power_side; A.to_csv(T / "d11_anemo.csv", index=False)
x = A[A.scenario == "six"].pivot(index="method", columns="fault", values=["input", "power_side"]).reindex(ORDER)
print("=== detection rate, mean of the six histories (matched thresholds): input | power side"); print(x.round(3).to_string())
rows = []
for lab, q in (("mean of the six histories", A[A.scenario == "six"]), ("single histories", A[A.scenario != "six"])):
    for f in AN + ["all three"]:
        y = q if f == "all three" else q[q.fault == f]; k = y["diff"].abs().idxmax()
        rows.append(dict(level=lab, setting=f, cells=len(y), mean_diff=y["diff"].mean(), mean_abs_diff=y["diff"].abs().mean(), max_abs_diff=y["diff"].abs().max(), at=f"{y.loc[k, 'method']} {y.loc[k, 'scenario']} {y.loc[k, 'fault']}",
                         input_at=y.loc[k, "input"], power_side_at=y.loc[k, "power_side"]))
# mean of the eleven settings
m11 = M[M.fault.isin(F11)].groupby(["method", "scenario"])["det_@1"].mean().unstack()[SC]; P11 = pd.concat([M[M.fault.isin(F11) & ~M.fault.isin(AN)], P])
p11 = P11.groupby(["method", "scenario"])["det_@1"].mean().unstack()[SC]; d11 = pd.DataFrame({"input": m11.mean(1), "power_side": p11.mean(1)}).reindex(ORDER); d11["diff"] = d11.input - d11.power_side
d11.to_csv(T / "d11_mean11.csv"); k = d11["diff"].abs().idxmax()
rows.append(dict(level="mean of the six histories", setting="mean of the eleven settings, matched", cells=len(d11), mean_diff=d11["diff"].mean(), mean_abs_diff=d11["diff"].abs().mean(), max_abs_diff=d11["diff"].abs().max(), at=k,
                 input_at=d11.loc[k, "input"], power_side_at=d11.loc[k, "power_side"]))
R = pd.read_csv(OUT / "d9_rows.csv"); RP = pd.read_csv(OUT / "pw_d9_rows.csv").assign(fault=lambda d: d.fault.str.replace("_pw", ""))
for rule in ("preq", "cal"):
    a = R[(R.rule == rule) & R.fault.isin(F11)].groupby(["method", "scenario"]).det.mean().unstack()[SC].mean(1)
    b = pd.concat([R[(R.rule == rule) & R.fault.isin(F11) & ~R.fault.isin(AN)], RP[RP.rule == rule]]).groupby(["method", "scenario"]).det.mean().unstack()[SC].mean(1); d = (a - b).reindex(ORDER); k = d.abs().idxmax()
    rows.append(dict(level="mean of the six histories, folds 5-10", setting=f"mean of the eleven settings, rule {rule}", cells=len(d), mean_diff=d.mean(), mean_abs_diff=d.abs().mean(), max_abs_diff=d.abs().max(), at=k, input_at=a[k], power_side_at=b[k]))
S = pd.DataFrame(rows); S.to_csv(T / "d11_summary.csv", index=False); print("\n=== input minus power side"); print(S.round(4).to_string(index=False))
# slope-based minus binned scale, fold blocks, mean of the six histories
rows = []
for f in AN:
    for m in MODELS:
        for lab, X in (("input", M), ("power_side", P)):
            a = X[(X.fault == f) & (X.method == f"{m}+S")].set_index(["fold", "scenario"])["det_@1"]; b = X[(X.fault == f) & (X.method == f"{m}+B")].set_index(["fold", "scenario"])["det_@1"]
            d = (a - b).dropna(); df = d.groupby("fold").mean(); mm, lo, hi, _ = ST.fold_ci(df)
            rows.append(dict(setting=f, model=m, injection=lab, S=a.reindex(d.index).groupby("scenario").mean().mean(), B=b.reindex(d.index).groupby("scenario").mean().mean(), delta=mm, lo=lo, hi=hi, p_t=ST.ttest(df), folds_pos=int((df > 0).sum()), folds=len(df)))
SB = pd.DataFrame(rows); SB.to_csv(T / "d11_scale.csv", index=False); print("\n=== slope-based minus binned scale (S, B: mean of the six history means; delta: mean of the fold differences)"); print(SB.round(3).to_string(index=False))
