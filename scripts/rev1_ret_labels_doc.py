"""Facts about the rule-based labels for the description in the paper.
Reads the frozen rules of the earlier run (one JSON per fold) and the labels in slim.pkl; writes CSV summaries.
Usage: python -I rev1_ret_labels_doc.py <work_dir> <dir_with_fold_XX_of_the_earlier_run> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
W, RES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
rows = []
for fd in sorted(RES.glob("fold_[0-9][0-9]")):
    r = json.loads((fd / "cleaning_rules_train_history.json").read_text(encoding="utf-8")); k = int(fd.name[-2:])
    for t, u in r["units"].items():
        rows.append(dict(fold=k, turbine=int(t), fit_start=r["fit_start"], fit_end=r["fit_end"], n_history=u["n_history"], history_last=u["history_last"],
                         reference_kw=round(u["observed_reference_kw"], 1), curve_bins=len(u["curve_power"]), plateau_bands=len(u["plateau_bands"]),
                         bands="; ".join(f"{a:.0f}-{b:.0f}" for a, b in u["plateau_bands"]), power_fence_bins=len(u["power_fences"]), wind_fence_bins=len(u["wind_fences"])))
    if k == 1: print("config of the stored rules:", r["config"])
R = pd.DataFrame(rows); R.to_csv(OUT / "rules_by_fold_turbine.csv", index=False)
print(R.groupby("fold").agg(fit_start=("fit_start", "first"), fit_end=("fit_end", "first"), n_history=("n_history", "mean"), ref_min=("reference_kw", "min"), ref_max=("reference_kw", "max"),
                            bands=("plateau_bands", "sum"), pf=("power_fence_bins", "mean"), wf=("wind_fence_bins", "mean")).round(1).to_string())
print("plateau bands found:"); print(R[R.plateau_bands > 0][["fold", "turbine", "bands"]].to_string(index=False))
S = pd.read_pickle(W / "slim.pkl")
sh = S.groupby(["split", "final_label"]).size().unstack(fill_value=0); sh["total"] = sh.sum(axis=1); print(sh.to_string()); print((sh.div(sh.total, axis=0) * 100).round(2).to_string())
sh.to_csv(OUT / "label_counts_by_split.csv")
ft = S.groupby(["fold", "split", "final_label"]).size().unstack(fill_value=0); ft.to_csv(OUT / "label_counts_by_fold_split.csv")
# training end per fold against the end of the fitting data of the rules
ends = S[S.split == "train"].groupby("fold").datetime.max(); chk = R.groupby("fold").fit_end.first().to_frame().assign(train_end=ends.astype(str)); print(chk.to_string())
# labels of the hours labeled abnormal: where they lie (Type 3 above or below the fences cannot be told from the label; report power relative to the bin median)
T = S[(S.split == "test")]; op = T[T.wind_speed_mps >= 3.0]
print("test quarters: share of hours by label among hours with v >= 3 m/s"); print((op.final_label.value_counts(normalize=True) * 100).round(2).to_string())
