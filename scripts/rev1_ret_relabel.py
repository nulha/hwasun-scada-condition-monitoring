"""Alternative labels for the sensitivity analysis (settings fixed in advance).
  L- (lenient): only Type 1 (CUTIN_ANOMALY) and Type 2 (CURTAILMENT) hours are removed; Type 3 hours (ABNORMAL_DATA) count as normal.
  L+ (strict) : in addition to the original labels, an hour labeled normal is removed if its power lies outside the median +- 3 robust
                standard deviations (1.4826 MAD, at least 5 kW as in pirm_lib.binned_scales) of its 0.5 m/s wind-speed bin; the bin
                statistics come from the normal hours of the training window of the same fold and turbine and need at least 30 hours;
                the frozen band is applied to the training window, the validation quarter and the test quarter.
Writes <out_root>/Lminus/slim.pkl and <out_root>/Lplus/slim.pkl with the columns of slim.pkl (is_normal changed; removed hours of L+
get final_label STRICT_OUTLIER) and label_shares.csv.
Usage: python -I rev1_ret_relabel.py <work_dir> <out_root>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); K, MIN_N, FLOOR, BIN = 3.0, 30, 5.0, 0.5
S = pd.read_pickle(W / "slim.pkl"); print("slim:", S.shape)
A = S.copy(); A["is_normal"] = ~A.final_label.isin(["CUTIN_ANOMALY", "CURTAILMENT"])
B = S.copy(); out = np.zeros(len(B), bool); b = np.floor(B.wind_speed_mps.to_numpy() / BIN).astype(int); p = B.power_kw.to_numpy(); nrm = B.is_normal.to_numpy(); istr = (B.split == "train").to_numpy()
for (f, t), ix in B.groupby(["fold", "turbine_id"]).indices.items():
    fit = ix[nrm[ix] & istr[ix]]; st = pd.DataFrame(dict(b=b[fit], p=p[fit])).groupby("b").p.agg(med="median", n="size", mad=lambda x: np.median(np.abs(x - np.median(x))))
    st = st[st.n >= MIN_N]; med = st.med.reindex(b[ix]).to_numpy(); sd = np.maximum(1.4826 * st.mad.reindex(b[ix]).to_numpy(), FLOOR)
    out[ix] = nrm[ix] & np.isfinite(med) & (np.abs(p[ix] - med) > K * sd)
B.loc[out, "final_label"] = "STRICT_OUTLIER"; B["is_normal"] = nrm & ~out
rows = []
for name, X in (("original", S), ("L-", A), ("L+", B)):
    op = X.wind_speed_mps.between(3.5, 25)
    for sp in ("train", "validation", "test"):
        m = X.split == sp; rows.append(dict(labels=name, split=sp, hours=int(m.sum()), normal=int((m & X.is_normal).sum()), normal_pct=round((m & X.is_normal).sum() / m.sum() * 100, 2),
                                            eval_hours=int((m & X.is_normal & op).sum()), eval_pct_of_original=round((m & X.is_normal & op).sum() / (m & S.is_normal & op).sum() * 100, 2)))
R = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); R.to_csv(OUT / "label_shares.csv", index=False); print(R.to_string(index=False))
te = (S.split == "test").to_numpy(); v = S.wind_speed_mps.to_numpy()
print("L+ removed share of the normal test hours by wind speed:", {f"{lo}-{hi}": round(out[te & nrm & (v >= lo) & (v < hi)].mean() * 100, 2) for lo, hi in ((0, 3.5), (3.5, 6), (6, 9), (9, 12), (12, 25))})
print("L- added hours (Type 3) with 3.5 <= v <= 25 in the test quarters:", int((te & (S.final_label == "ABNORMAL_DATA").to_numpy() & (v >= 3.5) & (v <= 25)).sum()))
for name, X in (("Lminus", A), ("Lplus", B)):
    (OUT / name).mkdir(exist_ok=True); X[list(S.columns)].to_pickle(OUT / name / "slim.pkl"); print("written", OUT / name / "slim.pkl", X.shape)
