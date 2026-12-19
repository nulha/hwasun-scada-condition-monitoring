"""Field case study with the proposed configuration (PINN-sel, 24-month scenario, physics scale, cross-turbine EWMA).
Usage: python -I case_v3.py <work_dir> <v3_dir> <out_dir>
All operating test hours (P > 0, 3.5 <= v <= 25) are scored; rule labels are NOT used for scoring, only for the
validation-quarter calibration (scale, robust sd, threshold at 1 episode / 1000 h) and for describing the alarms afterwards.
"""
import sys, os, math, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = Path(sys.argv[3]); sys.argv = sys.argv[:3]
import pirm_lib as L, eval_v3_det as E
E.init(); S = E.S; R = L.R; NORM = math.sqrt(L.LAM / (2 - L.LAM))
SCEN, CFG = "full", "PINN-sel"

def zphys(r, sl, ok, pars):
    z = (r - pars[:, :1]) / (1.4826 * np.log(2) * np.sqrt(pars[:, 1:2] ** 2 + (pars[:, 2:3] * np.abs(np.nan_to_num(sl))) ** 2))
    return np.where(ok, np.clip(z, -10, 10), np.nan)

hourly, eps, cal = [], [], []
for f in range(1, 11):
    G = E.fold_grids(f); V_, T_ = G["validation"], G["test"]
    lab = {}
    d = S[(S.fold == f) & (S.split == "test")]
    for k in ("CUTIN_ANOMALY", "CURTAILMENT", "ABNORMAL_DATA"):
        lab[k] = L.grid(d.assign(n=(d.final_label == k).astype(float)), "n", T_["times"]) == 1
    PV, PT = E.pgrid(f, SCEN, CFG, V_["times"], 1), E.pgrid(f, SCEN, CFG, T_["times"], 1)
    SV, ST = E.pgrid(f, SCEN, CFG, V_["times"], 2), E.pgrid(f, SCEN, CFG, T_["times"], 2)
    okV = V_["normal"] & (V_["v"] >= 3.5) & (V_["v"] <= 25) & np.isfinite(PV) & np.isfinite(SV)
    pars = np.array(L.fit_physics_scale(V_["P"] - PV, SV, okV), dtype=float)
    zV = zphys(V_["P"] - PV, SV, okV, pars); relV = zV - L.loo_median(zV)
    sd = 1.4826 * np.nanmedian(np.abs(relV - np.nanmedian(relV))); xV = relV / sd
    h = L.pick_threshold(E.run_stat(xV, "EWMA")[0], np.isfinite(xV))
    op = (T_["P"] > 0) & (T_["v"] >= 3.5) & (T_["v"] <= 25) & np.isfinite(PT) & np.isfinite(ST)
    z = zphys(T_["P"] - PT, ST, op, pars); x = (z - L.loo_median(z)) / sd
    stat, (hist,) = E.run_stat(x, "EWMA"); Es = hist / NORM; alarm = (stat > h) & op
    # farm channel (median z over turbines)
    fzV = np.where(np.isfinite(zV).sum(0) >= 3, np.nanmedian(zV, 0), np.nan); sdf = 1.4826 * np.nanmedian(np.abs(fzV - np.nanmedian(fzV)))
    fz = np.where(np.isfinite(z).sum(0) >= 3, np.nanmedian(z, 0), np.nan)
    hf = L.pick_threshold(E.run_stat((fzV / sdf)[None], "EWMA")[0], np.isfinite(fzV)[None])
    fstat, (fhist,) = E.run_stat((fz / sdf)[None], "EWMA")
    cal.append(dict(fold=f, threshold=h, sd=sd, farm_threshold=hf, op_hours=int(op.sum()), alarm_hours=int(alarm.sum()),
                    episodes=L.episodes(alarm), farm_alarm_hours=int((fstat[0] > hf).sum())))
    for i in range(8):
        hourly.append(pd.DataFrame({"t": T_["times"], "turbine": i + 1, "fold": f, "E": Es[i], "alarm": alarm[i], "op": op[i], "z": z[i], "x": x[i],
                                    "stop": lab["CUTIN_ANOMALY"][i], "abn": lab["ABNORMAL_DATA"][i], "v": T_["v"][i], "P": T_["P"][i], "Phat": PT[i],
                                    "farmE": fhist[0] / NORM, "h": h}))
        idx = np.flatnonzero(alarm[i])
        if len(idx):
            sp = np.flatnonzero(np.diff(idx) > L.MERGE_GAP)
            for a, b in zip(np.r_[0, sp + 1], np.r_[sp, len(idx) - 1]):
                st, en = idx[a], idx[b]; w = slice(st, en + 1); m = op[i, w]
                eps.append(dict(turbine=i + 1, fold=f, start=T_["times"][st], end=T_["times"][en], hours=int(en - st + 1),
                                sign="negative" if Es[i, w].mean() < 0 else "positive", peak=float(Es[i, w][np.argmax(np.abs(Es[i, w]))]),
                                mean_resid_pct=float(np.nanmean(((T_["P"][i, w] - PT[i, w]) / R * 100)[m])) if m.any() else np.nan,
                                stop_frac_next30d=float(lab["CUTIN_ANOMALY"][i, en:en + 720].mean())))
H = pd.concat(hourly, ignore_index=True); EP = pd.DataFrame(eps); C = pd.DataFrame(cal)
OUT.mkdir(parents=True, exist_ok=True)
H.to_pickle(OUT / "case_v3_hourly.pkl"); EP.to_csv(OUT / "case_v3_episodes.csv", index=False); C.to_csv(OUT / "case_v3_cal.csv", index=False)
months = (H.t.max() - H.t.min()).days / 30.44
print(C.round(3).to_string(index=False))
print("episodes", len(EP), "per turbine-month", round(len(EP) / (8 * months), 2), ">=48h", int((EP.hours >= 48).sum()), "negative share", round((EP.sign == "negative").mean(), 3))
print("op hours", int(H.op.sum()), "alarm hours", int(H.alarm.sum()), "share", round(H.alarm.sum() / H.op.sum(), 4), "FAR/1000h", round(len(EP) / H.op.sum() * 1000, 2))
print(EP.groupby(["turbine", "sign"]).size().unstack(fill_value=0).to_string())
print(EP.sort_values("hours", ascending=False).head(20).round(2).to_string(index=False))
