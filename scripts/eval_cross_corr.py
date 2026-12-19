"""Correlation of the standardized residuals between turbines and variance removed by the peer median (proposed model, 24-month scenario,
normal test hours). Usage: python -I eval_cross_corr.py <work_dir> <v3_dir>"""
import sys, os, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L, eval_v3_det as E
E.init()
def zphys(r, sl, ok, pars):
    z = (r - pars[:, :1]) / (1.4826 * np.log(2) * np.sqrt(pars[:, 1:2] ** 2 + (pars[:, 2:3] * np.abs(np.nan_to_num(sl))) ** 2))
    return np.where(ok, np.clip(z, -10, 10), np.nan)
rs = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))
Z, PR, ZA, rows = [], [], [], []
for f in range(1, 11):
    G = E.fold_grids(f); V_, T_ = G["validation"], G["test"]
    PV, PT = E.pgrid(f, "full", "PINN-sel", V_["times"], 1), E.pgrid(f, "full", "PINN-sel", T_["times"], 1)
    SV, ST = E.pgrid(f, "full", "PINN-sel", V_["times"], 2), E.pgrid(f, "full", "PINN-sel", T_["times"], 2)
    okV = V_["normal"] & (V_["v"] >= 3.5) & (V_["v"] <= 25) & np.isfinite(PV) & np.isfinite(SV)
    okT = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25) & np.isfinite(PT) & np.isfinite(ST)
    pars = np.array(L.fit_physics_scale(V_["P"] - PV, SV, okV), dtype=float)
    z = zphys(T_["P"] - PT, ST, okT, pars); pm = L.loo_median(z); m = np.isfinite(z) & np.isfinite(pm)
    c = pd.DataFrame(z.T).corr().to_numpy(); off = c[~np.eye(8, dtype=bool)]
    rows.append(dict(fold=f, pair_mean=np.nanmean(off), corr_peer=np.corrcoef(z[m], pm[m])[0, 1], rob=1 - rs((z - pm)[m]) ** 2 / rs(z[m]) ** 2, var=1 - np.var((z - pm)[m]) / np.var(z[m])))
    Z.append(z[m]); PR.append(pm[m]); ZA.append(z)
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); print(R.mean().round(3).to_dict())
z, pm = np.concatenate(Z), np.concatenate(PR)
print("pooled corr", round(np.corrcoef(z, pm)[0, 1], 3), "robust var reduction", round(1 - rs(z - pm) ** 2 / rs(z) ** 2, 3), "ordinary", round(1 - np.var(z - pm) / np.var(z), 3), "rs(z)", round(rs(z), 3), "sd(z)", round(z.std(), 3))
c = pd.DataFrame(np.concatenate(ZA, 1).T).corr().to_numpy(); off = c[np.triu_indices(8, 1)]
print("pairwise correlation pooled over the test period: mean", round(off.mean(), 3), "min", round(off.min(), 3), "max", round(off.max(), 3))
