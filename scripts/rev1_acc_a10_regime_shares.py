"""Shares of the constraint regimes in the wind-speed ranges of Table A15.
Table A15 bins the hours by the nacelle wind speed v, whereas the regime bounds of the penalties (10 and 13 m/s) refer to the
density-normalized wind speed v_norm = v (rho / rho0)^(1/3). For the normal test hours of A10 this script counts, in each range
of v, the hours whose v_norm is at most 10 m/s (density scaling), between 10 and 13 m/s (nothing imposed) and at least 13 m/s
(rated invariance), and gives the range of the factor (rho / rho0)^(1/3). No model output is used.
Usage: python -I rev1_acc_a10_regime_shares.py   -> work/rev1/acc/a10_regime_shares.csv"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "work/rev1/acc"; RHO0 = 1.225
RANGES = [("4-8", 4., 8.), ("8-10", 8., 10.), ("10-11.5", 10., 11.5), ("11.5-13", 11.5, 13.), ("13-16", 13., 16.)]

H = pd.read_pickle(OUT / "a10_hours.pkl"); H = H[(H.model == "NN") & (H.split == "test")]          # one row per turbine-hour (the hours are the same for every model)
assert len(H) == 86253 and not H.duplicated(["fold", "turbine", "datetime"]).any()
v = H.v.to_numpy(float); k = (H.rho.to_numpy(float) / RHO0) ** (1 / 3); vn = v * k; ok = H["e0.02"].notna().to_numpy()   # hours that enter the elasticity (prediction >= 20 kW)
A = pd.read_csv(OUT / "a10_model_elasticity.csv"); A = A[(A.model == "NN") & (A.hours == "test") & (A.h == .02)].set_index("v_range")
ncol = [c for c in A.columns if c in ("n", "n_hours", "hours_n", "count")]
rows = []
for name, lo, hi in RANGES:
    m = (v >= lo) & (v < hi) & ok; n = int(m.sum())
    rows.append(dict(v_range=name, hours=n, scaling=int((m & (vn <= 10)).sum()), between=int((m & (vn > 10) & (vn < 13)).sum()), invariance=int((m & (vn >= 13)).sum()),
                     factor_min=k[m].min(), factor_max=k[m].max()))
    if ncol: assert n == int(A.loc[name, ncol[0]]), (name, n, int(A.loc[name, ncol[0]]))             # the hours of Table A15
R = pd.DataFrame(rows)
for c in ("scaling", "between", "invariance"): R[c + "_pct"] = 100 * R[c] / R.hours
assert (R.scaling + R.between + R.invariance == R.hours).all()
R["factor_min_all"], R["factor_max_all"] = k[ok].min(), k[ok].max(); R["hours_counted_as_in_a10"] = bool(ncol)
R.to_csv(OUT / "a10_regime_shares.csv", index=False)
pd.set_option("display.width", 220); print(R.to_string(index=False))
print("density of the test hours (kg/m3):", round(float(H.rho.min()), 4), "to", round(float(H.rho.max()), 4), "| factor:", round(float(k.min()), 4), "to", round(float(k.max()), 4))
