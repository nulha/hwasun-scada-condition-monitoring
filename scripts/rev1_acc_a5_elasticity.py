"""Elasticity of power with respect to air density, estimated from the data.
Usage: python -I rev1_acc_a5_elasticity.py     Writes work/rev1/acc/a5_*.csv
Within bins of 0.5 m/s of nacelle wind speed: log P = a_turbine + e log(rho) + c log(v), ordinary least squares on hours labeled normal
with P > 20 kW; e is the elasticity that the constraints set to 1 at partial load (v_ref <= 10 m/s) and to 0 at rated power
(v_ref >= 13 m/s). Every turbine-hour is used once: labels of fold 1 for April 2021 to September 2023, labels of the test quarter of
folds 2 to 10 afterwards. Intervals: bootstrap of calendar months (blocks), 1000 draws. The density is the day-ahead forecast used in
the paper, so the estimate is attenuated by forecast errors, and season-dependent influences (turbulence, stability, icing) are
confounded with density; variant "above 0 C" leaves out hours with a forecast hub-height temperature below 0 C, and variant
"within calendar month" adds effects of the month of the year (per turbine), so that only the variation of density within a month
of the year (weather systems, differences between years) identifies the elasticity.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250); rng = np.random.default_rng(0); B = 1000
S = A.slim(); D = pd.concat([S[S.fold == 1], S[(S.fold > 1) & (S.split == "test")]]); assert not D.duplicated(["datetime", "turbine_id"]).any()
M = pd.read_pickle(A.W / "merged.pkl")[["datetime", "turbine_id", "ldaps_temperature_2m_k"]]; D = D.merge(M, on=["datetime", "turbine_id"], how="left")
D["T_hub"] = D.ldaps_temperature_2m_k - 273.15 - 0.0065 * 80
D = D[D.is_normal & (D.power_kw > 20) & D.wind_speed_mps.between(3.5, 16)].copy()
D["ly"], D["lr"], D["lv"] = np.log(D.power_kw), np.log(D.air_density_kgm3), np.log(D.wind_speed_mps); D["month"] = D.datetime.dt.to_period("M").astype(str)
D["bin"] = np.floor(D.wind_speed_mps * 2) / 2
print("hours:", len(D), "| period:", D.datetime.min(), "to", D.datetime.max(), "| density 1 % and 99 % quantile:", D.air_density_kgm3.quantile([.01, .99]).round(3).tolist())

def fit(g, by_turbine_effects=True):
    """elasticity with a month-block bootstrap; turbine effects by centring within turbine (column fe, if present, replaces the turbine)"""
    g = g.copy(); key = (g.fe if "fe" in g.columns else g.turbine_id) if by_turbine_effects else np.zeros(len(g))
    for c in ("ly", "lr", "lv"): g[c] = g[c] - g.groupby(key)[c].transform("mean")
    X = g[["lr", "lv"]].to_numpy(); y = g.ly.to_numpy(); months, inv = np.unique(g.month, return_inverse=True)
    if len(g) < 200 or len(months) < 6: return None
    XtX = np.zeros((len(months), 2, 2)); Xty = np.zeros((len(months), 2))
    np.add.at(XtX, inv, X[:, :, None] * X[:, None, :]); np.add.at(Xty, inv, X * y[:, None])
    e = np.linalg.solve(XtX.sum(0), Xty.sum(0)); idx = rng.integers(0, len(months), (B, len(months))); bs = []
    for i in idx:
        try: bs.append(np.linalg.solve(XtX[i].sum(0), Xty[i].sum(0))[0])
        except np.linalg.LinAlgError: pass
    return dict(n=len(g), months=len(months), elasticity=e[0], lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), wind_exponent=e[1], rho_sd_pct=float(g.lr.std() * 100))

rows = []
DM = D.assign(fe=D.turbine_id.astype(str) + "_" + D.datetime.dt.month.astype(str))
for var, sub in (("all normal hours", D), ("above 0 C", D[D.T_hub >= 0]), ("within calendar month", DM)):
    for b, g in sub.groupby("bin"):
        r = fit(g)
        if r: rows.append(dict(variant=var, turbine="pooled", v_lo=b, v_hi=b + .5, mean_P_kw=g.power_kw.mean()) | r)
    for (t, b), g in sub.groupby(["turbine_id", "bin"]):
        r = fit(g, "fe" in g.columns)
        if r: rows.append(dict(variant=var, turbine=f"T{t}", v_lo=b, v_hi=b + .5, mean_P_kw=g.power_kw.mean()) | r)
E = pd.DataFrame(rows); E.to_csv(A.OUT / "a5_elasticity_by_bin.csv", index=False)
for var in ("all normal hours", "above 0 C", "within calendar month"):
    x = E[(E.variant == var) & (E.turbine == "pooled")]; print(f"\n=== pooled over the turbines (turbine effects), {var}")
    print(x.assign(interval=[f"{r.elasticity:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" for r in x.itertuples()])[["v_lo", "v_hi", "n", "mean_P_kw", "interval", "wind_exponent"]].round(2).to_string(index=False))
print("\n=== per turbine, all normal hours: elasticity by wind-speed bin")
print(E[(E.variant == "all normal hours") & (E.turbine != "pooled")].pivot(index="v_lo", columns="turbine", values="elasticity").round(2).to_string())
# regime summary: weighted by the number of hours
def regime(x, lo, hi): y = x[(x.v_lo >= lo) & (x.v_hi <= hi)]; return (y.elasticity * y.n).sum() / y.n.sum()
out = []
for (var, t), x in E.groupby(["variant", "turbine"]):
    out.append(dict(variant=var, turbine=t, e_4_8=regime(x, 4, 8), e_8_10=regime(x, 8, 10), e_10_13=regime(x, 10, 13), e_13_16=regime(x, 13, 16)))
RG = pd.DataFrame(out); RG.to_csv(A.OUT / "a5_elasticity_regimes.csv", index=False); print("\n=== hour-weighted mean elasticity by regime of nacelle wind speed (m/s)"); print(RG.round(2).to_string(index=False))
# pooled regime estimates with intervals: one regression per regime with bin effects
print("\n=== one regression per regime (bin x turbine effects), month-block intervals")
for var, sub in (("all normal hours", D), ("above 0 C", D[D.T_hub >= 0]), ("within calendar month", DM)):
    for lo, hi in ((4, 8), (8, 10), (10, 11.5), (11.5, 13), (13, 16)):
        g = sub[(sub.wind_speed_mps >= lo) & (sub.wind_speed_mps < hi)].copy(); g["fe"] = (g.fe if "fe" in g.columns else g.turbine_id.astype(str)) + "_" + g.bin.astype(str); r = fit(g)
        print(f"  {var:22s} {lo:>4}-{hi:<4} m/s: e = {r['elasticity']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], n = {r['n']}")
        out.append(dict(variant=var, turbine="pooled regression", regime=f"{lo}-{hi}", elasticity=r["elasticity"], lo=r["lo"], hi=r["hi"], n=r["n"]))
pd.DataFrame([o for o in out if "regime" in o]).to_csv(A.OUT / "a5_elasticity_regime_regressions.csv", index=False)
