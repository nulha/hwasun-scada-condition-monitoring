"""Sustained field events against forecast temperature and humidity; moist-air density.
Usage: python -I rev1_acc_a6_field.py     Writes work/rev1/acc/a6_*.csv
Hourly field results: work/paper/case_v3_hourly.pkl (proposed configuration, 24-month model, all operating hours of the test quarters,
July 2023 to December 2025); events: work/paper/case_events.csv. Energy ratio = sum of measured power / sum of predicted power over
operating hours (P > 0, 3.5 <= v <= 25 m/s), as in case_events.py.
Temperature: day-ahead LDAPS forecast of the 2 m temperature at the site (merged.pkl), reduced to hub height (80 m) with the standard
lapse rate of 6.5 K/km (-0.52 K); every result is also given for the 2 m forecast without reduction. No measured temperature exists.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
C = A.W / "paper"; EV = pd.read_csv(C / "case_events.csv", parse_dates=["start", "end"])
H = pd.read_pickle(C / "case_v3_hourly.pkl").sort_values(["turbine", "t"]).drop_duplicates(["turbine", "t"]).reset_index(drop=True); H["t"] = pd.to_datetime(H["t"])
M = pd.read_pickle(A.W / "merged.pkl")[["datetime", "turbine_id", "ldaps_temperature_2m_k", "ldaps_relative_humidity_2m_pct", "ldaps_surface_pressure_pa", "air_density_kgm3"]]
M = M.rename(columns={"datetime": "t", "turbine_id": "turbine", "ldaps_relative_humidity_2m_pct": "rh", "ldaps_surface_pressure_pa": "ps"}); M["T2"] = M.ldaps_temperature_2m_k - 273.15; M["Th"] = M.T2 - 0.0065 * 80
H = H.merge(M[["t", "turbine", "T2", "Th", "rh", "ps", "air_density_kgm3"]], on=["t", "turbine"], how="left"); O = H[H.op & H.P.notna() & H.Phat.notna()].copy()
print("operating hours:", len(O), "| without temperature forecast:", int(O.Th.isna().sum()))
er = lambda x: x.P.sum() / x.Phat.sum() if len(x) else np.nan; dfc = lambda x: (x.Phat - x.P).sum() / 1000
O["event"] = -1
for i, e in EV.iterrows(): O.loc[(O.turbine == e.turbine) & O.t.between(e.start, e.end), "event"] = i
chk = pd.DataFrame([dict(event=i, er=er(O[O.event == i]), deficit=dfc(O[O.event == i]), op_h=int((O.event == i).sum())) for i in EV.index])
print("events reproduced: energy ratio max deviation", float((chk.er - EV.er).abs().max()), "| deficit max deviation (MWh)", float((chk.deficit - EV.deficit_mwh).abs().max()), "| sum of deficits", round(chk.deficit.sum(), 1))
name = lambda e: f"T{e.turbine} {e.start:%Y-%m-%d}..{e.end:%Y-%m-%d}"

# (a) every event by temperature class, with and without the reduction to hub height
def classes(x, col): return pd.cut(x[col], [-np.inf, 0, 3, np.inf], labels=["below 0 C", "0 to 3 C", "above 3 C"], right=False)
rows = []
for i, e in EV.iterrows():
    x = O[O.event == i]
    for col, lab in (("Th", "hub height"), ("T2", "2 m")):
        for k, g in x.groupby(classes(x, col), observed=False):
            rows.append(dict(event=name(e), temperature=lab, cls=k, hours=len(g), er=er(g), deficit_mwh=dfc(g), deficit_share_pct=dfc(g) / dfc(x) * 100, mean_v=g.v.mean()))
TA = pd.DataFrame(rows); TA.to_csv(A.OUT / "a6_events_by_temperature.csv", index=False)
for lab in ("hub height", "2 m"):
    x = TA[TA.temperature == lab]; p = x.pivot(index="event", columns="cls", values=["hours", "er", "deficit_mwh", "deficit_share_pct"]).reindex([name(e) for _, e in EV.iterrows()])
    print(f"\n=== sustained events by forecast temperature ({lab}): operating hours | energy ratio | deficit (MWh) | share of the deficit (%)"); print(p.round({"er": 3}).round(2).to_string())
tot = TA[TA.temperature == "hub height"].groupby("cls", observed=False).deficit_mwh.sum(); print("\nsum over the seven events, deficit by class (MWh):", tot.round(1).to_dict(), "| share below 0 C:", round(tot["below 0 C"] / tot.sum() * 100, 1), "%")
tot2 = TA[TA.temperature == "2 m"].groupby("cls", observed=False).deficit_mwh.sum(); print("with the 2 m temperature:", tot2.round(1).to_dict(), "| share below 0 C:", round(tot2["below 0 C"] / tot2.sum() * 100, 1), "%")

# (b) by relative humidity and by the icing proxy
rows = []
for i, e in EV.iterrows():
    x = O[O.event == i]; g1 = x[(x.Th < 0) & (x.rh >= 85)]; g2 = x[(x.Th < 0) & (x.rh < 85)]; g3 = x[x.Th >= 0]
    rows.append(dict(event=name(e), h_cold_humid=len(g1), er_cold_humid=er(g1), h_cold_dry=len(g2), er_cold_dry=er(g2), h_above0=len(g3), er_above0=er(g3),
                     er_rh_below70=er(x[x.rh < 70]), er_rh_70_90=er(x[(x.rh >= 70) & (x.rh < 90)]), er_rh_above90=er(x[x.rh >= 90])))
RH = pd.DataFrame(rows); RH.to_csv(A.OUT / "a6_events_by_humidity.csv", index=False); print("\n=== events by forecast humidity (cold = hub-height temperature below 0 C; humid = relative humidity of at least 85 %)"); print(RH.round(3).to_string(index=False))

# (c) the other turbines in the same periods
rows = []
for i, e in EV.iterrows():
    x = O[O.t.between(e.start, e.end) & (O.turbine != e.turbine)]
    for tb, g in x.groupby("turbine"):
        rows.append(dict(event=name(e), turbine=f"T{tb}", op_h=len(g), er=er(g), er_below0=er(g[g.Th < 0]), h_below0=int((g.Th < 0).sum()), er_above3=er(g[g.Th >= 3]), in_own_event=bool((g.event >= 0).any())))
OT = pd.DataFrame(rows); OT.to_csv(A.OUT / "a6_other_turbines.csv", index=False)
print("\n=== the other turbines in the period of each event: energy ratio in all hours | below 0 C (turbines with at least 200 operating hours)")
x = OT[OT.op_h >= 200]; print(x.assign(c=[f"{r.er:.2f}|{r.er_below0:.2f}" + ("e" if r.in_own_event else "") for r in x.itertuples()]).pivot(index="event", columns="turbine", values="c").reindex([name(e) for _, e in EV.iterrows()]).to_string())
print("(e: this turbine has a sustained event of its own in the period)"); print("turbines with fewer than 200 operating hours in an event period:"); print(OT[OT.op_h < 200].round(3).to_string(index=False))

# (d) farm-wide: every turbine and winter, by temperature class
O["winter"] = np.where(O.t.dt.month.isin([11, 12, 1, 2, 3]), (O.t.dt.year - (O.t.dt.month <= 3)).astype(str), "other")
O["winter"] = O.winter.map(lambda y: y if y == "other" else f"{y}/{str(int(y) + 1)[2:]}"); rows = []
for (w, tb), g in O.groupby(["winter", "turbine"]):
    rows.append(dict(period=w, turbine=f"T{tb}", op_h=len(g), er=er(g), h_below0=int((g.Th < 0).sum()), er_below0=er(g[g.Th < 0]), er_0_3=er(g[(g.Th >= 0) & (g.Th < 3)]), er_above3=er(g[g.Th >= 3]),
                     deficit_below0_mwh=dfc(g[g.Th < 0]), event_hours=int((g.event >= 0).sum())))
FW = pd.DataFrame(rows); FW.to_csv(A.OUT / "a6_turbine_winter.csv", index=False)
print("\n=== every turbine and winter (November to March): energy ratio below 0 C | above 3 C | deficit below 0 C in MWh (* = sustained event in that winter)")
print(FW[FW.period != "other"].assign(c=[f"{r.er_below0:.2f}|{r.er_above3:.2f}|{r.deficit_below0_mwh:+.0f}" + ("*" if r.event_hours > 0 else "") for r in FW[FW.period != "other"].itertuples()]).pivot(index="turbine", columns="period", values="c").to_string())
x = O[O.event < 0]; b = pd.cut(x.Th, [-30, -5, 0, 3, 10, 20, 40]); tb = x.groupby(b, observed=True).apply(lambda g: pd.Series(dict(hours=len(g), er=er(g))), include_groups=False)
print("\n=== all turbines outside the seven events: energy ratio by forecast hub-height temperature"); print(tb.round(3).T.to_string()); tb.to_csv(A.OUT / "a6_er_by_temperature_outside_events.csv")
x = O.copy(); x["cold"] = x.Th < 0; pt = x.groupby(["turbine", "cold"]).apply(er, include_groups=False).unstack(); pt.columns = ["er_above0", "er_below0"]; pt["difference"] = pt.er_below0 - pt.er_above0
print("\n=== whole test period per turbine: energy ratio above and below 0 C"); print(pt.round(3).T.to_string()); pt.to_csv(A.OUT / "a6_turbine_cold_warm.csv")

# (e) moist-air against dry-air density
Rd, eps = 287.05, 0.622
M["es"] = 611.2 * np.exp(17.62 * M.T2 / (243.12 + M.T2)); M["e"] = M.rh / 100 * M.es; M["delta_pct"] = -(1 - eps) * M.e / M.ps * 100          # rho_moist / rho_dry - 1
M["ph"] = M.ps * np.exp(-9.80665 * 80 / (Rd * (M.T2 + 273.15 - 0.0065 * 40))); M["rho_ldaps_dry"] = M.ph / (Rd * (M.Th + 273.15)); M["rho_ratio_pct"] = (M.air_density_kgm3 / M.rho_ldaps_dry - 1) * 100
mm = M[M.turbine == 1].groupby(M.t.dt.month).agg(moist_minus_dry_pct=("delta_pct", "mean"), T2=("T2", "mean"), rh=("rh", "mean"), density_used=("air_density_kgm3", "mean"), used_vs_ldaps_mean_pct=("rho_ratio_pct", "mean"), used_vs_ldaps_sd_pct=("rho_ratio_pct", "std"))
mm.round(5).to_csv(A.OUT / "a6_moist_density_by_month.csv"); print("\n=== by calendar month: moist-air minus dry-air density (%), LDAPS forecasts of 2 m temperature, humidity and surface pressure; density used in the paper against a dry-air density from the LDAPS forecasts at hub height")
print(mm.round(2).T.to_string()); a = M[M.turbine == 1]; print("density used in the paper against LDAPS-based dry density at hub height: correlation", round(a.air_density_kgm3.corr(a.rho_ldaps_dry), 4), "| mean difference %", round(a.rho_ratio_pct.mean(), 2), "| sd of the hourly difference %", round(a.rho_ratio_pct.std(), 2))
rows = []; S = A.slim()
for i, e in EV.iterrows():
    x = O[O.event == i]; f = int(x.fold.mode().iloc[0]); tr = S[(S.fold == f) & (S.turbine_id == e.turbine) & (S.split == "train") & S.is_normal & (S.wind_speed_mps >= 3.5)][["datetime"]].rename(columns={"datetime": "t"})
    dtr = tr.merge(M[M.turbine == e.turbine][["t", "delta_pct"]], on="t").delta_pct.mean(); dev = x.merge(M[M.turbine == e.turbine][["t", "delta_pct"]], on="t").delta_pct.mean()
    rows.append(dict(event=name(e), fold=f, moist_correction_event_pct=dev, moist_correction_training_pct=dtr, difference_pct=dev - dtr, er=e.er, deficit_pct=(1 - e.er) * 100))
MD = pd.DataFrame(rows); MD.to_csv(A.OUT / "a6_moist_density_events.csv", index=False)
print("\n=== moist-air correction of the density in the event hours against the training hours of the fold (percent of density). A positive difference means that the dry-air density")
print("    understates the density of the event hours relative to the training hours, i.e. the real turbine should produce MORE than predicted (at most by that percentage at partial load)"); print(MD.round(3).to_string(index=False))

# (f) is the trend of the energy ratio with temperature a property of the constrained model?
P = A.preds(); MAIN, SEL = A.logs(); selmap = A.envelope_pick(SEL, A.DROP_R1); parts = []
for (f, tb), g in O.groupby(["fold", "turbine"]):
    d = g[["t", "turbine", "fold", "P", "Phat", "Th", "event", "v"]].copy()
    for c, key in (("NN", "NN"), ("GBM", "GBM"), ("IEC", "M1"), ("PINN", selmap.get(("full", f), "NN"))):
        r = P.get((f, tb, "full", key)); a = pd.Series(r[1], index=pd.DatetimeIndex(r[0])) if r is not None else pd.Series(dtype=float); d[c] = a[~a.index.duplicated()].reindex(d.t).to_numpy()
    parts.append(d)
Q = pd.concat(parts); print("\ncheck: PINN prediction of the field study identical to the saved prediction:", bool(np.allclose(Q.Phat, Q.PINN, equal_nan=True)))
x = Q[(Q.event < 0) & ~Q.turbine.isin([2, 7])].dropna(subset=["NN", "GBM", "IEC", "PINN"]); b = pd.cut(x.Th, [-30, -5, 0, 3, 10, 20, 40])
tm = x.groupby(b, observed=True).apply(lambda g: pd.Series({"hours": len(g)} | {c: g.P.sum() / g[c].sum() for c in ("IEC", "GBM", "NN", "PINN")}), include_groups=False)
tm.round(4).to_csv(A.OUT / "a6_er_by_temperature_models.csv"); print("=== turbines other than T2 and T7, outside the events, 24-month models: energy ratio by forecast hub-height temperature"); print(tm.round(3).T.to_string())
rows = []
for i, e in EV.iterrows():
    g = Q[Q.event == i].dropna(subset=["NN", "GBM", "IEC", "PINN"]); rows.append({"event": name(e), "hours": len(g)} | {f"er_{c}": g.P.sum() / g[c].sum() for c in ("IEC", "GBM", "NN", "PINN")} | {f"deficit_{c}_mwh": (g[c] - g.P).sum() / 1000 for c in ("IEC", "GBM", "NN", "PINN")})
EM = pd.DataFrame(rows); EM.to_csv(A.OUT / "a6_events_by_model.csv", index=False); print("\n=== the seven events with the predictions of other 24-month models: energy ratio and deficit (MWh)"); print(EM.round(3).to_string(index=False))
print("sum of the deficits (MWh):", {c: round(EM[f"deficit_{c}_mwh"].sum(), 1) for c in ("IEC", "GBM", "NN", "PINN")})
