"""Day-ahead forecast inputs against station observations (A8).
Usage: python -I rev1_acc_a8_obs.py <dir_with_station_csv> [<dir_with_ogimet_synop>]
  first directory: files <station>_<year>.csv of the NOAA global-hourly archive (ends 2025-08-24) -> a8_*.csv in work/rev1/acc
  with the second directory (SYNOP reports of the same stations, OGIMET) the hours after the end of the NOAA archive are added and
  everything is computed up to 2025-12-31 -> a8x_*.csv"""
import os, sys, csv, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
import rev1_acc_a8_synop as SY
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
RAW = sys.argv[1]; OGI = sys.argv[2] if len(sys.argv) > 2 else None; END = pd.Timestamp("2025-12-31 23:00" if OGI else "2025-08-24 23:00"); PRE = "a8x_" if OGI else "a8_"; ST = {"47156099999": "Gwangju", "47174099999": "Suncheon"}; Rd, g0, eps = 287.05, 9.80665, 0.622

def num(s, scale, miss):                                   # ISD field "value,quality": value in tenths, quality 1 or 5 accepted
    try: v, q = s.split(",")[:2]
    except Exception: return np.nan
    return float(v) / scale if v.lstrip("+-") not in miss and q in ("1", "5") else np.nan
def read(st):
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, f"{st}_*.csv"))):
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                if r.get("REPORT_TYPE", "").strip() != "FM-12" or not r["DATE"].endswith(":00:00"): continue
                ma = (r.get("MA1") or "").split(","); ps = np.nan
                if len(ma) >= 4 and ma[2] not in ("99999",) and ma[3] in ("1", "5"): ps = float(ma[2]) / 10
                rows.append((r["DATE"], num(r.get("TMP", ""), 10, ("9999",)), num(r.get("DEW", ""), 10, ("9999",)), num(r.get("SLP", ""), 10, ("99999",)), ps, float(r["ELEVATION"])))
    d = pd.DataFrame(rows, columns=["utc", "T", "Td", "slp", "ps", "elev"]); d["t"] = pd.to_datetime(d.utc) + pd.Timedelta(hours=9)
    d = d.drop_duplicates("t").set_index("t").sort_index(); d["source"] = "NOAA"
    if OGI:                                              # same reports from the second archive, only after the last hour of the first
        o = SY.read(OGI, st[:5]); o = o[o.index > d.index.max()]; o = o.assign(elev=float(d.elev.iloc[0]), source="OGIMET")[["utc", "T", "Td", "slp", "ps", "elev", "source"]]
        d = pd.concat([d, o.astype({"utc": str})]).sort_index()
    psd = d.slp * np.exp(-g0 * d.elev / (Rd * (d["T"] + 273.15 + 0.0065 * d.elev / 2)))          # station pressure from the sea-level pressure where not reported
    d["ps_src"] = np.where(d.ps.notna(), "reported", "from sea-level pressure"); d["ps"] = d.ps.fillna(psd)
    es = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x)); d["rh"] = 100 * es(d.Td) / es(d["T"]); d["e"] = es(d.Td)
    d["rho_dry"] = d.ps * 100 / (Rd * (d["T"] + 273.15)); d["moist_pct"] = -(1 - eps) * d.e / d.ps * 100
    return d
OBS = {n: read(s) for s, n in ST.items()}
M = pd.read_pickle(A.W / "merged.pkl"); M = M[M.turbine_id == M.turbine_id.min()].set_index("datetime").sort_index()
F = pd.DataFrame({"T2": M.ldaps_temperature_2m_k - 273.15, "rh": M.ldaps_relative_humidity_2m_pct, "ps": M.ldaps_surface_pressure_pa / 100, "rho": M.air_density_kgm3})
F = F[(F.index >= "2021-04-01") & (F.index <= END)]; F["Th"] = F.T2 - 0.0065 * 80
season = lambda idx: pd.Series(idx.month, index=idx).map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})

# coverage
cov = []
for n, d in OBS.items():
    x = d.reindex(F.index); cov.append(dict(station=n, elevation_m=float(d.elev.iloc[0]), forecast_hours=len(F), obs_temperature=int(x["T"].notna().sum()), obs_dew_point=int(x.Td.notna().sum()),
                                           obs_pressure=int(x.ps.notna().sum()), pressure_reported=int((x.ps_src == "reported").sum()), from_second_archive=int((x.source == "OGIMET").sum()), first=str(d.index.min()), last=str(d.index.max())))
COV = pd.DataFrame(cov); COV.to_csv(A.OUT / (PRE + "coverage.csv"), index=False); print("=== coverage (hours of the forecast series, 2021-04-01 to the end date)"); print(COV.to_string(index=False))

# (1) temperature
def stats(a, b, lab, **kw):
    m = a.notna() & b.notna(); d = (a - b)[m]
    return dict(kw, pair=lab, hours=int(m.sum()), mean_diff=d.mean(), sd_diff=d.std(), mae_after_mean=(d - d.mean()).abs().mean(), corr=a[m].corr(b[m]))
rows = []; OFF = {}
for n, d in OBS.items():
    o = d["T"].reindex(F.index); OFF[n] = float((F.T2 - o).mean()); se = season(F.index)
    rows.append(stats(F.T2, o, f"forecast - {n}", subset="all"))
    for s in ("DJF", "MAM", "JJA", "SON"): rows.append(stats(F.T2[se == s], o[se == s], f"forecast - {n}", subset=s))
    near = ((o + OFF[n]).abs() <= 5); rows.append(stats(F.T2[near], o[near], f"forecast - {n}", subset="within 5 K of freezing (station, shifted)"))
a, b = OBS["Gwangju"]["T"].reindex(F.index), OBS["Suncheon"]["T"].reindex(F.index); se = season(F.index)
rows.append(stats(a, b, "Gwangju - Suncheon", subset="all"))
for s in ("DJF", "MAM", "JJA", "SON"): rows.append(stats(a[se == s], b[se == s], "Gwangju - Suncheon", subset=s))
T1 = pd.DataFrame(rows); T1.to_csv(A.OUT / (PRE + "temperature.csv"), index=False); print("\n=== (1) 2 m temperature: LDAPS day-ahead forecast at the site against the stations (K)"); print(T1.round(3).to_string(index=False))
print("constant offsets (forecast minus station, K):", {k: round(v, 2) for k, v in OFF.items()})

# (2) freezing classification on the operating hours of the field case
C = A.W / "paper"; EV = pd.read_csv(C / "case_events.csv", parse_dates=["start", "end"])
H = pd.read_pickle(C / "case_v3_hourly.pkl").sort_values(["turbine", "t"]).drop_duplicates(["turbine", "t"]).reset_index(drop=True); H["t"] = pd.to_datetime(H["t"])
H = H[H.t <= END]; H["Th_fc"] = H.t.map(F.Th)
for n, d in OBS.items(): H[f"Th_{n}"] = H.t.map(d["T"] + OFF[n] - 0.0065 * 80); H[f"rh_{n}"] = H.t.map(d.rh)
O = H[H.op & H.P.notna() & H.Phat.notna()].copy(); er = lambda x: x.P.sum() / x.Phat.sum() if len(x) else np.nan; dfc = lambda x: (x.Phat - x.P).sum() / 1000
O["event"] = -1
for i, e in EV.iterrows(): O.loc[(O.turbine == e.turbine) & O.t.between(e.start, e.end), "event"] = i
cls = lambda s: pd.cut(s, [-np.inf, 0, 3, np.inf], labels=["below 0 C", "0 to 3 C", "above 3 C"], right=False)
U = H.drop_duplicates("t").set_index("t"); rows = []
for n in OBS:
    m = U.Th_fc.notna() & U[f"Th_{n}"].notna(); fc, ob = U.Th_fc[m] < 0, U[f"Th_{n}"][m] < 0
    rows.append(dict(station=n, hours=int(m.sum()), forecast_below0=int(fc.sum()), observed_below0=int(ob.sum()), both=int((fc & ob).sum()), agreement_pct=float((fc == ob).mean() * 100),
                     forecast_below0_confirmed_pct=float((fc & ob).sum() / fc.sum() * 100), observed_below0_found_pct=float((fc & ob).sum() / ob.sum() * 100)))
AG = pd.DataFrame(rows); AG.to_csv(A.OUT / (PRE + "freezing_agreement.csv"), index=False); print("\n=== (2) hours below 0 deg C at hub height, test period up to the end date: forecast against shifted station temperature"); print(AG.round(1).to_string(index=False))
rows = []
for i, e in EV.iterrows():
    x = O[O.event == i]
    if e.end > END or not len(x): continue
    for col, lab in [("Th_fc", "forecast")] + [(f"Th_{n}", n) for n in OBS]:
        y = x.dropna(subset=[col])
        for k, gk in y.groupby(cls(y[col]), observed=False): rows.append(dict(event=f"T{e.turbine} {e.start:%Y-%m-%d}..{e.end:%Y-%m-%d}", temperature=lab, cls=k, hours=len(gk), er=er(gk), deficit_mwh=dfc(gk)))
EVT = pd.DataFrame(rows); EVT.to_csv(A.OUT / (PRE + "events_by_temperature.csv"), index=False)
p = EVT.pivot_table(index=["event", "temperature"], columns="cls", values=["er", "deficit_mwh"], observed=False); print("\n=== events before the end date: energy ratio and deficit (MWh) by temperature class"); print(p.round(3).to_string())
tot = EVT.groupby(["temperature", "cls"], observed=False).deficit_mwh.sum().unstack(); tot["share_below0_pct"] = tot["below 0 C"] / tot.sum(axis=1) * 100; tot.to_csv(A.OUT / (PRE + "events_total.csv"))
print("\nsum over these events (MWh) and share below 0 deg C:"); print(tot.round(1).to_string())
rows = []
for tb, x in O.groupby("turbine"):
    for col, lab in [("Th_fc", "forecast")] + [(f"Th_{n}", n) for n in OBS]:
        y = x.dropna(subset=[col]); rows.append(dict(turbine=f"T{tb}", temperature=lab, h_below0=int((y[col] < 0).sum()), er_below0=er(y[y[col] < 0]), er_above3=er(y[y[col] >= 3])))
TB = pd.DataFrame(rows); TB.to_csv(A.OUT / (PRE + "turbine_cold_warm.csv"), index=False); print("\n=== whole test period up to the end date, per turbine: energy ratio below 0 deg C | above 3 deg C")
print(TB.assign(c=[f"{r.er_below0:.2f}|{r.er_above3:.2f} ({r.h_below0})" for r in TB.itertuples()]).pivot(index="temperature", columns="turbine", values="c").to_string())

# (3) density
rows = []; se = season(F.index)
for n, d in OBS.items():
    o = d.reindex(F.index); r = (np.log(F.rho) - np.log(o.rho_dry)) * 100; m = r.notna()
    for s in ("all", "DJF", "MAM", "JJA", "SON"):
        k = m if s == "all" else m & (se == s); sl = np.polyfit(np.log(o.rho_dry[k]), np.log(F.rho[k]), 1)[0]
        rows.append(dict(station=n, subset=s, hours=int(k.sum()), mean_logdiff_pct=r[k].mean(), sd_logdiff_pct=r[k].std(), corr_log=np.log(F.rho[k]).corr(np.log(o.rho_dry[k])), slope_log=sl,
                         sd_after_month_means_pct=(r[k] - r[k].groupby(r[k].index.month).transform("mean")).std()))
    dz = (Rd * (o["T"] + 273.15 + F.T2 + 273.15) / 2 / g0 * np.log(o.ps / F.ps)); print(f"LDAPS grid point above {n}: mean {dz.mean():.0f} m (sd {dz.std():.0f} m), i.e. about {dz.mean() + float(d.elev.iloc[0]):.0f} m above sea level")
a, b = OBS["Gwangju"].reindex(F.index), OBS["Suncheon"].reindex(F.index); r = (np.log(a.rho_dry) - np.log(b.rho_dry)) * 100
rows.append(dict(station="Gwangju - Suncheon", subset="all", hours=int(r.notna().sum()), mean_logdiff_pct=r.mean(), sd_logdiff_pct=r.std(), corr_log=np.log(a.rho_dry).corr(np.log(b.rho_dry)), slope_log=np.nan,
                 sd_after_month_means_pct=(r - r.groupby(r.index.month).transform("mean")).std()))
DN = pd.DataFrame(rows); DN.to_csv(A.OUT / (PRE + "density.csv"), index=False); print("\n=== (3) density used in the paper against dry-air density at the station: difference of the logarithms (%)"); print(DN.round(3).to_string(index=False))
mo = pd.DataFrame({n: d.reindex(F.index).moist_pct.groupby(F.index.month).mean() for n, d in OBS.items()}); mo.index.name = "month"; mo.to_csv(A.OUT / (PRE + "moist_by_month.csv"))
print("\n=== moist minus dry density from the observed dew point, by calendar month (%)"); print(mo.round(2).T.to_string())

# (4) humidity
rows = []
for n, d in OBS.items():
    o = d.rh.reindex(F.index); rows.append(stats(F.rh, o, f"forecast - {n}", subset="all"))
    x = O[(O.event >= 0) & (O[f"Th_{n}"] < 0)]; hum = x[f"rh_{n}"] >= 85
    rows.append(dict(pair=f"event hours below 0 deg C ({n})", subset="observed RH >= 85 %", hours=int(hum.sum()), mean_diff=np.nan, sd_diff=np.nan, mae_after_mean=np.nan, corr=np.nan,
                     share_of_hours_pct=float(hum.mean() * 100), share_of_deficit_pct=float(dfc(x[hum]) / dfc(x) * 100), er_humid=er(x[hum]), er_dry=er(x[~hum & x[f"rh_{n}"].notna()])))
HU = pd.DataFrame(rows); HU.to_csv(A.OUT / (PRE + "humidity.csv"), index=False); print("\n=== (4) relative humidity (%): forecast at the site against the stations; sub-zero event hours by observed humidity"); print(HU.round(3).to_string(index=False))
