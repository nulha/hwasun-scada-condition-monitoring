"""Station comparison of A8 (rev1_acc_a8_obs.py) without the constant offset.
Usage: python -I rev1_acc_a9_obs.py <dir_with_station_csv> <dir_with_ogimet_synop> <scratch_dir>
Item A8 (2) shifted the station temperature by one constant per station (mean of forecast minus station) and by -0.52 K to hub height
before the operating hours were classified. Here the same classification is made with
  raw     the station temperature as reported (station height, no shift)
  lapse   the station temperature reduced with 6.5 K/km to the height of the forecast grid point (height difference from the station
          pressure and the forecast surface pressure) and by -0.52 K to hub height; no forecast temperature enters
  offset  the temperature of A8 (constant per station and -0.52 K)
and the mean difference of the density is split into the parts implied by pressure and by temperature.
The script of A8 is executed unchanged (its files are written into <scratch_dir>, the stored a8x_*.csv are not touched) and its objects
are used. Writes work/rev1/acc/a9_*.csv.
"""
import os, sys, io, runpy, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
RAW, OGI, TMP = sys.argv[1:4]; REAL = A.OUT; A.OUT = type(REAL)(TMP); A.OUT.mkdir(parents=True, exist_ok=True); argv = sys.argv
sys.argv = [argv[0], RAW, OGI]
with contextlib.redirect_stdout(io.StringIO()): N = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev1_acc_a8_obs.py"))
sys.argv = argv; A.OUT = REAL
OBS, F, H, O, EV, OFF, er, dfc, cls, Rd, g0 = (N[k] for k in ("OBS", "F", "H", "O", "EV", "OFF", "er", "dfc", "cls", "Rd", "g0"))
for name in ("events_total", "turbine_cold_warm", "density"):                       # the rerun reproduces the stored files of A8
    a, b = pd.read_csv(os.path.join(TMP, f"a8x_{name}.csv")), pd.read_csv(REAL / f"a8x_{name}.csv"); num = a.select_dtypes("number").columns
    print(f"a8x_{name}.csv reproduced: largest difference {np.nanmax(np.abs(a[num].to_numpy() - b[num].to_numpy())):.3g}")

# heights and constants
rows = []; DZ = {}
for n, d in OBS.items():
    o = d.reindex(F.index); dz = Rd * (o["T"] + 273.15 + F.T2 + 273.15) / 2 / g0 * np.log(o.ps / F.ps); DZ[n] = float(dz.mean())
    rows.append(dict(station=n, station_elevation_m=float(d.elev.iloc[0]), grid_point_above_station_m=DZ[n], sd_m=float(dz.std()), grid_point_height_m=DZ[n] + float(d.elev.iloc[0]),
                     offset_A8_K=OFF[n], lapse_shift_K=-0.0065 * DZ[n], offset_minus_lapse_K=OFF[n] + 0.0065 * DZ[n]))
HT = pd.DataFrame(rows); HT.to_csv(REAL / "a9_heights.csv", index=False)
print("\n=== height of the forecast grid point from the two pressures, and the constants (forecast minus station, K)"); print(HT.round(2).to_string(index=False))

# classification with three versions of the station temperature
VAR = {"raw": lambda n, d: d["T"], "lapse": lambda n, d: d["T"] - 0.0065 * DZ[n] - 0.0065 * 80, "offset": lambda n, d: d["T"] + OFF[n] - 0.0065 * 80}
for v, f in VAR.items():
    for n, d in OBS.items(): H[f"T_{v}_{n}"] = H.t.map(f(n, d)); O[f"T_{v}_{n}"] = O.t.map(f(n, d))
assert all(np.allclose(O[f"T_offset_{n}"].to_numpy(), O[f"Th_{n}"].to_numpy(), equal_nan=True) for n in OBS)
U = H.drop_duplicates("t").set_index("t"); rows = []; COLS = [("forecast", "forecast", "Th_fc")] + [(v, n, f"T_{v}_{n}") for v in VAR for n in OBS]
for v, n, col in COLS[1:]:
    m = U.Th_fc.notna() & U[col].notna(); fc, ob = U.Th_fc[m] < 0, U[col][m] < 0
    rows.append(dict(version=v, station=n, hours=int(m.sum()), forecast_below0=int(fc.sum()), observed_below0=int(ob.sum()), both=int((fc & ob).sum()), agreement_pct=float((fc == ob).mean() * 100),
                     forecast_below0_confirmed_pct=float((fc & ob).sum() / fc.sum() * 100), mean_forecast_minus_observed_K=float((U.Th_fc[m] - U[col][m]).mean())))
AG = pd.DataFrame(rows); AG.to_csv(REAL / "a9_freezing_agreement.csv", index=False)
print("\n=== hours below 0 deg C, test period: forecast (hub height) against the three versions of the station temperature"); print(AG.round(2).to_string(index=False))

E_ = O[O.event >= 0]; rows = []
for v, n, col in COLS:
    y = E_.dropna(subset=[col]); k = cls(y[col]); tot = dfc(y)
    r = dict(version=v, station=n, hours=len(y), deficit_mwh=tot)
    for c in ("below 0 C", "0 to 3 C", "above 3 C"): r[f"mwh_{c}"] = dfc(y[k == c]); r[f"er_{c}"] = er(y[k == c]); r[f"h_{c}"] = int((k == c).sum())
    r["share_below0_pct"] = r["mwh_below 0 C"] / tot * 100; r["share_below3_pct"] = (r["mwh_below 0 C"] + r["mwh_0 to 3 C"]) / tot * 100; rows.append(r)
ET = pd.DataFrame(rows); ET.to_csv(REAL / "a9_events_total.csv", index=False)
print("\n=== seven events: deficit (MWh), hours and energy ratio by temperature class"); print(ET.round(2).to_string(index=False))

rows = []
for v, n, col in COLS:
    for tb, x in O.groupby("turbine"):
        y = x.dropna(subset=[col]); rows.append(dict(version=v, station=n, turbine=f"T{tb}", h_below0=int((y[col] < 0).sum()), er_below0=er(y[y[col] < 0]), h_0to3=int(((y[col] >= 0) & (y[col] < 3)).sum()),
                                                      er_0to3=er(y[(y[col] >= 0) & (y[col] < 3)]), er_above3=er(y[y[col] >= 3])))
TB = pd.DataFrame(rows); TB.to_csv(REAL / "a9_turbine_cold_warm.csv", index=False)
others = lambda g, c: f"{g[~g.turbine.isin(['T2', 'T7'])][c].min():.2f}-{g[~g.turbine.isin(['T2', 'T7'])][c].max():.2f}"
S = pd.DataFrame([dict(version=v, station=n, T7=float(g[g.turbine == "T7"].er_below0.iloc[0]), T2=float(g[g.turbine == "T2"].er_below0.iloc[0]), other_six=others(g, "er_below0"),
                       h_T7=int(g[g.turbine == "T7"].h_below0.iloc[0]), above3_all_eight=f"{g.er_above3.min():.2f}-{g.er_above3.max():.2f}") for (v, n), g in TB.groupby(["version", "station"], sort=False)])
S.to_csv(REAL / "a9_turbine_summary.csv", index=False); print("\n=== whole test period: energy ratio below 0 deg C (T7, T2, range of the other six) and above 3 deg C (range of all eight)"); print(S.round(2).to_string(index=False))

# density: mean difference and its parts
rows = []; rho_dry_fc = F.ps * 100 / (Rd * (F.T2 + 273.15))
print("\ndensity used in the paper against dry-air density from the forecast pressure and 2 m temperature: mean difference of the logarithms "
      f"{(np.log(F.rho) - np.log(rho_dry_fc)).mean() * 100:.3f} %, sd {(np.log(F.rho) - np.log(rho_dry_fc)).std() * 100:.3f} %")
for n, d in OBS.items():
    o = d.reindex(F.index); m = o.rho_dry.notna() & F.rho.notna()
    tot = (np.log(F.rho) - np.log(o.rho_dry))[m] * 100; pp = (np.log(F.ps) - np.log(o.ps))[m] * 100; tp = -(np.log(F.T2 + 273.15) - np.log(o["T"] + 273.15))[m] * 100
    rows.append(dict(station=n, hours=int(m.sum()), mean_logdiff_pct=tot.mean(), from_pressure_pct=pp.mean(), from_temperature_pct=tp.mean(), remainder_pct=(tot - pp - tp).mean(),
                     sd_logdiff_pct=tot.std(), sd_pressure_part_pct=pp.std(), sd_temperature_part_pct=tp.std(),
                     expected_from_height_pct=(-g0 * DZ[n] / (Rd * (o["T"][m].mean() + 273.15)) + 0.0065 * DZ[n] / (o["T"][m].mean() + 273.15)) * 100))
DN = pd.DataFrame(rows); DN.to_csv(REAL / "a9_density_mean.csv", index=False)
print("\n=== density used in the paper minus dry-air density at the station: mean difference of the logarithms (%) and its parts"); print(DN.round(3).to_string(index=False))
