"""Cross-turbine residuals by forecast wind-direction sector.
Usage: python -I rev1_acc_a7_sector.py     Writes work/rev1/acc/a7_*.csv
Field configuration (work/paper/case_v3_hourly.pkl: 24-month PINN, slope-based scale, cross-turbine score x in robust standard
deviations, EWMA alarms on all operating hours of the ten test quarters). The wind direction is the day-ahead GFS forecast at hub height
(one value for the farm), in 12 sectors of 30 degrees; no measured direction and no nacelle position exist, and the coordinates of the
turbines are not in the data, so wake sectors cannot be named - the analysis shows only whether the score of a turbine depends
systematically on the forecast direction. Hours inside the seven sustained events and hours labeled abnormal are left out.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
C = A.W / "paper"; EV = pd.read_csv(C / "case_events.csv", parse_dates=["start", "end"]); EP = pd.read_csv(C / "case_v3_episodes.csv", parse_dates=["start", "end"])
H = pd.read_pickle(C / "case_v3_hourly.pkl").sort_values(["turbine", "t"]).drop_duplicates(["turbine", "t"]).reset_index(drop=True); H["t"] = pd.to_datetime(H["t"])
M = pd.read_pickle(A.W / "merged.pkl")[["datetime", "turbine_id", "wind_dir_sin", "wind_dir_cos"]].rename(columns={"datetime": "t", "turbine_id": "turbine"})
M["dir"] = np.degrees(np.arctan2(M.wind_dir_sin, M.wind_dir_cos)) % 360; M["sector"] = (((M.dir + 15) % 360) // 30).astype(int)       # sector k is centred at k * 30 degrees
H = H.merge(M[["t", "turbine", "dir", "sector"]], on=["t", "turbine"], how="left"); H["event"] = False
for _, e in EV.iterrows(): H.loc[(H.turbine == e.turbine) & H.t.between(e.start, e.end), "event"] = True
H["r_pct"] = (H.P - H.Phat) / A.R * 100
O = H[H.op & ~H.event & ~H.abn & H.x.notna()].copy(); O["rel_pct"] = O.r_pct - O.groupby("t").r_pct.transform("median")
print("hours used:", len(O), "| share of the operating hours by sector (%):", (O.groupby("sector").size() / len(O) * 100).round(1).to_dict())

# (a) mean cross-turbine score and relative residual per turbine and sector
g = O.groupby(["turbine", "sector"]); T = pd.DataFrame(dict(hours=g.size(), mean_x=g.x.mean(), mean_rel_pct=g.rel_pct.mean())).reset_index(); T.to_csv(A.OUT / "a7_turbine_sector.csv", index=False)
print("\n=== mean cross-turbine score (robust standard deviations) per turbine (rows) and sector centre in degrees (columns)")
px = T.pivot(index="turbine", columns="sector", values="mean_x"); px.columns = [c * 30 for c in px.columns]; print(px.round(2).to_string())
print("\n=== mean residual relative to the farm median (% of rated power)"); pr = T.pivot(index="turbine", columns="sector", values="mean_rel_pct"); pr.columns = [c * 30 for c in pr.columns]; print(pr.round(2).to_string())
print("\nhours per turbine and sector:"); ph = T.pivot(index="turbine", columns="sector", values="hours"); ph.columns = [c * 30 for c in ph.columns]; print(ph.to_string())

# (b) size and persistence of the sector effect
rows = []
for tb, d in O.groupby("turbine"):
    m = d.groupby("sector").x.agg(["mean", "size"]); m = m[m["size"] >= 100]; tot = d.x.var()
    eta = ((d.groupby("sector").x.transform("mean") - d.x.mean()) ** 2).mean() / tot
    a = d[d.fold <= 5].groupby("sector").x.agg(["mean", "size"]); b = d[d.fold > 5].groupby("sector").x.agg(["mean", "size"]); k = a.index.intersection(b.index); k = [s for s in k if a.at[s, "size"] >= 50 and b.at[s, "size"] >= 50]
    rows.append(dict(turbine=f"T{tb}", hours=len(d), mean_x=d.x.mean(), sd_x=d.x.std(), sector_min=m["mean"].min(), sector_max=m["mean"].max(), sector_range=m["mean"].max() - m["mean"].min(),
                     eta2_pct=eta * 100, corr_first_second_half=np.corrcoef(a.loc[k, "mean"], b.loc[k, "mean"])[0, 1] if len(k) >= 4 else np.nan, sectors_compared=len(k)))
SZ = pd.DataFrame(rows); SZ.to_csv(A.OUT / "a7_sector_effect_size.csv", index=False)
print("\n=== per turbine: range of the sector means of the score (sectors with at least 100 h), share of the variance of the hourly score explained by the sector, and correlation of the sector means between test quarters 1-5 and 6-10")
print(SZ.round(3).to_string(index=False))
tot = ((O.groupby(["turbine", "sector"]).x.transform("mean") - O.groupby("turbine").x.transform("mean")) ** 2).mean() / (O.x - O.groupby("turbine").x.transform("mean")).pow(2).mean()
print("all turbines: share of the within-turbine variance of the hourly score explained by turbine x sector means:", round(tot * 100, 2), "%")
# the same for the accumulated statistic (EWMA, in units of its asymptotic standard deviation): sector at the hour
OE = O[O.E.notna()]; g = OE.groupby(["turbine", "sector"]).E.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= 100]
print("EWMA statistic: largest and smallest turbine x sector mean:", round(g["mean"].max(), 2), round(g["mean"].min(), 2), "| alarm thresholds of the folds:", sorted(H.groupby("fold").h.first().round(2).tolist()))

# (c) alarms outside the sustained events by sector
ins = lambda r: ((EV.turbine == r.turbine) & (EV.start <= r.start) & (EV.end >= r.start)).any()
EP["in_event"] = [ins(r) for r in EP.itertuples()]; FA = EP[~EP.in_event].merge(M[["t", "turbine", "sector"]].rename(columns={"t": "start"}), on=["start", "turbine"], how="left")
print("\nalarm episodes:", len(EP), "| inside the seven sustained events:", int(EP.in_event.sum()), "| outside:", len(FA), f"(negative {int((FA.sign == 'negative').sum())}, positive {int((FA.sign == 'positive').sum())})")
AH = H[H.alarm & ~H.event]; opx = H[H.op & ~H.event]
S = pd.DataFrame(dict(op_hours_pct=opx.groupby("sector").size() / len(opx) * 100, alarm_hours_pct=AH.groupby("sector").size() / len(AH) * 100, episodes=FA.groupby("sector").size())).fillna(0)
S["episodes_pct"] = S.episodes / S.episodes.sum() * 100; S["expected_episodes"] = S.op_hours_pct / 100 * S.episodes.sum(); S["episodes_per_1000h"] = S.episodes / opx.groupby("sector").size() * 1000
S["alarm_share_ratio"] = S.alarm_hours_pct / S.op_hours_pct; S.index = [int(i) * 30 for i in S.index]; S.index.name = "sector_deg"; S.to_csv(A.OUT / "a7_alarms_by_sector.csv")
chi = ((S.episodes - S.expected_episodes) ** 2 / S.expected_episodes).sum(); from scipy.stats import chi2
print("=== alarms outside the sustained events by forecast sector (sector of the first alarm hour for episodes)"); print(S.round(2).to_string())
print(f"chi-square of the episode counts against the shares of operating hours: {chi:.1f} with {len(S) - 1} degrees of freedom, p = {chi2.sf(chi, len(S) - 1):.4f} (episodes of one turbine are not independent, so the p-value is too small rather than too large)")
ft = FA.groupby(["turbine", "sector"]).size().unstack(fill_value=0); ft.columns = [int(c) * 30 for c in ft.columns]; ft.to_csv(A.OUT / "a7_episodes_turbine_sector.csv"); print("\nepisodes outside the events per turbine and sector:"); print(ft.to_string())
# sign of the episodes against the sign of the sector mean of the turbine
mx = O.groupby(["turbine", "sector"]).x.mean(); FA["sector_mean_x"] = [mx.get((r.turbine, r.sector), np.nan) for r in FA.itertuples()]
agree = ((FA.sign == "negative") == (FA.sector_mean_x < 0)); big = FA.sector_mean_x.abs() >= 0.2
print("\nepisodes outside the events whose sign agrees with the sign of the sector mean of the turbine:", int(agree.sum()), "of", len(FA), f"({agree.mean() * 100:.0f} %); among the {int(big.sum())} episodes that start in a turbine-sector with |mean score| >= 0.2: {int((agree & big).sum())} ({(agree & big).sum() / max(big.sum(), 1) * 100:.0f} %)")
print("share of the operating hours in turbine-sector cells with |mean score| >= 0.2:", round(float((O.groupby(['turbine', 'sector']).x.transform('mean').abs() >= 0.2).mean() * 100), 1), "% | share of the episodes outside the events that start there:", round(big.mean() * 100, 1), "%")

# (d) sector against season and wind speed (the north-westerly sectors are the winter monsoon)
opx = opx.assign(cold=opx.t.dt.month.isin([11, 12, 1, 2, 3])); FA["cold"] = FA.start.dt.month.isin([11, 12, 1, 2, 3]); FA["nw"] = FA.sector.isin([9, 10, 11]); opx["nw"] = opx.sector.isin([9, 10, 11])
q = pd.DataFrame(dict(op_hours=opx.groupby(["cold", "nw"]).size(), episodes=FA.groupby(["cold", "nw"]).size(), mean_v=opx.groupby(["cold", "nw"]).v.mean(), share_v_above_10=opx.groupby(["cold", "nw"]).apply(lambda g: (g.v > 10).mean() * 100, include_groups=False)))
q["episodes_per_1000h"] = q.episodes / q.op_hours * 1000; q.index = [("Nov-Mar" if c else "Apr-Oct") + ", " + ("sectors 270-330" if n else "other sectors") for c, n in q.index]; q.to_csv(A.OUT / "a7_season_sector.csv")
print("\n=== alarm episodes outside the sustained events by season and sector group"); print(q.round(2).to_string())
vb = pd.cut(opx.v, [3.5, 6, 8, 10, 12, 25], include_lowest=True); fv = FA.merge(H[["t", "turbine", "v"]].rename(columns={"t": "start"}), on=["start", "turbine"], how="left")
w = pd.DataFrame(dict(op_hours=opx.groupby(vb, observed=True).size(), episodes=fv.groupby(pd.cut(fv.v, [3.5, 6, 8, 10, 12, 25], include_lowest=True), observed=True).size())); w["episodes_per_1000h"] = w.episodes / w.op_hours * 1000
w.to_csv(A.OUT / "a7_episodes_by_wind_speed.csv"); print("\n=== alarm episodes outside the sustained events by nacelle wind speed at the first alarm hour"); print(w.round(2).to_string())
