"""Sustained events and long stoppages of the field case study. Usage: python -I case_events.py <case_dir> <tables_dir>
Reads case_v3_episodes.csv and case_v3_hourly.pkl (written by case_v3.py). Negative alarm episodes of a turbine that are separated by at
most GAP_D days form an event; an event with at least MIN_H negative alarm hours is called sustained. Long stoppages are runs of at least
STOP_D days without positive power. Writes case_events.csv and case_stoppages.csv into <case_dir> and the rows of the events table
into <tables_dir>/events.tex.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C, OUT = Path(sys.argv[1]), Path(sys.argv[2]); pd.set_option("display.width", 250)
GAP_D, MIN_H, STOP_D, LOOK_D, REF_D, MIN_OP = 14, 100, 14, 30, 60, 200
EP = pd.read_csv(C / "case_v3_episodes.csv", parse_dates=["start", "end"])
H = pd.read_pickle(C / "case_v3_hourly.pkl").sort_values(["turbine", "t"]).drop_duplicates(["turbine", "t"]).reset_index(drop=True)
H["neg"] = H.alarm & (H.E < 0); H["pos"] = H.alarm & (H.E > 0); T0, T1 = H.t.min(), H.t.max(); day = pd.Timedelta(days=1)

def ratio(tb, a, b):
    """energy ratio and number of operating hours of turbine tb in [a, b]"""
    o = H[(H.turbine == tb) & (H.t >= a) & (H.t <= b) & H.op]
    return (o.P.sum() / o.Phat.sum() if len(o) >= MIN_OP else np.nan), len(o)

# long stoppages
stops = []
for tb, d in H.groupby("turbine"):
    c = (~(d.P > 0)).to_numpy(); t = d.t.to_numpy(); e = np.flatnonzero(np.diff(np.r_[0, c.astype(int), 0]))
    stops += [dict(turbine=tb, start=pd.Timestamp(t[a]), end=pd.Timestamp(t[b - 1]), days=(b - a) / 24) for a, b in zip(e[::2], e[1::2]) if b - a >= STOP_D * 24]
ST = pd.DataFrame(stops)

# events
rows = []
for tb, e in EP[EP.sign == "negative"].sort_values("start").groupby("turbine"):
    cid = ((e.start - e.end.shift()) > GAP_D * day).cumsum()
    for _, c in e.groupby(cid):
        a, b = c.start.min(), c.end.max(); d = H[(H.turbine == tb) & (H.t >= a) & (H.t <= b)]; o = d[d.op]
        nxt = ST[(ST.turbine == tb) & (ST.start >= b) & (ST.start <= b + LOOK_D * day)]
        rows.append(dict(turbine=tb, start=a, end=b, episodes=len(c), episode_h=int(c.hours.sum()), longest_h=int(c.hours.max()), neg_alarm_h=int(d.neg.sum()),
                         op_h=len(o), er=o.P.sum() / o.Phat.sum(), deficit_mwh=(o.Phat - o.P).sum() / 1000, type3_share=o.abn.mean(),
                         er_before=ratio(tb, a - REF_D * day, a - pd.Timedelta(hours=1))[0], er_after=ratio(tb, b + pd.Timedelta(hours=1), b + REF_D * day)[0],
                         stop_start=nxt.start.min() if len(nxt) else pd.NaT, stop_days=nxt.days.iloc[0] if len(nxt) else np.nan, at_end=b > T1 - GAP_D * day))
EV = pd.DataFrame(rows); S = EV[EV.neg_alarm_h >= MIN_H].sort_values("start").reset_index(drop=True)
S.to_csv(C / "case_events.csv", index=False)
print(f"{len(EV)} events, {len(S)} sustained (>= {MIN_H} negative alarm hours); largest of the others: {EV[EV.neg_alarm_h < MIN_H].neg_alarm_h.max()} h")
print(S.round(3).to_string(index=False))
print("sum of deficits (MWh)", round(S.deficit_mwh.sum(), 1), "| share of all negative alarm hours inside sustained events", round(S.neg_alarm_h.sum() / H.neg.sum(), 3),
      "| Type-3 share of their operating hours", round((S.type3_share * S.op_h).sum() / S.op_h.sum(), 3))

# what preceded the stoppages
out = []
for s in ST.itertuples():
    a = s.start - LOOK_D * day; d = H[(H.turbine == s.turbine) & (H.t >= a) & (H.t < s.start)]
    e = EP[(EP.turbine == s.turbine) & (EP.end >= a) & (EP.start < s.start)]
    ev = S[(S.turbine == s.turbine) & (S.end >= a) & (S.end <= s.start)]
    out.append(dict(turbine=s.turbine, start=s.start, end=s.end, days=round(s.days, 1), op_h_30d=int(d.op.sum()), neg_episodes=int((e.sign == "negative").sum()),
                    neg_alarm_h=int(d.neg.sum()), pos_episodes=int((e.sign == "positive").sum()), pos_alarm_h=int(d.pos.sum()), sustained_event=len(ev) > 0,
                    lead_days=round((s.start - ev.start.min()) / day, 1) if len(ev) else np.nan))
SP = pd.DataFrame(out); SP.to_csv(C / "case_stoppages.csv", index=False); print(SP.to_string(index=False))

# background: 30-day windows with enough operation
bg = []
for tb, d in H.groupby("turbine"):
    d = d.set_index("t"); n, o = d.neg.astype(int).rolling(f"{LOOK_D}D").sum(), d.op.astype(int).rolling(f"{LOOK_D}D").sum()
    k = (d.index >= T0 + LOOK_D * day) & (d.index.hour == 0) & (o >= MIN_OP).to_numpy(); bg.append(n[k])
bg = pd.concat(bg); print(f"30-day windows with >= {MIN_OP} operating hours: {len(bg)}; share with >= 1 / 24 / {MIN_H} negative alarm hours:",
                          round((bg >= 1).mean(), 3), round((bg >= 24).mean(), 3), round((bg >= MIN_H).mean(), 3))

# table rows
def period(a, b):
    if (a.year, a.month) == (b.year, b.month): return f"{a.day} to {b.day} {b:%B %Y}"
    return f"{a.day} {a:%B} to {b.day} {b:%B %Y}" if a.year == b.year else f"{a.day} {a:%B %Y} to {b.day} {b:%B %Y}"
def follow(r):
    if pd.notna(r.stop_start): return f"Stoppage of {r.stop_days:.0f} days"
    return "End of the record" if r.at_end else "No stoppage"
f2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
tex = [f"T{r.turbine} & {period(r.start, r.end)} & {r.episodes} & {r.neg_alarm_h} & {r.op_h} & {f2(r.er_before)} & {f2(r.er)} & {f2(r.er_after)} & {r.deficit_mwh:.0f} & {follow(r)} \\\\"
       for r in S.itertuples()]
OUT.mkdir(parents=True, exist_ok=True); (OUT / "events.tex").write_text("\n".join(tex) + "\n"); print("\n".join(tex))
