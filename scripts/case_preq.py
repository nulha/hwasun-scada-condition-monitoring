"""Field case study with the prequential threshold of the benchmark. Usage: python -I case_preq.py <case_dir> <sota_dir> <tables_dir>
Reads case_v3_hourly.pkl (written by case_v3.py) and preq_sota.csv (written by eval_sota_det.py). For the folds with four preceding test
quarters (5 to 10), the alarms of the proposed combination on all operating hours are recomputed with the prequential threshold of the
24-month scenario and compared with those of the validation-quarter threshold. Episodes, events and sustained events follow the conventions
of case_v3.py and case_events.py (MERGE_GAP hours, GAP_D days, MIN_H negative alarm hours). Writes case_preq.csv and case_preq_events.csv
into <case_dir> and the rows of the comparison table into <tables_dir>/case_preq.tex.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C, SO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); pd.set_option("display.width", 250)
MERGE_GAP, GAP_D, MIN_H, FOLDS = 24, 14, 100, range(5, 11); day = pd.Timedelta(days=1)
H = pd.read_pickle(C / "case_v3_hourly.pkl").sort_values(["turbine", "fold", "t"]).reset_index(drop=True)
Q = pd.read_csv(SO / "preq_sota.csv"); Q = Q[(Q.scenario == "full") & (Q.method == "PINN")].pivot(index="fold", columns="threshold", values="h")
assert np.allclose(H.groupby("fold").h.first(), Q.cal), "validation-quarter thresholds of benchmark and case study differ"
assert (Q.loc[list(FOLDS)].index == list(FOLDS)).all()
H = H[H.fold.isin(FOLDS)].copy(); H["h_cal"] = H.h; H["h_preq"] = H.fold.map(Q.preq)

def episodes(al):
    """alarm episodes per fold and turbine, as in case_v3.py"""
    eps = []
    for (tb, f), d in H.assign(al=al).groupby(["turbine", "fold"]):
        idx = np.flatnonzero(d.al.to_numpy()); t = d.t.to_numpy(); e = d.E.to_numpy()
        if not len(idx): continue
        sp = np.flatnonzero(np.diff(idx) > MERGE_GAP)
        for a, b in zip(np.r_[0, sp + 1], np.r_[sp, len(idx) - 1]):
            st, en = idx[a], idx[b]
            eps.append(dict(turbine=tb, fold=f, start=pd.Timestamp(t[st]), end=pd.Timestamp(t[en]), hours=int(en - st + 1), sign="negative" if e[st:en + 1].mean() < 0 else "positive"))
    return pd.DataFrame(eps)

def events(EP, neg):
    """events of negative alarm episodes, as in case_events.py"""
    rows = []
    for tb, e in EP[EP.sign == "negative"].sort_values("start").groupby("turbine"):
        cid = ((e.start - e.end.shift()) > GAP_D * day).cumsum()
        for _, c in e.groupby(cid):
            a, b = c.start.min(), c.end.max(); k = (H.turbine == tb) & (H.t >= a) & (H.t <= b); o = H[k & H.op]
            rows.append(dict(turbine=tb, start=a, end=b, episodes=len(c), neg_alarm_h=int(neg[k].sum()), op_h=len(o), er=o.P.sum() / o.Phat.sum(), deficit_mwh=(o.Phat - o.P).sum() / 1000))
    return pd.DataFrame(rows)

res, evs = [], {}
for lab in ("cal", "preq"):
    al = (H.E.abs() > H["h_" + lab]) & H.op; neg = al & (H.E < 0); EP = episodes(al); EV = events(EP, neg); S = EV[EV.neg_alarm_h >= MIN_H].sort_values("start"); evs[lab] = EV
    res.append(dict(threshold=lab, h_mean=H.groupby("fold")["h_" + lab].first().mean(), op_hours=int(H.op.sum()), episodes=len(EP), per_1000h=len(EP) / H.op.sum() * 1000,
                    per_turbine_month=len(EP) / (8 * 18), ge48h=int((EP.hours >= 48).sum()), alarm_h=int(al.sum()), neg_alarm_h=int(neg.sum()), neg_episodes=int((EP.sign == "negative").sum()),
                    events=len(EV), sustained=len(S), sustained_neg_h=int(S.neg_alarm_h.sum()), sustained_deficit=S.deficit_mwh.sum()))
    print(f"=== {lab}: episodes per fold", EP.groupby("fold").size().to_dict()); print(S.to_string(index=False))
R = pd.DataFrame(res).set_index("threshold"); R.to_csv(C / "case_preq.csv"); print(R.round(3).T.to_string())

# the sustained events of the validation-quarter threshold under the prequential threshold
al = (H.E.abs() > H.h_preq) & H.op; neg = al & (H.E < 0); S = evs["cal"]; S = S[S.neg_alarm_h >= MIN_H].sort_values("start"); out = []
for r in S.itertuples():
    k = (H.turbine == r.turbine) & (H.t >= r.start) & (H.t <= r.end); p = evs["preq"]; p = p[(p.turbine == r.turbine) & (p.end >= r.start) & (p.start <= r.end)]
    out.append(dict(turbine=r.turbine, start=r.start, end=r.end, neg_h_cal=r.neg_alarm_h, neg_h_preq=int(neg[k].sum()), first_neg_preq=H.t[k & neg].min(), delay_d=(H.t[k & neg].min() - r.start) / day,
                    preq_events=len(p), preq_max_event_h=int(p.neg_alarm_h.max()) if len(p) else 0, deficit_cal=r.deficit_mwh, deficit_preq=p[p.neg_alarm_h >= MIN_H].deficit_mwh.sum()))
E = pd.DataFrame(out); E.to_csv(C / "case_preq_events.csv", index=False); print(E.to_string(index=False))
print("thresholds", Q.loc[list(FOLDS)].round(2).to_dict())

# table rows
def period(a, b):
    if (a.year, a.month) == (b.year, b.month): return f"{a.day} to {b.day} {b:%B %Y}"
    return f"{a.day} {a:%B} to {b.day} {b:%B %Y}" if a.year == b.year else f"{a.day} {a:%B %Y} to {b.day} {b:%B %Y}"
rng = lambda lab: "--".join(f"{x:.1f}" for x in (Q.loc[list(FOLDS), lab].min(), Q.loc[list(FOLDS), lab].max()))
c, p = R.loc["cal"], R.loc["preq"]
print("threshold ranges", rng("cal"), rng("preq"))
lab = "Negative alarm hours, "; ind = "\\phantom{" + lab + "}"                # the label is printed once, the other events are aligned below it
tex = [f"Alarm episodes (per 1000 operating hours) & {c.episodes:.0f} ({c.per_1000h:.1f}) & {p.episodes:.0f} ({p.per_1000h:.1f}) \\\\",
       f"Sustained events & {c.sustained:.0f} & {p.sustained:.0f} \\\\", "\\midrule"]
tex += [f"{ind if k else lab}T{r.turbine}, {period(r.start, r.end)} & {r.neg_h_cal} & {r.neg_h_preq} \\\\" for k, r in enumerate(E.itertuples())]
OUT.mkdir(parents=True, exist_ok=True); (OUT / "case_preq.tex").write_text("\n".join(tex) + "\n"); print("\n".join(tex))
