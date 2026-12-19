"""One-month history: results by fold and with one fold left out (post hoc analysis).
Written independently of rev1_acc_lib (own evaluation mask, own choice of the constraint weight) so that it also serves as a cross-check of the
accuracy table. Usage: python -I rev1_acc_a1_lofo.py"""
import pickle, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "work/rev1/acc"; R = 2000.0
P = pickle.load(open(ROOT / "work/v3/v3_preds.pkl", "rb")); P.update(pickle.load(open(ROOT / "work/sota/sota_preds.pkl", "rb")))
txt = (ROOT / "results/reanalysis_A/drop_r1.txt").read_text().strip()
DROP = {(int(a.split(":")[0]), int(a.split(":")[1]), s) for a in txt.split(",") for s in a.split(":")[2].split("+")}
L = pd.read_csv(ROOT / "work/v3/v3_log.csv"); sel = L[(L.kind == "sel") & ~L.skipped.astype(bool)]
sel = sel[[(f, t, s) not in DROP for f, t, s in zip(sel.fold, sel.turbine_id, sel.scenario)]]; PICK = {}
for (sc, f), g in sel.groupby(["scenario", "fold"]):                       # constraint weight: smallest pooled hold-out error inside the history
    n = g.groupby("turbine_id").config.nunique(); g = g[g.turbine_id.isin(n[n == g.config.nunique()].index)]
    PICK[(sc, f)] = g.groupby("config").apply(lambda x: x.hold_abs.sum() / x.hold_n.sum(), include_groups=False).idxmin()
S = pd.read_pickle(ROOT / "work/slim.pkl"); S = S[S.split.isin(["validation", "test"])].copy(); S["ev"] = S.is_normal & S.wind_speed_mps.between(3.5, 25)
IDX = {(f, t): g.set_index("datetime") for (f, t), g in S.groupby(["fold", "turbine_id"])}
M = ["NN", "PINN", "GBM", "GP", "M1", "DE", "LSTM"]; LAB = {"M1": "IEC"}

def series(f, t, sc, m):
    v = P.get((f, t, sc, PICK[(sc, f)] if m == "PINN" else m)); return None if v is None else pd.Series(v[1], index=pd.DatetimeIndex(v[0]))

def hours(sc, split, first_days=None):
    out = []
    for f in range(1, 11):
        for t in range(1, 9):
            if (f, t, sc) in DROP: continue
            g = IDX[(f, t)]; ss = {m: series(f, t, sc, m) for m in M}
            if any(s is None for s in ss.values()): continue
            ok = g.ev & (g.split == split)
            if first_days: ok &= g.index < g.index[g.split == split].min() + pd.Timedelta(days=first_days)
            for s in ss.values(): ok &= s.reindex(g.index).notna()
            if ok.sum() == 0: continue
            d = pd.DataFrame({k: 100 * (g.power_kw[ok] - s.reindex(g.index)[ok]).abs() / R for k, s in ss.items()}); d["fold"] = f; d["turbine"] = t; out.append(d)
    return pd.concat(out)

rng = np.random.default_rng(7)
def block(u, col, folds, n=10000):
    by = {f: (u.loc[f, col] - u.loc[f, "PINN"]).to_numpy() for f in folds}
    b = [np.concatenate([by[f] for f in rng.choice(folds, len(folds))]).mean() for _ in range(n)]
    return np.concatenate([by[f] for f in folds]).mean(), np.quantile(b, .025), np.quantile(b, .975)

byfold, pooled, diff = [], [], []
for tag, D in (("first 31 days", hours("m1", "validation", 31)), ("months 1-3", hours("m1", "validation")), ("months 4-6", hours("m1", "test"))):
    u = D.groupby(["fold", "turbine"])[M].mean(); folds = sorted(u.index.get_level_values(0).unique())
    x = D.groupby("fold")[M].mean(); x["hours"] = D.groupby("fold").size(); x["units"] = u.groupby(level=0).size(); byfold.append(x.assign(period=tag).reset_index())
    pooled.append(dict(period=tag, left_out="none", units=len(u), hours=len(D), **D[M].mean().to_dict(), lowest=D[M].mean().idxmin()))
    for f in folds:
        d = D[D.fold != f]; pooled.append(dict(period=tag, left_out=f, units=len(u) - int((u.index.get_level_values(0) == f).sum()), hours=len(d), **d[M].mean().to_dict(), lowest=d[M].mean().idxmin()))
    for col in ("NN", "GBM", "M1", "GP", "DE", "LSTM"):
        fm = (u[col] - u["PINN"]).groupby(level=0).mean(); a = block(u, col, folds); b = block(u, col, [f for f in folds if f != 2])
        loo = [(u[col] - u["PINN"])[u.index.get_level_values(0) != f].mean() for f in folds]
        diff.append(dict(period=tag, model=LAB.get(col, col), delta=a[0], lo=a[1], hi=a[2], delta_wo2=b[0], lo_wo2=b[1], hi_wo2=b[2], fold_median=fm.median(), folds_pos=int((fm > 0).sum()), loo_min=min(loo), loo_max=max(loo)))
BF = pd.concat(byfold).rename(columns=LAB); PO = pd.DataFrame(pooled).rename(columns=LAB); DI = pd.DataFrame(diff)
BF.round(4).to_csv(OUT / "a1_lofo_byfold.csv", index=False); PO.round(4).to_csv(OUT / "a1_lofo_pooled.csv", index=False); DI.round(4).to_csv(OUT / "a1_lofo_diff.csv", index=False)
# unrounded copies
BF.to_csv(OUT / "a1_lofo_byfold_exact.csv", index=False); PO.to_csv(OUT / "a1_lofo_pooled_exact.csv", index=False); DI.to_csv(OUT / "a1_lofo_diff_exact.csv", index=False)
pd.set_option("display.width", 250)
print("=== pooled NMAE (%) by fold, one-month history, months 4-6 (Table 1)"); print(BF[BF.period == "months 4-6"].drop(columns="period").round(2).to_string(index=False))
print("\n=== pooled NMAE (%) with one fold left out"); print(PO.round(2).to_string(index=False))
print("\n=== model - PINN, mean of unit differences (percentage points), fold-block 95 % interval; all folds and without fold 2"); print(DI.round(2).to_string(index=False))
