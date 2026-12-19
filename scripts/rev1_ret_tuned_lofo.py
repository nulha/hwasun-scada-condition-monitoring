"""Tuned benchmark models against the constrained network (post hoc analysis),
recomputed independently of rev1_ret_tab_tuned.py from the stored predictions, by fold and with fold 2 left out (one-month history).
Usage: python -I rev1_ret_tuned_lofo.py"""
import pickle, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "work/rev1/ret/tune/tables"; R = 2000.0
P = pickle.load(open(ROOT / "work/v3/v3_preds.pkl", "rb")); P.update(pickle.load(open(ROOT / "work/sota/sota_preds.pkl", "rb"))); T = {}
for m, path in (("GBM", "work/rev1/ret/tune/GBM_preds.pkl"), ("NN", "work/rev1/ret/tune/NN_preds.pkl"), ("DE", "work/rev1/ret/tune/DE_preds.pkl"), ("LSTM", "work/rev1/ret/tune_remote/LSTM_preds.pkl"), ("GP", "work/rev1/ret/tune_remote/GP_preds.pkl")):
    for k, v in pickle.load(open(ROOT / path, "rb")).items(): T[(k[0], k[1], k[2], k[3] + "-t")] = v
txt = (ROOT / "results/reanalysis_A/drop_r1.txt").read_text().strip()
DROP = {(int(a.split(":")[0]), int(a.split(":")[1]), s) for a in txt.split(",") for s in a.split(":")[2].split("+")}
L = pd.read_csv(ROOT / "work/v3/v3_log.csv"); sel = L[(L.kind == "sel") & ~L.skipped.astype(bool)]
sel = sel[[(f, t, s) not in DROP for f, t, s in zip(sel.fold, sel.turbine_id, sel.scenario)]]; PICK = {}
for (sc, f), g in sel.groupby(["scenario", "fold"]):
    n = g.groupby("turbine_id").config.nunique(); g = g[g.turbine_id.isin(n[n == g.config.nunique()].index)]
    PICK[(sc, f)] = g.groupby("config").apply(lambda x: x.hold_abs.sum() / x.hold_n.sum(), include_groups=False).idxmin()
S = pd.read_pickle(ROOT / "work/slim.pkl"); S = S[S.split == "test"].copy(); S["ev"] = S.is_normal & S.wind_speed_mps.between(3.5, 25)
IDX = {(f, t): g.set_index("datetime") for (f, t), g in S.groupby(["fold", "turbine_id"])}
SUB = ["M1", "GP", "GBM", "NN", "DE", "LSTM", "PINN"]; TUN = ["GBM-t", "NN-t", "DE-t", "LSTM-t", "GP-t"]

def series(f, t, sc, m):
    v = T.get((f, t, sc, m)) if m.endswith("-t") else P.get((f, t, sc, PICK[(sc, f)] if m == "PINN" else m))
    return None if v is None else pd.Series(v[1], index=pd.DatetimeIndex(v[0]))

def hours(sc):
    out = []
    for f in range(1, 11):
        for t in range(1, 9):
            if (f, t, sc) in DROP: continue
            g = IDX[(f, t)]; ss = {m: series(f, t, sc, m) for m in SUB + TUN}
            if any(ss[m] is None for m in SUB): continue
            ok = g.ev.copy()
            for m in SUB: ok &= ss[m].reindex(g.index).notna()
            if ok.sum() == 0: continue
            d = pd.DataFrame({k: (100 * (g.power_kw[ok] - s.reindex(g.index)[ok]).abs() / R if s is not None else np.nan) for k, s in ss.items()}); d["fold"] = f; d["turbine"] = t; out.append(d)
    return pd.concat(out)

rng = np.random.default_rng(11)
def block(u, a, folds, n=10000):
    by = {f: (u.loc[f, a] - u.loc[f, "PINN"]).to_numpy() for f in folds}; b = [np.concatenate([by[f] for f in rng.choice(folds, len(folds))]).mean() for _ in range(n)]
    return np.concatenate([by[f] for f in folds]).mean(), np.quantile(b, .025), np.quantile(b, .975)

ref = pd.read_csv(OUT / "tuned_acc.csv").set_index("scenario").rename(columns={"PINN-sel": "PINN"}); chk = []; keep = {}
for sc in ("w2", "m1", "m3", "m6", "m12", "full"):
    D = hours(sc); keep[sc] = D; mine = D[SUB + TUN].mean()
    chk.append(dict(scenario=sc, units=D[["fold", "turbine"]].drop_duplicates().shape[0], **mine.to_dict(), lowest=mine.idxmin(), max_abs_diff_to_report=max(abs(mine[m] - ref.at[sc, m]) for m in SUB + TUN)))
C = pd.DataFrame(chk); C.round(5).to_csv(OUT / "tuned_lofo_check.csv", index=False); pd.set_option("display.width", 250)
print("=== pooled test NMAE (%) recomputed; last column = largest difference from tuned_acc.csv"); print(C.round(3).to_string(index=False))
D = keep["m1"]; folds = list(range(1, 11)); BF = D.groupby("fold")[["NN", "NN-t", "DE-t", "GBM-t", "GP-t", "LSTM-t", "PINN"]].mean(); BF.round(4).to_csv(OUT / "tuned_lofo_m1_byfold.csv")
print("\n=== one month, pooled NMAE (%) by fold"); print(BF.round(2).to_string())
u = D.groupby(["fold", "turbine"])[SUB + TUN].mean(); rows = []
for m in TUN:
    a = block(u, m, folds); b = block(u, m, [f for f in folds if f != 2]); fm = (u[m] - u["PINN"]).groupby(level=0).mean()
    rows.append(dict(model=m, delta=a[0], lo=a[1], hi=a[2], delta_wo2=b[0], lo_wo2=b[1], hi_wo2=b[2], folds_pos=int((fm > 0).sum()), fold_median=fm.median(), pooled=D[m].mean(), pooled_wo2=D[D.fold != 2][m].mean()))
rows.append(dict(model="PINN", pooled=D["PINN"].mean(), pooled_wo2=D[D.fold != 2]["PINN"].mean()))
X = pd.DataFrame(rows); X.round(4).to_csv(OUT / "tuned_lofo_m1_diff.csv", index=False)
print("\n=== one month: tuned model - PINN, mean of unit differences (percentage points), fold-block 95 % interval, all folds and without fold 2"); print(X.round(2).to_string(index=False))
print("lowest pooled model with one fold left out:", {f: D[D.fold != f][SUB + TUN].mean().idxmin() for f in folds})
