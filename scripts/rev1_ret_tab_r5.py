"""Table of the one-month accuracy under changed constraint settings. Selection of beta per fold on the
envelope holdout and pooling as in eval_v3_acc.py / eval_sota_acc.py (rule R1, units of the accuracy table).
Usage: python -I rev1_ret_tab_r5.py <work_dir> <r5_dir>      (environment: DROP)     -> <r5_dir>/r5_table.csv, r5_choice.csv"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
W, O = Path(sys.argv[1]), Path(sys.argv[2]); pd.set_option("display.width", 250); rng = np.random.default_rng(0); S_ = os.environ.get("SCEN", "m1")
DROP = {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in os.environ.get("DROP", "").split(",") if x for sc in x.split(":")[2].split("+")}
GRID = ["NN", "PINNspec(b=0.03)", "PINNspec(b=0.1)", "PINNspec(b=0.3)", "PINNspec(b=1)"]; SHOW = ["M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM"]
S = pd.read_pickle(W / "slim.pkl"); T = S[(S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]; cnt = T.groupby(["fold", "turbine_id"]).size()
LV = pd.read_csv(W / "v3/v3_log.csv"); LV = LV[LV.scenario == S_]; L0 = LV[LV.config.isin(GRID)].assign(setting="default"); SO = pd.read_csv(W / "sota/sota_log.csv"); R5 = pd.read_csv(O / "r5_log.csv")
def clean(x, ne=True):                                # as eval_v3_acc.py: units without evaluation hours are dropped from the accuracy rows, not from the selection runs
    x = x[~x.skipped.astype(bool)]; x = x[[(f, t, S_) not in DROP for f, t in zip(x.fold, x.turbine_id)]].copy(); x["n_eval"] = [cnt.get((f, t), 0) for f, t in zip(x.fold, x.turbine_id)]
    return x[x.n_eval > 0] if ne else x
base = clean(pd.concat([LV[LV.config.isin(["NN", "M1"])], SO[SO.scenario == S_]]).query("kind == 'main'")); U = base.pivot_table(index=["fold", "turbine_id"], columns="config", values="test_nmae")
common = U[U[SHOW].notna().all(axis=1)].index                                            # units of the accuracy table (PINN-sel falls back to NN, so NN decides)
def boots(d):
    x = d.to_numpy(); bu = [rng.choice(x, len(x)).mean() for _ in range(2000)]; fo = d.index.get_level_values("fold").to_numpy(); fs = np.unique(fo); grp = [x[fo == f] for f in fs]
    bf = [np.concatenate([grp[i] for i in rng.integers(0, len(fs), len(fs))]).mean() for _ in range(2000)]
    return dict(delta_vs_NN=x.mean(), lo_unit=np.quantile(bu, .025), hi_unit=np.quantile(bu, .975), lo_fold=np.quantile(bf, .025), hi_fold=np.quantile(bf, .975))
rows, choice = [], []
for st in ["default"] + [s for s in R5.setting.unique() if s != "default"]:
    X = L0 if st == "default" else pd.concat([L0[L0.config == "NN"], R5[R5.setting == st]]); M, SEL = clean(X[X.kind == "main"]), clean(X[X.kind == "sel"], False)
    full = SEL.groupby(["fold", "turbine_id"]).config.nunique(); full = full[full == len(GRID)].reset_index()[["fold", "turbine_id"]]
    g = SEL.merge(full, on=["fold", "turbine_id"]).groupby(["fold", "config"]).apply(lambda g: g.hold_abs.sum() / g.hold_n.sum(), include_groups=False); pick = g.groupby(level=0).idxmin().map(lambda x: x[-1])
    TN = M.set_index(["fold", "turbine_id", "config"]).test_nmae; w = pd.Series({k: cnt[k] for k in common}); w.index.names = ["fold", "turbine_id"]
    val = lambda fn: pd.Series({(f, t): TN.get((f, t, fn(f)), TN[(f, t, "NN")]) for (f, t) in common}).rename_axis(["fold", "turbine_id"])
    nn, sel = val(lambda f: "NN"), val(lambda f: pick.get(f, "NN")); pool = lambda x: float((x * w).sum() / w.sum())
    row = dict(setting=st, units=len(common), NN=pool(nn), PINN_sel=pool(sel), **boots(sel - nn))
    for c in GRID[1:]: row[c] = pool(val(lambda f, c=c: c))
    rows.append(row); vc = pick.value_counts(); choice.append(dict(setting=st, **{c: int(vc.get(c, 0)) for c in GRID}))
A, B = pd.DataFrame(rows), pd.DataFrame(choice); A.to_csv(O / "r5_table.csv", index=False); B.to_csv(O / "r5_choice.csv", index=False)
print(f"=== scenario {S_}: pooled test NMAE (%) on the units of the submitted Table 1; PINN_sel = envelope selection per fold; difference to NN with unit and fold-block intervals")
print(A.round(3).to_string(index=False)); print("=== configuration chosen per fold (number of folds)"); print(B.to_string(index=False))
