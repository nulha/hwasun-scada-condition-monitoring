"""Constraint weight chosen by the envelope hold-out per scenario and fold.
Usage: python -I rev1_acc_a4_beta.py     Writes work/rev1/acc/a4_*.csv
The choice is made at farm level: for every scenario and fold the candidate (beta = 0, i.e. the unconstrained network, or 0.03, 0.1,
0.3, 1) with the smallest pooled absolute error on the envelope hold-out of the training subset is taken (rule R1 for the units).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rev1_acc_lib as A
pd.set_option("display.width", 250)
S = A.slim(); MAIN, SEL = A.logs(); cnt = A.eval_counts(S); selmap = A.envelope_pick(SEL, A.DROP_R1)
beta = lambda c: 0. if c == "NN" else float(c.split("=")[1].rstrip(")"))
B = pd.Series({k: beta(v) for k, v in selmap.items()}); B.index.names = ["scenario", "fold"]; T = B.unstack("fold").reindex(A.SCEN8); T.to_csv(A.OUT / "a4_beta_by_fold.csv")
print("=== chosen constraint weight (columns: fold)"); print(T.to_string())
c = B.groupby(level=0).value_counts().unstack(fill_value=0).reindex(A.SCEN8); c.to_csv(A.OUT / "a4_beta_counts.csv"); print("\n=== number of folds per chosen weight"); print(c.to_string())
# hold-out error of the candidates (pooled over the turbines with all candidates), relative to the chosen one, and test NMAE of every candidate
df = A.undrop(SEL, A.DROP_R1); df = df[df.config.isin(A.GRID)]; full = df.groupby(["scenario", "fold", "turbine_id"]).config.nunique(); full = full[full == 5].reset_index()[["scenario", "fold", "turbine_id"]]
h = df.merge(full).groupby(["scenario", "fold", "config"]).apply(lambda x: x.hold_abs.sum() / x.hold_n.sum() / A.R * 100, include_groups=False).unstack()[A.GRID]
h.columns = [f"holdout_b{beta(c):g}" for c in h.columns]; h.round(5).to_csv(A.OUT / "a4_holdout_nmae.csv")
print("\n=== NMAE (%) on the envelope hold-out, mean over the folds"); print(h.groupby(level=0).mean().reindex(A.SCEN8).round(2).to_string())
U = A.unit_table(MAIN, selmap, cnt, A.DROP_R1); C = U[U.common]; t = C[A.GRID + ["PINN-sel"]].mul(C.n_eval, axis=0).groupby(level=0).sum().div(C.n_eval.groupby(level=0).sum(), axis=0).reindex(A.SCEN8)
t.columns = [f"test_b{beta(c):g}" for c in A.GRID] + ["test_selected"]; t.round(5).to_csv(A.OUT / "a4_test_nmae_by_beta.csv"); print("\n=== pooled test NMAE (%) of every fixed weight and of the selected one (units of Table 1)"); print(t.round(2).to_string())
