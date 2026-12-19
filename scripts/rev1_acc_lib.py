"""Shared helpers of the rev1_acc_* scripts. Stored results are only read.

Conventions as in eval_sota_acc.py: evaluation rows are normal hours with 3.5 <= v <= 25 m/s, a unit is (scenario, fold, turbine),
PINN-sel is the constraint weight chosen per scenario and fold by the envelope hold-out at farm level, the units of a table are those
for which all models of SHOW are available, the pooled NMAE weights the units by their evaluation hours.
"""
import os, sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; W = ROOT / "work"; V = W / "v3"; O = W / "sota"; OUT = W / "rev1" / "acc"; OUT.mkdir(parents=True, exist_ok=True)
R = 2000.
SCEN6 = ["w2", "m1", "m3", "m6", "m12", "full"]; SCEN8 = SCEN6 + ["lowwind", "summer"]
NAME = {"w2": "2 weeks", "m1": "1 month", "m3": "3 months", "m6": "6 months", "m12": "12 months", "full": "24 months", "lowwind": "low wind only", "summer": "summer only"}
SHOW = ["M1", "GP", "GBM", "GBM-mono", "NN", "DE", "LSTM", "PINN-sel"]            # availability rule of the accuracy table
T1 = ["M1", "GP", "GBM", "NN", "DE", "LSTM", "PINN-sel"]                          # columns of the accuracy table
LAB = {"M1": "IEC", "GP": "GP", "GBM": "GBM", "NN": "NN", "DE": "DE", "LSTM": "LSTM", "PINN-sel": "PINN"}
GRID = ["NN", "PINNspec(b=0.03)", "PINNspec(b=0.1)", "PINNspec(b=0.3)", "PINNspec(b=1)"]

def parse_drop(txt): return {(int(x.split(":")[0]), int(x.split(":")[1]), sc) for x in txt.strip().split(",") if x for sc in x.split(":")[2].split("+")}
DROP_R1 = parse_drop((ROOT / "results/reanalysis_A/drop_r1.txt").read_text())

def slim(): return pd.read_pickle(W / "slim.pkl")
def preds():
    P = pickle.load(open(V / "v3_preds.pkl", "rb")); P.update(pickle.load(open(O / "sota_preds.pkl", "rb"))); return P
def logs():
    """(main log of all models, log of the envelope hold-out runs), skipped runs removed"""
    v3 = pd.read_csv(V / "v3_log.csv"); so = pd.read_csv(O / "sota_log.csv")
    main = pd.concat([v3[(v3.kind == "main") & (v3.config != "GBM-mono")], so[so.kind == "main"]], ignore_index=True)
    return main[~main.skipped.astype(bool)].copy(), v3[(v3.kind == "sel") & ~v3.skipped.astype(bool)].copy()

def undrop(df, drop): return df[[(f, t, s) not in drop for f, t, s in zip(df.fold, df.turbine_id, df.scenario)]]

def envelope_pick(sel, drop):
    """Constraint weight per (scenario, fold): smallest pooled hold-out error over the turbines for which all five candidates exist."""
    df = undrop(sel, drop); df = df[df.config.isin(GRID)]
    full = df.groupby(["scenario", "fold", "turbine_id"]).config.nunique(); full = full[full == len(GRID)].reset_index()[["scenario", "fold", "turbine_id"]]
    df = df.merge(full, on=["scenario", "fold", "turbine_id"]); g = df.groupby(["scenario", "fold", "config"]).apply(lambda x: x.hold_abs.sum() / x.hold_n.sum(), include_groups=False)
    return g.groupby(level=[0, 1]).idxmin().map(lambda x: x[-1]).to_dict()

def eval_counts(S):
    T = S[(S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]; cnt = {}
    for (f, t), g in T.groupby(["fold", "turbine_id"]):
        cnt[(f, t, "summer")] = int(g.datetime.dt.month.isin([12, 1, 2, 3]).sum()); cnt[(f, t, "lowwind")] = int((g.wind_speed_mps > 10).sum())
        for s in SCEN6: cnt[(f, t, s)] = len(g)
    return cnt

def unit_table(main, selmap, cnt, drop):
    """Unit-level test NMAE of every model (columns) with PINN-sel, the evaluation hours and the flag 'common' (all models of SHOW present)."""
    m = undrop(main, drop).copy(); m["n_eval"] = [cnt.get((f, t, s), 0) for f, t, s in zip(m.fold, m.turbine_id, m.scenario)]; m = m[m.n_eval > 0]
    U = m.pivot_table(index=["scenario", "fold", "turbine_id"], columns="config", values="test_nmae")
    def sel(k):
        c = selmap.get((k[0], k[1]), "NN"); v = U.at[k, c] if c in U.columns else np.nan
        return v if np.isfinite(v) else U.at[k, "NN"]
    U["PINN-sel"] = [sel(k) for k in U.index]; U["n_eval"] = m.groupby(["scenario", "fold", "turbine_id"]).n_eval.first().reindex(U.index)
    U["common"] = U[SHOW].notna().all(axis=1); return U

def pooled(U, cols=T1):
    C = U[U.common]; w = C.n_eval
    return C[cols].mul(w, axis=0).groupby(level=0).sum().div(w.groupby(level=0).sum(), axis=0)

# resampling
def _draw(values, folds, turbines, how, B, rng):
    """Bootstrap distribution of the mean of unit values. how: unit (units independent), fold (folds as blocks), turbine (turbines as
    blocks), fold2 (moving blocks of two adjacent folds, circular)."""
    v = np.asarray(values, float); ok = np.isfinite(v); v = v[ok]; f = np.asarray(folds)[ok]; t = np.asarray(turbines)[ok]
    if how == "unit": return v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    if how == "turbine": keys, lab = np.unique(t), t
    else: keys, lab = np.arange(1, 11), f
    s = np.array([v[lab == k].sum() for k in keys]); n = np.array([(lab == k).sum() for k in keys], float)
    if how == "fold2": s, n = s + np.roll(s, -1), n + np.roll(n, -1); idx = rng.integers(0, len(keys), (B, len(keys) // 2))
    else: idx = rng.integers(0, len(keys), (B, len(keys)))
    den = n[idx].sum(1); return np.where(den > 0, s[idx].sum(1) / np.maximum(den, 1), np.nan)

def ci(values, folds, turbines, how="fold", B=10000, seed=0):
    """mean, 2.5 % and 97.5 % quantile of the bootstrap distribution and the two-sided percentile p-value against zero"""
    rng = np.random.default_rng(seed); b = _draw(values, folds, turbines, how, B, rng); b = b[np.isfinite(b)]
    v = np.asarray(values, float); m = np.nanmean(v); p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return m, np.quantile(b, .025), np.quantile(b, .975), float(min(1., max(p, 1 / B)))

def holm(p):
    """Holm-adjusted p-values"""
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); run = 0.
    for k, i in enumerate(o): run = max(run, min(1., (len(p) - k) * p[i])); a[i] = run
    return a

def sgn(x, nd=2): return f"{x:+.{nd}f}"
def fmt_ci(m, lo, hi, nd=2): return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"
def md(df, index=True, floatfmt=None):
    """Markdown table without external packages"""
    d = df.reset_index() if index else df; cols = [str(c) for c in d.columns]; f = (lambda x: floatfmt.format(x)) if floatfmt else str
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in d.itertuples(index=False): rows.append("| " + " | ".join(f(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + " |")
    return "\n".join(rows)
