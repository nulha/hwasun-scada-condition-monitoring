"""Resampling statistics for the detection tables of the revision (D6); imported by rev1_det_tables.py.
Paired differences of detection rates are means over the folds of the difference of the fold rates, as in the submitted tables.
  fold_ci   : folds resampled as blocks (all turbines and windows of a fold stay together); percentile interval and two-sided p
  adj_ci    : circular blocks of two adjacent folds (adjacent folds share 21 of 24 training months)
  turb_ci   : turbines resampled as blocks; the fold rates are recomputed from the windows of the drawn turbines (thresholds unchanged)
  ttest     : paired t-test on the fold differences (two-sided)
  signflip  : exact paired sign-flip test on the fold differences (two-sided; with ten folds the smallest value is 0.002)
  holm      : step-down adjustment within one table
"""
import itertools
import numpy as np, pandas as pd
SEED = 20261218; NB = 10000          # every call starts from the same seed: an interval depends on the differences only, not on the order of the calls

def fold_ci(d):
    x = np.asarray(d, float); x = x[np.isfinite(x)]; n = len(x)
    if n == 0: return np.nan, np.nan, np.nan, np.nan
    b = x[np.random.default_rng(SEED).integers(0, n, (NB, n))].mean(1); p = min(1., 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975), p

def adj_ci(d):
    x = pd.Series(d).dropna().sort_index().to_numpy(float); n = len(x)
    if n < 2: return np.nan, np.nan
    st = np.random.default_rng(SEED).integers(0, n, (NB, int(np.ceil(n / 2)))); idx = np.stack([st, (st + 1) % n], -1).reshape(NB, -1)[:, :n]; b = x[idx].mean(1)
    return np.quantile(b, .025), np.quantile(b, .975)

def signflip(d):
    x = np.asarray(d, float); x = x[np.isfinite(x)]; n = len(x)
    if n == 0 or np.allclose(x, 0): return 1.
    s = np.array(list(itertools.product([1., -1.], repeat=n))); m = np.abs((s * x).mean(1)); return float((m >= abs(x.mean()) - 1e-12).mean())

def ttest(d):
    """Two-sided paired t-test on the fold differences."""
    from scipy import stats
    x = np.asarray(d, float); x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, x[0]): return 1. if len(x) < 2 or np.isclose(x[0], 0) else 0.
    return float(stats.ttest_1samp(x, 0.).pvalue)

def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.flatnonzero(np.isfinite(p)); o = ok[np.argsort(p[ok])]; m = len(o); run = 0.
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); out[i] = min(1., run)
    return out

def cells(W, faults, scens, col):
    """Hits and windows per (fold, scenario, fault) and turbine."""
    g = W[W.fault.isin(faults) & W.scenario.isin(scens)].groupby(["fold", "scenario", "fault", "turbine"], observed=True)[col].agg(["sum", "size"])
    u = lambda c: g[c].unstack("turbine").reindex(columns=range(1, 9)).fillna(0.)
    return u("sum"), u("size")

def turb_ci(WA, WB, faults, scens, col="hit_@1", nb=4000):
    HA, NA = cells(WA, faults, scens, col); HB, NBb = cells(WB, faults, scens, col); idx = HA.index.intersection(HB.index)
    if len(idx) == 0: return np.nan, np.nan, np.nan
    m = np.random.default_rng(SEED).multinomial(8, np.full(8, 1 / 8), nb).astype(float); m = np.vstack([np.ones(8), m])            # first row: the sample itself
    with np.errstate(all="ignore"):
        d = (m @ HA.loc[idx].to_numpy().T) / (m @ NA.loc[idx].to_numpy().T) - (m @ HB.loc[idx].to_numpy().T) / (m @ NBb.loc[idx].to_numpy().T)
    folds = idx.get_level_values("fold").to_numpy(); per_fold = np.stack([np.nanmean(d[:, folds == f], 1) for f in np.unique(folds)], 1)
    b = np.nanmean(per_fold, 1); return b[0], np.quantile(b[1:], .025), np.quantile(b[1:], .975)
