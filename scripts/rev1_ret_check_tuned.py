"""Check inside the full tuning run. For every unit whose chosen configuration is the default, the
final fit is the unchanged configuration on the unchanged data, so its prediction must equal the stored one of the submitted results
(work/v3 for the network, work/sota for the others). For GBM and GP the default is refitted for every unit (test_nmae_default).
Usage: python -I rev1_ret_check_tuned.py <work_dir> <tune_dir> [<remote_result_dir>]   -> <tune_dir>/check_inrun.csv"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
W, T = Path(sys.argv[1]), Path(sys.argv[2]); RM = Path(sys.argv[3]) if len(sys.argv) > 3 else None; rows = []
Q = pickle.load(open(W / "sota/sota_preds.pkl", "rb")); Q.update({k: v for k, v in pickle.load(open(W / "v3/v3_preds.pkl", "rb")).items() if k[3] == "NN"})
SL = pd.concat([pd.read_csv(W / "sota/sota_log.csv"), pd.read_csv(W / "v3/v3_log.csv").query("config == 'NN' and kind == 'main'")]).set_index(["fold", "turbine_id", "scenario", "config"]).test_nmae
for m in ("GBM", "NN", "DE", "LSTM", "GP"):
    src, D = ("this machine", T) if (T / f"{m}_log.csv").exists() else ("second machine", RM) if RM is not None and (RM / f"{m}_log.csv").exists() else (None, None)
    if src is None: continue
    lg = pd.read_csv(D / f"{m}_log.csv"); P = pickle.load(open(D / f"{m}_preds.pkl", "rb")); ok = lg[~lg.skipped.astype(bool)]; d = ok[ok.is_default.astype(bool)]
    dp = [float(np.nanmax(np.abs(P[(f, t, s, m)][1].astype(float) - Q[(f, t, s, m)][1].astype(float)))) for f, t, s in zip(d.fold, d.turbine_id, d.scenario) if (f, t, s, m) in Q]
    dn = (d.test_nmae.to_numpy() - SL.reindex([(f, t, s, m) for f, t, s in zip(d.fold, d.turbine_id, d.scenario)]).to_numpy())
    row = dict(method=m, run_on=src, units=len(ok), skipped=int(lg.skipped.astype(bool).sum()), default_chosen=len(d), default_units_compared=len(dp), max_diff_prediction_kw=max(dp) if dp else np.nan,
               max_diff_test_nmae_pp=float(np.nanmax(np.abs(dn))) if len(dn) else np.nan)
    if "test_nmae_default" in ok:
        x = ok.test_nmae_default.to_numpy() - SL.reindex([(f, t, s, m) for f, t, s in zip(ok.fold, ok.turbine_id, ok.scenario)]).to_numpy()
        row |= dict(default_refit_units=int(np.isfinite(x).sum()), max_diff_default_refit_pp=float(np.nanmax(np.abs(x))))
    st = pd.read_csv(W / ("v3/v3_log.csv" if m == "NN" else "sota/sota_log.csv")); st = st[(st.config == m) & (st.kind == "main")].set_index(["fold", "turbine_id", "scenario"]).skipped.astype(bool)
    row["skipped_differs_from_stored"] = int((lg.set_index(["fold", "turbine_id", "scenario"]).skipped.astype(bool) != st.reindex(lg.set_index(["fold", "turbine_id", "scenario"]).index)).sum()); rows.append(row)
R = pd.DataFrame(rows); R.to_csv(T / "check_inrun.csv", index=False); pd.set_option("display.width", 250); print(R.to_string(index=False))
