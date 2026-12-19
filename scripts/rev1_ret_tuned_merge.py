"""Puts the tuned benchmark methods into a directory with the layout of work/sota, so that the unchanged
evaluation code can read them. GBM, DE, LSTM and GP entries of the stored predictions and logs are replaced where a tuned result exists
(the stored default stays where a method was not tuned for a scenario); the tuned network is added as config NN-tuned.
Results from the second machine (LSTM, GP; directory given as 4th argument, used for a method when its log is there and not in
<tune_dir>): for units whose chosen configuration is the default, the stored prediction and test NMAE of this machine are kept, so that
differences between tuned and default come only from units with a changed configuration.
Usage: python -I rev1_ret_tuned_merge.py <work_dir> <tune_dir> <out_dir> [<remote_result_dir>]"""
import sys, pickle, os
from pathlib import Path
import pandas as pd
W, T, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); RM = Path(sys.argv[4]) if len(sys.argv) > 4 else None; O.mkdir(parents=True, exist_ok=True)
P = pickle.load(open(W / "sota/sota_preds.pkl", "rb")); LOG = pd.read_csv(W / "sota/sota_log.csv").assign(source="stored"); rep = []
for m in ("GBM", "NN", "DE", "LSTM", "GP"):
    src, D = ("local", T) if (T / f"{m}_log.csv").exists() else ("remote", RM) if RM is not None and (RM / f"{m}_log.csv").exists() else (None, None)
    if src is None: print("no tuned run for", m); continue
    lg = pd.read_csv(D / f"{m}_log.csv").assign(source=src); pr = pickle.load(open(D / f"{m}_preds.pkl", "rb")); name = "NN-tuned" if m == "NN" else m; kept = 0
    if src == "remote":
        st = LOG[LOG.config == m].set_index(["fold", "turbine_id", "scenario"]).test_nmae; dflt = lg.is_default.fillna(False).astype(bool) & ~lg.skipped.astype(bool)
        for i in lg.index[dflt]:
            k = (lg.at[i, "fold"], lg.at[i, "turbine_id"], lg.at[i, "scenario"])
            if k + (m,) in P: lg.at[i, "test_nmae"] = st[k]; pr[k + (m,)] = P[k + (m,)]; kept += 1
    done = set(zip(lg.fold, lg.turbine_id, lg.scenario))
    if m != "NN": LOG = LOG[[not (c == m and (f, t, s) in done) for c, f, t, s in zip(LOG.config, LOG.fold, LOG.turbine_id, LOG.scenario)]]
    LOG = pd.concat([LOG, lg.assign(config=name)], ignore_index=True)
    for (f, t, s, _), v in pr.items(): P[(f, t, s, name)] = v
    rep.append(dict(method=m, source=src, units=len(pr), default_units_with_stored_prediction=kept, scenarios=",".join(sorted(lg.scenario.unique()))))
LOG.to_csv(O / "sota_log.csv", index=False); pickle.dump(P, open(O / "sota_preds.pkl", "wb"))
if not (O / "sota_models.pkl").exists(): os.symlink((W / "sota/sota_models.pkl").resolve(), O / "sota_models.pkl")
print(pd.DataFrame(rep).to_string(index=False)); print("written", O)
