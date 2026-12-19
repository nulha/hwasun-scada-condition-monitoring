"""Check of the restricted evaluation. Builds a directory with the layout of a label variant from the
STORED results of the submitted paper, restricted to the jobs that rev1_ret_labels_train.py retrains (six histories; NN, IEC curve, the
four beta and their selection runs; GP, GBM, GBM-mono, DE, LSTM, AE). The evaluation chain of the label variants run on this directory
must return the submitted numbers.   Usage: python -I rev1_ret_evalcheck_make.py <work_dir> <out_dir>"""
import sys, os, pickle
from pathlib import Path
import pandas as pd
W, O = Path(sys.argv[1]), Path(sys.argv[2]); SIX = ["w2", "m1", "m3", "m6", "m12", "full"]
CFG = ["NN", "M1", "PINNspec(b=0.03)", "PINNspec(b=0.1)", "PINNspec(b=0.3)", "PINNspec(b=1)"]; assert "rev1/ret" in str(O.resolve())
(O / "v3").mkdir(parents=True, exist_ok=True); (O / "sota").mkdir(exist_ok=True)
if not (O / "slim.pkl").exists(): os.symlink((W / "slim.pkl").resolve(), O / "slim.pkl")
a = pd.read_csv(W / "v3/v3_log.csv"); a = a[a.scenario.isin(SIX) & a.config.isin(CFG)]; a.to_csv(O / "v3/v3_log.csv", index=False)
P = pickle.load(open(W / "v3/v3_preds.pkl", "rb")); pickle.dump({k: v for k, v in P.items() if k[2] in SIX and k[3] in CFG}, open(O / "v3/v3_preds.pkl", "wb"))
b = pd.read_csv(W / "sota/sota_log.csv"); b = b[b.scenario.isin(SIX)]; b.to_csv(O / "sota/sota_log.csv", index=False)
Q = pickle.load(open(W / "sota/sota_preds.pkl", "rb")); pickle.dump({k: v for k, v in Q.items() if k[2] in SIX}, open(O / "sota/sota_preds.pkl", "wb"))
if not (O / "sota/sota_models.pkl").exists(): os.symlink((W / "sota/sota_models.pkl").resolve(), O / "sota/sota_models.pkl")
print("v3 log rows", len(a), "sota log rows", len(b), "written", O)
