"""Detection benchmark of eval_sota_det.py (unchanged chain, windows, thresholds and statistics) for a chosen
list of methods and, optionally, predictions that replace or extend the stored ones.
Usage: python -I rev1_ret_det.py <work_dir> <v3_dir> <sota_dir> <out_dir> <n_proc>
Environment: as eval_sota_det.py (FOLDS, TAG, DROP, SELTAG, EVQ), and
  RET_METHODS : name:config:scale entries separated by commas (default: the normal-power models of the detection table and the tuned network NN-tuned)
  RET_SCEN    : scenarios, comma-separated (default: the six histories)
  RET_PREDS   : pickle files, comma-separated, whose predictions {(fold, turbine, scenario, config): (datetime, P, dP/dv[, scale])}
                update the stored predictions in every worker process
Reads <sota_dir>/sota_preds.pkl and sota_models.pkl like the original; writes <out_dir>/det{TAG}.csv and det_paired{TAG}.csv (difference
to the method PINN, ten fold means resampled as in the original).
"""
import sys, os, pickle
argv = sys.argv; OUT = argv[4]; sys.argv = argv[:4] + argv[5:]
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sota_det as D
E = D.E; OUT = Path(OUT); NPROC = int(argv[5])
DEFAULT = "IEC:M1:binned,GP:GP:binned,GP-sigma:GP:learned,GBM:GBM:binned,NN:NN:binned,LSTM:LSTM:binned,LSTM-slope:LSTM:physics,DE:DE:binned,DE-sigma:DE:learned," \
          "DE-slope:DE:physics,NN-slope:NN:physics,PINN:PINN-sel:physics,NN-t:NN-tuned:binned,NN-t-slope:NN-tuned:physics"
D.METHODS = [tuple(x.split(":")) for x in os.environ.get("RET_METHODS", DEFAULT).split(",")]
if os.environ.get("RET_SCEN"): D.SCEN = tuple(os.environ["RET_SCEN"].split(","))
EXTRA = [x for x in os.environ.get("RET_PREDS", "").split(",") if x]

def init():
    D.init()
    for f in EXTRA: E.P.update(pickle.load(open(f, "rb")))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); folds = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]; tag = os.environ.get("TAG", "")
    with Pool(min(NPROC, len(folds)), initializer=init) as pool: res = pool.map(D.run_fold, folds)
    R = pd.DataFrame([r for x in res for r in x[0]]); R.to_csv(OUT / f"det{tag}.csv", index=False)
    names = [m[0] for m in D.METHODS]; rng = np.random.default_rng(0); out = []; pd.set_option("display.width", 250)
    for s in D.SCEN:
        for fl in sorted(R.fault.unique()) + ["all"]:
            x = R[R.scenario == s] if fl == "all" else R[(R.scenario == s) & (R.fault == fl)]; pv = x.pivot_table(index="fold", columns="method", values="det1")
            for m in names:
                if m == "PINN" or m not in pv or "PINN" not in pv: continue
                d, lo, hi = D.boot((pv[m] - pv["PINN"]).dropna(), rng); out.append(dict(scenario=s, fault=fl, method=m, det=pv[m].mean(), ref=pv["PINN"].mean(), delta=d, lo=lo, hi=hi))
    pd.DataFrame(out).to_csv(OUT / f"det_paired{tag}.csv", index=False)
    print("=== detection rate of a 5 % derating at 1 episode / 1000 h"); print(R[R.fault == "derate5"].pivot_table(index="method", columns="scenario", values="det1").reindex(names)[list(D.SCEN)].round(3).to_string())
    print("=== mean over the eleven faults"); print(R.pivot_table(index="method", columns="scenario", values="det1").reindex(names)[list(D.SCEN)].round(3).to_string())
    print("finished")
