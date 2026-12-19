"""Retraining with alternative labels, all label variants in one pool.
The job functions are those of run_v3.py and run_sota.py (imported, not changed); only the list of jobs is restricted to what the accuracy table
(six training histories), the detection table and the component contributions need:
  run_v3   : scenarios w2 m1 m3 m6 m12 full x {NN, IEC curve (M1), PINN with beta 0.03 / 0.1 / 0.3 / 1}, 5 seeds, and the envelope-holdout
             selection runs (2 seeds) for NN and the four beta
  run_sota : the same scenarios x {GP, GBM, GBM-mono, DE, LSTM, AE}  (GBM-mono and AE are not in the tables; they cost about 3 % of the
             computing time and let the evaluation scripts of the submitted tables run without a change of their method lists)
Left out: scenarios lowwind and summer, IEC-anchored variants, controls and term ablations.
Usage: python -I rev1_ret_labels_train.py <cap> <name>=<work_dir_with_slim.pkl> [<name>=<work_dir> ...]
Writes for each variant <root>/v3/v3_log.csv, v3_preds.pkl and <root>/sota/sota_log.csv, sota_preds.pkl, sota_models.pkl with the layout of
work/v3 and work/sota; <root> is the work directory of the variant, or $OUT/<name> if OUT is set (reproduction check on the original labels).
Environment: FOLDS, SCEN (comma-separated restrictions), LIGHT=1 (GP and LSTM only for w2, m1, m3), OUT. A checkpoint is written every
20 minutes (<root>/ckpt.pkl) and read at the start, so that an interrupted run continues with the missing jobs.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time, pickle
from pathlib import Path
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
argv = sys.argv; CAP = int(argv[1]); VAR = dict(a.split("=", 1) for a in argv[2:])
sys.argv = [argv[0], list(VAR.values())[0], "unused", str(CAP)]          # run_v3 and run_sota read their arguments when they are imported
import pirm_lib as L, run_v3 as V3, run_sota as RS, rev1_ret_pool as RP
sys.argv = argv
SIX = ("w2", "m1", "m3", "m6", "m12", "full"); SCEN = tuple(os.environ["SCEN"].split(",")) if os.environ.get("SCEN") else SIX
FOLDS = [int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5,6,7,8,9,10").split(",")]; LIGHT = os.environ.get("LIGHT") == "1"
ROOT = {n: (Path(os.environ["OUT"]) / n if os.environ.get("OUT") else Path(w)) for n, w in VAR.items()}
for r in ROOT.values(): assert "rev1/ret" in str(r.resolve()), f"refusing to write outside work/rev1/ret: {r}"
GRID = ["NN"] + [V3.bn(b) for b in V3.BETAS]; DSETS = {}

def init():
    import torch; torch.set_num_threads(1)
    for name, w in VAR.items():
        d = pd.read_pickle(Path(w) / "slim.pkl"); DSETS[name] = {k: g.sort_values("datetime").reset_index(drop=True) for k, g in d.groupby(["fold", "turbine_id"])}

def job(a):
    name, script, args = a; V3.DATA = DSETS[name]                           # the data of the label variant; job functions as in the submitted runs
    if script == "v3": lg, res = V3.job(args); return name, script, lg, res, None
    lg, res, mod = RS.job(args); return name, script, lg, res, mod

if __name__ == "__main__":
    units = [(f, t) for f in FOLDS for t in range(1, 9)]; heavy = {"full": 0, "m12": 1, "m6": 2, "m3": 3, "m1": 4, "w2": 5}; jobs = []
    for name in VAR:
        jobs += [(name, "v3", (f, t, s, c, "main")) for s in SCEN for c in ["M1"] + GRID for (f, t) in units]
        jobs += [(name, "v3", (f, t, s, c, "sel")) for s in SCEN for c in GRID for (f, t) in units]
        jobs += [(name, "sota", (f, t, s, c)) for s in SCEN for c in ("GP", "GBM", "GBM-mono", "DE", "LSTM", "AE") for (f, t) in units
                 if not (LIGHT and c in ("GP", "LSTM") and s not in ("w2", "m1", "m3"))]
    jobs.sort(key=lambda j: (j[2][3] != "GP", j[2][3] != "LSTM", heavy[j[2][2]], j[2][3] in ("M1", "GBM", "GBM-mono")))      # long jobs first
    key = lambda name, script, lg: (name, script, lg["fold"], lg["turbine_id"], lg["scenario"], lg["config"], lg.get("kind", "main"))
    jkey = lambda j: (j[0], j[1], j[2][0], j[2][1], j[2][2], j[2][3], j[2][4] if j[1] == "v3" else "main")
    ST = {n: dict(v3_log=[], v3_preds={}, sota_log=[], sota_preds={}, sota_models={}) for n in VAR}; done = set()
    for n, r in ROOT.items():
        if (r / "ckpt.pkl").exists():
            ST[n] = pickle.load(open(r / "ckpt.pkl", "rb")); done |= {key(n, sc, lg) for sc in ("v3", "sota") for lg in ST[n][f"{sc}_log"]}
    todo = [j for j in jobs if jkey(j) not in done]; print(f"{len(jobs)} jobs, {len(done)} from the checkpoint, {len(todo)} to run; variants {list(VAR)}", flush=True)
    def save(final):
        for n, r in ROOT.items():
            r.mkdir(parents=True, exist_ok=True)
            if not final:
                pickle.dump(ST[n], open(r / "ckpt.tmp", "wb")); os.replace(r / "ckpt.tmp", r / "ckpt.pkl"); continue
            for sc in ("v3", "sota"):
                (r / sc).mkdir(exist_ok=True); pd.DataFrame(ST[n][f"{sc}_log"]).to_csv(r / sc / f"{sc}_log.csv", index=False)
                pickle.dump(ST[n][f"{sc}_preds"], open(r / sc / f"{sc}_preds.pkl", "wb"))
            pickle.dump(ST[n]["sota_models"], open(r / "sota" / "sota_models.pkl", "wb"))
    t0 = tc = time.time()
    for name, script, lg, res, mod in RP.run(job, todo, init, cap=CAP, low=min(11, CAP)):
        s = ST[name]; s[f"{script}_log"].append(lg); k = (lg["fold"], lg["turbine_id"], lg["scenario"], lg["config"])
        if res is not None and lg.get("kind", "main") == "main": s[f"{script}_preds"][k] = res
        if mod is not None: s["sota_models"][k] = mod
        if time.time() - tc > 1200: save(False); tc = time.time(); print(f"{time.strftime('%H:%M:%S')} checkpoint", flush=True)
    save(True)
    for n in VAR: print(n, {k: len(v) for k, v in ST[n].items()})
    print("finished", len(todo), "jobs in", round(time.time() - t0), "s", flush=True)
