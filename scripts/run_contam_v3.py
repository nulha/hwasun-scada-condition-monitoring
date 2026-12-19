"""Contaminated-baseline experiment (paper run). Usage: python -I run_contam_v3.py <work_dir> <out_dir> [n_proc]
An unlabelled fault is present in the last k months of the 24-month training window (k = 6, 12, 24 -> 25/50/100 %)
and in the validation quarter. Faults: cap at 90 % rated, 5 % derate. Models: NN, PINNspec b=0.1, PINNspec b=1. 5 seeds.
Stores ensemble predictions on the clean test quarter (rule-NORMAL operating rows).
"""
import sys, os, time, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L
W, O = Path(sys.argv[1]), Path(sys.argv[2]); NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 15
FAULT = {"cap90": lambda p: np.minimum(p, .9 * L.R), "derate5": lambda p: p * .95}
MODELS = {"NN": ("NN", 0.), "PINNspec(b=0.1)": ("PINNspec", .1), "PINNspec(b=1)": ("PINNspec", 1.)}
MONTHS = (6, 12, 24); SEEDS = (41, 42, 43, 44, 45); DATA = {}

def init():
    import torch; torch.set_num_threads(1)
    d = pd.read_pickle(W / "slim.pkl")
    for k, g in d.groupby(["fold", "turbine_id"]): DATA[k] = g.sort_values("datetime").reset_index(drop=True)

def job(a):
    f, t, k, fault, model = a; d = DATA[(f, t)].copy(); end = d[d.split == "train"].datetime.max()
    bad = ((d.split == "train") & (d.datetime > end - pd.DateOffset(months=k))) | (d.split == "validation")
    d.loc[bad, "power_kw"] = FAULT[fault](d.loc[bad, "power_kw"].to_numpy())
    tr, va = d[(d.split == "train") & d.is_normal], d[(d.split == "validation") & d.is_normal]
    if len(va) < 200: tr, va = tr.iloc[:int(len(tr) * .8)], tr.iloc[int(len(tr) * .8):]
    te = d[(d.split == "test") & d.is_normal & d.wind_speed_mps.between(3.5, 25)]; v, b = MODELS[model]
    p = np.mean([L.predict(L.train_nbm(tr, va, v, b, s)[0], te)[0] for s in SEEDS], 0)
    return (f, t, k, fault, model), (te.datetime.to_numpy(), p.astype(np.float32))

if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True); t0 = time.time()
    jobs = sorted([(f, t, k, fl, m) for f in range(1, 11) for t in range(1, 9) for k in MONTHS for fl in FAULT for m in MODELS], key=lambda j: j[4] == "NN")
    out = {}
    with Pool(NPROC, initializer=init) as pool:
        for i, (key, res) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            out[key] = res
            if (i + 1) % 200 == 0: print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    pickle.dump(out, open(O / "contam_v3_preds.pkl", "wb")); print("finished in", round(time.time() - t0), "s", flush=True)
