"""Exclusion list of rule R1 for a set of labels - units that were trained (not skipped) although their training
window contains no normal operating hour (3.5 <= v <= 25 m/s, P > 0). Prints the list in the DROP format of the evaluation scripts.
Usage: python -I rev1_ret_droplist.py <work_dir_with_slim.pkl> <v3_dir_with_v3_log.csv>
"""
import sys
from pathlib import Path
import pandas as pd
W, V = Path(sys.argv[1]), Path(sys.argv[2]); S = pd.read_pickle(W / "slim.pkl"); LOG = pd.read_csv(V / "v3_log.csv")
run = LOG[(LOG.kind == "main") & (LOG.config == "NN") & ~LOG.skipped.astype(bool)]; run = set(zip(run.fold, run.turbine_id, run.scenario)); drop = {}
for (f, t), d in S[S.split == "train"].groupby(["fold", "turbine_id"]):
    end = d.datetime.max(); op = d[d.is_normal & d.wind_speed_mps.between(3.5, 25) & (d.power_kw > 0)]
    for s in ("w2", "m1", "m3", "m6", "m12", "full"):
        lo = pd.Timestamp.min if s == "full" else end - (pd.Timedelta(days=14) if s == "w2" else pd.DateOffset(months=int(s[1:])))
        if (f, t, s) in run and not (op.datetime > lo).any(): drop.setdefault((f, t), []).append(s)
print(",".join(f"{f}:{t}:{'+'.join(sorted(v))}" for (f, t), v in sorted(drop.items())))
