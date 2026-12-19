"""Hours per unit (training history, fold, turbine): normal hours and normal operating hours of the training subset, of the
validation quarter and of the test quarter, and whether the unit was trained.
Usage: python -I unit_ophours.py <work_dir>      -> <work_dir>/paper/unit_ophours.csv
Reads <work_dir>/slim.pkl and the training logs <work_dir>/v3/v3_log.csv and <work_dir>/sota/sota_log.csv.
An operating hour has positive power and a nacelle wind speed of 3.5 to 25 m/s. The table is the reference against which
rev1_acc_a3_units.py checks its own counts (Appendix B of the paper)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(sys.argv[1])
S = pd.read_pickle(W / "slim.pkl")
S["op"] = S.is_normal & (S.power_kw > 0) & S.wind_speed_mps.between(3.5, 25)
S["opany"] = (S.power_kw > 0) & S.wind_speed_mps.between(3.5, 25)
LOG = pd.concat([pd.read_csv(W / "v3/v3_log.csv"), pd.read_csv(W / "sota/sota_log.csv")])
adm = LOG[(LOG.kind == "main") & (LOG.config == "NN")].set_index(["scenario", "fold", "turbine_id"])
rows = []
for (f, t), d in S.groupby(["fold", "turbine_id"]):
    tr = d[d.split == "train"]; end = tr.datetime.max(); va = d[d.split == "validation"]; te = d[d.split == "test"]
    for s in ("w2", "m1", "m3", "m6", "m12", "full"):
        sub = tr if s == "full" else tr[tr.datetime > end - (pd.Timedelta(days=14) if s == "w2" else pd.DateOffset(months=int(s[1:])))]
        rows.append(dict(scenario=s, fold=f, turbine=t, n_normal=int(sub.is_normal.sum()), train_op=int(sub.op.sum()), train_opany=int(sub.opany.sum()),
                         val_normal=int(va.is_normal.sum()), val_op=int(va.op.sum()),
                         test_eval=int((te.is_normal & te.wind_speed_mps.between(3.5, 25)).sum()), test_op=int(te.op.sum()),
                         skipped=bool(adm.skipped.get((s, f, t), True)), n_train_log=adm.n_train.get((s, f, t), np.nan)))
U = pd.DataFrame(rows); (W / "paper").mkdir(parents=True, exist_ok=True); U.to_csv(W / "paper/unit_ophours.csv", index=False)
A = U[~U.skipped]; SC = ["w2", "m1", "m3", "m6", "m12", "full"]
print("trained units per history:", A.groupby("scenario").size().reindex(SC).to_dict())
print("trained units with evaluation hours:", A[A.test_eval > 0].groupby("scenario").size().reindex(SC).to_dict())
print("written", W / "paper/unit_ophours.csv")
