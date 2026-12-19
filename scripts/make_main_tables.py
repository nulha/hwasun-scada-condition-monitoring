"""Rows of Tables 2 to 4 of the paper (accuracy, detection, model-by-scale grid), from the result files.
Usage: python -I make_main_tables.py [<out_dir>]        (default: paper/rev1/tables)
Writes main_accuracy.tex, main_detection.tex and main_scale_grid.tex (rows only) and prints them.

  accuracy    pooled test NMAE (%) by training history: work/rev1/acc/a2_table1_reproduced.csv; mark * if the 95% interval of the paired
              difference to the constrained network (folds resampled as blocks) excludes zero: a2_paired_vs_pinn.csv; mark ** if the
              difference also remains after Holm's adjustment over the 48 comparisons with a paired t test: work/rev1/s1/s1_acc_cells.csv
  detection   detection rate of a 5% derating at one false alarm episode per 1000 h: work/rev1/win/det/tables/d6_table2_det5.csv
              (methods of the first version), d1_det5.csv and d6_proposed_vs_grid.csv (GBM + S, PINN + B); marks as above over the
              96 comparisons: work/rev1/s1/s1_det_cells.csv
  scale grid  mean over the six histories by model and residual scale, thresholds matched per quarter (d1_det5.csv, d1_mean11.csv)
              and prequential (d9_det_preq_derate5.csv, d9_det_preq_mean11.csv)
The lowest error of a row and the highest rate of a column are in bold, compared as printed (two decimals).
Column names of the result files give the training history in Korean: 2주 = two weeks, N개월 = N months, 6개 이력 = six histories."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper/rev1/tables"; OUT.mkdir(parents=True, exist_ok=True)
ACC, S1, DET = ROOT / "work/rev1/acc", ROOT / "work/rev1/s1", ROOT / "work/rev1/win/det/tables"
HIST = ["w2", "m1", "m3", "m6", "m12", "full"]
KO = {"w2": "2주", "m1": "1개월", "m3": "3개월", "m6": "6개월", "m12": "12개월", "full": "24개월"}
bold = lambda s, on: r"\textbf{" + s + "}" if on else s

# accuracy
t1 = pd.read_csv(ACC / "a2_table1_reproduced.csv").set_index("scenario")
a2 = pd.read_csv(ACC / "a2_paired_vs_pinn.csv").set_index(["scenario", "model"])
s1a = pd.read_csv(S1 / "s1_acc_cells.csv").set_index(["scenario", "model"])
ACC_ROWS = [("w2", "2 weeks"), ("m1", "1 month"), ("m3", "3 months"), ("m6", "6 months"), ("m12", "12 months"), ("full", "24 months"),
            ("lowwind", "Low wind only"), ("summer", "Summer only")]
ACC_COLS = [("M1", "IEC"), ("GP", "GP"), ("GBM", "GBM"), ("NN", "NN"), ("DE", "DE"), ("LSTM", "LSTM"), ("PINN-sel", None)]
acc = []
for sc, lab in ACC_ROWS:
    shown = [f"{t1.loc[sc, c]:.2f}" for c, _ in ACC_COLS]; lo = min(shown, key=float); cells = []
    for (c, m), s in zip(ACC_COLS, shown):
        star = m is not None and bool(a2.loc[(sc, m), "sig_fold"]); two = star and bool(s1a.loc[(sc, m), "markH"])
        cells.append(bold(s, s == lo) + (" **" if two else " *" if star else ""))
    acc.append(" & ".join([lab, str(int(a2.loc[(sc, "NN"), "units"]))] + cells) + r" \\")
(OUT / "main_accuracy.tex").write_text("\n".join(acc) + "\n")

# detection
t2 = pd.read_csv(DET / "d6_table2_det5.csv").set_index(["comparison", "history"])
grid = pd.read_csv(DET / "d6_proposed_vs_grid.csv").set_index(["comparison", "history"])
d1 = pd.read_csv(DET / "d1_det5.csv").set_index("method"); d1m = pd.read_csv(DET / "d1_mean11.csv").set_index("method")
s1d = pd.read_csv(S1 / "s1_det_cells.csv").set_index(["method", "scenario"])
FIRST = [("IEC curve + B", "IEC"), ("GP + B", "GP"), ("GBM + B", "GBM"), ("NN + B", "NN"), ("DE + B", "DE"), ("LSTM + B", "LSTM"), None,
         ("GP, own scale", "GP-sigma"), ("DE, own scale", "DE-sigma"), None, ("NN + S", "NN-slope"), ("DE + S", "DE-slope"), ("LSTM + S", "LSTM-slope"),
         ("GBM + S", "+GBM+S"), ("PINN + B", "+PINN+B"), ("PINN + S (proposed)", "PINN+S"), None,
         ("AE, residual of reconstructed power", "AE-P"), ("AE, reconstruction error", "AE"), ("IF", "IF")]
rows = []
for e in FIRST:
    if e is None: rows.append(None); continue
    name, key = e
    if key == "PINN+S": vals = [float(d1.loc["PINN+S", KO[h]]) for h in HIST]; star = two = [False] * 6
    elif key.startswith("+"):
        m = key[1:]; vals = [float(d1.loc[m, KO[h]]) for h in HIST]
        star = [grid.loc[(f"PINN+S - {m}", KO[h]), "sig95"] == "*" for h in HIST]; two = [bool(s1d.loc[(m, h), "markH"]) for h in HIST]
    else:
        vals = [float(t2.loc[(f"PINN+S - {key}", KO[h]), "b"]) for h in HIST]
        star = [t2.loc[(f"PINN+S - {key}", KO[h]), "sig95"] == "*" for h in HIST]; two = [bool(s1d.loc[(key, h), "markH"]) for h in HIST]
    rows.append((name, vals, star, two))
best = [max(f"{r[1][j]:.2f}" for r in rows if r) for j in range(6)]
det = []
for r in rows:
    if r is None: det.append(r"\midrule"); continue
    name, vals, star, two = r
    det.append(" & ".join([name] + [bold(f"{v:.2f}", f"{v:.2f}" == best[j]) + (" **" if two[j] else " *" if star[j] else "") for j, v in enumerate(vals)]) + r" \\")
(OUT / "main_detection.tex").write_text("\n".join(det) + "\n")

# model-by-scale grid
d9 = pd.read_csv(DET / "d9_det_preq_derate5.csv").set_index("method"); d9m = pd.read_csv(DET / "d9_det_preq_mean11.csv").set_index("method")
six = lambda df, meth: float(df.loc[meth, [KO[h] for h in HIST]].mean())
GRID_M, GRID_S = ["IEC", "GBM", "NN", "PINN"], [("B", "B"), ("S", "S"), ("C0", "C"), ("BW", "BW"), ("SI", "SI")]
blocks = [("Matched", lambda m: six(d1, m), lambda m: six(d1m, m)), ("Prequential", lambda m: float(d9.loc[m, "6개 이력"]), lambda m: float(d9m.loc[m, "6개 이력"]))]
grd = []
for bi, (lab, f5, f11) in enumerate(blocks):
    tab = {(sl, k, m): None if (m == "IEC" and sk == "SI") else f(f"{m}+{sk}") for sk, sl in GRID_S for k, f in (("5", f5), ("11", f11)) for m in GRID_M}
    top = {(k, m): max(f"{tab[(sl, k, m)]:.2f}" for _, sl in GRID_S if tab[(sl, k, m)] is not None) for k in ("5", "11") for m in GRID_M}
    for i, (sk, sl) in enumerate(GRID_S):
        cells = []
        for k in ("5", "11"):
            for m in GRID_M:
                v = tab[(sl, k, m)]; s = "--" if v is None else f"{v:.2f}"; cells.append(bold(s, v is not None and s == top[(k, m)]))
        grd.append(" & ".join([lab if i == 0 else "", sl] + cells) + r" \\")
    if bi == 0: grd.append(r"\midrule")
(OUT / "main_scale_grid.tex").write_text("\n".join(grd) + "\n")

for title, body in (("accuracy: history, units, IEC, GP, GBM, NN, DE, LSTM, PINN", acc), ("detection of a 5% derating: method, six histories", det),
                    ("scale grid: threshold, scale, 5% derating (IEC, GBM, NN, PINN), mean of the eleven fault settings (IEC, GBM, NN, PINN)", grd)):
    print("== " + title); print("\n".join(body)); print()
print("written", OUT)
