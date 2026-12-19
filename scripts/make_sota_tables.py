"""Table bodies for the comparison with state-of-the-art methods and for the calibration analyses (no hand-typed numbers).
Usage: python -I make_sota_tables.py <sota_dir> <case_events.csv> <out_dir>
Writes sota_acc.tex, sota_det.tex, calib.tex, preq_main.tex, scalecal.tex and, if the result files carry the columns of the analysis without
the turbine-quarters with a sustained field event (EVQ of eval_sota_det.py), evq.tex (rows only) into <out_dir>, and prints the numbers
quoted in the text.
Environment: TAG (suffix of the result files of the main analysis, i.e., its exclusion rule; default: none), SENS (comma-separated
suffixes of the result files of the sensitivity analyses, e.g. "_r0,_r3"; writes sens_acc.tex and sens_det.tex with one panel per suffix).
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
S, EV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
TAG = os.environ.get("TAG", ""); SENS = [x for x in os.environ.get("SENS", "").split(",") if x]
R = 2000.
SC6 = ["w2", "m1", "m3", "m6", "m12", "full"]
NAME = {"w2": "2 weeks", "m1": "1 month", "m3": "3 months", "m6": "6 months", "m12": "12 months", "full": "24 months",
        "lowwind": "Low wind only \\textsuperscript{1}", "summer": "Summer only \\textsuperscript{2}"}
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
def write(name, rows): (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n"); print(f"--- {name}"); print("\n".join(rows))
def mark(vals, sig, fmt, best=min, dag=()):
    """cells of one row: best value in bold, asterisk where the paired difference to the proposed method is significant,
    dagger where the (non-significant) paired difference and the difference of the pooled values differ in sign"""
    b = best(v for v in vals.values() if np.isfinite(v)); out = []
    for k, v in vals.items():
        c = fmt(v); c = f"\\textbf{{{c}}}" if round(v, 6) == round(b, 6) else c
        out.append(c + (" *" if sig.get(k) else "") + (" \\textsuperscript{\\dag}" if k in dag else ""))
    return out

# accuracy
A = pd.read_csv(S / f"sota_acc{TAG}.csv").set_index(["scenario", "config"]).nmae
PA = pd.read_csv(S / f"sota_acc_paired{TAG}.csv"); PA = PA[PA.ref == "PINN-sel"].set_index(["scenario", "config"])
CF = ["M1", "GP", "GBM", "NN", "DE", "LSTM", "PINN-sel"]; rows = []
for s in SC6 + ["lowwind", "summer"]:
    if s == "lowwind": rows.append("\\midrule")
    vals = {c: A[(s, c)] for c in CF}; sig = {c: (PA.loc[(s, c), "lo"] > 0 or PA.loc[(s, c), "hi"] < 0) for c in CF[:-1]}
    dag = [c for c in CF[:-1] if np.sign(PA.loc[(s, c), "delta"]) != np.sign(vals[c] - vals["PINN-sel"])]
    for c in dag: assert not sig[c], (s, c)                           # a significant difference never contradicts the pooled values
    if dag: print("    opposite signs of pooled and paired difference:", s, {c: (round(vals[c] - vals["PINN-sel"], 3), *PA.loc[(s, c), ["delta", "lo", "hi"]].round(3)) for c in dag})
    rows.append(f"{NAME[s]} & {int(PA.loc[(s, 'M1'), 'units'])} & " + " & ".join(mark(vals, sig, f2, dag=dag)) + " \\\\")
write("sota_acc", rows)
for tag in [TAG] + SENS:                                            # hours above the highest wind speed of the training data (quoted in the text)
    ER = pd.read_csv(S / f"sota_env_rows{tag}.csv"); ER = ER[ER.group == "wind_out"]
    for s_ in ("m1", "m3", "m6", "m12"):
        x = ER[ER.scenario == s_].groupby("config")[["n", "abs_sum"]].sum(); u = ER[(ER.scenario == s_) & (ER.config == "PINN-sel")].sort_values("n", ascending=False).iloc[0]
        print(f"    above range{tag} {s_}: {int(x.n.max())} h (largest unit: fold {int(u.fold)} turbine {int(u.turbine)}, {int(u.n)} h)", {c: round(x.loc[c, "abs_sum"] / x.loc[c, "n"] / R * 100, 1) for c in CF})

# detection
D = pd.read_csv(S / f"det_sota{TAG}.csv"); DP = pd.read_csv(S / f"det_sota_paired{TAG}.csv").set_index(["scenario", "fault", "method"])
GROUPS = [("Normal power model with binned scale (B)", [("IEC", "IEC curve"), ("GP", "Gaussian process"), ("GBM", "Gradient boosting"), ("NN", "NN"), ("DE", "Deep ensemble"), ("LSTM", "LSTM")]),
          ("Normal power model with its own predictive scale", [("GP-sigma", "Gaussian process"), ("DE-sigma", "Deep ensemble")]),
          ("Normal power model with slope-based scale (S)", [("NN-slope", "NN"), ("DE-slope", "Deep ensemble"), ("LSTM-slope", "LSTM"), ("PINN", "PINN (proposed)")]),
          ("Detectors without a normal power model", [("AE-P", "Autoencoder, residual of reconstructed power"), ("AE", "Autoencoder, reconstruction error"), ("IF", "Isolation forest")])]
METH = [m for _, g in GROUPS for m, _ in g]; rows = []
for pi, (fl, title) in enumerate((("derate5", "(\\textbf{a}) 5\\% derating"), ("all", "(\\textbf{b}) Mean over the eleven fault settings"))):
    x = D if fl == "all" else D[D.fault == fl]; T = x.pivot_table(index="method", columns="scenario", values="det1").loc[METH, SC6]
    cells = {m: [] for m in METH}
    for s in SC6:
        sig = {m: (DP.loc[(s, fl, m), "lo"] > 0 or DP.loc[(s, fl, m), "hi"] < 0) for m in METH if m != "PINN"}
        for m, c in zip(METH, mark({m: T.loc[m, s] for m in METH}, sig, f2, max)): cells[m].append(c)
    rows += (["\\midrule"] if pi else []) + [f"\\multicolumn{{7}}{{c}}{{{title}}} \\\\", "\\midrule"]
    for gname, g in GROUPS:
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{gname}}}}} \\\\")
        rows += [f"\\quad {lab} & " + " & ".join(cells[m]) + " \\\\" for m, lab in g]
    print(f"    {fl}: rank of the proposed method per history", {s: int((T[s] > T.loc['PINN', s]).sum()) + 1 for s in SC6})
write("sota_det", rows)

# threshold calibration (folds with one year of preceding test quarters)
ev = pd.read_csv(EV, parse_dates=["start", "end"]); q0 = lambda f: pd.Timestamp("2023-07-01") + pd.DateOffset(months=3 * (f - 1))
EVU = {(f, int(e.turbine)) for e in ev.itertuples() for f in range(1, 11) if e.start < q0(f + 1) and e.end >= q0(f)}
print("    turbine-quarters with a sustained event:", sorted(EVU))
PQ = pd.read_csv(S / f"preq_sota{TAG}.csv"); PU = pd.read_csv(S / f"preq_sota_units{TAG}.csv"); PQ, PU = PQ[PQ.fold >= 5], PU[PU.fold >= 5]
assert (PQ.n_prev == 4).all()
PU = PU.assign(event=[(f, t) in EVU for f, t in zip(PU.fold, PU.turbine)])
far = lambda x: x.groupby(["method", "scenario"])[["episodes", "hours"]].sum().pipe(lambda g: g.episodes / g.hours * 1000).unstack()[SC6]
CM = [("IEC", "IEC + B"), ("GBM", "Gradient boosting + B"), ("GP-sigma", "Gaussian process + own scale"), ("NN", "NN + B"), ("NN-slope", "NN + S"), ("LSTM-slope", "LSTM + S"), ("PINN", "PINN + S (proposed)")]
PAN = [("(\\textbf{a}) False alarm episodes per 1000~h, threshold of the validation quarter", far(PU[PU.threshold == "cal"]), f2),
       ("(\\textbf{b}) False alarm episodes per 1000~h, prequential threshold", far(PU[PU.threshold == "preq"]), f2),
       ("(\\textbf{c}) As (b), without the turbine-quarters that contain a sustained event", far(PU[(PU.threshold == "preq") & ~PU.event]), f2),
       ("(\\textbf{d}) Detection rate of a 5\\% derating, prequential threshold", PQ[PQ.threshold == "preq"].pivot_table(index="method", columns="scenario", values="det5")[SC6], f2)]
rows = []
for pi, (title, T, fmt) in enumerate(PAN):
    rows += (["\\midrule"] if pi else []) + [f"\\multicolumn{{7}}{{c}}{{{title}}} \\\\", "\\midrule"]
    rows += [f"{lab} & " + " & ".join(fmt(T.loc[m, s]) for s in SC6) + " \\\\" for m, lab in CM]
    allm = T.loc[[m for m in METH if m in T.index]]; print(f"    panel {pi}: shown methods {T.loc[[m for m, _ in CM]].min().min():.2f}-{T.loc[[m for m, _ in CM]].max().max():.2f}; "
                                                         f"all benchmark methods {allm.min().min():.2f}-{allm.max().max():.2f}; proposed {T.loc['PINN'].min():.2f}-{T.loc['PINN'].max():.2f}")
write("calib", rows)
# compact version for the main text: proposed combination and range of the seven methods above, both thresholds
FA = {k: far(PU[PU.threshold == k]) for k in ("cal", "preq")}; DT = {k: PQ[PQ.threshold == k].pivot_table(index="method", columns="scenario", values="det5")[SC6] for k in ("cal", "preq")}
cm = [m for m, _ in CM]; rng_ = lambda T, s: f"{T.loc[cm, s].min():.2f}--{T.loc[cm, s].max():.2f}"; rows = []
for k, lab in (("cal", "Validation quarter"), ("preq", "Prequential")):
    if k == "preq": rows.append("\\midrule")
    for T, q in ((FA[k], "False alarm episodes per 1000~h"), (DT[k], "Detection rate, 5\\% derating")):
        rows.append(f"{lab if T is FA[k] else ''} & {q} & " + " & ".join(f2(T.loc["PINN", s]) for s in SC6) + " \\\\")
        rows.append(f" & \\quad range of the seven methods & " + " & ".join(rng_(T, s) for s in SC6) + " \\\\")
write("preq_main", rows)
print("    best method at the prequential threshold:", {s: (DT["preq"].loc[cm, s].idxmax(), round(DT["preq"].loc[cm, s].max(), 2)) for s in SC6})
print("    ratio of realized to target false alarm rate: cal", f"{FA['cal'].loc[cm].min().min():.2f}-{FA['cal'].loc[cm].max().max():.2f}", "preq", f"{FA['preq'].loc[cm].min().min():.2f}-{FA['preq'].loc[cm].max().max():.2f}",
      "| proposed: cal", f"{FA['cal'].loc['PINN'].min():.2f}-{FA['cal'].loc['PINN'].max():.2f}", "preq", f"{FA['preq'].loc['PINN'].min():.2f}-{FA['preq'].loc['PINN'].max():.2f}")
h = PU[PU.threshold == "cal"].groupby("event").hours.sum(); print(f"    share of scored hours in event turbine-quarters (folds 5-10, mean over methods): {h[True] / h.sum():.3f}")
x = PU[(PU.threshold == "cal")]; print("    validation-quarter threshold without event turbine-quarters:"); print(far(x[~x.event]).loc[[m for m, _ in CM]].round(2).to_string())
pv = PQ[PQ.threshold == "preq"].pivot_table(index=["scenario", "fold"], columns="method", values="det5"); rng = np.random.default_rng(0)
print("    detection at the prequential threshold, difference to the proposed method (fold bootstrap):")
for m, _ in CM[:-1]:
    out = []
    for s in SC6:
        d = (pv.loc[s, m] - pv.loc[s, "PINN"]).dropna().to_numpy(); b = [rng.choice(d, len(d)).mean() for _ in range(4000)]; lo, hi = np.quantile(b, [.025, .975])
        out.append(f"{d.mean():+.3f}{'*' if lo > 0 or hi < 0 else ' '}")
    print(f"      {m:11s}", " ".join(out))

# calibration of the residual scale (24-month history)
SCALE = pd.read_csv(S / "scale_sota.csv"); SCALE = SCALE[SCALE.scenario == "full"].set_index("scale"); T5 = D[D.fault == "derate5"].pivot_table(index="method", columns="scenario", values="det1")
bins = [f"{b:.1f}" for b in range(3, 10)]
SR = [("PINN binned", "Binned table", "24", "PINN-bin"), ("PINN slope", "Slope-based, Equation~(\\ref{eq:sigma}) (proposed)", "3", "PINN"),
      ("PINN slope+curvature", "Slope-based with curvature term", "4", "PINN-curv"), ("PINN slope+turbulence", "Slope-based with turbulence term, Equation~(\\ref{eq:sigmaturb})", "4", "PINN-turb"),
      None, ("DE predictive", "Deep ensemble, predictive scale", "--", "DE-sigma"), ("GP predictive", "Gaussian process, predictive scale", "--", "GP-sigma")]
rows = []
for r in SR:
    if r is None: rows.append("\\midrule"); continue
    k, lab, npar, m = r; x = SCALE.loc[k]
    rows.append(f"{lab} & {npar} & {x[bins].min():.2f}--{x[bins].max():.2f} & {x['10.0']:.2f} & {x['11.0']:.2f} & {x['12.0']:.2f} & {x['tail3_pct']:.1f} & {T5.loc[m, 'm1']:.2f} & {T5.loc[m, 'full']:.2f} \\\\")
write("scalecal", rows)
PAR = pd.read_csv(S / "scale_sota_pars.csv"); print(PAR.groupby(["scenario", "scale"])[["a", "b", "c"]].median().round(4).to_string())

# matched threshold with and without the turbine-quarters with a sustained field event
SM = [("IEC", "IEC + B"), ("GBM", "Gradient boosting + B"), ("NN", "NN + B"), ("PINN-bin", "PINN + B"), ("GP-sigma", "Gaussian process + own scale"),
      ("NN-slope", "NN + S"), ("DE-slope", "Deep ensemble + S"), ("LSTM-slope", "LSTM + S"), ("PINN", "PINN + S (proposed)")]
def fold_sig(pv, ref="PINN", seed=0, n=20000):
    """significance of the fold-paired difference of every column to the reference (bootstrap over folds)"""
    rng = np.random.default_rng(seed); sig = {}
    for m in pv.columns:
        if m == ref: continue
        d = (pv[m] - pv[ref]).dropna().to_numpy(); b = rng.choice(d, (n, len(d))).mean(1); sig[m] = np.quantile(b, .025) > 0 or np.quantile(b, .975) < 0
    return sig
def stored_sig(dp, s, fl, methods): return {m: (dp.loc[(s, fl, m), "lo"] > 0 or dp.loc[(s, fl, m), "hi"] < 0) for m in methods if m != "PINN"}   # as in the detection table
if "det1x_ne" in D:
    x = D[D.fault == "derate5"]; p = x[x.method == "PINN"]; rows = []
    print("    event turbine-quarters: windows", p.groupby("scenario").n_win.sum().reindex(SC6).to_dict(), "->", p.groupby("scenario").n_win_ne.sum().reindex(SC6).to_dict(),
          "| scored hours (24 months)", int(p[p.scenario == "full"].hours.sum()), "->", int(p[p.scenario == "full"].hours_ne.sum()), "| folds with a changed threshold", sorted(p[p.h1 != p.h1x].fold.unique().tolist()))
    e = x[x.h1 != x.h1x]
    for k in ("far1_ev", "far1_ne", "h1", "h1x"): print(f"    {k} (folds with event turbine-quarters, fold mean):"); print(e.pivot_table(index="method", columns="scenario", values=k).loc[[m for m, _ in SM], SC6].round(2).to_string())
    for pi, (col, title) in enumerate((("det1", "(\\textbf{a}) All windows, threshold matched on all scored hours (as in Table~\\Mref{tab:sota-det})"),
                                       ("det1_ne", "(\\textbf{b}) Windows outside the event turbine-quarters, threshold as in (a)"),
                                       ("det1x_ne", "(\\textbf{c}) Windows outside the event turbine-quarters, threshold matched without them"))):
        cells = {m: [] for m, _ in SM}
        for s in SC6:
            pv = x[x.scenario == s].pivot_table(index="fold", columns="method", values=col)[[m for m, _ in SM]]
            sig = stored_sig(DP, s, "derate5", pv.columns) if col == "det1" else fold_sig(pv)
            for m, c in zip(pv.columns, mark({m: pv[m].mean() for m in pv.columns}, sig, f2, max)): cells[m].append(c)
        rows += (["\\midrule"] if pi else []) + [f"\\multicolumn{{7}}{{c}}{{{title}}} \\\\", "\\midrule"] + [f"{lab} & " + " & ".join(cells[m]) + " \\\\" for m, lab in SM]
        T_ = x.pivot_table(index="method", columns="scenario", values=col).loc[METH, SC6]
        print(f"    {col}: rank of the proposed method among the benchmark methods", {s: int((T_[s] > T_.loc['PINN', s]).sum()) + 1 for s in SC6})
    g = x.groupby(["method", "scenario"])[["det1_ne", "det1x_ne"]].mean(); print("    c - b:"); print((g.det1x_ne - g.det1_ne).unstack().loc[[m for m, _ in SM], SC6].round(2).to_string())
    write("evq", rows)

# sensitivity to the exclusion rule (one panel per suffix in SENS)
STITLE = {"_r0": "All admitted units, including those without operating data in the training window", "_r3": "Without turbine T5"}
if SENS:
    ra, rd = [], []
    for pi, tag in enumerate(SENS):
        title = f"(\\textbf{{{'abcd'[pi]}}}) {STITLE.get(tag, tag)}"
        A = pd.read_csv(S / f"sota_acc{tag}.csv").set_index(["scenario", "config"]).nmae; PA = pd.read_csv(S / f"sota_acc_paired{tag}.csv")
        PN = PA[PA.ref == "NN"].set_index(["scenario", "config"]); PA = PA[PA.ref == "PINN-sel"].set_index(["scenario", "config"])
        ra += (["\\midrule"] if pi else []) + [f"\\multicolumn{{10}}{{c}}{{{title}}} \\\\", "\\midrule"]
        for s in SC6:
            vals = {c: A[(s, c)] for c in CF}; sig = {c: (PA.loc[(s, c), "lo"] > 0 or PA.loc[(s, c), "hi"] < 0) for c in CF[:-1]}
            dag = [c for c in CF[:-1] if np.sign(PA.loc[(s, c), "delta"]) != np.sign(vals[c] - vals["PINN-sel"])]; assert not any(sig[c] for c in dag), (tag, s, dag)
            a = PA.loc[(s, "NN")]; sg = lambda v: ("+" if round(v, 2) > 0 else "$-$" if round(v, 2) < 0 else "") + f"{abs(round(v, 2)):.2f}"
            ra.append(f"{NAME[s]} & {int(PA.loc[(s, 'M1'), 'units'])} & " + " & ".join(mark(vals, sig, f2, dag=dag)) + f" & {sg(a.delta)} [{sg(a.lo)}, {sg(a.hi)}]{' *' if a.lo > 0 or a.hi < 0 else ''} \\\\")
        Dt = pd.read_csv(S / f"det_sota{tag}.csv"); x = Dt[Dt.fault == "derate5"]; cells = {m: [] for m, _ in SM}; dps = pd.read_csv(S / f"det_sota_paired{tag}.csv").set_index(["scenario", "fault", "method"])
        for s in SC6:
            pv = x[x.scenario == s].pivot_table(index="fold", columns="method", values="det1")[[m for m, _ in SM]]; assert np.allclose(pv.mean(), [dps.loc[(s, "derate5", m), "det"] if m != "PINN" else dps.loc[(s, "derate5", "GBM"), "ref"] for m in pv.columns])
            for m, c in zip(pv.columns, mark({m: pv[m].mean() for m in pv.columns}, stored_sig(dps, s, "derate5", pv.columns), f2, max)): cells[m].append(c)
            g_ = dps.loc[(s, "derate5", "GBM")]; print(f"    {tag} {s}: GBM - proposed {g_.delta:+.3f} [{g_.lo:+.3f}, {g_.hi:+.3f}]")
        rd += (["\\midrule"] if pi else []) + [f"\\multicolumn{{7}}{{c}}{{{title}}} \\\\", "\\midrule"] + [f"{lab} & " + " & ".join(cells[m]) + " \\\\" for m, lab in SM]
        T_ = x.pivot_table(index="method", columns="scenario", values="det1").loc[METH, SC6]
        print(f"    {tag}: rank of the proposed method", {s: int((T_[s] > T_.loc['PINN', s]).sum()) + 1 for s in SC6}, "| scenarios with values equal to the main analysis:",
              [s for s in SC6 if np.allclose(T_[s], D[D.fault == "derate5"].pivot_table(index="method", columns="scenario", values="det1").loc[METH, s])])
        all_ = Dt.pivot_table(index="method", columns="scenario", values="det1").loc[["IEC", "GBM", "NN-slope", "PINN"], SC6]; print(f"    {tag}: mean over the eleven fault settings"); print(all_.round(2).to_string())
    write("sens_acc", ra); write("sens_det", rd)
