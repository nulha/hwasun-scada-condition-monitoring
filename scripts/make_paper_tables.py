"""Table bodies for the manuscript, generated from the v3 result files (no hand-typed numbers).
Usage: python -I make_paper_tables.py <v3_dir> <out_dir>
Environment: TAG (suffix of the result files, i.e., the exclusion rule of the evaluation; default: none).
Writes one <name>.tex per table (rows only, booktabs rules included) into <out_dir>.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
V, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); TAG = os.environ.get("TAG", "")
SC6 = ["w2", "m1", "m3", "m6", "m12", "full"]
NAME = {"w2": "2 weeks", "m1": "1 month", "m3": "3 months", "m6": "6 months", "m12": "12 months", "full": "24 months",
        "lowwind": "Low wind only \\textsuperscript{1}", "summer": "Summer only \\textsuperscript{2}"}
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
def sgn(x, nd=2):
    x = round(float(x), nd)
    return ("+" if x > 0 else "$-$" if x < 0 else "") + f"{abs(x):.{nd}f}"
def ci(d, lo, hi, nd=2):
    star = " *" if (lo > 0 or hi < 0) else ""
    return f"{sgn(d, nd)} [{sgn(lo, nd)}, {sgn(hi, nd)}]{star}"
def write(name, rows): (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n"); print(f"--- {name}"); print("\n".join(rows))

# accuracy by training history
A = pd.read_csv(V / f"acc_v3{TAG}.csv").set_index(["scenario", "config"]); PA = pd.read_csv(V / f"acc_v3_paired{TAG}.csv").set_index(["scenario", "config", "ref"])
rows = []
for s in SC6 + ["lowwind", "summer"]:
    if s == "lowwind": rows.append("\\midrule")
    v = {c: A.loc[(s, c), "nmae"] for c in ("M1", "NN", "PINN-sel")}; best = min(v, key=v.get)
    cell = lambda c: f"\\textbf{{{f2(v[c])}}}" if c == best else f2(v[c])
    a, b = PA.loc[(s, "PINN-sel", "NN")], PA.loc[(s, "PINN-sel", "M1")]
    rows.append(f"{NAME[s]} & {int(a.units)} & {cell('M1')} & {cell('NN')} & {cell('PINN-sel')} & {ci(a.delta, a.lo, a.hi)} & {ci(b.delta, b.lo, b.hi)} \\\\")
write("acc", rows)

# controls and term ablations (1 month, low wind)
C = pd.read_csv(V / f"ctrl_v3{TAG}.csv").set_index(["scenario", "config", "ref"])
CT = [("PINNspec(b=0.1)", "PINN, all terms ($\\beta = 0.1$)"), None,
      ("NN", "NN (no physics terms)"), ("NN_wd1e-3", "NN, weight decay $\\times 10$"), ("NN_wd1e-2", "NN, weight decay $\\times 100$"),
      ("MONO(b=0.1)", "NN + monotonicity term only"), ("GBM-mono", "Monotone gradient boosting"), ("M1", "IEC binned curve"), None,
      ("spec-density", "PINN without density scaling"), ("spec-rated", "PINN without rated invariance"), ("spec-mono", "PINN without monotonicity"),
      ("spec-betz", "PINN without Betz bound"), ("spec-level", "PINN without rated-level prior"),
      ("spec_levelonly", "Rated-level prior only"), ("spec_densityonly", "Density scaling only")]
rows = []
for it in CT:
    if it is None: rows.append("\\midrule"); continue
    c, lab = it; cells = []
    for s in ("m1", "lowwind"):
        n = A.loc[(s, c), "nmae"]
        if c == "PINNspec(b=0.1)": cells += [f2(n), "(reference)"]
        else: r = C.loc[(s, c, "PINNspec(b=0.1)")]; cells += [f2(n), ci(r.delta, r.lo, r.hi)]
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
write("ctrl", rows)

# beta-selection strategies
S = pd.read_csv(V / f"sel_v3{TAG}.csv").set_index(["strategy", "scenario"]).nmae
ST = [("NN", "No physics terms ($\\beta = 0$)"), ("fixed:0.03", "Fixed $\\beta = 0.03$"), ("fixed:0.1", "Fixed $\\beta = 0.1$"),
      ("fixed:0.3", "Fixed $\\beta = 0.3$"), ("fixed:1", "Fixed $\\beta = 1$"), None,
      ("envelope, farm", "Envelope hold-out, farm level (proposed)"), ("envelope, turbine", "Envelope hold-out, per turbine"),
      ("in-range, farm", "In-range validation, farm level"), ("in-range, turbine", "In-range validation, per turbine"), None,
      ("oracle, farm", "Oracle (test error), farm level")]
rows = []
for it in ST:
    if it is None: rows.append("\\midrule"); continue
    k, lab = it; val = (lambda s: A.loc[(s, f"PINNspec(b={k[6:]})"), "nmae"]) if k.startswith("fixed:") else (lambda s: S[(k, s)])
    rows.append(f"{lab} & " + " & ".join(f2(val(s)) for s in SC6 + ["lowwind", "summer"]) + " \\\\")
write("sel", rows)

# training-envelope groups
ER = pd.read_csv(V / f"extrap_rows_v3{TAG}.csv"); EP = pd.read_csv(V / f"extrap_v3{TAG}.csv").set_index(["scenario", "group", "config"])
tot = ER[ER.config == "NN"].groupby("scenario").n.sum(); sh = ER[ER.config == "NN"].groupby(["scenario", "group"]).n.sum()
nm = ER.groupby(["scenario", "group", "config"]).apply(lambda g: g.abs_sum.sum() / max(g.n.sum(), 1) / 2000 * 100, include_groups=False)
GN = {"inside": "Inside", "rho_out": "Density outside", "wind_out": "Wind speed above"}
rows = []
for s, groups in (("m1", ("inside", "rho_out", "wind_out")), ("m3", ("inside", "rho_out")), ("m6", ("inside", "rho_out")), ("m12", ("inside",))):
    for k, g in enumerate(groups):
        r = EP.loc[(s, g, "PINN-sel")]
        rows.append(f"{NAME[s] if k == 0 else ''} & {GN[g]} & {sh[(s, g)] / tot[s] * 100:.1f} & {f2(nm[(s, g, 'M1')])} & {f2(nm[(s, g, 'NN')])} & {f2(nm[(s, g, 'PINN-sel')])} & "
                    f"{ci(r.delta_vs_NN, r.lo, r.hi)} & {int(r.units)} \\\\")
    if s != "m12": rows.append("\\midrule")
write("env", rows)

# detection by fault (1 month, 24 months)
D = pd.read_csv(V / f"det_v3{TAG}.csv"); D["method"] = D.config + "+" + D.scale
pv = D.pivot_table(index=["scenario", "method"], columns="fault", values="det1")
FL = [("derate3", "Derating 3\\%"), ("derate5", "Derating 5\\%"), ("derate10", "Derating 10\\%"), None,
      ("cap95", "Power cap at 95\\% of rated"), ("cap90", "Power cap at 90\\% of rated"), ("cap85", "Power cap at 85\\% of rated"), None,
      ("anemo0.3", "Anemometer bias +0.3 m/s"), ("anemo0.5", "Anemometer bias +0.5 m/s"), ("anemo1.0", "Anemometer bias +1.0 m/s"), None,
      ("yaw10", "Yaw misalignment 10$^\\circ$"), ("yaw20", "Yaw misalignment 20$^\\circ$")]
rows = []
for it in FL:
    if it is None: rows.append("\\midrule"); continue
    k, lab = it; cells = []
    for s in ("m1", "full"):
        a, b = pv.loc[(s, "NN+binned"), k], pv.loc[(s, "PINN-sel+physics"), k]; cells += [f2(a), f2(b), sgn(b - a)]
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
write("det", rows)

# paired differences for 5 % derating against the three references, all training histories
DP = pd.read_csv(V / f"det_v3_paired{TAG}.csv").set_index(["scenario", "ref", "metric"])
fr = D[D.fault == "derate5"].pivot_table(index="method", columns="scenario", values="far_cal")
rows = []
for s in SC6:
    a = DP.loc[(s, "NN+binned", "det1:derate5")]
    cells = [f2(DP.loc[(s, "M1+binned", "det1:derate5")].b), f2(a.b), f2(DP.loc[(s, "NN+physics", "det1:derate5")].b), f2(a.a)]
    cells += [ci(*DP.loc[(s, r, "det1:derate5"), ["delta", "lo", "hi"]], nd=3) for r in ("NN+binned", "NN+physics")]
    rows.append(f"{NAME[s]} & " + " & ".join(cells) + " \\\\")
write("det5", rows)
rows = [f"{lab} & " + " & ".join(f2(fr.loc[m, s]) for s in SC6) + " \\\\" for m, lab in
        (("M1+binned", "IEC + binned scale"), ("NN+binned", "NN + binned scale"), ("NN+physics", "NN + slope-based scale"), ("PINN-sel+physics", "PINN + slope-based scale (proposed)"))]
write("farcal", rows)

# cross-turbine / accumulation ablation (pooled over scenarios and folds)
AB = pd.read_csv(V / f"abl_v3{TAG}.csv"); AB["variant"] = AB.score + "+" + AB.temporal
pvA = AB.pivot_table(index="variant", columns="fault", values="det1"); frA = AB[AB.fault == "derate5"].groupby("variant").far_cal.mean()
rows = []
for k, lab in (("own+INST", "Single turbine, instantaneous"), ("own+EWMA", "Single turbine, EWMA"), ("cross+INST", "Cross-turbine, instantaneous"),
               ("cross+CUSUM", "Cross-turbine, CUSUM"), ("cross+EWMA", "Cross-turbine, EWMA (proposed)")):
    rows.append(f"{lab} & " + " & ".join(f2(pvA.loc[k, c]) for c in ("derate3", "derate5", "derate10", "cap90", "anemo0.5", "yaw20")) + f" & {f2(frA[k])} \\\\")
write("abl", rows)

# attribution accuracy
T = pd.read_csv(V / f"att_v3_paired{TAG}.csv"); T = T[T.ref == "NN"].set_index(["scenario", "subset"])
rows = []
for s in SC6 + ["all"]:
    if s == "all": rows.append("\\midrule")
    a, d = T.loc[(s, "all windows")], T.loc[(s, "detected")]
    rows.append(f"{NAME.get(s, 'All histories pooled')} & {f2(a.refv)} & {f2(a.sel)} & {ci(a.delta, a.lo, a.hi, 3)} & {f2(d.refv)} & {f2(d.sel)} & {ci(d.delta, d.lo, d.hi, 3)} \\\\")
write("att", rows)
