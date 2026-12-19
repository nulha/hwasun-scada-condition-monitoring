"""Static figures for the manuscript. Usage: python -I make_paper_figs.py <work_dir> <out_dir> [fig numbers ...]
Reads the v3 result tables (work/v3), the stored predictions and the field case-study output (work/paper)."""
import sys, os, math, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pirm_lib as L

W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); V3 = W / "v3"; ONLY = set(sys.argv[3:]); TAG = os.environ.get("TAG", "")   # TAG: suffix of the result files (exclusion rule)
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "lines.linewidth": 1.6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False, "mathtext.fontset": "dejavusans",
    "hatch.linewidth": .5, "figure.dpi": 150})
R = L.R
SCEN6 = ["w2", "m1", "m3", "m6", "m12", "full"]; LAB6 = ["2 wk", "1 mo", "3 mo", "6 mo", "12 mo", "24 mo"]

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=.02)
    plt.close(fig); print("wrote", name)

def tag(ax, s, x=-.02, y=1.04, **kw):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom", **kw)

def want(k): return not ONLY or str(k) in ONLY

_S = _P = _SEL = None
def slim():
    global _S
    if _S is None: _S = pd.read_pickle(W / "slim.pkl")
    return _S
def preds():
    global _P, _SEL
    if _P is None:
        _P = pickle.load(open(V3 / "v3_preds.pkl", "rb")); _SEL = pickle.load(open(V3 / f"sel_map{TAG}.pkl", "rb"))["envelope"]
    return _P, _SEL

# fig 1: framework
def fig1():
    fig = plt.figure(figsize=(7.1, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    def box(x, y, w, h, head, lines, col, num=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=col, lw=1.0))
        ax.add_patch(FancyBboxPatch((x, y + h - 4.6), w, 4.6, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=col, lw=1.0))
        ax.add_patch(Rectangle((x, y + h - 4.6), w, 2.0, fc=col, ec="none"))
        ax.text(x + 1.4, y + h - 2.3, (f"{num}  " if num else "") + head, color="white", fontweight="bold", fontsize=7.6, va="center")
        yy = y + h - 7.4
        for ln in lines:
            ax.text(x + 1.4, yy, ln, fontsize=6.9, va="center", color=INK); yy -= 3.25
    def arrow(x0, y0, x1, y1, **kw):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9, **kw))
    w, h, gap = 30.5, 21.5, 4.25; xs = [0, w + gap, 2 * (w + gap)]; y1, y0 = 27.5, 1.0
    box(xs[0], y1, w, h, "Inputs (hourly, eight turbines)", [
        "SCADA: wind speed $v$, active power $P$",
        "NWP context $\\mathbf{c}$: wind direction, shear,",
        "boundary-layer height, regional spread",
        "NWP air density $\\rho$",
        "Constants: rated power, rotor area"], INK2)
    box(xs[1], y1, w, h, "Physics-informed normal model", [
        "Per-turbine network: $\\hat{P} = P_{r}\\,g(v)\\,f_{\\theta}(v,\\rho,\\mathbf{c})$",
        "Loss: $\\mathcal{L}_{\\mathrm{data}} + \\beta\\,\\mathcal{L}_{\\mathrm{phys}}$ (collocation points)",
        "Density scaling, rated invariance,",
        "rated level, monotonicity, Betz bound",
        "$\\beta$ selected by envelope hold-out"], BLUE, "1")
    box(xs[2], y1, w, h, "Residual standardization", [
        "Residual: $r = P - \\hat{P}$",
        "Scale from the model slope:",
        "$\\sigma(v) = \\sqrt{a^{2} + (b\\,\\partial\\hat{P}/\\partial v)^{2}}$",
        "Standardized: $z = (r - m)\\,/\\,(1.4826\\,\\ln 2\\;\\sigma)$",
        "$m, a, b$ fitted on the validation quarter"], BLUE, "2")
    box(xs[0], y0, w, h, "Cross-turbine consistency", [
        "Turbine channel:",
        "$d_{i} = z_{i} - \\mathrm{median}_{j \\neq i}\\; z_{j}$,   $s_{i} = d_{i}\\,/\\,\\hat{\\sigma}_{d}$",       # as in Equation (5)
        "Farm channel:",
        "$s_{\\mathrm{farm}}$: standardized $\\mathrm{median}_{i}\\; z_{i}$",
        "Removes weather-driven common mode"], BLUE, "3")
    box(xs[1], y0, w, h, "Temporal accumulation", [
        "EWMA: $E_{t} = \\lambda s_{t} + (1-\\lambda)E_{t-1}$, $\\lambda = 0.05$",
        "Alarm when $Q_{t} \\propto |E_{t}|$ exceeds threshold $h$",
        "$h$ calibrated to one false alarm episode",
        "per 1000 scored hours",
        "Alarms within 24 h merged into episodes"], BLUE, "4")
    box(xs[2], y0, w, h, "Outputs for maintenance planning", [
        "Turbine- and farm-level alarm episodes",
        "Signature attribution of the residual:",
        "proportional / wind-speed-related / cap",
        "Estimated magnitude of the deviation",
        "Rule labels: not used as ground truth"], INK2)
    for k in (0, 1): arrow(xs[k] + w + .5, y1 + h / 2, xs[k + 1] - .5, y1 + h / 2)
    for k in (0, 1): arrow(xs[k] + w + .5, y0 + h / 2, xs[k + 1] - .5, y0 + h / 2)
    # elbow from box 2 (top right) down to box 3 (bottom left)
    xm = xs[2] + w / 2; ym = (y1 + y0 + h) / 2
    ax.plot([xm, xm, xs[0] + w / 2], [y1 - .4, ym, ym], color=INK2, lw=1.0, solid_capstyle="butt")
    arrow(xs[0] + w / 2, ym, xs[0] + w / 2, y0 + h + .5)
    save(fig, "fig01_framework")

# fig 2: data, density seasonality, folds
def fig2():
    S = slim(); fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw=dict(width_ratios=[1.15, .95, 1.2], wspace=.36))
    ax = axs[0]; T = 4
    d = S[(S.turbine_id == T) & (S.split == "test")].drop_duplicates("datetime")
    for lab, col, a, s_, name in (("NORMAL", MUTED, .22, 1.6, "Normal"), ("CUTIN_ANOMALY", YELLOW, .8, 3, "Type 1"), ("ABNORMAL_DATA", VIOLET, .9, 4, "Type 3")):
        g = d[d.final_label == lab]; ax.scatter(g.wind_speed_mps, g.power_kw, s=s_, c=col, alpha=a, lw=0, rasterized=True, label=f"{name} ({len(g) / len(d) * 100:.1f}%)")
    ax.set_xlim(0, 25); ax.set_ylim(-60, 2150); ax.set_xlabel("Nacelle wind speed (m/s)"); ax.set_ylabel("Active power (kW)")
    lg = ax.legend(loc="lower right", handletextpad=.2, borderaxespad=.2, markerscale=2.2)
    for h_ in lg.legend_handles: h_.set_alpha(1)
    tag(ax, "a", x=-.16)
    ax = axs[1]; dd = S[S.split == "test"].drop_duplicates("datetime"); dd = dd.assign(m=dd.datetime.dt.month)
    q = dd.groupby("m").air_density_kgm3.quantile([.05, .5, .95]).unstack()
    ax.fill_between(q.index, q[.05], q[.95], color=BASE, alpha=.55, lw=0, label="5th–95th percentile"); ax.plot(q.index, q[.5], color=INK, marker="o", ms=3, lw=1.4, label="Median")
    ax.axhline(1.225, color=MUTED, lw=.8, ls=(0, (4, 3))); ax.text(7.5, 1.2265, "standard 1.225", fontsize=7, color=INK2, ha="center", va="bottom")
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_xlabel("Month"); ax.set_ylabel("Air density (kg/m$^3$)"); ax.set_xlim(.6, 12.4)
    ax.set_ylim(1.085, 1.29); ax.legend(loc="lower left", borderaxespad=.3); tag(ax, "b", x=-.2)
    ax = axs[2]; cols = {"train": BASE, "validation": YELLOW, "test": BLUE}
    for f in range(1, 11):
        g = S[S.fold == f].groupby("split").datetime.agg(["min", "max"])
        for sp in ("train", "validation", "test"):
            a, b = mpl.dates.date2num(g.loc[sp, "min"]), mpl.dates.date2num(g.loc[sp, "max"]); ax.barh(f, b - a, left=a, height=.62, color=cols[sp], lw=0)
    ax.xaxis_date(); ax.xaxis.set_major_locator(mpl.dates.YearLocator()); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax.set_yticks(range(1, 11)); ax.invert_yaxis(); ax.set_ylabel("Fold"); ax.set_xlabel("Year"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(fc=cols["train"], label="Train 24 mo"), Patch(fc=cols["validation"], label="Val. 3 mo"), Patch(fc=cols["test"], label="Test 3 mo")],
              loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, borderaxespad=.2, handlelength=1.0, columnspacing=.8, handletextpad=.3, fontsize=6.9)
    tag(ax, "c", x=-.12, y=1.12)
    save(fig, "fig02_data")

# fig 3: accuracy vs training length, paired differences
def fig3():
    a = pd.read_csv(V3 / f"acc_v3{TAG}.csv").pivot_table(index="config", columns="scenario", values="nmae"); p = pd.read_csv(V3 / f"acc_v3_paired{TAG}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.42))
    ax = axs[0]; x = np.arange(6)
    ser = [("M1", "IEC binned curve", AQUA, "s", "-", AQUA), ("NN", "Unconstrained NN", ORANGE, "o", "-", ORANGE),
           ("PINN-sel", "PINN (proposed)", BLUE, "D", "-", BLUE), ("PINNspec-IEC(b=0.1)", "PINN + IEC anchor", BLUE, "D", (0, (3, 2)), "white")]
    for cfg, name, col, mk, ls, mfc in ser:
        y = a.loc[cfg, SCEN6].to_numpy(float); ax.plot(x, y, color=col, marker=mk, ms=4.6, ls=ls, mfc=mfc, mec=col, mew=1.1, label=name, lw=1.6, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(LAB6); ax.set_xlabel("Length of training history"); ax.set_ylabel("NMAE (% of rated power)"); ax.set_ylim(0, 10); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", borderaxespad=.2); tag(ax, "a", x=-.1, y=1.1)
    ax = axs[1]; sc = ["w2", "m1", "m3", "m6", "m12", "full", "lowwind", "summer"]; lab = LAB6 + ["Low wind\n→ high wind", "Summer\n→ winter"]
    q = p[(p.config == "PINN-sel") & (p.ref == "NN")].set_index("scenario").loc[sc]; y = np.arange(len(sc))[::-1]
    ax.axvline(0, color=INK2, lw=.8)
    sig = (q.hi < 0) | (q.lo > 0)
    ax.errorbar(q.delta, y, xerr=[q.delta - q.lo, q.hi - q.delta], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.2, capthick=1.1, zorder=2)
    ax.scatter(q.delta[sig.to_numpy()], y[sig.to_numpy()], s=26, c=BLUE, edgecolors=BLUE, lw=1.1, zorder=3)
    ax.scatter(q.delta[~sig.to_numpy()], y[~sig.to_numpy()], s=26, c="white", edgecolors=BLUE, lw=1.1, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlabel("NMAE difference, PINN − NN (percentage points)"); ax.set_xlim(-5.6, 1.4); ax.grid(axis="y", visible=False)
    ax.axhline(1.5, color=GRID, lw=.8)
    ax.text(.0, 1.02, "← PINN better", transform=ax.transAxes, fontsize=7.2, color=INK2, ha="left", va="bottom"); ax.text(1.0, 1.02, "NN better →", transform=ax.transAxes, fontsize=7.2, color=INK2, ha="right", va="bottom")
    ax.set_ylim(-.6, 7.6)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=BLUE, ms=5, label="95% CI excludes 0"), Line2D([], [], marker="o", ls="none", mfc="white", mec=BLUE, ms=5, label="95% CI includes 0")],
              loc="lower left", borderaxespad=.2, handletextpad=.2)
    tag(ax, "b", x=-.2, y=1.1)
    save(fig, "fig03_accuracy")

# fig 4: behaviour outside the training envelope
def fig4():
    S = slim(); P, SEL = preds()
    # (a) example unit = fold-turbine with the median NN-minus-PINN error difference in the low-wind scenario
    rows = []
    for f in range(1, 11):
        for t in range(1, 9):
            d = S[(S.fold == f) & (S.turbine_id == t) & (S.split == "test") & S.is_normal & (S.wind_speed_mps > 10) & (S.wind_speed_mps <= 25)]
            if len(d) < 150: continue
            e = {}
            for cfg in ("NN", SEL[("lowwind", f)]):
                r = P.get((f, t, "lowwind", cfg))
                if r is None: break
                pr = pd.Series(r[1], index=pd.DatetimeIndex(r[0])); pr = pr[~pr.index.duplicated()].reindex(d.datetime).to_numpy()
                e[cfg] = np.nanmean(np.abs(d.power_kw.to_numpy() - pr)) / R * 100
            if len(e) == 2: rows.append((f, t, e["NN"] - e[SEL[("lowwind", f)]], len(d)))
    U = pd.DataFrame(rows, columns=["fold", "turbine", "diff", "n"]).sort_values("diff").reset_index(drop=True); f, t = map(int, U.iloc[len(U) // 2][["fold", "turbine"]])
    print("fig4 example unit: fold", f, "turbine", t, "diff", round(U.iloc[len(U) // 2]["diff"], 2), "of", len(U), "units; median", round(U["diff"].median(), 2))
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=.38))
    ax = axs[0]; d = S[(S.fold == f) & (S.turbine_id == t) & (S.split == "test") & S.is_normal & S.wind_speed_mps.between(3.5, 25)]
    ax.scatter(d.wind_speed_mps, d.power_kw, s=2.2, c=MUTED, alpha=.3, lw=0, rasterized=True, label="Observed (test)")
    for cfg, name, col, ls in (("M1", "IEC binned curve", AQUA, "-"), ("NN", "Unconstrained NN", ORANGE, "-"), (SEL[("lowwind", f)], "PINN (proposed)", BLUE, "-")):
        r = P[(f, t, "lowwind", cfg)]; pr = pd.Series(r[1], index=pd.DatetimeIndex(r[0])); pr = pr[~pr.index.duplicated()].reindex(d.datetime).to_numpy()
        g = pd.DataFrame({"v": d.wind_speed_mps.to_numpy(), "p": pr}).dropna(); b = g.groupby(np.floor(g.v / .5)).p.agg(["median", "size"]); b = b[b["size"] >= 3]
        ax.plot((b.index + .5) * .5, b["median"], color=col, ls=ls, lw=1.7, label=name, zorder=3)
    ax.axvspan(10, 25, color=BASE, alpha=.22, lw=0, zorder=0); ax.axvline(10, color=INK2, lw=.8, ls=(0, (4, 3)))
    ax.text(10.4, 760, "not seen in training\n(v > 10 m/s)", fontsize=7, color=INK2, va="bottom")
    ax.set_xlim(3.5, 20); ax.set_ylim(0, 2250); ax.set_xlabel("Nacelle wind speed (m/s)"); ax.set_ylabel("Active power (kW)")
    ax.legend(loc="lower right", borderaxespad=.3, handlelength=1.4, markerscale=2.5); tag(ax, "a", x=-.15)
    e = pd.read_csv(V3 / f"extrap_rows_v3{TAG}.csv"); g = e.groupby(["scenario", "group", "config"])[["n", "abs_sum"]].sum(); g["nmae"] = g.abs_sum / g.n / R * 100
    ser = [("M1", "IEC binned curve", AQUA), ("NN", "Unconstrained NN", ORANGE), ("PINN-sel", "PINN (proposed)", BLUE)]
    def bars(ax, cats, labels, ylab, ymax, fmt="{:.1f}"):
        x = np.arange(len(cats)); bw = .25
        for k, (cfg, name, col) in enumerate(ser):
            y = [g.loc[(s, grp, cfg), "nmae"] for s, grp in cats]; xx = x + (k - 1) * (bw + .02)
            ax.bar(xx, y, bw, color=col, lw=0, label=name)
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel(ylab); ax.set_ylim(0, ymax); ax.grid(axis="x", visible=False)
    bars(axs[1], [("m1", "inside"), ("m1", "rho_out"), ("m3", "inside"), ("m3", "rho_out")], ["inside", "outside", "inside", "outside"], "NMAE (% of rated power)", 9.4)
    axs[1].tick_params(axis="x", labelsize=7); axs[1].set_xlabel("Air density relative to training range", labelpad=13)
    for xc, t_ in ((.5, "1 month"), (2.5, "3 months")): axs[1].text(xc, -.115, t_, transform=axs[1].get_xaxis_transform(), ha="center", va="top", fontsize=7.2, color=INK2)
    axs[1].axvline(1.5, color=GRID, lw=.8); axs[1].legend(loc="upper right", borderaxespad=.1, handlelength=1.1); tag(axs[1], "b", x=-.17)
    bars(axs[2], [("w2", "wind_out"), ("m1", "wind_out"), ("m3", "wind_out"), ("m6", "wind_out"), ("m12", "wind_out")], ["2 wk", "1 mo", "3 mo", "6 mo", "12 mo"], "NMAE (% of rated power)", 46, "{:.0f}")
    axs[2].tick_params(axis="x", labelsize=6.6); axs[2].set_xlabel("Length of training history"); tag(axs[2], "c", x=-.17)
    axs[2].text(.98, .97, "wind speed above the\ntraining maximum", transform=axs[2].transAxes, ha="right", va="top", fontsize=7.2, color=INK2)
    print(g.nmae.unstack("config").round(2).to_string())
    sh = e[e.config == "NN"].groupby(["scenario", "group"]).n.sum().unstack(); print((sh.div(sh.sum(1), axis=0) * 100).round(1).to_string())
    save(fig, "fig04_envelope")

# fig 5: residual spread and the slope-based scale
def fig5():
    import eval_v3_det as E
    E.W, E.V = W, V3; E.init(); rows = []
    for f in range(1, 11):
        G = E.fold_grids(f); V_, T_ = G["validation"], G["test"]
        PV, PT = E.pgrid(f, "full", "PINN-sel", V_["times"], 1), E.pgrid(f, "full", "PINN-sel", T_["times"], 1)
        SV, ST = E.pgrid(f, "full", "PINN-sel", V_["times"], 2), E.pgrid(f, "full", "PINN-sel", T_["times"], 2)
        okV = V_["normal"] & (V_["v"] >= 3.5) & (V_["v"] <= 25) & np.isfinite(PV) & np.isfinite(SV)
        okT = T_["normal"] & (T_["v"] >= 3.5) & (T_["v"] <= 25) & np.isfinite(PT) & np.isfinite(ST)
        pars = L.fit_physics_scale(V_["P"] - PV, SV, okV); mu, sg = L.binned_scales(V_["P"] - PV, V_["v"], okV); pa = np.array(pars, dtype=float)
        zp = L.z_physics(T_["P"] - PT, ST, okT, pars); zb = L.z_binned(T_["P"] - PT, T_["v"], okT, mu, sg)
        bT = np.clip(np.digitize(np.nan_to_num(T_["v"]), L.EDGES) - 1, 0, len(L.EDGES) - 2)
        sig = 1.4826 * np.log(2) * np.sqrt(pa[:, 1:2] ** 2 + (pa[:, 2:3] * np.abs(np.nan_to_num(ST))) ** 2)
        for i in range(8):
            m = okT[i]
            rows.append(pd.DataFrame({"v": T_["v"][i][m], "r": (T_["P"][i] - PT[i])[m], "slope": np.abs(ST[i][m]), "sig": sig[i][m], "zp": zp[i][m], "zb": zb[i][m],
                                      "sgb": np.take_along_axis(sg[i:i + 1], bT[i:i + 1], 1)[0][m], "fold": f, "turbine": i + 1}))
    D = pd.concat(rows, ignore_index=True); D["b"] = np.floor(D.v); rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    u = D.groupby(["fold", "turbine", "b"]).agg(n=("r", "size"), emp=("r", rs), zp=("zp", rs), zb=("zb", rs)); u = u[u.n >= 30]
    g = u.groupby("b").agg(units=("n", "size"), emp=("emp", "median"), zp=("zp", "median"), zb=("zb", "median"))
    g = g.join(D.groupby("b").agg(n=("r", "size"), sig=("sig", "median"), sgb=("sgb", "median"), slope=("slope", "median")))
    g = g[g.units >= 10]; x = g.index + .5; print(g.round(2).to_string())
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3), gridspec_kw=dict(wspace=.42))
    ax = axs[0]; ax.plot(x, g.slope, color=BLUE, marker="D", ms=3.8); ax.set_xlabel("Nacelle wind speed (m/s)"); ax.set_ylabel("Model slope $|\\partial\\hat{P}/\\partial v|$ (kW per m/s)")
    ax.set_ylim(0, 340); ax.set_xlim(3, 13); ax.set_xticks([4, 6, 8, 10, 12]); tag(ax, "a", x=-.17)
    ax = axs[1]
    ax.plot(x, g.emp, color=INK, marker="o", ms=3.8, lw=1.4, label="Test residuals")
    ax.plot(x, g.sig, color=BLUE, marker="D", ms=3.8, label="Slope-based scale")
    ax.plot(x, g.sgb, color=ORANGE, marker="s", ms=3.6, ls=(0, (3, 2)), mfc="white", mew=1.1, label="Binned scale")
    ax.set_xlabel("Nacelle wind speed (m/s)"); ax.set_ylabel("Robust residual spread (kW)"); ax.set_ylim(0, 110); ax.set_xlim(3, 13); ax.set_xticks([4, 6, 8, 10, 12]); ax.legend(loc="upper left", borderaxespad=.2); tag(ax, "b", x=-.17)
    ax = axs[2]; ax.axhline(1, color=INK2, lw=.8, ls=(0, (4, 3)))
    ax.plot(x, g.zp, color=BLUE, marker="D", ms=3.8, label="Slope-based scale"); ax.plot(x, g.zb, color=ORANGE, marker="s", ms=3.6, ls=(0, (3, 2)), mfc="white", mew=1.1, label="Binned scale")
    ax.set_xlabel("Nacelle wind speed (m/s)"); ax.set_ylabel("Spread of standardized residual"); ax.set_ylim(0, 4); ax.set_xlim(3, 13); ax.set_xticks([4, 6, 8, 10, 12]); ax.legend(loc="upper left", borderaxespad=.2); tag(ax, "c", x=-.17)
    ax.text(3.3, 1.08, "ideal", fontsize=7, color=INK2, va="bottom")
    save(fig, "fig05_scale")

# fig 6: detection of injected faults
FAULT_LAB = {"derate3": "Derating 3%", "derate5": "Derating 5%", "derate10": "Derating 10%", "cap95": "Power cap 95%", "cap90": "Power cap 90%", "cap85": "Power cap 85%",
             "anemo0.3": "Anemometer +0.3 m/s", "anemo0.5": "Anemometer +0.5 m/s", "anemo1.0": "Anemometer +1.0 m/s", "yaw10": "Yaw misalignment 10°", "yaw20": "Yaw misalignment 20°"}
def fig6():
    d = pd.read_csv(V3 / f"det_v3{TAG}.csv"); m = d.groupby(["scenario", "config", "scale", "fault"]).det1.mean()
    fig = plt.figure(figsize=(7.1, 2.65)); outer = fig.add_gridspec(1, 2, width_ratios=[2.2, 3.3], wspace=.58)
    inner = outer[0, 1].subgridspec(1, 2, wspace=.1); axs = [fig.add_subplot(outer[0, 0]), fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[0, 1])]
    ax = axs[0]; x = np.arange(6)
    ser = [("M1", "binned", "IEC + binned scale", AQUA, "s", "-", AQUA), ("NN", "binned", "NN + binned scale", ORANGE, "o", "-", ORANGE),
           ("NN", "physics", "NN + slope scale", ORANGE, "o", (0, (3, 2)), "white"), ("PINN-sel", "physics", "PINN + slope scale", BLUE, "D", "-", BLUE)]
    for cfg, sc, name, col, mk, ls, mfc in ser:
        ax.plot(x, [m[(s, cfg, sc, "derate5")] for s in SCEN6], color=col, marker=mk, ms=4.6, ls=ls, mfc=mfc, mec=col, mew=1.1, label=name, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(LAB6, fontsize=7); ax.set_ylim(0, .8); ax.set_xlabel("Length of training history"); ax.set_ylabel("Detection rate, 5% derating"); ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", borderaxespad=.2, handlelength=2.2); tag(ax, "a", x=-.12)
    order = ["derate3", "derate5", "derate10", "cap95", "cap90", "cap85", "anemo0.3", "anemo0.5", "anemo1.0", "yaw10", "yaw20"]; y = np.arange(len(order))[::-1]
    for ax, s, ttl, tg in ((axs[1], "m1", "1-month history", "b"), (axs[2], "full", "24-month history", "c")):
        a = np.array([m[(s, "NN", "binned", f)] for f in order]); b = np.array([m[(s, "PINN-sel", "physics", f)] for f in order])
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=BASE, lw=1.6, zorder=1)
        ax.scatter(a, y, s=24, c=ORANGE, zorder=3, label="NN + binned scale", marker="o"); ax.scatter(b, y, s=26, c=BLUE, zorder=4, label="PINN + slope scale", marker="D")
        ax.set_xlim(-.04, 1.04); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_ylim(-.6, len(order) - .4)
        ax.set_xlabel("Detection rate"); ax.set_title(ttl, loc="left", pad=3); ax.grid(axis="y", visible=False)
        for yy in (1.5, 4.5, 7.5): ax.axhline(yy, color=GRID, lw=.8)
        ax.set_yticks(y); ax.set_yticklabels([FAULT_LAB[f] for f in order] if tg == "b" else [])
        if tg == "c": ax.tick_params(axis="y", length=0)
        ax.text(-.03, 1.035, f"({tg})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    axs[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.07), ncol=2, borderaxespad=0, handletextpad=.1, columnspacing=1.0)
    save(fig, "fig06_detection")

# fig 7: temporal / cross-turbine ablation, farm-wide fault
def fig7():
    a = pd.read_csv(V3 / f"abl_v3{TAG}.csv"); m = a.groupby(["score", "temporal", "fault"]).det1.mean(); fr = pd.read_csv(V3 / f"farm_v3{TAG}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.3))
    ax = axs[0]; var = [("own", "INST", "Own\nINST"), ("own", "EWMA", "Own\nEWMA"), ("cross", "INST", "Cross\nINST"), ("cross", "CUSUM", "Cross\nCUSUM"), ("cross", "EWMA", "Cross\nEWMA")]
    seq = ["#9ec5f4", "#3987e5", "#104281"]; x = np.arange(len(var)); bw = .25
    for k, (f, name) in enumerate((("derate3", "3% derating"), ("derate5", "5% derating"), ("derate10", "10% derating"))):
        y = [m[(s, t, f)] for s, t, _ in var]; ax.bar(x + (k - 1) * (bw + .02), y, bw, color=seq[k], lw=0, label=name)
    ax.set_xticks(x); ax.set_xticklabels([v[2] for v in var]); ax.set_ylim(0, .9); ax.set_xlabel("Score and accumulation"); ax.set_ylabel("Detection rate"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", borderaxespad=.1, handlelength=1.1); tag(ax, "a", x=-.1)
    ax = axs[1]; g = fr[fr.temporal == "EWMA"].groupby(["scenario", "score"])[["turbine_alarm_share", "farm_channel_det"]].mean()
    x = np.arange(6); ser = [("own", "turbine_alarm_share", "Turbine alarms, own score", MUTED), ("cross", "turbine_alarm_share", "Turbine alarms, cross-turbine score", BLUE),
                             ("cross", "farm_channel_det", "Farm-channel detection", YELLOW)]
    for k, (sc, col, name, c) in enumerate(ser):
        ax.bar(x + (k - 1) * (bw + .02), [g.loc[(s, sc), col] for s in SCEN6], bw, color=c, lw=0, label=name)
    ax.set_xticks(x); ax.set_xticklabels(LAB6); ax.set_ylim(0, 1.12); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.set_xlabel("Length of training history"); ax.set_ylabel("Share of farm-wide 5% derating windows"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", borderaxespad=.1, handlelength=1.1); tag(ax, "b", x=-.12)
    save(fig, "fig07_ablation")

# fig 8: contaminated training data
def fig8():
    c = pd.read_csv(V3 / "contam_v3_paired.csv"); fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True, gridspec_kw=dict(wspace=.1))
    panels = [("cap90", "rated v>11", "90% power cap, v > 11 m/s"), ("derate5", "rated v>11", "5% derating, v > 11 m/s"), ("derate5", "partial v<=10", "5% derating, v ≤ 10 m/s")]
    x = np.array([25, 50, 100])
    for ax, (f, reg, ttl), tg in zip(axs, panels, "abc"):
        q = c[(c.fault == f) & (c.region == reg)]; nn = q[q.model == "PINNspec(b=1)"].set_index("months").NN.loc[[6, 12, 24]].to_numpy()
        ax.plot(x, nn, color=ORANGE, marker="o", ms=4.6, label="Unconstrained NN")
        for mdl, name, ls, mfc in (("PINNspec(b=0.1)", "PINN, β = 0.1", (0, (3, 2)), "white"), ("PINNspec(b=1)", "PINN, β = 1", "-", BLUE)):
            y = q[q.model == mdl].set_index("months").value.loc[[6, 12, 24]].to_numpy(); ax.plot(x, y, color=BLUE, marker="D", ms=4.4, ls=ls, mfc=mfc, mec=BLUE, mew=1.1, label=name)
        ax.set_xticks(x); ax.set_xticklabels(["25%", "50%", "100%"]); ax.set_xlim(15, 110); ax.set_ylim(-.05, 1); ax.set_title(ttl, loc="left", pad=3); ax.grid(axis="x", visible=False)
        tag(ax, tg, x=-.02 if tg != "a" else -.14, y=1.1)
    axs[0].set_ylabel("Fault visibility in the residual"); axs[2].legend(loc="upper right", borderaxespad=.1); axs[1].set_xlabel("Share of the 24-month training window that contains the fault")
    save(fig, "fig08_contamination")

# fig 9: field case study
def fig9():
    H = pd.read_pickle(W / "paper" / "case_v3_hourly.pkl"); H = H.sort_values(["turbine", "t", "fold"]).drop_duplicates(["turbine", "t"]); H["En"] = H.E / H.h
    H["wk"] = H.t.dt.to_period("W-SUN").dt.start_time
    PQ = pd.read_csv(W / "sota" / "preq_sota.csv").query("scenario == 'full' and method == 'PINN' and threshold == 'preq' and fold >= 5").set_index("fold").h   # prequential threshold of the proposed combination
    g = H.groupby(["turbine", "wk"]).agg(E=("En", "mean"), op=("op", "sum"), n=("op", "size")); Z = g.E.unstack("wk"); OP = g.op.unstack("wk")
    N = g.n.unstack("wk"); keep = N.max(0) >= 120; Z, OP = Z.loc[:, keep], OP.loc[:, keep]; Z = Z.where(OP >= 24)
    cmap = LinearSegmentedColormap.from_list("div", ["#b3401a", ORANGE, "#f6c4ae", "#f0efec", "#b7d3f6", BLUE, "#184f95"]); cmap.set_bad("#ffffff")
    fig = plt.figure(figsize=(7.1, 4.25)); gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], hspace=.58, wspace=.22, bottom=.15, top=.95)
    ax = fig.add_subplot(gs[0, :]); wk = Z.columns; x = mpl.dates.date2num(wk)
    im = ax.pcolormesh(np.r_[x, x[-1] + 7], np.arange(.5, 9.5), Z.to_numpy(), cmap=cmap, vmin=-2.5, vmax=2.5, edgecolors="white", linewidth=.25, rasterized=True)
    stop = (OP < 24).to_numpy()
    for i in range(8):
        for j in np.flatnonzero(stop[i]): ax.add_patch(Rectangle((x[j], i + .5), 7, 1, fc="#d9d8d2", ec="none", hatch="////", lw=0, zorder=2))
    ax.xaxis_date(); ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=(1, 4, 7, 10))); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b\n%Y"))
    ax.set_yticks(range(1, 9)); ax.set_yticklabels([f"T{i}" for i in range(1, 9)]); ax.invert_yaxis(); ax.grid(False); ax.set_ylabel("Turbine")
    cb = fig.colorbar(im, ax=ax, pad=.012, aspect=14, fraction=.03); cb.set_label("Weekly mean EWMA statistic\n(in units of the alarm threshold)", fontsize=7.3); cb.outline.set_linewidth(.4)
    cb.set_ticks([-2, -1, 0, 1, 2]); cb.ax.tick_params(labelsize=7)
    ax.legend(handles=[Patch(fc="#d9d8d2", hatch="////", ec=MUTED, lw=0, label="fewer than 24 operating hours in the week")], loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=.1, handlelength=1.4)
    ax.text(-.03, 1.03, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    zooms = [(7, "2023-10-20", "2023-12-01", "T7, October–November 2023", "b"), (2, "2023-10-20", "2024-05-25", "T2, October 2023–May 2024", "c"), (7, "2024-11-01", "2025-04-30", "T7, November 2024–April 2025", "d")]
    for k, (t, a, b, ttl, tg) in enumerate(zooms):
        ax = fig.add_subplot(gs[1, k]); d = H[(H.turbine == t) & (H.t >= a) & (H.t < b)]; tt = mpl.dates.date2num(d.t)
        nop = ~(d.P > 0).to_numpy()
        ax.fill_between(tt, -9, 9, where=nop, color="#d9d8d2", lw=0, step="mid", zorder=0); ax.fill_between(tt, -9, 9, where=d.alarm.to_numpy(), color=ORANGE, alpha=.22, lw=0, step="mid", zorder=1)
        ax.plot(tt, d.En, color=INK, lw=.9, zorder=3); ax.axhline(1, color=INK2, lw=.7, ls=(0, (4, 3))); ax.axhline(-1, color=INK2, lw=.7, ls=(0, (4, 3))); ax.axhline(0, color=BASE, lw=.6)
        if tg == "d":                                                    # the same event with the prequential threshold, in units of the validation threshold
            r = (d.fold.map(PQ) / d.h).to_numpy()
            for sg in (-1, 1): ax.plot(tt, sg * r, color=BLUE, lw=1.0, ls=(0, (1, 1.5)), drawstyle="steps-post", zorder=2)
        ax.set_ylim(-8.5, 3.5); ax.set_xlim(tt[0], tt[-1]); ax.xaxis_date(); ax.grid(axis="x", visible=False)
        span = (pd.Timestamp(b) - pd.Timestamp(a)).days
        if span < 80: ax.xaxis.set_major_locator(mpl.dates.DayLocator(bymonthday=(1, 15))); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
        else: ax.xaxis.set_major_locator(mpl.dates.MonthLocator(interval=2)); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b\n%Y"))
        ax.tick_params(axis="x", labelsize=6.8); ax.set_title(ttl, loc="left", pad=3)
        if k == 0: ax.set_ylabel("EWMA statistic / threshold")
        ax.text(-.02 if k else -.14, 1.06, f"({tg})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    fig.legend(handles=[Patch(fc=ORANGE, alpha=.3, label="alarm"), Patch(fc="#d9d8d2", label="not producing"), Line2D([], [], color=INK2, lw=.7, ls=(0, (4, 3)), label="alarm threshold"),
                        Line2D([], [], color=BLUE, lw=1.0, ls=(0, (1, 1.5)), label="prequential threshold (d)")],
               loc="lower center", ncol=4, bbox_to_anchor=(.5, .0), handlelength=1.6, columnspacing=1.6)
    save(fig, "fig09_case")

for k, fn in enumerate((fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9), 1):
    if want(k): fn()
