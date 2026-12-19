"""Figure 2 of the paper: as fig 6 of make_paper_figs.py, with gradient boosting added.
Usage: python -I rev1_fig2.py <project_dir> <out_dir>.  Source: work/rev1/win/det/tables/d1_det5.csv and d1_faults_<history>.csv
(detection rates at thresholds matched to one false alarm episode per 1000 h). The 5 % derating reproduces the values of the first version;
the three anemometer settings of panels (b) and (c) are injected into the wind-speed input (D11), not on the power side."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); T = ROOT / "work/rev1/win/det/tables"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "lines.linewidth": 1.6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False, "mathtext.fontset": "dejavusans", "figure.dpi": 150})
KO = ["2주", "1개월", "3개월", "6개월", "12개월", "24개월"]; LAB6 = ["2 wk", "1 mo", "3 mo", "6 mo", "12 mo", "24 mo"]
FAULT_LAB = {"derate3": "Derating 3%", "derate5": "Derating 5%", "derate10": "Derating 10%", "cap95": "Power cap 95%", "cap90": "Power cap 90%", "cap85": "Power cap 85%",
             "anemo0.3": "Anemometer +0.3 m/s", "anemo0.5": "Anemometer +0.5 m/s", "anemo1.0": "Anemometer +1.0 m/s", "yaw10": "Yaw misalignment 10°", "yaw20": "Yaw misalignment 20°"}

d5 = pd.read_csv(T / "d1_det5.csv").set_index("method")
fig = plt.figure(figsize=(7.1, 2.95)); outer = fig.add_gridspec(1, 2, width_ratios=[2.2, 3.3], wspace=.58)
inner = outer[0, 1].subgridspec(1, 2, wspace=.1); axs = [fig.add_subplot(outer[0, 0]), fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[0, 1])]
ax = axs[0]; x = np.arange(6)
# binned scale: solid line, filled marker; slope-based scale: dashed line, open marker; the proposed combination keeps its solid blue diamond
ser = [("IEC+B", "IEC + binned scale", AQUA, "s", "-", AQUA), ("GBM+B", "GBM + binned scale", VIOLET, "^", "-", VIOLET), ("GBM+S", "GBM + slope scale", VIOLET, "^", (0, (3, 2)), "white"),
       ("NN+B", "NN + binned scale", ORANGE, "o", "-", ORANGE), ("NN+S", "NN + slope scale", ORANGE, "o", (0, (3, 2)), "white"), ("PINN+S", "PINN + slope scale", BLUE, "D", "-", BLUE)]
for key, name, col, mk, ls, mfc in ser:
    ax.plot(x, d5.loc[key, KO].to_numpy(float), color=col, marker=mk, ms=4.6 if mk != "^" else 5.0, ls=ls, mfc=mfc, mec=col, mew=1.1, label=name, zorder=4 if key == "PINN+S" else 3)
ax.set_xticks(x); ax.set_xticklabels(LAB6, fontsize=7); ax.set_ylim(0, .8); ax.set_xlabel("Length of training history"); ax.set_ylabel("Detection rate, 5% derating"); ax.grid(axis="x", visible=False)
ax.legend(loc="lower right", borderaxespad=.1, handlelength=2.2, labelspacing=.28)
ax.text(-.12, 1.04, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
order = list(FAULT_LAB); y = np.arange(len(order))[::-1]
for ax, s, ttl, tg in ((axs[1], "m1", "1-month history", "b"), (axs[2], "full", "24-month history", "c")):
    f = pd.read_csv(T / f"d1_faults_{s}.csv").set_index("method")
    a, g, b = (f.loc[k, order].to_numpy(float) for k in ("NN+B", "GBM+B", "PINN+S"))
    ax.hlines(y, np.minimum(np.minimum(a, b), g), np.maximum(np.maximum(a, b), g), color=BASE, lw=1.2, zorder=1)
    # the three methods are set slightly apart vertically so that markers with nearly equal rates stay visible
    ax.scatter(a, y + .24, s=20, c=ORANGE, zorder=3, label="NN + binned scale", marker="o", edgecolors="white", linewidths=.4)
    ax.scatter(g, y, s=26, c=VIOLET, zorder=4, label="GBM + binned scale", marker="^", edgecolors="white", linewidths=.4)
    ax.scatter(b, y - .24, s=20, c=BLUE, zorder=5, label="PINN + slope scale", marker="D", edgecolors="white", linewidths=.4)
    ax.set_xlim(-.04, 1.04); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel("Detection rate"); ax.set_title(ttl, loc="left", pad=3); ax.grid(axis="y", visible=False)
    for yy in (1.5, 4.5, 7.5): ax.axhline(yy, color=GRID, lw=.8)
    ax.set_yticks(y); ax.set_yticklabels([FAULT_LAB[k] for k in order] if tg == "b" else [])
    if tg == "c": ax.tick_params(axis="y", length=0)
    ax.text(-.03, 1.035, f"({tg})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
axs[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.09), ncol=3, borderaxespad=0, handletextpad=.1, columnspacing=.9)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig06_detection_rev1.{ext}", bbox_inches="tight", pad_inches=.02)
print("wrote", OUT / "fig06_detection_rev1.pdf")
