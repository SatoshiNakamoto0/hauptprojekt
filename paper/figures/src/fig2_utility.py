#!/usr/bin/env python3
"""Fig. 2 (confirmatory): AUROC on the holdout per world and generator.

Data: fig2_utility_data.csv -- means over 20 contexts with 95% t-intervals
(TSTR for S0, S+ and NB; TRTR for REAL), computed from the main-phase
context scores in ergebnisse/messwerte.csv. The exploratory labels-only
condition is reported in Sect. 5.1.

All text is set at 7.5 pt, and the figure is included at its natural width (the text width).

usage: python3 fig2_utility.py  ->  ../fig2_utility.pdf
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT, GRID, AXIS = "#52514e", "#e1e0d9", "#c3c2b7"
STYLE = {  # order = vertical order within each world (top to bottom)
    "S0": dict(color="#2a78d6", marker="o", label="codes (S0)"),
    "S+": dict(color="#eb6834", marker="s", label="labels (S+)"),
    "NB": dict(color="#898781", marker="D", label="NB sampler"),
    "REAL": dict(color="#000000", marker="^", label="REAL (TRTR)"),
}
WORLDS = ["Adult", "Online Shoppers", "SimCredit-P", "SimCredit-C"]
YLAB = ["Adult", "Online Shoppers", "SimCredit-P\n(plausible)", "SimCredit-C\n(counterfactual)"]
OFFSET = dict(zip(STYLE, [0.30, 0.10, -0.10, -0.30]))

rows = list(csv.DictReader(open(os.path.join(HERE, "fig2_utility_data.csv"))))
data = {(r["world"], r["generator"]): tuple(float(r[k]) for k in ("mean", "ci_low", "ci_high")) for r in rows}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
fig = plt.figure(figsize=(4.80, 1.92))
ax = fig.add_axes([0.205, 0.225, 0.47, 0.65])
ax.set_xlim(0.45, 0.90)
ax.set_ylim(-3.55, 0.55)

for i, w in enumerate(WORLDS):
    y0 = -i
    for g, st in STYLE.items():
        m, lo, hi = data[(w, g)]
        y = y0 + OFFSET[g]
        ax.plot([lo, hi], [y, y], color=st["color"], lw=1.1, solid_capstyle="butt", zorder=2)
        ax.plot([m], [y], marker=st["marker"], color=st["color"], ms=4.2 if g != "NB" else 3.8,
                mec="white", mew=0.5, ls="none", zorder=3)

# table of exact means to the right of the panel: one row per world, one column per generator
COLX = [0.763, 0.839, 0.915, 0.991]
for j, (g, st) in enumerate(STYLE.items()):
    yhead = ax.transData.transform((0.5, 0.42))[1] / fig.bbox.height
    fig.text(COLX[j], yhead, g, ha="right", va="center", fontsize=7.5, color=TEXT, fontweight="bold")
    for i, w in enumerate(WORLDS):
        yfig = ax.transData.transform((0.5, -i))[1] / fig.bbox.height
        fig.text(COLX[j], yfig, f"{data[(w, g)][0]:.3f}", ha="right", va="center", fontsize=7.5, color=TEXT)
fig.text(0.846, 0.10, "mean AUROC", ha="center", va="center", fontsize=7.5, color=TEXT, style="italic")


ax.axvline(0.5, color="#a9a8a1", lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(0.505, -3.47, "chance", fontsize=7.5, color=TEXT, va="center", ha="left")

ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_yticks([-i for i in range(4)])
ax.set_yticklabels(YLAB, color=TEXT, fontsize=7.5)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=TEXT, length=2.5, width=0.6, labelsize=7.5)
for x in [0.5, 0.6, 0.7, 0.8, 0.9]:
    ax.axvline(x, color=GRID, lw=0.6, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(0.6)
ax.set_xlabel("AUROC on the holdout (mean, 95% CI)", fontsize=7.5, color="black", labelpad=3)

handles = [Line2D([], [], color=st["color"], marker=st["marker"], ms=4.2, mec="white", mew=0.5, lw=1.1,
                  label=st["label"]) for st in STYLE.values()]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, 1.0), ncol=4, frameon=False,
           fontsize=7.5, handlelength=1.5, columnspacing=1.0, handletextpad=0.4)

out = os.path.join(HERE, "..", "fig2_utility.pdf")
fig.savefig(out)
print("wrote", os.path.normpath(out))
