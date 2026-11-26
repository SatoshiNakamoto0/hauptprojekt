"""Figures for the paper (English, decimal point, LNCS text width 12.2 cm).

fig_decomposition: Fig. 2 of the paper. What the generator gets from labels alone, rows alone and both, per world,
                   with the NB and REAL references (main run: 20 contexts, 500 rows; labels without rows:
                   explorative n = 0, 5 repetitions, 300 rows, drawn small, grey and hollow). Mean with 95 % t-interval.
fig_prior:         data fidelity beta and prior pull pi (A10, correlation scale) over the number of example rows
                   (SimKredit; not in the paper). At 10 rows, S+ rests on 3 of the 5 contexts.
fig_ratio:         superseded by fig_ratio_somersD (a11_somersD.py, Fig. 3 of the paper).
Colours: labels = orange, codes = blue; references in neutral ink. SimKredit-K is called SimCredit-C in the paper.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

ORANGE, BLUE, INK, MUTED, GRID, AXIS = "#eb6834", "#2a78d6", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.linewidth": 0.6})
W_IN = 12.2 / 2.54
NAMES = {"adult": "Adult", "osi": "Online Shoppers", "simkredit_p": "SimCredit-P\n(plausible)",
         "simkredit_k": "SimCredit-C\n(counterfactual)"}


def ci(x):
    w, se, df, n = gepaart(np.asarray(x, float))
    lo, hi = ki(w, se, df, 0.95)
    return w, lo, hi


def fig_decomposition():
    m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
    h, e = m[m.phase == "haupt"], m[m.phase == "explorativ"]
    conds = [("labels, no rows (exploratory)",
              lambda w: e[(e.welt == w) & (e.n_beispiele == 0) & (e.bedingung == "splus")].auroc,
              dict(marker="s", mfc="white", mec=MUTED, color=MUTED, ms=4.0, lw=0.7)),
             ("codes + 100 rows (S0)", lambda w: h[(h.welt == w) & (h.bedingung == "s0")].auroc,
              dict(marker="o", mfc=BLUE, mec="white", color=BLUE)),
             ("labels + 100 rows (S+)", lambda w: h[(h.welt == w) & (h.bedingung == "splus")].auroc,
              dict(marker="s", mfc=ORANGE, mec="white", color=ORANGE)),
             ("NB sampler", lambda w: h[(h.welt == w) & (h.bedingung == "nb")].auroc,
              dict(marker="D", mfc=MUTED, mec="white", color=MUTED)),
             ("REAL (100 rows)", lambda w: h[(h.welt == w) & (h.bedingung == "real")].auroc,
              dict(marker="^", mfc=INK, mec="white", color=INK))]
    fig, ax = plt.subplots(figsize=(W_IN, 2.9))
    worlds = lib.WORLDS
    off = np.linspace(-0.28, 0.28, len(conds))
    rows = []
    for yi, w in enumerate(worlds):
        for (lab, f, st), o in zip(conds, off):
            v, lo, hi = ci(f(w))
            rows.append({"world": w, "condition": lab, "mean": v, "lo": lo, "hi": hi})
            ax.plot([lo, hi], [yi + o] * 2, color=st["color"], lw=st.get("lw", 1.0), solid_capstyle="round", zorder=2)
            ax.plot([v], [yi + o], ls="none", marker=st["marker"], ms=st.get("ms", 5.5), mfc=st["mfc"], mec=st["mec"],
                    mew=1.0,
                    zorder=3, label=lab if yi == 0 else None)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(0.505, len(worlds) - 0.55, "chance", color="#52514e", fontsize=7, ha="left", va="bottom")
    ax.set_yticks(range(len(worlds)), [NAMES[w] for w in worlds])
    ax.set_ylim(len(worlds) - 0.45, -0.7)
    ax.set_xlim(0.25, 0.9)
    ax.set_xlabel("TSTR AUROC on the real holdout (mean, 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=3, frameon=False, fontsize=7, handletextpad=0.3,
              columnspacing=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{lib.OUT}/fig_decomposition.{ext}", dpi=300, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(f"{lib.OUT}/fig_decomposition_data.csv", index=False)


def fig_prior():
    d = pd.read_csv(f"{lib.OUT}/a10_llm.csv")
    ns = [0, 10, 25, 50, 100]
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 2.2), sharex=True)
    for ax, col, title, ylim in ((axes[0], "beta", "data fidelity β (share of the prompt's\nassociations reproduced)", (-0.1, 1.3)),
                                 (axes[1], "pi", "prior pull π (shift towards common-sense\nexpectation, correlation units)", (-0.1, 0.6))):
        for arm, colr, mk, lab, dx in (("splus", ORANGE, "s", "labels (S+)", 0.08), ("s0", BLUE, "o", "codes (S0)", -0.08)):
            g = d[(d.arm == arm) & d.gruppe.str.startswith("explorativ")].copy()
            g["n"] = g.gruppe.str[-3:].astype(int)
            g = g.set_index("n").reindex(ns)
            x = np.arange(len(ns)) + dx
            ax.plot(x, g[col], color=colr, lw=1.2, zorder=2)
            ax.vlines(x, g[f"{col}_lo"], g[f"{col}_hi"], color=colr, lw=0.9, zorder=2)
            ax.plot(x, g[col], ls="none", marker=mk, ms=5, mfc=colr, mec="white", mew=1.0, zorder=3, label=lab + ", ≤ 5 contexts")
            mrow = d[(d.arm == arm) & (d.gruppe == "haupt_n100")].iloc[0]
            xm = len(ns) - 1 + (0.36 if arm == "splus" else 0.24)
            ax.vlines(xm, mrow[f"{col}_lo"], mrow[f"{col}_hi"], color=colr, lw=0.9, zorder=2)
            ax.plot([xm], [mrow[col]], ls="none", marker=mk, ms=5, mfc="white", mec=colr, mew=1.2, zorder=3,
                    label=f"{lab}, main run ({int(mrow.n)})")
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        if col == "beta":
            ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("example rows in the prompt")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.32), ncol=4, frameon=False, fontsize=6.5, handletextpad=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{lib.OUT}/fig_prior.{ext}", dpi=300, bbox_inches="tight")


def fig_ratio():
    """Association strength of the generated data relative to the prompt (common-sense direction), SimKredit P vs K,
    correlation scale. Superseded by fig_ratio_somersD (a11_somersD.py).
    A generator without prior has the same ratio in both worlds; a prior raises it in P and lowers it in K."""
    d = pd.read_csv(f"{lib.OUT}/b4_b5_verhaeltnisse.csv")
    order = [("S+", "labels (S+)", ORANGE, "s"), ("S0", "codes (S0)", BLUE, "o"), ("NB", "NB sampler", MUTED, "D"),
             ("SMOTE", "SMOTE", MUTED, "v"), ("Copula je Klasse", "class-wise copula", MUTED, "^")]
    fig, ax = plt.subplots(figsize=(W_IN, 2.3))
    for yi, (key, lab, col, mk) in enumerate(order):
        for w, filled, dy in (("simkredit_p", True, -0.13), ("simkredit_k", False, 0.13)):
            r = d[(d.welt == w) & (d.daten == key)].iloc[0]
            ax.plot([r.lo, r.hi], [yi + dy] * 2, color=col, lw=1.0, zorder=2)
            ax.plot([r.verhaeltnis], [yi + dy], ls="none", marker=mk, ms=5.5, mfc=col if filled else "white", mec=col,
                    mew=1.2, zorder=3)
    ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(len(order)), [o[1] for o in order])
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xlim(-0.1, 1.75)
    ax.set_xlabel("association strength of generated data / prompt rows\n(correlation scale; mean, 95% bootstrap CI)")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="none", marker="o", mfc=INK, mec=INK, ms=5, label="plausible world P"),
         Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=5, label="counterfactual world C")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{lib.OUT}/fig_ratio.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    fig_decomposition()
    fig_prior()
    fig_ratio()
    print("ok")
