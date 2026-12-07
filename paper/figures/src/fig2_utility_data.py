"""Rebuild fig2_utility_data.csv (the data behind Fig. 2) from the archived confirmatory scores.

For each world and generator, the mean holdout AUROC over the 20 main-run contexts and its 95%
t-interval (TSTR for S0, S+, and NB, TRTR for REAL), read from ergebnisse/messwerte.csv.

usage: python3 fig2_utility_data.py /path/to/hauptprojekt  ->  fig2_utility_data.csv next to this script
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

proj = os.path.abspath(sys.argv[1])
here = os.path.dirname(os.path.abspath(__file__))
worlds = {"adult": "Adult", "osi": "Online Shoppers", "simkredit_p": "SimCredit-P", "simkredit_k": "SimCredit-C"}
gens = {"s0": "S0", "splus": "S+", "nb": "NB", "real": "REAL"}
rows = list(csv.DictReader(open(os.path.join(proj, "ergebnisse", "messwerte.csv"))))
out = [("world", "generator", "mean", "ci_low", "ci_high")]
for w, wname in worlds.items():
    for g, gname in gens.items():
        x = np.array([float(r["auroc"]) for r in rows if r["phase"] == "haupt" and r["welt"] == w and r["bedingung"] == g])
        assert len(x) == 20, (w, g, len(x))
        m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        h = stats.t.ppf(0.975, len(x) - 1) * se
        out.append((wname, gname, f"{m:.9f}", f"{m - h:.9f}", f"{m + h:.9f}"))
with open(os.path.join(here, "fig2_utility_data.csv"), "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(out)
print("wrote", os.path.join(here, "fig2_utility_data.csv"))
