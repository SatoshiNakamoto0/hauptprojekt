"""Post hoc check: H1-H3 decisions under a Bonferroni adjustment across the three hypotheses.

The frozen plan tests H1 at alpha = 0.05 and H2 and H3 at alpha = 0.025 each. This script repeats
analyse.hypothesen on the archived scores with alpha = 0.05/3 for every hypothesis, which widens the
(1 - alpha) intervals to 98.3%, and prints the planned and adjusted decisions side by side.

usage: python3 bonferroni_check.py /path/to/hauptprojekt
"""
import copy
import os
import sys

import pandas as pd

proj = os.path.abspath(sys.argv[1])
sys.path.insert(0, proj)
os.chdir(proj)
import analyse  # noqa: E402
import run  # noqa: E402

cfg = run.lade_config(os.path.join(proj, "config.yaml"))
m = pd.read_csv("ergebnisse/messwerte.csv")
settings = {"planned": (cfg["auswertung"]["alpha_h1"], cfg["auswertung"]["alpha_zweig"]),
            "Bonferroni": (0.05 / 3, 0.05 / 3)}
print("setting,hypothesis,estimate,alpha,ci_low,ci_high,decision")
for label, (a_h1, a_branch) in settings.items():
    c = copy.deepcopy(cfg)
    c["auswertung"]["alpha_h1"], c["auswertung"]["alpha_zweig"] = a_h1, a_branch
    h = analyse.hypothesen(m, c)
    for k in ("H1", "H2", "H3"):
        e = h[k]
        print(f"{label},{k},{e['wert']:.4f},{e['alpha']:.4f},{e['ki'][0]:.4f},{e['ki'][1]:.4f},{e['kategorie']}")
