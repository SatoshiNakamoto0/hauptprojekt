"""A7: sensitivity of the decision categories to δ and minimal detectable effects (80 % power).
Uses the project's own estimators (analyse.hypothesen, analyse.vorwissen) on the official messwerte.csv."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402  (sets paths)
import numpy as np, pandas as pd, yaml
from scipy.stats import t as tdist
from analyse import hypothesen, vorwissen, schaetzer

cfg = yaml.safe_load(open(f"{lib.B}/config.yaml"))
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
h = hypothesen(m, cfg)
v = vorwissen(m, cfg, h["H2"])
rows = []
for name, e in [("H1", h["H1"]), ("H2", h["H2"]), ("H3", h["H3"]), ("Delta_K", v["delta_K"]), ("Z_K", v["Z_K"]),
                ("Z_P", v["Z_P"])]:
    r = {"groesse": name, "wert": e["wert"], "se": e["se"], "df": e["df"], "alpha": e["alpha"],
         "ki_lo": e["ki"][0], "ki_hi": e["ki"][1]}
    for d in (0.01, 0.02, 0.03):
        kat = schaetzer(name, e["wert"], e["se"], e["df"], e["n"], e["alpha"], d)["kategorie"]
        if name == "H2" and kat == "äquivalent":
            kat = "inkonklusiv"
        r[f"kategorie_delta_{d:.2f}"] = kat
    q1 = tdist.ppf(1 - e["alpha"] / 2, e["df"]); q2 = tdist.ppf(0.80, e["df"])
    r["mde_ungleich_0"] = (q1 + q2) * e["se"]                  # two-sided (1-α)-CI excludes 0 with 80 % power
    r["mde_relevant"] = 0.02 + (q1 + q2) * e["se"]             # lower bound of the (1-α)-CI above δ = 0.02
    q3 = tdist.ppf(1 - e["alpha"], e["df"])                    # TOST uses the (1-2α)-CI
    r["aequivalenz_moeglich"] = bool(q3 * e["se"] < 0.02)      # can a TOST at δ = 0.02 ever succeed at this SE?
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(f"{lib.OUT}/a7_delta_power.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(4).to_string(index=False))
# contexts needed (paired H2-type SD) for 80 % power at given effects, α as in the project
sd_h2 = h["H2"]["se"] * np.sqrt(h["H2"]["n"])
def n_needed(effect, sd, alpha):
    for n in range(5, 5000):
        se = sd / np.sqrt(n)
        if (tdist.ppf(1 - alpha / 2, n - 1) + tdist.ppf(0.8, n - 1)) * se <= effect:
            return n
print("H2: SD of paired differences", round(sd_h2, 4), "| contexts for 0.05:", n_needed(0.05, sd_h2, 0.025),
      "| for 0.03:", n_needed(0.03, sd_h2, 0.025))
