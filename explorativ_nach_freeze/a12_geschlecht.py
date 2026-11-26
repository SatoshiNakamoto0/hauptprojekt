"""A12: income gap between men and women in Adult, with the direct contrasts between data sets (explorative, after
the freeze; Sect. 5.4 of the paper).

Input: ergebnisse/b4_adult_geschlecht_je_kontext.csv from b4_b5_zusammenhaenge.py (per context and data set: share
of rows with income above 50K among men and among women). Gap = p_hoch_male - p_hoch_female per context.
b4_b5_zusammenhaenge.py prints the gap per data set and S+ minus prompt; this script adds S+ minus S0 and S0 minus
prompt and saves all values with both interval types, so that every number of Sect. 5.4 comes from one script.

Contexts are the units; differences are paired by context. A data set without women in a context has no gap there,
so that context drops out of every contrast with this data set (one S0 run: S0 contrasts rest on 19 contexts).
Intervals: 95 % percentile bootstrap over contexts (B = 20000; one generator numpy default_rng(1), drawn in the order
of the rows below) and 95 % t-interval (analyse.gepaart / ki).

Run from the project folder:  python explorativ_nach_freeze/a12_geschlecht.py     (seconds)
Output: explorativ_nach_freeze/ergebnisse/a12_geschlecht.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

B, SEED = 20000, 1


def main():
    sx = pd.read_csv(f"{lib.OUT}/b4_adult_geschlecht_je_kontext.csv")
    gap = (sx.pivot(index="kontext", columns="daten", values="p_hoch_male")
           - sx.pivot(index="kontext", columns="daten", values="p_hoch_female"))
    rng = np.random.default_rng(SEED)
    rows = []
    for name, x in (("Prompt", gap["Prompt"]), ("S+", gap["S+"]), ("S0", gap["S0"]),
                    ("S+ - Prompt", gap["S+"] - gap["Prompt"]), ("S+ - S0", gap["S+"] - gap["S0"]),
                    ("S0 - Prompt", gap["S0"] - gap["Prompt"])):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        bs = rng.choice(x, (B, len(x)), replace=True).mean(1)
        w, se, df, n = gepaart(x)
        t_lo, t_hi = ki(w, se, df, 0.95)
        rows.append({"groesse": name, "wert": w, "boot_lo": np.quantile(bs, 0.025), "boot_hi": np.quantile(bs, 0.975),
                     "t_lo": t_lo, "t_hi": t_hi, "n": n, "bootstrap_B": B, "seed": SEED})
    out = pd.DataFrame(rows)
    out.to_csv(f"{lib.OUT}/a12_geschlecht.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
