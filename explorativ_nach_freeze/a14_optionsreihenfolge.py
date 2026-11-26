"""A14: order of the category options in the prompt header (explorative, after the freeze; no new LLM runs).

The prompt header lists the allowed categories of every categorical column ("one of: ..."). generierung.Schema sorts
them by the label shown in the prompt: under S+ alphabetically by the real name, under S0 by the code number. The
codes are a random permutation without fixed points (daten/s0_codes.csv), so after back-translation the S0 list is
in a different order than the S+ list. The frozen check generierung.pruefe_minimalpaar sorts the back-translated
options before comparing; it therefore tests the set of options, not their order.

This script reruns the frozen check for all 80 prompt pairs (0 violations means: apart from the option order, the
back-translated S0 prompt equals the S+ prompt character for character) and compares the option order of every list.
A position effect cannot be estimated from the main runs: within each arm, a category has the same position in all
contexts, so position and category are confounded.

Run from the project folder:  python explorativ_nach_freeze/a14_optionsreihenfolge.py     (seconds)
Output: ergebnisse/a14_optionslisten.csv (one row per prompt pair and categorical column)
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402  (sets the paths to the project code)
from generierung import baue_prompt, pruefe_minimalpaar  # noqa: E402

CFG = yaml.safe_load(open(f"{lib.B}/config.yaml"))
CFG["_wurzel"] = lib.B


def main():
    rows, violations = [], 0
    for w in lib.WORLDS:
        spec, _, pool = lib.load_world(w)
        for i in range(lib.N_CTX):
            ctx = lib.context(w, i, pool)
            violations += len(pruefe_minimalpaar(CFG, w, ctx))
            sp, _ = baue_prompt(CFG, w, "splus", ctx)
            s0, _ = baue_prompt(CFG, w, "s0", ctx)
            for c in (n for n, t, _ in spec if t == "cat"):
                plus = list(sp.labels[c])
                null = [s0.zu_kanon[c][code] for code in s0.labels[c]]   # S0 order, back-translated
                k = len(plus)
                rows.append({"welt": w, "kontext": i, "spalte": c, "optionen": k,
                             "gleiche_menge": sorted(plus) == sorted(null), "gleiche_reihenfolge": plus == null,
                             "gleiche_erste_option": plus[0] == null[0],
                             "kendall_tau": kendalltau(range(k), [null.index(x) for x in plus])[0] if k > 1 else np.nan,
                             "reihenfolge_splus": " | ".join(plus), "reihenfolge_s0": " | ".join(null)})
    d = pd.DataFrame(rows)
    d.to_csv(f"{lib.OUT}/a14_optionslisten.csv", index=False)
    print(f"frozen minimal-pair check (options sorted before comparing): {violations} violations in 80 prompt pairs")
    print(f"option lists: {len(d)} (categorical columns x contexts), same set of options: {d.gleiche_menge.sum()}, "
          f"same order: {d.gleiche_reihenfolge.sum()}, same first option: {d.gleiche_erste_option.sum()}")
    print(f"Kendall's tau between the two orders: median {d.kendall_tau.median():+.2f}, "
          f"range {d.kendall_tau.min():+.2f} to {d.kendall_tau.max():+.2f}")
    print(d.groupby("welt").agg(listen=("spalte", "size"), spalten=("spalte", "nunique"),
                                gleiche_reihenfolge=("gleiche_reihenfolge", "sum"),
                                tau_median=("kendall_tau", "median")).round(2).to_string())


if __name__ == "__main__":
    main()
