"""A10 robustness: the same decomposition with a prevalence-invariant association measure.

Correlations with a binary target shrink when the positive class becomes rare, and the LLM collapses the
prevalence in K. To rule out that the prior pull is a by-product of this, every association is measured by
Somers' D = 2 * AUROC(feature, target) - 1 (rank-biserial; ties count 1/2), which does not depend on the class
balance. Main run, 20 contexts; baselines use draw 0 (saved samples). Fit per context as in a10_prior.py.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from a10_prior import ITEMS, E, fit, summarise  # noqa: E402

RC = [f"r:{k}" for k in ITEMS]


def somers(df):
    y = df["target"].to_numpy(int)
    out = []
    for it in ITEMS:
        if "=" in it:
            sp, v = it.split("=", 1)
            x = df[sp].astype(str).isin(v.split("|")).to_numpy(float)
        else:
            x = df[it].to_numpy(float)
        out.append(2 * roc_auc_score(y, x) - 1 if len(np.unique(y)) == 2 and x.std() > 0 else np.nan)
    return np.array(out, float)


def run(with_baselines=False):
    sets = ["splus", "s0"] + (["nb", "smote", "copula", "copula_k"] if with_baselines else [])
    data = {}
    for w in ("simkredit_p", "simkredit_k"):
        spec, test, pool = lib.load_world(w)
        for i in range(20):
            data[(w, i, "prompt")] = somers(lib.context(w, i, pool))
            for s in sets:
                d = lib.load_run(w, i, s, spec) if s in ("splus", "s0") else lib.read(f"{lib.OUT}/samples/{w}_{i:02d}_{s}.csv", spec)
                data[(w, i, s)] = somers(d)
    rows, zrows = [], []
    for i in range(20):
        xp, xk = data[("simkredit_p", i, "prompt")], data[("simkredit_k", i, "prompt")]
        for s in sets:
            b, p = fit(xp, xk, data[("simkredit_p", i, s)], data[("simkredit_k", i, s)])
            rows.append({"gruppe": "haupt_n100_somersD", "arm": s, "kontext": i, "beta": b, "pi": p})
        # project-style Z with Somers' D: S+ minus S0 per world, everyday sign
        zp = np.nanmean(E * (data[("simkredit_p", i, "splus")] - data[("simkredit_p", i, "s0")]))
        zk = np.nanmean(E * (data[("simkredit_k", i, "splus")] - data[("simkredit_k", i, "s0")]))
        zrows.append({"kontext": i, "Z_P": zp, "Z_K": zk})
    res = summarise(rows, "robust_somersD" + ("_baselines" if with_baselines else ""))
    z = pd.DataFrame(zrows).dropna()
    from analyse import gepaart, ki
    out = []
    for name, x in (("Z_P (Somers' D)", z.Z_P), ("Z_K (Somers' D)", z.Z_K), ("(Z_P + Z_K)/2", (z.Z_P + z.Z_K) / 2),
                    ("(Z_P − Z_K)/2", (z.Z_P - z.Z_K) / 2)):
        wv, se, df, n = gepaart(x.to_numpy(float))
        lo, hi = ki(wv, se, df, 0.95)
        out.append({"groesse": name, "wert": wv, "lo": lo, "hi": hi, "n": n})
    zz = pd.DataFrame(out)
    zz.to_csv(f"{lib.OUT}/a10_robust_z_somersD.csv", index=False)
    return res, zz


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    res, zz = run(len(sys.argv) > 1 and sys.argv[1] == "baselines")
    print(res.round(3).to_string(index=False))
    print(zz.round(4).to_string(index=False))
