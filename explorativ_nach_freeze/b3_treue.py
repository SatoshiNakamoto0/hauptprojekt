"""B3: statistical fidelity beyond TSTR (no new runs).

Per data set D, against the real holdout H of the world:
  marginal       mean over the 8 features of TV distance (categorical) or KS statistic (numeric)
  marginal_pos   the same within the positive class only (D's positives vs H's positives; needs >= 5 positives)
  abhaengigkeit  mean absolute difference of the pairwise Pearson correlations between D and H, computed on
                 numeric features, one-hot categories (all categories seen in H) and the target
Data sets: S+, S0 (main runs), draw 0 of NB, SMOTE, Copula, Copula je Klasse, the 100 prompt rows, and as a
noise floor 500 fresh real rows from the pool that are not in the context (what a perfect generator would reach
with 500 rows). Mean over the 20 contexts with 95 % t-interval.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

rng = np.random.default_rng(3030)
SETS = ["splus", "s0", "nb", "smote", "copula", "copula_k"]


def design(df, spec, cats):
    cols = []
    for n, t, _ in spec:
        if t == "cat":
            v = df[n].astype(str)
            cols += [(v == c).to_numpy(float) for c in cats[n]]
        else:
            cols.append(df[n].to_numpy(float))
    cols.append(df["target"].to_numpy(float))
    return np.column_stack(cols)


def corr(X):
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X, rowvar=False)
    return C


def marg(D, H, spec):
    out = []
    for n, t, _ in spec:
        if len(D) == 0:
            return np.nan
        if t == "cat":
            p = D[n].astype(str).value_counts(normalize=True)
            q = H[n].astype(str).value_counts(normalize=True)
            out.append(0.5 * p.subtract(q, fill_value=0).abs().sum())
        else:
            out.append(ks_2samp(D[n].to_numpy(float), H[n].to_numpy(float)).statistic)
    return float(np.mean(out))


rows = []
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    cats = {n: sorted(test[n].astype(str).unique()) for n, t, _ in spec if t == "cat"}
    CH = corr(design(test, spec, cats))
    Hpos = test[test.target == 1]
    iu = np.triu_indices_from(CH, 1)
    for i in range(lib.N_CTX):
        ctx = lib.context(w, i, pool)
        rest = pool.drop(index=ctx.index)
        fresh = rest.iloc[rng.choice(len(rest), 500, replace=False)]
        data = {"Prompt (100 echt)": ctx, "Echt (500 neu)": fresh}
        for s in SETS:
            data[s] = (lib.load_run(w, i, s, spec) if s in ("splus", "s0")
                       else lib.read(f"{lib.OUT}/samples/{w}_{i:02d}_{s}.csv", spec))
        for lab, D in data.items():
            CD = corr(design(D, spec, cats))
            ok = np.isfinite(CD[iu]) & np.isfinite(CH[iu])
            # a column without variation in D has correlation 0 with everything (not missing)
            diff = np.abs(np.nan_to_num(CD[iu], nan=0.0) - CH[iu])[np.isfinite(CH[iu])]
            pos = D[D.target == 1]
            rows.append({"welt": w, "kontext": i, "daten": lab, "marginal": marg(D, test, spec),
                         "marginal_pos": marg(pos, Hpos, spec) if len(pos) >= 5 else np.nan,
                         "abhaengigkeit": float(diff.mean())})
    print(w, "done", flush=True)

d = pd.DataFrame(rows)
d.to_csv(f"{lib.OUT}/b3_treue_je_kontext.csv", index=False)
out = []
for (w, s), g in d.groupby(["welt", "daten"], sort=False):
    rec = {"welt": w, "daten": s}
    for c in ("marginal", "marginal_pos", "abhaengigkeit"):
        x = g[c].to_numpy(float)
        x = x[np.isfinite(x)]
        v, se, df, n = gepaart(x)
        lo, hi = ki(v, se, df, 0.95)
        rec[c] = v
        rec[f"{c}_ki"] = f"[{lo:.3f}; {hi:.3f}]"
        rec[f"{c}_n"] = n
    out.append(rec)
res = pd.DataFrame(out)
res.to_csv(f"{lib.OUT}/b3_treue.csv", index=False)
pd.set_option("display.width", 250)
print(res[["welt", "daten", "marginal", "marginal_pos", "marginal_pos_n", "abhaengigkeit"]].round(3).to_string(index=False))
