"""B9: how much do H1 and H3 move if the fixed holdout were drawn again?

The confirmatory intervals treat contexts as units and the holdout as fixed. Here the TSTR models of S+, S0
and NB (10 official draws) are fitted once; their scores on the holdout are kept, and the holdout rows are
resampled with replacement (200 times, per world, the same resample for all runs of that world). For every
resample H1 (S+ - S0) and H3 (S+ - NB) are recomputed exactly like the primary estimate (mean of LR and RF
AUROC, one-class runs = 0.5, mean per world, equal weights over the plausible worlds).
Result: standard deviation of the estimates over holdout resamples, compared with the reported SE.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import recompute_lib as R  # noqa: E402

B = 200
rng = np.random.default_rng(909)


def scores(train, test, spec):
    """Test scores of LR and RF fitted exactly as in the project's TSTR (None for one-class training data)."""
    y = train["target"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return None
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [n for n, t, _ in spec if t != "cat"]
    cat = [n for n, t, _ in spec if t == "cat"]
    cols = [n for n, _, _ in spec]
    out = []
    for kind in ("lr", "rf"):
        if kind == "lr":
            prep = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
            mdl = LogisticRegression(C=1.0, max_iter=2000)
        else:
            prep = ColumnTransformer([("n", "passthrough", num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
            mdl = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=0, n_jobs=-1)
        p = Pipeline([("v", prep), ("m", mdl)]).fit(train[cols], y)
        out.append(p.predict_proba(test[cols])[:, 1])
    return out


t0 = time.time()
est = {"H1": np.zeros(B), "H3": np.zeros(B)}
point = {}
per_world = {}
for w in lib.PLAUSIBLE:
    spec, test, pool = lib.load_world(w)
    yt = test["target"].to_numpy(int)
    idx = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]
    store = {"splus": [], "s0": [], "nb": []}
    for i in range(lib.N_CTX):
        ctx = lib.context(w, i, pool)
        for arm in ("splus", "s0"):
            store[arm].append([scores(lib.load_run(w, i, arm, spec), test, spec)])
        store["nb"].append([scores(lib.nb_sample(ctx, spec, lib.N_SYNTH, lib.NB_SEED + k), test, spec) for k in range(10)])
    print(w, "fitted", round(time.time() - t0), "s", flush=True)

    def auc(sc, sel):
        return 0.5 if sc is None else (roc_auc_score(yt[sel], sc[0][sel]) + roc_auc_score(yt[sel], sc[1][sel])) / 2

    def world_means(sel):
        u = {a: np.array([np.mean([auc(sc, sel) for sc in store[a][i]]) for i in range(lib.N_CTX)]) for a in store}
        return (u["splus"] - u["s0"]).mean(), (u["splus"] - u["nb"]).mean()

    full = np.arange(len(yt))
    point[w] = world_means(full)
    per_world[w] = np.array([world_means(s) for s in idx])
    print(w, "bootstrapped", round(time.time() - t0), "s", flush=True)

h1 = np.mean([per_world[w][:, 0] for w in lib.PLAUSIBLE], axis=0)
h3 = np.mean([per_world[w][:, 1] for w in lib.PLAUSIBLE], axis=0)
rows = [{"groesse": "H1", "punkt": np.mean([point[w][0] for w in lib.PLAUSIBLE]), "sd_holdout": h1.std(ddof=1),
         "se_berichtet": 0.012893},
        {"groesse": "H3", "punkt": np.mean([point[w][1] for w in lib.PLAUSIBLE]), "sd_holdout": h3.std(ddof=1),
         "se_berichtet": 0.010431}]
for w in lib.PLAUSIBLE:
    rows.append({"groesse": f"S+ − S0 {w}", "punkt": point[w][0], "sd_holdout": per_world[w][:, 0].std(ddof=1)})
    rows.append({"groesse": f"S+ − NB {w}", "punkt": point[w][1], "sd_holdout": per_world[w][:, 1].std(ddof=1)})
res = pd.DataFrame(rows)
res["anteil_varianz"] = res.sd_holdout ** 2 / (res.sd_holdout ** 2 + res.se_berichtet ** 2)
res.to_csv(f"{lib.OUT}/b9_holdout_bootstrap.csv", index=False)
print(res.round(4).to_string(index=False))
