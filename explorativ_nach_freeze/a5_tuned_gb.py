"""A5: tuned gradient boosting as a second TSTR evaluator (no new runs).

Evaluator: GradientBoostingClassifier (one-hot categoricals, learning_rate 0.05, min_samples_leaf 5).
Hyperparameters chosen per training set by 3-fold stratified CV (AUROC) on that training set only,
grid: n_estimators {100, 300} x max_depth {2, 3}. Fewer than 3 rows in a class: default (100, 3) without
tuning; one class: AUROC 0.5 (project rule).
Conditions: REAL, NB (the 10 official draws 2101-2110), S+, S0. Output: ergebnisse/a5/<welt>_<kontext>.csv
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

GRID = list(itertools.product([100, 300], [2, 3]))  # n_estimators x max_depth, learning_rate 0.05
NB_DRAWS = 10
os.makedirs(f"{lib.OUT}/a5", exist_ok=True)


def model(spec, n_est, depth):
    num = [n for n, t, _ in spec if t != "cat"]
    cat = [n for n, t, _ in spec if t == "cat"]
    prep = ColumnTransformer([("num", "passthrough", num), ("kat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("v", prep), ("m", GradientBoostingClassifier(n_estimators=n_est, max_depth=depth, learning_rate=0.05,
                                                                    min_samples_leaf=5, random_state=0))])


def tuned_auroc(train, test, spec):
    y = train["target"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return 0.5, "konstant"
    X = train[[n for n, _, _ in spec]]
    best = (100, 3)
    if np.bincount(y).min() >= 3:
        cv = StratifiedKFold(3, shuffle=True, random_state=0)
        scores = []
        for g in GRID:
            s = []
            for a, b in cv.split(X, y):
                mdl = model(spec, *g).fit(X.iloc[a], y[a])
                s.append(roc_auc_score(y[b], mdl.predict_proba(X.iloc[b])[:, 1]))
            scores.append(np.mean(s))
        best = GRID[int(np.argmax(scores))]
    mdl = model(spec, *best).fit(X, y)
    Xt = test[[n for n, _, _ in spec]]
    return float(roc_auc_score(test["target"].to_numpy(int), mdl.predict_proba(Xt)[:, 1])), str(best)


if __name__ == "__main__":
    worlds = sys.argv[1:] or lib.WORLDS
    t0 = time.time()
    for w in worlds:
        spec, test, pool = lib.load_world(w)
        for i in range(lib.N_CTX):
            path = f"{lib.OUT}/a5/{w}_{i:02d}.csv"
            if os.path.exists(path):
                continue
            ctx = lib.context(w, i, pool)
            rows = []
            a, g = tuned_auroc(ctx, test, spec)
            rows.append({"welt": w, "kontext": i, "bedingung": "real", "draw": 0, "auroc_gb": a, "param": g})
            for k in range(NB_DRAWS):
                a, g = tuned_auroc(lib.nb_sample(ctx, spec, lib.N_SYNTH, lib.NB_SEED + k), test, spec)
                rows.append({"welt": w, "kontext": i, "bedingung": "nb", "draw": k, "auroc_gb": a, "param": g})
            for arm in ("splus", "s0"):
                a, g = tuned_auroc(lib.load_run(w, i, arm, spec), test, spec)
                rows.append({"welt": w, "kontext": i, "bedingung": arm, "draw": 0, "auroc_gb": a, "param": g})
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{w} ctx{i:02d} done {time.time() - t0:.0f}s", flush=True)
    print("FERTIG", flush=True)
