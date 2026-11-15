"""Batch for A1 (extra baselines), A2 (NB with the prevalence of each LLM run), A8 (300-row truncation)
and A9 (augmentation). One CSV per world and context in ergebnisse/batch/ (resumable).

Rows: one per evaluated synthetic data set (draw level). Conditions:
  smote, copula, copula_k            new baselines, 10 draws, 500 rows, TSTR
  nb_prev_splus, nb_prev_s0          NB sampler with exactly as many positives as the LLM run, 10 draws, TSTR
  splus_300, s0_300                  first 300 rows of the main runs (as in the explorative n = 0 runs)
  aug_<x>                            augmentation: 100 real context rows + 500 synthetic rows of <x>
Standard TSTR of REAL, NB, S+ and S0 comes from recompute_main.csv (same code, same platform).
Draw 0 of every baseline is saved to ergebnisse/samples/ for the distance analysis (A4).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

DRAWS = 10
SEEDS = {"smote": 5101, "copula": 6101, "copula_k": 7101, "nb_prev_splus": 8101, "nb_prev_s0": 9101}
os.makedirs(f"{lib.OUT}/batch", exist_ok=True)
os.makedirs(f"{lib.OUT}/samples", exist_ok=True)
mom = json.load(open(f"{lib.OUT}/simkredit_loginc_moments.json"))
ITEMS = {"adult": ["sex=Male", "race=White", "marital-status=Married-civ-spouse", "education=Bachelors",
                   "occupation=Exec-managerial", "age", "hours-per-week"],
         "osi": ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration", "Administrative", "Month=Nov",
                 "VisitorType=New_Visitor"],
         "simkredit": list(lib.ITEMS)}
GEN = {"smote": lib.smote_nc, "copula": lib.gauss_copula, "copula_k": lib.gauss_copula_class}


def fidelity(df, w):
    """Label fidelity (SimKredit): AUROC of the world's own true risk direction for the generated labels."""
    from sklearn.metrics import roc_auc_score
    y = df["target"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return np.nan
    s = lib.risk_term(df, mom["m_log"], mom["s_log"]) * (1 if w == "simkredit_p" else -1)
    return float(roc_auc_score(y, s))


t0 = time.time()
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    items = ITEMS[lib.fam(w)]
    for i in range(lib.N_CTX):
        path = f"{lib.OUT}/batch/{w}_{i:02d}.csv"
        if os.path.exists(path):
            continue
        ctx = lib.context(w, i, pool)
        rows = []

        def add(cond, draw, df, train=None, **extra):
            tr = df if train is None else train
            lr, rf = lib.tstr(tr, test, spec)
            r = {"welt": w, "kontext": i, "bedingung": cond, "draw": draw, "auroc_lr": lr, "auroc_rf": rf,
                 "auroc": (lr + rf) / 2, "n": len(df), "n_pos": int(df["target"].sum()),
                 "praevalenz": float(df["target"].mean()), **lib.r_values(df, items), **extra}
            if lib.fam(w) == "simkredit":
                r["fidelity"] = fidelity(df, w)
            rows.append(r)

        # prompt itself (for r values and fidelity; TSTR = REAL)
        add("real", 0, ctx)
        runs = {arm: lib.load_run(w, i, arm, spec) for arm in ("splus", "s0")}
        for arm, run in runs.items():
            add(f"{arm}_300", 0, run.head(300))
            add(f"aug_{arm}", 0, run, train=pd.concat([ctx, run], ignore_index=True))
            # NB with exactly the LLM run's number of positives
            for k in range(DRAWS):
                d = lib.nb_fixed(ctx, spec, len(run), int(run["target"].sum()), SEEDS[f"nb_prev_{arm}"] + k)
                add(f"nb_prev_{arm}", k, d)
        for k in range(DRAWS):
            d = lib.nb_sample(ctx, spec, lib.N_SYNTH, lib.NB_SEED + k)  # identical to the official NB draws
            add("aug_nb", k, d, train=pd.concat([ctx, d], ignore_index=True))
            if k == 0:
                d.to_csv(f"{lib.OUT}/samples/{w}_{i:02d}_nb.csv", index=False)
        for name, gen in GEN.items():
            for k in range(DRAWS):
                d = gen(ctx, spec, lib.N_SYNTH, SEEDS[name] + k)
                add(name, k, d)
                add(f"aug_{name}", k, d, train=pd.concat([ctx, d], ignore_index=True))
                if k == 0:
                    d.to_csv(f"{lib.OUT}/samples/{w}_{i:02d}_{name}.csv", index=False)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{w} ctx{i:02d} done {time.time() - t0:.0f}s", flush=True)
print("FERTIG", flush=True)
