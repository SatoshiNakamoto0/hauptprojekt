"""A13: further association results of the paper on Somers' D(X|Y) (explorative, after the freeze; no new LLM runs).

A11 gives the main decomposition, strength ratios, Z split, positive control and second model. This script adds the
remaining Somers' D values that the paper plan reports, with the same definitions (functions imported from
a11_somersD.py: somers, fit, ratio, est; contexts as units, 95 % t-intervals):

  1. leave-one-out: beta / pi of S+ and S0 with one of the 7 SimKredit associations left out (main run, 20 contexts);
  2. population x: x = association in the pool of each world (the project's population, as in bewertung.py)
     instead of the prompt rows (main run);
  3. dose-response: 5 contexts, n = 0, 10, 25, 50, 100 example rows, 300 rows per run (n = 100: first 300 rows of
     the main run, as in config.yaml); x = the n example rows (daten.teilmenge), for n = 0 the population; the n = 0
     runs are the same for P and K, so their associations enter both worlds;
  4. labels without rows: mean association of the 5 SimKredit runs with n = 0 under S+, item by item;
  5. spread between draws: SD of pi over the 10 draws of each baseline per context (seeds as in a11), median over
     contexts;
  6. strength ratio R on the real worlds (Adult, OSI), main run; direction e = sign of the population correlation
     (as b4_b5_zusammenhaenge.py), items as there; a feature without variation counts as 0;
  7. second model (Llama 3.1 8B, first 10 contexts): R under S+ in P, K and Adult next to Qwen3-8B on the same
     contexts, and the Spearman correlation between TSTR AUROC (project protocol) and the number of positive rows
     over the 20 Llama runs (10 contexts x 2 arms) per SimKredit world.

Run from the project folder:  python explorativ_nach_freeze/a13_somersD_zusatz.py     (about 1 min)
Output: ergebnisse/a13_somersD_zusatz.csv (long format: analyse, generator, welt, variante, wert, lo, hi, n)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a11_somersD as a11  # noqa: E402  (also sets the paths of lib)
import lib  # noqa: E402
from daten import teilmenge  # noqa: E402  (nested example rows of the explorative part)

P, K = a11.W
ARMS = ("splus", "s0")
EXPL = f"{lib.B}/laeufe/explorativ"
LLAMA = f"{a11.EX}/zweitmodell/llama31_8b"
REAL = {"adult": ["sex=Male", "race=White", "marital-status=Married-civ-spouse", "education=Bachelors",
                  "occupation=Exec-managerial", "age", "hours-per-week"],
        "osi": ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration", "Administrative", "Month=Nov",
                "VisitorType=New_Visitor"]}
M = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
OUT = []


def put(analyse, generator, welt, variante, v):
    OUT.append({"analyse": analyse, "generator": generator, "welt": welt, "variante": variante, **a11.est(v)})


def somers_items(df, items, zero_if_constant=False):
    """a11.somers for any list of items."""
    y = df["target"].to_numpy(int)
    out = []
    for it in items:
        if "=" in it:
            sp, v = it.split("=", 1)
            x = df[sp].astype(str).isin(v.split("|")).to_numpy(float)
        else:
            x = df[it].to_numpy(float)
        if len(np.unique(y)) < 2:
            out.append(np.nan)
        elif x.std() == 0:
            out.append(0.0 if zero_if_constant else np.nan)
        else:
            out.append(2 * roc_auc_score(y, x) - 1)
    return np.array(out, float)


def ratio_real(x, y, e):
    x, y = e * x, e * y
    return float(np.sum(y) / np.sum(x)) if np.isfinite(x).all() and np.isfinite(y).all() else np.nan


def only(v, keep):
    return np.where(keep, v, np.nan)


def main():
    world = {w: lib.load_world(w) for w in a11.W}
    spec = world[P][0]
    ctx = {(w, i): lib.context(w, i, world[w][2]) for w in a11.W for i in range(20)}
    x = {k: a11.somers(c) for k, c in ctx.items()}
    run = {(w, i, a): a11.somers(lib.load_run(w, i, a, spec)) for w in a11.W for i in range(20) for a in ARMS}
    pop = {w: a11.somers(world[w][2]) for w in a11.W}

    # 1 leave-one-out and 2 population x (main run)
    for a in ARMS:
        for j, item in enumerate(a11.ITEMS):
            keep = np.arange(len(a11.ITEMS)) != j
            f = np.array([a11.fit(only(x[(P, i)], keep), only(x[(K, i)], keep), only(run[(P, i, a)], keep),
                                  only(run[(K, i, a)], keep)) for i in range(20)], float)
            put("leave-one-out: pi", a, "SimKredit", f"without {item}", f[:, 1])
        f = np.array([a11.fit(pop[P], pop[K], run[(P, i, a)], run[(K, i, a)]) for i in range(20)], float)
        put("population x: beta", a, "SimKredit", "x = pool", f[:, 0])
        put("population x: pi", a, "SimKredit", "x = pool", f[:, 1])

    # 3 dose-response and 4 labels without rows
    for n in (0, 10, 25, 50, 100):
        fits = {a: [] for a in ARMS}
        for i in range(5):
            for a in ARMS:
                if n == 0:
                    path = f"{EXPL}/simkredit/ctx{i:02d}_n000_{a}.csv"
                    if not os.path.exists(path):
                        continue
                    y = a11.somers(lib.read(path, spec))
                    fits[a].append(a11.fit(pop[P], pop[K], y, y))
                    continue
                xs = {w: a11.somers(teilmenge(ctx[(w, i)], n)) for w in a11.W}
                ys = {w: a11.somers(lib.load_run(w, i, a, spec).iloc[:300] if n == 100 else
                                    lib.read(f"{EXPL}/{w}/ctx{i:02d}_n{n:03d}_{a}.csv", spec)) for w in a11.W}
                fits[a].append(a11.fit(xs[P], xs[K], ys[P], ys[K]))
        for a in ARMS:
            if fits[a]:
                f = np.array(fits[a], float)
                put("dose-response: beta", a, "SimKredit", f"n = {n}", f[:, 0])
                put("dose-response: pi", a, "SimKredit", f"n = {n}", f[:, 1])
    labels_only = np.array([a11.somers(lib.read(f"{EXPL}/simkredit/ctx{i:02d}_n000_splus.csv", spec))
                            for i in range(5)], float)
    for j, item in enumerate(a11.ITEMS):
        put(f"labels without rows: association (common-sense sign {int(a11.E[j]):+d})", "splus", "SimKredit", item,
            labels_only[:, j])

    # 5 spread of pi between the 10 draws of each baseline
    for name, (gen, seed) in a11.BASE.items():
        sd = []
        for i in range(20):
            f = np.array([a11.fit(x[(P, i)], x[(K, i)], a11.somers(gen(ctx[(P, i)], spec, lib.N_SYNTH, seed + k)),
                                  a11.somers(gen(ctx[(K, i)], spec, lib.N_SYNTH, seed + k)))
                          for k in range(a11.DRAWS)], float)
            sd.append(np.nanstd(f[:, 1], ddof=1))
        OUT.append({"analyse": "SD of pi between draws (median over contexts)", "generator": name,
                    "welt": "SimKredit", "variante": f"{a11.DRAWS} draws", "wert": float(np.median(sd)),
                    "lo": float(np.min(sd)), "hi": float(np.max(sd)), "n": len(sd)})

    # 6 strength ratio on the real worlds and 7 second model
    signs = {}
    for w, items in REAL.items():
        spec_w, _, pool = lib.load_world(w)
        e = np.sign(M[(M.phase == "population") & (M.welt == w)][[f"r:{k}" for k in items]].to_numpy(float)[0])
        signs[w] = e
        for a in ARMS:
            put("strength ratio R", a, w, "main run, 20 contexts",
                [ratio_real(somers_items(lib.context(w, i, pool), items, True),
                            somers_items(lib.load_run(w, i, a, spec_w), items, True), e) for i in range(20)])
    spec_a, _, pool_a = lib.load_world("adult")
    for src in ("Llama 3.1 8B", "Qwen3-8B"):
        def gen_run(w, i, s=spec, src=src):
            return (lib.read(f"{LLAMA}/{w}/ctx{i:02d}_splus.csv", s) if src.startswith("Llama")
                    else lib.load_run(w, i, "splus", s))
        for w in a11.W:
            put("strength ratio R, S+", src, w, "first 10 contexts",
                [a11.ratio(a11.somers(ctx[(w, i)], True), a11.somers(gen_run(w, i), True)) for i in range(10)])
        put("strength ratio R, S+", src, "adult", "first 10 contexts",
            [ratio_real(somers_items(lib.context("adult", i, pool_a), REAL["adult"], True),
                        somers_items(gen_run("adult", i, spec_a), REAL["adult"], True), signs["adult"])
             for i in range(10)])
    for w in a11.W:
        test = world[w][1]
        auroc, pos = [], []
        for i in range(10):
            for a in ARMS:
                g = lib.read(f"{LLAMA}/{w}/ctx{i:02d}_{a}.csv", spec)
                auroc.append(np.mean(lib.tstr(g, test, spec)))
                pos.append(int(g["target"].sum()))
        OUT.append({"analyse": "Spearman: TSTR AUROC vs. number of positive rows", "generator": "Llama 3.1 8B",
                    "welt": w, "variante": "20 runs (10 contexts x S+ and S0)",
                    "wert": float(spearmanr(auroc, pos)[0]), "lo": np.nan, "hi": np.nan, "n": len(pos)})

    out = pd.DataFrame(OUT)
    out.to_csv(f"{lib.OUT}/a13_somersD_zusatz.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
