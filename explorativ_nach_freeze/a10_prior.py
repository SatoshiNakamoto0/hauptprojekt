"""A10: prior pull versus attenuation per arm (SimKredit), without new runs.

For each context and generator, the seven feature-target associations of the generated data (r_gen) are
compared with those of the prompt rows (r_prompt) in both worlds P and K. With e = everyday sign
(config: zusammenhaenge.simkredit), x = e * r_prompt and y = e * r_gen, the 14 points (7 associations x 2
worlds) of one context are fitted by OLS:  y = beta * x + pi.
  beta  share of the prompt's association pattern that the generator reproduces (1 = all, 0 = none)
  pi    shift towards the everyday expectation that does not depend on the prompt = prior pull
Because P and K carry opposite patterns on the same rows, attenuation (beta < 1) and prior pull (pi > 0)
are separable; Z in the project contrasts S+ with S0 and cannot see a prior acting in both arms.
For n = 0 (no prompt rows) x is the population association of each world.
Estimates: mean over contexts with 95 % t-interval (explorative, no tests).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

ITEMS = list(lib.ITEMS)
E = np.array([lib.ITEMS[k] for k in ITEMS], float)
RC = [f"r:{k}" for k in ITEMS]
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
pop = {w: m[(m.phase == "population") & (m.welt == w)][RC].to_numpy(float)[0] for w in ("simkredit_p", "simkredit_k")}


def fit(xp, xk, yp, yk):
    x = np.concatenate([E * xp, E * xk])
    y = np.concatenate([E * yp, E * yk])
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 6 or not np.isfinite(yp).any() or not np.isfinite(yk).any():
        return np.nan, np.nan
    X = np.column_stack([x[ok], np.ones(ok.sum())])
    beta, pi = np.linalg.lstsq(X, y[ok], rcond=None)[0]
    return float(beta), float(pi)


def summarise(rows, label):
    d = pd.DataFrame(rows)
    out = []
    for (grp, arm), g in d.groupby(["gruppe", "arm"], sort=False):
        rec = {"gruppe": grp, "arm": arm}
        for col in ("beta", "pi"):
            wert, se, df, n = gepaart(g[col].to_numpy(float))
            lo, hi = ki(wert, se, df, 0.95)
            rec.update({col: wert, f"{col}_lo": lo, f"{col}_hi": hi, "n": n})
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(f"{lib.OUT}/a10_{label}.csv", index=False)
    d.to_csv(f"{lib.OUT}/a10_{label}_je_kontext.csv", index=False)
    return res


def llm_rows():
    rows = []
    h = m[m.welt.isin(["simkredit_p", "simkredit_k"])]
    # main run, 20 contexts, 500 rows
    for i in range(20):
        g = h[(h.phase == "haupt") & (h.kontext == i)].set_index(["welt", "bedingung"])
        xp, xk = g.loc[("simkredit_p", "real"), RC].to_numpy(float), g.loc[("simkredit_k", "real"), RC].to_numpy(float)
        for arm in ("splus", "s0"):
            b, p = fit(xp, xk, g.loc[("simkredit_p", arm), RC].to_numpy(float), g.loc[("simkredit_k", arm), RC].to_numpy(float))
            rows.append({"gruppe": "haupt_n100", "arm": arm, "kontext": i, "beta": b, "pi": p})
    # explorative dose-response, 5 contexts, 300 rows
    e = h[h.phase == "explorativ"]
    for n in (0, 10, 25, 50, 100):
        for i in range(5):
            g = e[(e.kontext == i) & (e.n_beispiele == n)].set_index(["welt", "bedingung"])
            if n == 0:
                xp, xk = pop["simkredit_p"], pop["simkredit_k"]
            else:
                xp, xk = g.loc[("simkredit_p", "real"), RC].to_numpy(float), g.loc[("simkredit_k", "real"), RC].to_numpy(float)
            for arm in ("splus", "s0"):
                if (("simkredit_p", arm) not in g.index) or (("simkredit_k", arm) not in g.index):
                    continue
                b, p = fit(xp, xk, g.loc[("simkredit_p", arm), RC].to_numpy(float),
                           g.loc[("simkredit_k", arm), RC].to_numpy(float))
                rows.append({"gruppe": f"explorativ_n{n:03d}", "arm": arm, "kontext": i, "beta": b, "pi": p})
    return rows


def baseline_rows():
    rows = []
    bt = pd.concat([pd.read_csv(f"{lib.OUT}/batch/{w}_{i:02d}.csv") for w in ("simkredit_p", "simkredit_k")
                    for i in range(20)], ignore_index=True)
    for name, cond in (("NB", "aug_nb"), ("SMOTE", "aug_smote"), ("Copula", "aug_copula"), ("Copula je Klasse", "aug_copula_k"),
                       ("S+ (Kontrolle)", "aug_splus"), ("S0 (Kontrolle)", "aug_s0")):
        for i in range(20):
            g = bt[bt.kontext == i]
            xp = g[(g.welt == "simkredit_p") & (g.bedingung == "real")][RC].to_numpy(float)[0]
            xk = g[(g.welt == "simkredit_k") & (g.bedingung == "real")][RC].to_numpy(float)[0]
            gp = g[(g.welt == "simkredit_p") & (g.bedingung == cond)].sort_values("draw")
            gk = g[(g.welt == "simkredit_k") & (g.bedingung == cond)].sort_values("draw")
            fits = [fit(xp, xk, a, b) for a, b in zip(gp[RC].to_numpy(float), gk[RC].to_numpy(float))]
            fits = np.array(fits, float)
            rows.append({"gruppe": "haupt_n100", "arm": name, "kontext": i, "beta": np.nanmean(fits[:, 0]),
                         "pi": np.nanmean(fits[:, 1])})
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(summarise(llm_rows(), "llm").round(3).to_string(index=False))
    if len(sys.argv) > 1 and sys.argv[1] == "baselines":
        print(summarise(baseline_rows(), "baselines").round(3).to_string(index=False))


def z_decomposition():
    """Same idea with the project's own Z (S+ vs S0 contrast per context, analyse.zug):
    Z_P = data-following advantage + prior, Z_K = -data-following advantage + prior, hence
    (Z_P + Z_K) / 2 = prior pull of names relative to codes, (Z_P - Z_K) / 2 = better reproduction of the prompt."""
    import yaml
    from analyse import zug
    cfg = yaml.safe_load(open(f"{lib.B}/config.yaml"))
    zp, zk = zug(m, cfg, "simkredit_p"), zug(m, cfg, "simkredit_k")
    ok = np.isfinite(zp) & np.isfinite(zk)
    out = []
    for name, x in (("Z_P", zp[ok]), ("Z_K", zk[ok]), ("(Z_P + Z_K)/2  Prior-Zug der Namen", (zp + zk)[ok] / 2),
                    ("(Z_P − Z_K)/2  bessere Wiedergabe des Prompts", (zp - zk)[ok] / 2)):
        w, se, df, n = gepaart(x)
        lo, hi = ki(w, se, df, 0.95)
        out.append({"groesse": name, "wert": w, "lo": lo, "hi": hi, "n": n})
    res = pd.DataFrame(out)
    res.to_csv(f"{lib.OUT}/a10_z_zerlegung.csv", index=False)
    return res


def per_world_shift():
    """Descriptive: mean everyday-direction association (e * r, mean over the 7 items) of prompt and generated
    data per world, main run, plus the item-wise shift y - x."""
    h = m[(m.phase == "haupt") & m.welt.isin(["simkredit_p", "simkredit_k"])]
    rows, items = [], []
    for w in ("simkredit_p", "simkredit_k"):
        g = h[h.welt == w]
        x = g[g.bedingung == "real"].set_index("kontext")[RC] * E
        for arm in ("splus", "s0"):
            y = g[g.bedingung == arm].set_index("kontext")[RC] * E
            idx = y.dropna().index.intersection(x.index)
            rows.append({"welt": w, "arm": arm, "prompt": float(x.loc[idx].mean(1).mean()),
                         "erzeugt": float(y.loc[idx].mean(1).mean()), "n": len(idx)})
            for k, c in zip(ITEMS, RC):
                d = (y.loc[idx, c] - x.loc[idx, c]).to_numpy(float)
                wv, se, df, n = gepaart(d)
                lo, hi = ki(wv, se, df, 0.95)
                items.append({"welt": w, "arm": arm, "zusammenhang": k, "prompt": float(x.loc[idx, c].mean()),
                              "verschiebung": wv, "lo": lo, "hi": hi})
    pd.DataFrame(items).to_csv(f"{lib.OUT}/a10_items.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(items)


def sensitivity_population_x():
    """Sensitivity: x = population associations instead of the prompt's (removes sampling noise in x)."""
    rows = []
    h = m[(m.phase == "haupt") & m.welt.isin(["simkredit_p", "simkredit_k"])]
    for i in range(20):
        g = h[h.kontext == i].set_index(["welt", "bedingung"])
        for arm in ("splus", "s0"):
            b, p = fit(pop["simkredit_p"], pop["simkredit_k"], g.loc[("simkredit_p", arm), RC].to_numpy(float),
                       g.loc[("simkredit_k", arm), RC].to_numpy(float))
            rows.append({"gruppe": "haupt_n100_x_population", "arm": arm, "kontext": i, "beta": b, "pi": p})
    return summarise(rows, "sens_population")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "extra":
    print(z_decomposition().round(4).to_string(index=False))
    a, b = per_world_shift()
    print(a.round(3).to_string(index=False))
    print(b.round(3).to_string(index=False))
    print(sensitivity_population_x().round(3).to_string(index=False))
