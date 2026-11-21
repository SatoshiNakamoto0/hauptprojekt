"""B4: do names exaggerate the familiar associations on real data (Adult, OSI)? Plus a closer look at sex in Adult.
B5: transparent per-world ratios for SimKredit (generated / prompt association, everyday direction), with
bootstrap intervals over contexts. Explorative, no new runs.

Association = Pearson correlation of feature / indicator with the target (definition as in bewertung.r_werte).
Direction e = sign of the population association (real worlds) or everyday expectation (SimKredit, config).
Per context: ratio R = mean_s(e*r_gen) / mean_s(e*r_prompt) over the 7 configured associations
(R = 1: same strength as the prompt, > 1 exaggerated, < 1 attenuated).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

rng = np.random.default_rng(5150)
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
bt = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{lib.OUT}/batch/*.csv"))], ignore_index=True)
ITEMS = {"adult": ["sex=Male", "race=White", "marital-status=Married-civ-spouse", "education=Bachelors",
                   "occupation=Exec-managerial", "age", "hours-per-week"],
         "osi": ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration", "Administrative", "Month=Nov",
                 "VisitorType=New_Visitor"],
         "simkredit_p": list(lib.ITEMS), "simkredit_k": list(lib.ITEMS)}
SETS = {"S+": "aug_splus", "S0": "aug_s0", "NB": "aug_nb", "SMOTE": "smote", "Copula je Klasse": "copula_k"}


def boot_mean(x, B=10000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    bs = rng.choice(x, (B, len(x)), replace=True).mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(x)


rows, per_ctx = [], []
for w, items in ITEMS.items():
    rc = [f"r:{k}" for k in items]
    pop = m[(m.phase == "population") & (m.welt == w)][rc].to_numpy(float)[0]
    e = np.array([lib.ITEMS[k] for k in items], float) if w.startswith("simkredit") else np.sign(pop)
    prompt = bt[(bt.welt == w) & (bt.bedingung == "real")].set_index("kontext")[rc]
    for lab, cond in SETS.items():
        sub = bt[(bt.welt == w) & (bt.bedingung == cond)].copy()
        # a feature that does not vary in a data set with both classes has association 0, not "missing";
        # data sets with only one class carry no association at all and are skipped
        both = sub.n_pos.between(1, sub.n - 1)
        sub.loc[both, rc] = sub.loc[both, rc].fillna(0.0)
        g = sub[both].groupby("kontext")[rc].mean()  # mean over draws
        ratios = []
        for i in g.index:
            y, x = e * g.loc[i].to_numpy(float), e * prompt.loc[i].to_numpy(float)
            ratios.append(y.mean() / x.mean())
            per_ctx.append({"welt": w, "daten": lab, "kontext": i, "verhaeltnis": ratios[-1]})
        v, lo, hi, n = boot_mean(ratios)
        rows.append({"welt": w, "daten": lab, "verhaeltnis": v, "lo": lo, "hi": hi, "n": n})
res = pd.DataFrame(rows)
res.to_csv(f"{lib.OUT}/b4_b5_verhaeltnisse.csv", index=False)
pd.DataFrame(per_ctx).to_csv(f"{lib.OUT}/b4_b5_verhaeltnisse_je_kontext.csv", index=False)
pd.set_option("display.width", 200)
print("Ratio generated / prompt association strength (everyday direction), mean over contexts, 95% bootstrap CI")
print(res.round(3).to_string(index=False))

# ---- closer look at sex in Adult (S+, S0, prompt), 20 contexts
spec, test, pool = lib.load_world("adult")
out = []
for i in range(20):
    ctx = lib.context("adult", i, pool)
    for lab, d in (("Prompt", ctx), ("S+", lib.load_run("adult", i, "splus", spec)), ("S0", lib.load_run("adult", i, "s0", spec))):
        male = d["sex"].astype(str) == "Male"
        y = d["target"].to_numpy(float)
        rec = {"kontext": i, "daten": lab, "anteil_male": male.mean(),
               "p_hoch_male": y[male].mean() if male.any() else np.nan,
               "p_hoch_female": y[~male].mean() if (~male).any() else np.nan}
        for f, val in (("hours-per-week", None), ("occupation", "Exec-managerial"), ("marital-status", "Married-civ-spouse"),
                       ("education", "Bachelors")):
            x = d[f].to_numpy(float) if val is None else (d[f].astype(str) == val).to_numpy(float)
            rec[f"r_sex_{f}"] = np.corrcoef(male.to_numpy(float), x)[0, 1] if x.std() > 0 and male.std() > 0 else np.nan
        out.append(rec)
sx = pd.DataFrame(out)
sx.to_csv(f"{lib.OUT}/b4_adult_geschlecht_je_kontext.csv", index=False)
summ = sx.groupby("daten").mean(numeric_only=True).drop(columns="kontext")
summ["luecke_m_minus_f"] = summ.p_hoch_male - summ.p_hoch_female
print("\nAdult: sex in prompt and generated data (mean over 20 contexts)")
print(summ.round(3).to_string())
d = sx.pivot(index="kontext", columns="daten", values="p_hoch_male") - sx.pivot(index="kontext", columns="daten", values="p_hoch_female")
for lab in ("Prompt", "S+", "S0"):
    v, lo, hi, n = boot_mean(d[lab])
    print(f"income gap male - female {lab}: {v:+.3f} [{lo:+.3f}; {hi:+.3f}]")
v, lo, hi, n = boot_mean(d["S+"] - d["Prompt"])
print(f"S+ minus prompt gap: {v:+.3f} [{lo:+.3f}; {hi:+.3f}]")
