"""B3b: which features drive the marginal infidelity of the LLM data? Per feature TV (categorical) / KS (numeric)
against the holdout, mean over 20 contexts; plus heaping: share of numeric values that are multiples of 5/10/100."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import lib

rows = []
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    for i in range(lib.N_CTX):
        ctx = lib.context(w, i, pool)
        sets = {"Prompt": ctx, "S+": lib.load_run(w, i, "splus", spec), "S0": lib.load_run(w, i, "s0", spec),
                "NB": lib.read(f"{lib.OUT}/samples/{w}_{i:02d}_nb.csv", spec)}
        for lab, D in sets.items():
            for n, t, s in spec:
                if t == "cat":
                    p = D[n].astype(str).value_counts(normalize=True); q = test[n].astype(str).value_counts(normalize=True)
                    v = 0.5 * p.subtract(q, fill_value=0).abs().sum(); extra = np.nan
                else:
                    x = D[n].to_numpy(float)
                    v = ks_2samp(x, test[n].to_numpy(float)).statistic
                    step = 100 if np.nanmedian(np.abs(test[n])) > 500 else (10 if np.nanmedian(np.abs(test[n])) > 20 else None)
                    extra = np.mean(np.mod(x, step) == 0) if step and t == "int" else np.nan
                rows.append({"welt": w, "daten": lab, "merkmal": n, "abstand": v, "rund": extra,
                             "mittel": D[n].astype(float).mean() if t != "cat" else np.nan,
                             "mittel_holdout": test[n].astype(float).mean() if t != "cat" else np.nan})
d = pd.DataFrame(rows)
t = d.groupby(["welt", "merkmal", "daten"]).mean(numeric_only=True).unstack("daten")
pd.set_option("display.width", 250)
print(t["abstand"][["Prompt", "NB", "S0", "S+"]].round(3).to_string())
r = d[d.rund.notna()].groupby(["welt", "merkmal", "daten"]).rund.mean().unstack("daten")
print("\nshare of round values (multiples of 10 or 100), holdout reference below")
hold = []
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    for n, tt, s in spec:
        if tt == "int":
            step = 100 if np.nanmedian(np.abs(test[n])) > 500 else (10 if np.nanmedian(np.abs(test[n])) > 20 else None)
            if step:
                hold.append({"welt": w, "merkmal": n, "Holdout": np.mean(np.mod(test[n].to_numpy(float), step) == 0)})
print(r[["Prompt", "NB", "S0", "S+"]].join(pd.DataFrame(hold).set_index(["welt", "merkmal"])).round(3).to_string())
d.to_csv(f"{lib.OUT}/b3b_merkmale.csv", index=False)
