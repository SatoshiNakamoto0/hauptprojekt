"""A10 robustness: leave one association out (Pearson r from messwerte.csv, main run)."""
import os
import sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import a10_prior as A
from analyse import gepaart, ki

h = A.m[(A.m.phase == "haupt") & A.m.welt.isin(["simkredit_p", "simkredit_k"])]
rows = []
for drop in [None] + A.ITEMS:
    keep = np.array([it != drop for it in A.ITEMS])
    for arm in ("splus", "s0"):
        pis, betas = [], []
        for i in range(20):
            g = h[h.kontext == i].set_index(["welt", "bedingung"])
            v = [g.loc[(w, c), A.RC].to_numpy(float) for w, c in (("simkredit_p", "real"), ("simkredit_k", "real"),
                                                                   ("simkredit_p", arm), ("simkredit_k", arm))]
            E0 = A.E
            A.E = E0[keep]
            b, p = A.fit(*[x[keep] for x in v])
            A.E = E0
            pis.append(p); betas.append(b)
        w_, se, df, n = gepaart(np.array(pis)); lo, hi = ki(w_, se, df, 0.95)
        rows.append({"ohne": drop or "(alle)", "arm": arm, "pi": w_, "lo": lo, "hi": hi, "beta": np.nanmean(betas), "n": n})
out = pd.DataFrame(rows)
out.to_csv(f"{lib.OUT}/a10_loo.csv", index=False)
print(out.round(3).to_string(index=False))
