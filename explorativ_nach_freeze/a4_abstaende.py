"""A4: copying and distances (no new runs).

Gower distance (numeric: |a - b| / (q99 - q1 of the pool), capped at 1; categorical: 0/1), mean over the
eight features. For every generated row: distance to the nearest of the 100 prompt rows (d_prompt) and to
the nearest of 2 000 holdout rows (d_hold). Reference: 500 other holdout rows (real, unseen rows) of the same
world, whose distances define the context-specific thresholds tau_p and tau_h (5th percentiles).
Per data set:
  exakt          share of exact prompt copies (d_prompt = 0)
  nah            share with d_prompt < tau_p (real rows: 5 % by construction)
  median_rel     median d_prompt relative to the median of the real reference rows
  holdout_nah    share with d_hold < tau_h and d_prompt >= tau_p (near a test row although not near the prompt;
                 real rows: about 5 %) - a coarse memorisation indicator, exact matches were checked before
Data sets: S+, S0 (main runs) and draw 0 of NB, SMOTE, Copula, Copula je Klasse.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

rng = np.random.default_rng(4040)
SETS = ["splus", "s0", "nb", "smote", "copula", "copula_k"]


def encoder(spec, pool):
    num = [n for n, t, _ in spec if t != "cat"]
    cat = [n for n, t, _ in spec if t == "cat"]
    rng_ = {n: max(np.quantile(pool[n].astype(float), 0.99) - np.quantile(pool[n].astype(float), 0.01), 1e-9) for n in num}
    cats = {n: {c: j for j, c in enumerate(sorted(pool[n].astype(str).unique()))} for n in cat}

    def f(df):
        a = np.column_stack([df[n].to_numpy(float) / rng_[n] for n in num])
        b = np.column_stack([df[n].astype(str).map(lambda v, n=n: cats[n].get(v, -1)).to_numpy(float) for n in cat])
        return a, b
    return f


def nearest(A, B, chunk=250):
    (an, ac), (bn, bc) = A, B
    out = np.empty(len(an))
    k = an.shape[1] + ac.shape[1]
    for s in range(0, len(an), chunk):
        dn = np.minimum(np.abs(an[s:s + chunk, None, :] - bn[None, :, :]), 1.0).sum(-1)
        dc = (ac[s:s + chunk, None, :] != bc[None, :, :]).sum(-1)
        out[s:s + chunk] = ((dn + dc) / k).min(1)
    return out


rows = []
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    enc = encoder(spec, pool)
    perm = rng.permutation(len(test))
    ref, hold = test.iloc[perm[:500]], test.iloc[perm[500:2500]]
    He = enc(hold)
    for i in range(lib.N_CTX):
        ctx = lib.context(w, i, pool)
        Pe = enc(ctx)
        Re = enc(ref)
        rp, rh = nearest(Re, Pe), nearest(Re, He)
        tau_p, tau_h, med = np.quantile(rp, 0.05), np.quantile(rh, 0.05), np.median(rp)
        for s in SETS:
            try:
                d = lib.load_run(w, i, s, spec) if s in ("splus", "s0") else lib.read(f"{lib.OUT}/samples/{w}_{i:02d}_{s}.csv", spec)
            except FileNotFoundError:
                continue
            De = enc(d)
            dp, dh = nearest(De, Pe), nearest(De, He)
            rows.append({"welt": w, "kontext": i, "daten": s, "exakt": float((dp == 0).mean()), "nah": float((dp < tau_p).mean()),
                         "median_rel": float(np.median(dp) / med) if med > 0 else np.nan,
                         "holdout_nah": float(((dh < tau_h) & (dp >= tau_p)).mean())})
        rows.append({"welt": w, "kontext": i, "daten": "echt (Holdout)", "exakt": float((rp == 0).mean()),
                     "nah": float((rp < tau_p).mean()), "median_rel": 1.0, "holdout_nah": float(((rh < tau_h) & (rp >= tau_p)).mean())})
    print(w, "done", flush=True)

d = pd.DataFrame(rows)
d.to_csv(f"{lib.OUT}/a4_abstaende_je_kontext.csv", index=False)
out = []
for (w, s), g in d.groupby(["welt", "daten"], sort=False):
    rec = {"welt": w, "daten": s, "n": len(g)}
    for c in ("exakt", "nah", "median_rel", "holdout_nah"):
        v, se, df, n = gepaart(g[c].to_numpy(float))
        lo, hi = ki(v, se, df, 0.95)
        rec[c] = v
        rec[f"{c}_ki"] = f"[{lo:.3f}; {hi:.3f}]"
    out.append(rec)
res = pd.DataFrame(out)
res.to_csv(f"{lib.OUT}/a4_abstaende.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
