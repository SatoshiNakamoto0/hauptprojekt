"""Sanity checks for the new generators and the SimKredit risk term."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lib
from daten import simkredit_merkmale  # project code (copy), for the risk term check

# 1) log-income moments and risk term
rng_n = 110000
X, r, u = simkredit_merkmale(rng_n, 20261101)
# replicate the generator up to log_inc to get its moments (same draw order as daten.simkredit_merkmale)
rng = np.random.default_rng(20261101)
age = np.clip(np.round(rng.normal(44, 13, rng_n)), 21, 75)
logits = np.log([0.60, 0.12, 0.20, 0.08]) + np.zeros((rng_n, 1))
logits[:, 2] += 0.8 * (age < 30); logits[:, 0] -= 0.2 * (age < 30); logits[:, 3] += 0.6 * (age > 60)
p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
uu = rng.random((rng_n, 1))
emp = np.array(["permanent", "self_employed", "temporary", "unemployed"])[(uu > p.cumsum(1)).sum(1)]
assert (emp == X["employment_status"].to_numpy()).all(), "draw order mismatch"
log_inc = (7.55 + 0.25 * (emp == "permanent") + 0.35 * (emp == "self_employed") - 0.9 * (emp == "unemployed")
           + 0.008 * (age - 21) + rng.normal(0, 0.35, rng_n))
m_log, s_log = float(log_inc.mean()), float(log_inc.std())
rr = lib.risk_term(X, m_log, s_log)
print("risk term: corr with true r =", np.corrcoef(rr, r)[0, 1], " max abs diff =", np.abs(rr - r).max())
json.dump({"m_log": m_log, "s_log": s_log}, open(f"{lib.OUT}/simkredit_loginc_moments.json", "w"))

# 2) generators on real contexts
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    ctx = lib.context(w, 0, pool)
    cats = {n: set(ctx[n].astype(str)) for n, t, _ in spec if t == "cat"}
    for name, f in (("nb_fixed", lambda: lib.nb_fixed(ctx, spec, 500, 37, 1)),
                    ("smote", lambda: lib.smote_nc(ctx, spec, 500, 1)),
                    ("copula", lambda: lib.gauss_copula(ctx, spec, 500, 1))):
        t0 = time.time(); d = f(); dt = time.time() - t0
        assert len(d) == 500 and not d.isna().any().any(), name
        for n, c in cats.items():
            assert set(d[n].astype(str)) <= c, (name, n)
        num = [n for n, t, _ in spec if t != "cat"]
        rng_ok = all(d[n].min() >= ctx[n].min() - 1e-9 and d[n].max() <= ctx[n].max() + 1e-9 for n in num)
        rel = np.mean([abs(d[n].mean() - ctx[n].mean()) / (ctx[n].std() + 1e-9) for n in num])
        print(f"{w:12s} {name:8s} prev={d.target.mean():.3f} (ctx {ctx.target.mean():.3f}) in-range={rng_ok} "
              f"mean shift={rel:.3f} sd  {dt*1000:.0f} ms")
    # dtypes equal to the LLM runs
    run = lib.load_run(w, 0, "splus", spec)
    print("   dtypes match run:", all(str(run[n].dtype) == str(lib.smote_nc(ctx, spec, 50, 2)[n].dtype) for n, _, _ in spec))
    t0 = time.time(); a = lib.tstr(run, test, spec); print(f"   TSTR S+ ctx0 {a}  {time.time()-t0:.2f}s, test n={len(test)}")
# 3) nb_fixed reproduces nb_sample's per-class sampling: compare AUROC distribution quickly
spec, test, pool = lib.load_world("adult"); ctx = lib.context("adult", 0, pool)
a1 = [np.mean(lib.tstr(lib.nb_sample(ctx, spec, 500, 2101 + k), test, spec)) for k in range(5)]
a2 = [np.mean(lib.tstr(lib.nb_fixed(ctx, spec, 500, int(round(500 * ctx.target.mean())), 2101 + k), test, spec)) for k in range(5)]
print("NB vs NB-fixed (prompt prevalence):", np.round(a1, 4), np.round(a2, 4))
# 4) copula correlation check on a world with known structure
spec, test, pool = lib.load_world("simkredit_p"); ctx = lib.context("simkredit_p", 0, pool)
d = lib.gauss_copula(ctx, spec, 5000, 3)
print("copula r(target, missed) ctx/gen:", lib.r_values(ctx, ["missed_payments_24m"]), lib.r_values(d, ["missed_payments_24m"]))
d = lib.smote_nc(ctx, spec, 5000, 3)
print("smote  r(target, missed) gen:", lib.r_values(d, ["missed_payments_24m"]))
