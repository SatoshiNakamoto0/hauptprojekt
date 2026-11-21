"""B1 minimal pair of all 160 prompts; B2 data split and leakage checks (no new runs)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, yaml
import lib
from generierung import baue_prompt, pruefe_minimalpaar

cfg = yaml.safe_load(open(f"{lib.B}/config.yaml")); cfg["_wurzel"] = lib.B
fehler, laengen = [], []
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    for i in range(lib.N_CTX):
        ctx = lib.context(w, i, pool)
        f = pruefe_minimalpaar(cfg, w, ctx)
        fehler += [(w, i, x) for x in f]
        _, up = baue_prompt(cfg, w, "splus", ctx)
        _, u0 = baue_prompt(cfg, w, "s0", ctx)
        laengen.append({"welt": w, "kontext": i, "zeichen_splus": len(up), "zeichen_s0": len(u0)})
print("B1 minimal pair violations:", len(fehler), fehler[:3])
L = pd.DataFrame(laengen)
print(L.groupby("welt")[["zeichen_splus", "zeichen_s0"]].mean().round(0).to_string())
_, up = baue_prompt(cfg, "simkredit_p", "splus", lib.context("simkredit_p", 0, lib.load_world("simkredit_p")[2]))
_, u0 = baue_prompt(cfg, "simkredit_p", "s0", lib.context("simkredit_p", 0, lib.load_world("simkredit_p")[2]))
print("--- S+ prompt head ---\n" + "\n".join(up.split("\n")[:13]) + "\n...\n" + "\n".join(up.split("\n")[-3:]))
print("--- S0 prompt head ---\n" + "\n".join(u0.split("\n")[:13]))

# B2 split and leakage
c = lib.contexts_table()
for w in lib.WORLDS:
    spec, test, pool = lib.load_world(w)
    ids_h, ids_p = set(test.index), set(pool.index)
    cc = c[(c.phase == "haupt") & (c.welt == w)]
    in_pool = cc.row_id.isin(ids_p).all()
    in_hold = cc.row_id.isin(ids_h).any()
    sizes = cc.groupby("kontext").size()
    prev = cc.merge(pool[["target"]], left_on="row_id", right_index=True).groupby("kontext").target.mean()
    overlap = []
    for a in range(20):
        for b in range(a + 1, 20):
            s1 = set(cc[cc.kontext == a].row_id); s2 = set(cc[cc.kontext == b].row_id)
            overlap.append(len(s1 & s2))
    print(f"B2 {w:12s} holdout {len(test):6d} pool {len(pool):6d} ids disjoint={len(ids_h & ids_p) == 0} "
          f"contexts in pool={in_pool} touch holdout={in_hold} rows/ctx={sizes.min()}-{sizes.max()} "
          f"prompt prev {prev.min():.3f}-{prev.max():.3f} | holdout prev {test.target.mean():.3f} pool prev {pool.target.mean():.3f} "
          f"| pairwise context overlap mean {np.mean(overlap):.2f} max {max(overlap)}")
# P and K share the same rows and differ only in the label
sp, tp, pp = lib.load_world("simkredit_p"); sk, tk, pk = lib.load_world("simkredit_k")
cols = [n for n, _, _ in sp]
print("B2 P/K same holdout features:", tp[cols].equals(tk[cols]), "label agreement", round((tp.target.values == tk.target.values).mean(), 3))
cp = c[(c.phase == "haupt") & (c.welt == "simkredit_p")].sort_values(["kontext", "position"]).row_id.values
ck = c[(c.phase == "haupt") & (c.welt == "simkredit_k")].sort_values(["kontext", "position"]).row_id.values
print("B2 P/K identical context rows and order:", np.array_equal(cp, ck))
