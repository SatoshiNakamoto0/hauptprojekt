"""Aggregation of A1 (extra baselines), A2 (prevalence mechanism), A3 (prevalence, label fidelity),
A5 (second evaluator), A8 (300 rows) and A9 (augmentation). Explorative: estimates with 95 % CI, no tests.

Per context, draws are averaged first; contexts are the units. Pooling over the plausible worlds uses the
project's estimator (gepoolt: equal weights, Welch-Satterthwaite); per world a paired t-interval.
Standard TSTR of REAL, NB, S+ and S0 is taken from recompute_main.csv (independent re-evaluation on the
same platform as the new conditions; LR identical, RF within 0.0025 of messwerte.csv).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, gepoolt, ki  # noqa: E402

pd.set_option("display.width", 220)
NAMES = {"adult": "Adult", "osi": "OSI", "simkredit_p": "SimKredit-P", "simkredit_k": "SimKredit-K"}


def load():
    rm = pd.read_csv(f"{lib.OUT}/recompute_main.csv")
    rm["auroc"] = (rm.auroc_lr + rm.auroc_rf) / 2
    base = rm.pivot_table(index=["welt", "kontext"], columns="bedingung", values="auroc")
    bt = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{lib.OUT}/batch/*.csv"))], ignore_index=True)
    new = bt.groupby(["welt", "kontext", "bedingung"]).auroc.mean().unstack("bedingung")
    t = base.join(new.drop(columns=["real"], errors="ignore"), how="inner")
    return rm, bt, t


def est_world(x, level=0.95):
    w, se, df, n = gepaart(x)
    lo, hi = ki(w, se, df, level)
    return w, lo, hi, n


def est_pooled(d, level=0.95):
    w, se, df, n = gepoolt(d)
    lo, hi = ki(w, se, df, level)
    return w, lo, hi


def contrast_table(t, pairs, worlds_present):
    rows = []
    for name, a, b in pairs:
        if a not in t or b not in t:
            continue
        rec = {"vergleich": name}
        for w in worlds_present:
            x = (t.loc[w][a] - t.loc[w][b]).to_numpy(float)
            v, lo, hi, n = est_world(x)
            rec[NAMES[w]] = f"{v:+.3f} [{lo:+.3f}; {hi:+.3f}]"
        pl = [w for w in lib.PLAUSIBLE if w in worlds_present]
        if len(pl) == 3:
            v, lo, hi = est_pooled({w: (t.loc[w][a] - t.loc[w][b]).to_numpy(float) for w in pl})
            rec["gepoolt (plausibel)"] = f"{v:+.3f} [{lo:+.3f}; {hi:+.3f}]"
            rec["_wert"], rec["_lo"], rec["_hi"] = v, lo, hi
        rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rm, bt, t = load()
    worlds = [w for w in lib.WORLDS if w in t.index.get_level_values(0)]
    n_ctx = t.groupby(level=0).size().to_dict()
    print("contexts per world:", n_ctx)

    # ---- A1: means per world
    cols = [c for c in ["real", "nb", "copula_k", "smote", "copula", "splus", "s0", "nb_prev_splus", "nb_prev_s0",
                        "splus_300", "s0_300"] if c in t]
    means = t[cols].groupby(level=0).mean().reindex(worlds)
    print("\nMean TSTR AUROC per world\n", means.round(3).to_string())
    means.to_csv(f"{lib.OUT}/a1_mittelwerte.csv")

    pairs = [("S+ − NB (wie H3)", "splus", "nb"), ("S+ − SMOTE", "splus", "smote"), ("S+ − Copula", "splus", "copula"),
             ("S+ − Copula je Klasse", "splus", "copula_k"), ("SMOTE − NB", "smote", "nb"), ("Copula − NB", "copula", "nb"),
             ("Copula je Klasse − NB", "copula_k", "nb"), ("S0 − SMOTE", "s0", "smote"), ("S0 − Copula", "s0", "copula")]
    a1 = contrast_table(t, pairs, worlds)
    print("\nA1 contrasts (95 % CI)\n", a1.drop(columns=[c for c in a1 if c.startswith("_")]).to_string(index=False))
    a1.to_csv(f"{lib.OUT}/a1_kontraste.csv", index=False)

    # ---- A2: decomposition of the gap to NB
    pairs2 = [("S+ − NB gesamt", "splus", "nb"), ("Prävalenzanteil: NB@Präv(S+) − NB", "nb_prev_splus", "nb"),
              ("Rest: S+ − NB@Präv(S+)", "splus", "nb_prev_splus"),
              ("S0 − NB gesamt", "s0", "nb"), ("Prävalenzanteil: NB@Präv(S0) − NB", "nb_prev_s0", "nb"),
              ("Rest: S0 − NB@Präv(S0)", "s0", "nb_prev_s0"),
              ("S+ − S0 gesamt (wie H1)", "splus", "s0"), ("Prävalenzteil von H1: NB@Präv(S+) − NB@Präv(S0)", "nb_prev_splus", "nb_prev_s0")]
    a2 = contrast_table(t, pairs2, worlds)
    print("\nA2 decomposition (95 % CI)\n", a2.drop(columns=[c for c in a2 if c.startswith("_")]).to_string(index=False))
    a2.to_csv(f"{lib.OUT}/a2_zerlegung.csv", index=False)

    # ---- A8: 300 rows vs 500 rows
    a8 = contrast_table(t, [("S+ 300 − S+ 500", "splus_300", "splus"), ("S0 300 − S0 500", "s0_300", "s0")], worlds)
    print("\nA8 truncation\n", a8.drop(columns=[c for c in a8 if c.startswith("_")]).to_string(index=False))
    a8.to_csv(f"{lib.OUT}/a8_kuerzung.csv", index=False)

    # ---- A9: augmentation (100 real + 500 synthetic) vs REAL alone
    pairs9 = [(f"{lab} + echt − REAL", f"aug_{c}", "real") for lab, c in
              (("S+", "splus"), ("S0", "s0"), ("NB", "nb"), ("SMOTE", "smote"), ("Copula", "copula"), ("Copula je Klasse", "copula_k"))]
    pairs9 += [("Aug S+ − Aug NB", "aug_splus", "aug_nb"), ("Aug S+ − Aug SMOTE", "aug_splus", "aug_smote")]
    a9 = contrast_table(t, pairs9, worlds)
    print("\nA9 augmentation\n", a9.drop(columns=[c for c in a9 if c.startswith("_")]).to_string(index=False))
    a9.to_csv(f"{lib.OUT}/a9_augmentierung.csv", index=False)

    # ---- A3: prevalence and its relation to AUROC
    llm = rm[rm.bedingung.isin(["splus", "s0"])].copy()
    pr = rm[rm.bedingung == "real"].set_index(["welt", "kontext"]).praevalenz
    llm["prompt"] = [pr.loc[(w, k)] for w, k in zip(llm.welt, llm.kontext)]
    rows = []
    for (w, arm), g in llm.groupby(["welt", "bedingung"]):
        rho, p = spearmanr(g.n_pos, g.auroc)
        rows.append({"welt": NAMES[w], "arm": arm, "praevalenz_prompt": g.prompt.mean(), "praevalenz_erzeugt": g.praevalenz.mean(),
                     "verhaeltnis_median": float(np.median(g.praevalenz / g.prompt)), "positive_median": float(g.n_pos.median()),
                     "laeufe_unter_10_pos": int((g.n_pos < 10).sum()), "spearman_npos_auroc": rho})
    a3 = pd.DataFrame(rows)
    print("\nA3 prevalence\n", a3.round(3).to_string(index=False))
    a3.to_csv(f"{lib.OUT}/a3_praevalenz.csv", index=False)

    # ---- A3b: label fidelity (SimKredit) – AUROC of the world's own true risk direction for the generated labels
    sk = bt[bt.welt.isin(["simkredit_p", "simkredit_k"])]
    if len(sk):
        fid_map = {"real": "Prompt (echt)", "aug_splus": "S+", "aug_s0": "S0", "aug_nb": "NB", "smote": "SMOTE",
                   "copula": "Copula", "copula_k": "Copula je Klasse"}
        rows = []
        for w in ("simkredit_p", "simkredit_k"):
            for c, lab in fid_map.items():
                x = sk[(sk.welt == w) & (sk.bedingung == c)].groupby("kontext").fidelity.mean().to_numpy(float)
                if len(x) == 0:
                    continue
                v, lo, hi, n = est_world(x)
                rows.append({"welt": NAMES[w], "daten": lab, "label_treue": v, "lo": lo, "hi": hi, "n": n})
        a3b = pd.DataFrame(rows)
        print("\nA3b label fidelity (oracle direction AUROC; population value 0.81)\n", a3b.round(3).to_string(index=False))
        a3b.to_csv(f"{lib.OUT}/a3b_label_treue.csv", index=False)

    # ---- A5: second evaluator
    files = sorted(glob.glob(f"{lib.OUT}/a5/*.csv"))
    if files:
        g5 = pd.concat([pd.read_csv(f) for f in files]).groupby(["welt", "kontext", "bedingung"]).auroc_gb.mean().unstack()
        w5 = [w for w in lib.WORLDS if w in g5.index.get_level_values(0)]
        print("\nA5 tuned GB: contexts", g5.groupby(level=0).size().to_dict())
        print(g5.groupby(level=0).mean().reindex(w5).round(3).to_string())
        a5 = contrast_table(g5, [("S+ − S0 (H1 mit GB)", "splus", "s0"), ("S+ − NB (H3 mit GB)", "splus", "nb"),
                                 ("NB − REAL", "nb", "real")], w5)
        print(a5.drop(columns=[c for c in a5 if c.startswith("_")]).to_string(index=False))
        a5.to_csv(f"{lib.OUT}/a5_gb_kontraste.csv", index=False)
