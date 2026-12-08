"""Post hoc check: H1 and H3 without holdout rows that repeat a main-run example's features.

In Adult and Online Shoppers, some holdout rows repeat all eight feature values of an example
row from the 20 main-run contexts (Adult 500 of 9,207, Online Shoppers 132 of 2,466, credit 0).
This script drops those rows, re-scores S+, S0, and NB with the frozen TSTR code, and recomputes
H1 and H3 with analyse.hypothesen. Both decisions stay unchanged. The archived result from Apple
silicon is in ergebnisse/holdout_duplicates_check_output.txt. Other platforms can differ in the
fourth decimal of the refitted AUROCs.

usage: python3 holdout_duplicates_check.py /path/to/hauptprojekt
"""
import sys, os, numpy as np, pandas as pd
proj = sys.argv[1]
sys.path.insert(0, proj); os.chdir(proj)
import run, daten, bewertung, analyse
from generierung import lies_lauf
cfg = run.lade_config(os.path.join(proj, "config.yaml"))
m = pd.read_csv("ergebnisse/messwerte.csv")
k = pd.read_csv("daten/kontexte.csv")
neu = m.copy()
for welt in ["adult", "osi"]:
    spalten = daten.merkmale(cfg, welt)
    feats = [n for n, _, _ in spalten]
    test = daten.lade(cfg, welt, "holdout")
    pool = daten.lade(cfg, welt, "pool")
    ids = k[(k.phase == "haupt") & (k.welt == welt)].row_id.to_numpy()
    key = lambda d: d[feats].astype(str).agg("|".join, axis=1)
    pk = set(key(pool.loc[ids]))
    mask = ~key(test).isin(pk)
    t2 = test[mask.to_numpy()]
    print(welt, "holdout", len(test), "kept", len(t2), flush=True)
    for i in range(cfg["studie"]["kontexte_je_welt"]):
        ctx = daten.kontext(cfg, welt, "haupt", i)
        # NB: 10 draws with the official seeds
        nb = [bewertung.tstr(bewertung.nb_stichprobe(ctx, spalten, cfg["studie"]["n_synth"], cfg["seeds"]["nb"] + d),
                             t2, spalten, cfg) for d in range(cfg["studie"]["nb_ziehungen"])]
        a_nb = np.mean([(d["auroc_lr"] + d["auroc_rf"]) / 2 for d in nb])
        sel = (neu.phase == "haupt") & (neu.welt == welt) & (neu.kontext == i)
        neu.loc[sel & (neu.bedingung == "nb"), "auroc"] = a_nb
        for arm in ("splus", "s0"):
            syn = lies_lauf(cfg, "haupt", f"{welt}/ctx{i:02d}_{arm}")
            r = bewertung.tstr(syn, t2, spalten, cfg)
            neu.loc[sel & (neu.bedingung == arm), "auroc"] = (r["auroc_lr"] + r["auroc_rf"]) / 2
        print(welt, i, flush=True)
alt = analyse.hypothesen(m, cfg); h = analyse.hypothesen(neu, cfg)
for key_ in ("H1", "H3"):
    a, b = alt[key_], h[key_]
    print(key_, "orig", round(a["wert"], 4), [round(x, 4) for x in a["ki"]], a["kategorie"],
          "| without dup rows", round(b["wert"], 4), [round(x, 4) for x in b["ki"]], b["kategorie"])
for welt in ["adult", "osi"]:
    for c in ("splus", "s0", "nb"):
        s = neu[(neu.phase == "haupt") & (neu.welt == welt) & (neu.bedingung == c)].auroc.mean()
        o = m[(m.phase == "haupt") & (m.welt == welt) & (m.bedingung == c)].auroc.mean()
        print(welt, c, "orig %.4f new %.4f" % (o, s))
