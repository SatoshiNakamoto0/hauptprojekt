"""Data checks of the second-model runs (zweitmodell.py) next to Qwen3-8B on the same contexts.
Usage: python explorativ_nach_freeze/zweitmodell_diagnose.py <name>     (folder zweitmodell/<name>/)
       python explorativ_nach_freeze/zweitmodell_diagnose.py <folder>   (any path containing a '/')

Per run (status ok only):
  kopien       share of rows that are exact copies of a prompt row (same key as the project's S5 check)
  ausserhalb   share of rows with a numeric value outside the range of the world's pool
  auroc_ohne_kopien   TSTR AUROC (mean of LR and RF) with the copies removed, as S5 in the project
S+ - S0 without copies: mean over contexts with 95 % t-interval; Qwen from messwerte.csv (auroc_ohne_kopien).
Writes diagnose.csv into the run folder.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

arg = sys.argv[1] if len(sys.argv) > 1 else "probelauf"
ordner = os.path.abspath(arg) if os.sep in arg else os.path.join(lib.HERE, "zweitmodell", arg)
name = os.path.basename(os.path.normpath(ordner))
status = pd.read_csv(os.path.join(ordner, "status.csv")).drop_duplicates("lauf", keep="last")
ok = set(status[status.status == "ok"].lauf)
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
m = m[m.phase == "haupt"].set_index(["welt", "kontext", "bedingung"])

rows = []
for w in [x for x in ("simkredit_p", "simkredit_k", "adult", "osi") if x in set(status.welt)]:
    spec, test, pool = lib.load_world(w)
    num = [n for n, t, _ in spec if t != "cat"]
    lo, hi = pool[num].min(), pool[num].max()
    for i in sorted(status[status.welt == w].kontext.unique()):
        prompt = set(lib.key(lib.context(w, i, pool), spec))
        for arm in ("splus", "s0"):
            runs = [("Qwen3-8B", lib.load_run(w, i, arm, spec))]
            if f"{w}/ctx{i:02d}_{arm}" in ok:
                runs.insert(0, (name, lib.read(os.path.join(ordner, w, f"ctx{i:02d}_{arm}.csv"), spec)))
            for mod, d in runs:
                kopie = np.array([k in prompt for k in lib.key(d, spec)], bool)
                rec = {"welt": w, "kontext": i, "arm": arm, "modell": mod, "zeilen": len(d), "kopien": kopie.mean(),
                       "ausserhalb": ((d[num] < lo) | (d[num] > hi)).any(axis=1).mean()}
                if mod == name:
                    lr, rf = lib.tstr(d[~kopie].reset_index(drop=True), test, spec)
                    rec["auroc_ohne_kopien"] = (lr + rf) / 2
                else:
                    rec["auroc_ohne_kopien"] = m.loc[(w, i, arm), "auroc_ohne_kopien"]
                rows.append(rec)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(ordner, "diagnose.csv"), index=False)

pd.set_option("display.width", 200)
print("Anteil der Zeilen, Mittel über Kontexte (kopien = exakte Kopien von Prompt-Zeilen, "
      "ausserhalb = Wert außerhalb des Bereichs im Pool)")
print(d.groupby(["welt", "arm", "modell"])[["kopien", "ausserhalb"]].mean().round(3).unstack("modell").to_string())
print("\nS+ − S0 ohne Kopien (TSTR-AUROC), Mittel über Kontexte mit 95-%-t-Intervall")
for (w, mod), g in d.groupby(["welt", "modell"], sort=False):
    p = g.pivot(index="kontext", columns="arm", values="auroc_ohne_kopien")
    if not {"splus", "s0"} <= set(p.columns):
        continue
    v, se, df_, n = gepaart((p.splus - p.s0).to_numpy(float))
    lo_, hi_ = ki(v, se, df_, 0.95)
    print(f"{w:12s} {mod:12s} {v:+.3f} [{lo_:+.3f}; {hi_:+.3f}]  n = {n}")
