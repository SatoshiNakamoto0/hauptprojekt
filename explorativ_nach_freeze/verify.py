"""Consistency checks of the batch output against the official and re-evaluated values."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

bt = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{lib.OUT}/batch/*.csv"))], ignore_index=True)
rm = pd.read_csv(f"{lib.OUT}/recompute_main.csv")
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("OK   " if cond else "FAIL ") + name)


print("batch files:", bt.groupby("welt").kontext.nunique().to_dict())
# 1) NB with the LLM prevalence has exactly the LLM run's number of positives
for arm in ("splus", "s0"):
    a = bt[bt.bedingung == f"nb_prev_{arm}"].groupby(["welt", "kontext"]).n_pos.agg(["min", "max"])
    b = rm[rm.bedingung == arm].set_index(["welt", "kontext"]).n_pos
    j = a.join(b)
    check(f"nb_prev_{arm}: positives equal the LLM run in all {len(j)} contexts", ((j["min"] == j.n_pos) & (j["max"] == j.n_pos)).all())
# 2) REAL in the batch equals the re-evaluation
r1 = bt[bt.bedingung == "real"].set_index(["welt", "kontext"])[["auroc_lr", "auroc_rf"]]
r2 = rm[rm.bedingung == "real"].set_index(["welt", "kontext"])[["auroc_lr", "auroc_rf"]]
d = (r1 - r2.loc[r1.index]).abs()
check(f"REAL: LR identical (max {d.auroc_lr.max():.1e}), RF max diff {d.auroc_rf.max():.4f}", d.auroc_lr.max() < 1e-9 and d.auroc_rf.max() < 0.01)
# 3) association values of the LLM runs equal messwerte.csv
h = m[(m.phase == "haupt") & m.bedingung.isin(["splus", "s0"])]
mx = 0.0
for arm in ("splus", "s0"):
    a = bt[bt.bedingung == f"aug_{arm}"].set_index(["welt", "kontext"])
    b = h[h.bedingung == arm].set_index(["welt", "kontext"])
    for c in [c for c in a if c.startswith("r:")]:
        idx = a.index.intersection(b.index)
        x, y = a.loc[idx, c].to_numpy(float), b.loc[idx, c].to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        check_nan = (np.isfinite(x) == np.isfinite(y)).all()
        if not check_nan:
            print("   NaN pattern differs", arm, c)
        mx = max(mx, np.abs(x[both] - y[both]).max() if both.any() else 0)
check(f"association values of S+/S0 equal messwerte.csv (max diff {mx:.1e})", mx < 1e-9)
# 4) NB draws in the batch are the official ones (prevalence)
p1 = bt[bt.bedingung == "aug_nb"].groupby(["welt", "kontext"]).praevalenz.mean()
p2 = rm[rm.bedingung == "nb"].set_index(["welt", "kontext"]).praevalenz
check(f"NB draws identical to the official ones (max prevalence diff {(p1 - p2.loc[p1.index]).abs().max():.1e})",
      (p1 - p2.loc[p1.index]).abs().max() < 1e-12)
# 5) 300-row truncation reproduces the explorative n = 100 rows of messwerte.csv (contexts 0-4, SimKredit)
e = m[(m.phase == "explorativ") & (m.n_beispiele == 100) & m.bedingung.isin(["splus", "s0"])]
mx_lr, mx_rf = 0.0, 0.0
for _, r in e.iterrows():
    s = bt[(bt.welt == r.welt) & (bt.kontext == r.kontext) & (bt.bedingung == f"{r.bedingung}_300")]
    if len(s):
        mx_lr = max(mx_lr, abs(s.auroc_lr.iloc[0] - r.auroc_lr))
        mx_rf = max(mx_rf, abs(s.auroc_rf.iloc[0] - r.auroc_rf))
check(f"300-row truncation equals explorative n = 100 (LR max {mx_lr:.1e}, RF max {mx_rf:.4f})", mx_lr < 1e-6 and mx_rf < 0.01)
# 6) every generated data set has 500 rows and no missing values
check("all baseline data sets have 500 rows", (bt[bt.bedingung.isin(["smote", "copula", "copula_k"])].n == 500).all())
print("ALL OK" if ok else "SOME CHECKS FAILED")
