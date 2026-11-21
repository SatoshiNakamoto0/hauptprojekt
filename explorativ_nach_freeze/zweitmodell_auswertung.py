"""Evaluation of the second-model runs (zweitmodell.py), side by side with Qwen3-8B on the same contexts.
Usage: python explorativ_nach_freeze/zweitmodell_auswertung.py <name>     (folder zweitmodell/<name>/)
       python explorativ_nach_freeze/zweitmodell_auswertung.py <folder>   (any path containing a '/')

Same protocol and estimators as before (explorative: means with 95 % t-interval over contexts, no tests):
  per world   TSTR AUROC of S+ and S0, prevalence, one-class runs; S+ - S0 (name effect); S+ - NB
  SimKredit   ratio of generated to prompt association strength in P and K (b4_b5), beta and pi (a10_prior)
  Adult       ratio of association strength; income gap men - women in prompt, S+ and S0
Failed runs (status 'ausfall': fewer than n_synth valid rows after max_aufrufe calls) are missing, as in analyse.py:
they enter no estimate, differences use only contexts where both arms are ok, and their number is reported.

Sensitivity check (second model only). The prompt asks for zeilen_je_aufruf (25) rows per call; a model that keeps
writing up to max_tokens puts many rows of a run into a few calls. Two extra columns, from the same runs:
  '<name>, max. 25 je Aufruf'   only the first 25 valid rows of each call (call of each row from the run's .jsonl)
  '<name>, Zufall gleiche n'    control: random subsets of the full run with the same number of rows,
                                mean over N_KONTROLLE draws with fixed seeds
max. 25 vs control isolates the clustering in long calls; control vs full run isolates the smaller number of rows.
NB and REAL come from recompute_main.csv (official draws). Qwen values: recompute_main.csv / messwerte.csv.
Writes auswertung.csv and auswertung.md into the run folder.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
from a10_prior import fit  # noqa: E402
from analyse import gepaart, ki  # noqa: E402

arg = sys.argv[1] if len(sys.argv) > 1 else "probelauf"
ordner = os.path.abspath(arg) if os.sep in arg else os.path.join(lib.HERE, "zweitmodell", arg)
name = os.path.basename(os.path.normpath(ordner))
status = pd.read_csv(os.path.join(ordner, "status.csv")).drop_duplicates("lauf", keep="last")
STATUS = dict(zip(status.lauf, status.status))
with open(os.path.join(lib.B, "config.yaml"), encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
JE_AUFRUF = int(cfg["studie"]["zeilen_je_aufruf"])
MAX_TOKENS = int(cfg["modell"]["max_tokens"])
if os.path.exists(os.path.join(ordner, "meta.json")):
    with open(os.path.join(ordner, "meta.json"), encoding="utf-8") as f:
        MAX_TOKENS = int(json.load(f)["sampling"]["max_tokens"])
N_KONTROLLE = 10
KONTROLL_SEED = 4711
ARME = ("splus", "s0")
WELTEN = ("simkredit_p", "simkredit_k", "adult", "osi")

rm = pd.read_csv(f"{lib.OUT}/recompute_main.csv")
rm["auroc"] = (rm.auroc_lr + rm.auroc_rf) / 2
ITEMS = {"adult": ["sex=Male", "race=White", "marital-status=Married-civ-spouse", "education=Bachelors",
                   "occupation=Exec-managerial", "age", "hours-per-week"],
         "simkredit_p": list(lib.ITEMS), "simkredit_k": list(lib.ITEMS)}
m = pd.read_csv(f"{lib.B}/ergebnisse/messwerte.csv")
GEKAPPT = f"{name}, max. {JE_AUFRUF} je Aufruf"
KONTROLLE = f"{name}, Zufall gleiche n"
MODELLE = (name, GEKAPPT, KONTROLLE, "Qwen3-8B")
hinweise = []


def sign(w):
    rc = [f"r:{k}" for k in ITEMS[w]]
    if w.startswith("simkredit"):
        return np.array([lib.ITEMS[k] for k in ITEMS[w]], float)
    return np.sign(m[(m.phase == "population") & (m.welt == w)][rc].to_numpy(float)[0])


def rvec(df, w):
    if df["target"].nunique() < 2:
        return None
    r = lib.r_values(df, ITEMS[w])
    return np.nan_to_num(np.array([r[f"r:{k}"] for k in ITEMS[w]], float), nan=0.0)


def gap(df):
    male = df["sex"].astype(str) == "Male"
    y = df["target"].to_numpy(float)
    return y[male].mean() - y[~male].mean() if male.any() and (~male).any() else np.nan


def kennzahlen(df, w, test, spec, auroc=None):
    """All per-run quantities; auroc given = official value (Qwen), otherwise TSTR on the holdout."""
    if auroc is None:
        lr, rf = lib.tstr(df, test, spec)
        auroc = (lr + rf) / 2
    k = {"auroc": auroc, "praev": df["target"].mean(), "einklassig": float(df["target"].nunique() < 2)}
    if w in ITEMS:
        k["r"] = rvec(df, w)
    if w == "adult":
        k["gap"] = gap(df)
    return k


def mittel(ks):
    """Mean of the per-run quantities over the control draws (the strength ratio is linear in r)."""
    out = {x: float(np.nanmean([k[x] for k in ks])) for x in ("auroc", "praev", "einklassig", "gap") if x in ks[0]}
    if "r" in ks[0]:
        rs = [k["r"] for k in ks if isinstance(k["r"], np.ndarray)]
        out["r"] = np.mean(rs, axis=0) if rs else None
    return out


def aufrufe(jsonl, n):
    """Position of each of the n run rows within its call, and the token count of every call. The run CSV holds
    the valid rows of all calls in call order, cut at n_synth (generierung.lauf); 'gueltig' counts them per call."""
    with open(jsonl, encoding="utf-8") as f:
        log = [json.loads(z) for z in f if z.strip()]
    g = [int(r["gueltig"]) for r in log]
    if sum(g) < n:
        raise ValueError(f"{sum(g)} gültige Zeilen im Protokoll, aber {n} in der CSV")
    pos = np.concatenate([np.arange(k) for k in g] or [np.zeros(0, int)])[:n]
    return pos, np.array([int(r["tokens"]) for r in log])


def ablegen(rec, mod, arm, k):
    for x, v in k.items():
        rec[f"{mod}|{arm}|{x}"] = v


rows = []
for w in [x for x in WELTEN if x in set(status.welt)]:
    spec, test, pool = lib.load_world(w)
    for i in sorted(status[status.welt == w].kontext.unique()):
        ctx = lib.context(w, i, pool)
        base = rm[(rm.welt == w) & (rm.kontext == i)].set_index("bedingung")
        rec = {"welt": w, "kontext": i, "nb": base.loc["nb", "auroc"], "real": base.loc["real", "auroc"],
               "prompt_r": rvec(ctx, w) if w in ITEMS else None, "prompt_gap": gap(ctx) if w == "adult" else np.nan}
        for arm in ARME:
            q = lib.load_run(w, i, arm, spec)
            ablegen(rec, "Qwen3-8B", arm, kennzahlen(q, w, test, spec, auroc=base.loc[arm, "auroc"]))
            lauf = f"{w}/ctx{i:02d}_{arm}"
            if lauf not in STATUS:  # not run yet
                continue
            rec[f"{name}|{arm}|ausfall"] = float(STATUS[lauf] != "ok")
            f = os.path.join(ordner, w, f"ctx{i:02d}_{arm}.csv")
            if STATUS[lauf] != "ok":
                continue
            if not os.path.exists(f):
                hinweise.append(f"{lauf}: Status ok, aber CSV fehlt; Lauf nicht ausgewertet")
                continue
            d = lib.read(f, spec)
            voll = kennzahlen(d, w, test, spec)
            ablegen(rec, name, arm, voll)
            try:
                pos, tok = aufrufe(f[:-4] + ".jsonl", len(d))
            except FileNotFoundError:
                hinweise.append(f"{lauf}: .jsonl fehlt; Lauf ohne Sensitivitätsprüfung")
                continue
            except (OSError, ValueError, KeyError) as e:
                hinweise.append(f"{lauf}: .jsonl nicht lesbar ({e}); Lauf ohne Sensitivitätsprüfung")
                continue
            rec[f"{name}|{arm}|tokenlimit"] = float(np.mean(tok >= MAX_TOKENS))
            dk = d[pos < JE_AUFRUF].reset_index(drop=True)
            ablegen(rec, GEKAPPT, arm, {**kennzahlen(dk, w, test, spec), "zeilen": float(len(dk))})
            if len(dk) == len(d):  # no call above the limit: the control is the full run
                kontrolle = voll
            else:
                rng = np.random.default_rng([KONTROLL_SEED, WELTEN.index(w), int(i), ARME.index(arm)])
                kontrolle = mittel([kennzahlen(d.iloc[np.sort(rng.choice(len(d), len(dk), replace=False))]
                                               .reset_index(drop=True), w, test, spec) for _ in range(N_KONTROLLE)])
            ablegen(rec, KONTROLLE, arm, kontrolle)
        rows.append(rec)
d = pd.DataFrame(rows)


def spalte(g, c):
    return g[c] if c in g else pd.Series(np.nan, index=g.index, dtype=object)


def est(x, label, modell, welt):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"groesse": label, "modell": modell, "welt": welt, "wert": np.nan, "lo": np.nan, "hi": np.nan, "n": len(x)}
    v, se, df_, n = gepaart(x)
    lo, hi = ki(v, se, df_, 0.95)
    return {"groesse": label, "modell": modell, "welt": welt, "wert": v, "lo": lo, "hi": hi, "n": n}


def anzahl(x, label, modell, welt):
    x = pd.to_numeric(x, errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    return {"groesse": label, "modell": modell, "welt": welt, "wert": x.sum(), "n": len(x)}


out = []
for w in d.welt.unique():
    g = d[d.welt == w]
    e = sign(w) if w in ITEMS else None
    for mod in MODELLE:
        if mod != name and not spalte(g, f"{mod}|splus|auroc").notna().any():
            continue
        au = {arm: pd.to_numeric(spalte(g, f"{mod}|{arm}|auroc"), errors="coerce") for arm in ARME}
        for arm in ARME:
            out.append(est(au[arm], f"AUROC {arm}", mod, w))
            out.append(est(spalte(g, f"{mod}|{arm}|praev"), f"Prävalenz {arm}", mod, w))
            out.append(anzahl(spalte(g, f"{mod}|{arm}|einklassig"), f"einklassige Läufe {arm}", mod, w))
            if mod == name:
                out.append(anzahl(spalte(g, f"{mod}|{arm}|ausfall"), f"Ausfälle {arm}", mod, w))
                out.append(est(spalte(g, f"{mod}|{arm}|tokenlimit"), f"Anteil Aufrufe am Tokenlimit {arm}", mod, w))
            if mod == GEKAPPT:
                out.append(est(spalte(g, f"{mod}|{arm}|zeilen"), f"Zeilen je Lauf {arm}", mod, w))
        out.append(est(au["splus"] - au["s0"], "S+ − S0", mod, w))
        out.append(est(au["splus"] - g.nb, "S+ − NB", mod, w))
        if e is not None:
            for arm in ARME:
                ratio = [np.mean(e * r) / np.mean(e * p) for r, p in zip(spalte(g, f"{mod}|{arm}|r"), g.prompt_r)
                         if isinstance(r, np.ndarray)]
                out.append(est(ratio, f"Zusammenhangsstärke / Prompt {arm}", mod, w))
        if w == "adult":
            for arm in ARME:
                out.append(est(spalte(g, f"{mod}|{arm}|gap"), f"Einkommenslücke M−F {arm}", mod, w))
            out.append(est(g.prompt_gap, "Einkommenslücke M−F Prompt", mod, w))
    out.append(est(g.nb, "AUROC NB", "Referenz", w))
    out.append(est(g.real, "AUROC REAL", "Referenz", w))
# beta and pi (needs P and K of the same context)
if {"simkredit_p", "simkredit_k"} <= set(d.welt):
    for mod in MODELLE:
        for arm in ARME:
            fits = []
            for i in sorted(set(d[d.welt == "simkredit_p"].kontext) & set(d[d.welt == "simkredit_k"].kontext)):
                p = d[(d.welt == "simkredit_p") & (d.kontext == i)].iloc[0]
                k = d[(d.welt == "simkredit_k") & (d.kontext == i)].iloc[0]
                rp, rk = p.get(f"{mod}|{arm}|r"), k.get(f"{mod}|{arm}|r")
                if isinstance(rp, np.ndarray) and isinstance(rk, np.ndarray):
                    fits.append(fit(p.prompt_r, k.prompt_r, rp, rk))
            if fits:
                fits = np.array(fits, float)
                out.append(est(fits[:, 0], f"beta {arm}", mod, "SimKredit"))
                out.append(est(fits[:, 1], f"pi {arm}", mod, "SimKredit"))
res = pd.DataFrame(out)
res.to_csv(os.path.join(ordner, "auswertung.csv"), index=False)


def fmt(r):
    if r.groesse.startswith(("einklassige", "Ausfälle")):
        return f"{r.wert:.0f} von {int(r.n)}" if float(r.wert).is_integer() else f"{r.wert:.1f} von {int(r.n)}"
    if pd.isna(r.wert):
        return "n. v."
    if pd.isna(r.get("lo")):
        return f"{r.wert:.3f}"
    if r.groesse.startswith("Zeilen"):
        return f"{r.wert:.0f} [{r.lo:.0f}; {r.hi:.0f}]"
    return f"{r.wert:+.3f} [{r.lo:+.3f}; {r.hi:+.3f}]"


tab = res.assign(text=res.apply(fmt, axis=1)).pivot_table(index=["welt", "groesse"], columns="modell", values="text",
                                                           aggfunc="first")
tab = tab[[c for c in (*MODELLE, "Referenz") if c in tab.columns]].fillna("")
erklaerung = f"""Mittelwerte über Kontexte mit 95-%-t-Intervall. Ausfälle (weniger als {cfg['studie']['n_synth']} gültige \
Zeilen nach {cfg['studie']['max_aufrufe']} Aufrufen) fehlen in allen Kennzahlen; Differenzen nur über Kontexte, in denen \
beide Arme ok sind.

Sensitivitätsprüfung: Der Prompt verlangt {JE_AUFRUF} Zeilen je Aufruf. Schreibt das Modell bis zum Tokenlimit \
({MAX_TOKENS}) weiter, stammt ein großer Teil eines Laufs aus wenigen Aufrufen.
- **{GEKAPPT}**: dieselben Läufe, aber nur die ersten {JE_AUFRUF} gültigen Zeilen jedes Aufrufs; dadurch weniger \
Zeilen je Lauf (siehe „Zeilen je Lauf“).
- **{KONTROLLE}**: Kontrolle, zufällige Teilmengen des vollen Laufs mit derselben Zeilenzahl, Mittel über \
{N_KONTROLLE} Ziehungen.
- Unterschied max. {JE_AUFRUF} gegenüber Kontrolle: Wirkung der Häufung in langen Aufrufen. Unterschied Kontrolle \
gegenüber vollem Lauf: Wirkung der kleineren Zeilenzahl.
"""
with open(os.path.join(ordner, "auswertung.md"), "w", encoding="utf-8") as f:
    f.write(f"# Zweitmodell {name} neben Qwen3-8B (gleiche Kontexte)\n\n{erklaerung}\n")
    if hinweise:
        f.write("Hinweise:\n" + "".join(f"- {h}\n" for h in hinweise) + "\n")
    try:
        f.write(tab.to_markdown() + "\n")
    except ImportError:  # tabulate fehlt
        f.write("```\n" + tab.to_string() + "\n```\n")
pd.set_option("display.width", 250, "display.max_colwidth", 40)
print(tab.to_string())
for h in hinweise:
    print("Hinweis:", h)
