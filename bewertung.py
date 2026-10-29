"""Bewertung: TSTR mit logistischer Regression und Random Forest, Referenzen NB und REAL, Diagnosen.

Ergebnis: ergebnisse/messwerte.csv mit einer Zeile je synthetischem Datensatz oder Referenz.
  phase, welt, kontext, n_beispiele, bedingung   was bewertet wurde (bedingung: real, nb, splus, s0, population)
  status                                         ok, ausfall oder fehlt
  auroc, auroc_lr, auroc_rf                      TSTR auf dem Holdout; auroc = Mittel aus LR und RF
  auroc_ohne_kopien                              wie auroc, Lerner ohne exakte Kopien von Prompt-Zeilen (S5)
  lr_konvergiert                                 logistische Regression ohne Konvergenzwarnung (NB: alle Ziehungen)
  n_zeilen, kopien, duplikate, praevalenz, praevalenz_prompt, gueltig_quote, tokens_je_zeile, aufrufe, minuten
  r:<zusammenhang>                               Korrelation von Merkmal bzw. Indikator mit dem Ziel
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from daten import ZIEL, familie, kontext, lade, merkmale, pfad, runde, teilmenge
from generierung import lies_lauf, lies_status, plan

QUANTILE = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])


def nb_stichprobe(train: pd.DataFrame, spalten, m: int, seed: int) -> pd.DataFrame:
    """Klassenbedingter Sampler: Merkmale je Klasse unabhängig. Kategorial (Anzahl + 1) über die beobachteten
    Kategorien; numerisch uniform innerhalb der Quantilintervalle 0/5/25/50/75/95/100 % der Klasse."""
    rng = np.random.default_rng(seed)
    y = (rng.random(m) < train[ZIEL].mean()).astype(int)
    out = {n: np.empty(m, dtype=object) for n, _, _ in spalten}
    for k in (0, 1):
        idx = np.where(y == k)[0]
        teil = train[train[ZIEL] == k] if (train[ZIEL] == k).any() else train
        for n, typ, _ in spalten:
            if typ == "cat":
                kat = sorted(train[n].astype(str).unique())
                w = np.array([(teil[n].astype(str) == c).sum() for c in kat], float) + 1
                out[n][idx] = rng.choice(np.array(kat, dtype=object), len(idx), p=w / w.sum())
            else:
                q = np.quantile(teil[n].to_numpy(float), QUANTILE)
                j = rng.choice(6, len(idx), p=np.diff(QUANTILE))
                out[n][idx] = rng.uniform(q[j], q[j + 1])
    df = pd.DataFrame({n: out[n] if t == "cat" else runde(out[n].astype(float), s).astype(int if t == "int" else float)
                       for n, t, s in spalten})
    df[ZIEL] = y
    return df


def tstr(train: pd.DataFrame, test: pd.DataFrame, spalten, cfg: dict) -> dict:
    """Train on synthetic, test on real. Nur eine Klasse im Training: konstanter Prädiktor (AUROC 0,5, kein Fit)."""
    y = train[ZIEL].to_numpy(int)
    if len(train) == 0 or len(np.unique(y)) < 2:
        return {"auroc_lr": 0.5, "auroc_rf": 0.5, "lr_konvergiert": True}
    num = [n for n, t, _ in spalten if t != "cat"]
    kat = [n for n, t, _ in spalten if t == "cat"]

    def vorbereitung(skalieren: bool):
        return ColumnTransformer([("num", StandardScaler() if skalieren else "passthrough", num),
                                  ("kat", OneHotEncoder(handle_unknown="ignore"), kat)])

    a = cfg["auswertung"]
    lerner = {
        "lr": Pipeline([("v", vorbereitung(True)), ("m", LogisticRegression(C=a["lr_C"], max_iter=2000))]),
        "rf": Pipeline([("v", vorbereitung(False)),
                        ("m", RandomForestClassifier(n_estimators=a["rf_baeume"], max_features="sqrt",
                                                     random_state=cfg["seeds"]["rf"], n_jobs=-1))])}
    X, Xt = train[num + kat], test[num + kat]
    out = {}
    for name, modell in lerner.items():
        with warnings.catch_warnings(record=True) as meldungen:
            warnings.simplefilter("always")
            modell.fit(X, y)
        if name == "lr":  # Konvergenzstatus wird protokolliert (Konzept, Kapitel 8)
            out["lr_konvergiert"] = not any(issubclass(w.category, ConvergenceWarning) for w in meldungen)
        out[f"auroc_{name}"] = float(roc_auc_score(test[ZIEL].to_numpy(int), modell.predict_proba(Xt)[:, 1]))
    return out


def _schluessel(df: pd.DataFrame, spalten) -> list[tuple]:
    cols = [n for n, _, _ in spalten] + [ZIEL]
    return [tuple(f"{v:.6g}" if isinstance(v, float) else str(v) for v in z)
            for z in df[cols].itertuples(index=False)]


def zusammenhaenge(cfg: dict, welt: str) -> list[str]:
    z = cfg["zusammenhaenge"][familie(welt)]
    return list(z) if isinstance(z, (dict, list)) else []


def r_werte(df: pd.DataFrame, items: list[str]) -> dict:
    """Korrelation jedes Merkmals (bzw. Indikators 'spalte=a|b') mit dem Ziel."""
    y = df[ZIEL].to_numpy(float)
    out = {}
    for it in items:
        if "=" in it:
            sp, werte = it.split("=", 1)
            x = df[sp].astype(str).isin(werte.split("|")).to_numpy(float)
        else:
            x = df[it].to_numpy(float)
        out[f"r:{it}"] = float(np.corrcoef(x, y)[0, 1]) if len(df) > 2 and x.std() > 0 and y.std() > 0 else np.nan
    return out


def _referenzen(cfg, kopf: dict, train, test, spalten, items, n_synth: int) -> list[dict]:
    """REAL (Lerner auf den echten Zeilen) und NB (Mittel über nb_ziehungen Stichproben)."""
    real = tstr(train, test, spalten, cfg)
    zeilen = [{**kopf, "bedingung": "real", "status": "ok", **real, **r_werte(train, items)}]
    nb = [tstr(nb_stichprobe(train, spalten, n_synth, cfg["seeds"]["nb"] + k), test, spalten, cfg)
          for k in range(cfg["studie"]["nb_ziehungen"])]
    zeilen.append({**kopf, "bedingung": "nb", "status": "ok",
                   **{k: float(np.mean([d[k] for d in nb])) for k in ("auroc_lr", "auroc_rf")},
                   "lr_konvergiert": all(d["lr_konvergiert"] for d in nb)})
    for z in zeilen:
        z["auroc"] = (z["auroc_lr"] + z["auroc_rf"]) / 2
        z["auroc_ohne_kopien"] = z["auroc"]
    return zeilen


def _arm(cfg, kopf: dict, phase: str, lauf: str, status: pd.DataFrame, prompt, test, spalten, items,
         n_zeilen: int | None = None) -> dict:
    zeile = {**kopf, "status": "fehlt"}
    s = status[status["lauf"] == lauf]
    if s.empty:
        return zeile
    s = s.iloc[-1]
    zeile.update(status=s["status"], **{k: s[k] for k in ("gueltig_quote", "tokens_je_zeile", "aufrufe", "minuten")})
    if s["status"] != "ok":
        return zeile
    syn = lies_lauf(cfg, phase, lauf)
    syn = syn.head(n_zeilen) if n_zeilen else syn
    res = tstr(syn, test, spalten, cfg)
    vorhanden = set(_schluessel(prompt, spalten)) if len(prompt) else set()
    kopie = np.array([k in vorhanden for k in _schluessel(syn, spalten)], bool)
    ohne = tstr(syn[~kopie], test, spalten, cfg) if kopie.any() else res
    zeile.update(**res, auroc=(res["auroc_lr"] + res["auroc_rf"]) / 2,
                 auroc_ohne_kopien=(ohne["auroc_lr"] + ohne["auroc_rf"]) / 2,
                 kopien=float(kopie.mean()), duplikate=float(syn.duplicated().mean()), n_zeilen=len(syn),
                 praevalenz=float(syn[ZIEL].mean()),
                 praevalenz_prompt=float(prompt[ZIEL].mean()) if len(prompt) else np.nan, **r_werte(syn, items))
    return zeile


def bewerte(cfg: dict, ausgabe=print) -> pd.DataFrame:
    st, ex = cfg["studie"], cfg["explorativ"]
    geplant = {it["lauf"] for it in plan(cfg, "haupt")}
    offen = geplant - set(lies_status({**cfg, "_probelauf": False}, "haupt")["lauf"])  # Holdouts immer in daten/
    if offen:
        raise RuntimeError(f"Noch {len(offen)} Läufe des echten Hauptlaufs offen – bewertet wird erst danach (keine "
                           "Zwischenauswertung; auch --ersatzmodell liest die echten Holdouts).")
    haupt = lies_status(cfg, "haupt")
    offen = geplant - set(haupt["lauf"])  # nur im Probelauf ein anderer Stand als oben
    if offen:
        raise RuntimeError(f"Noch {len(offen)} Läufe des Probelaufs offen.")
    expl = lies_status(cfg, "explorativ")
    zeilen = []
    for welt in st["welten"]:
        spalten, items = merkmale(cfg, welt), zusammenhaenge(cfg, welt)
        test = lade(cfg, welt, "holdout")
        zeilen.append({"phase": "population", "welt": welt, "bedingung": "population", "status": "ok",
                       **r_werte(lade(cfg, welt, "pool"), items)})
        for i in range(st["kontexte_je_welt"]):
            ctx = kontext(cfg, welt, "haupt", i)
            kopf = {"phase": "haupt", "welt": welt, "kontext": i, "n_beispiele": len(ctx)}
            zeilen += _referenzen(cfg, kopf, ctx, test, spalten, items, st["n_synth"])
            for arm in ("splus", "s0"):
                zeilen.append(_arm(cfg, {**kopf, "bedingung": arm}, "haupt", f"{welt}/ctx{i:02d}_{arm}", haupt,
                                   ctx, test, spalten, items))
        ausgabe(f"{welt}: Hauptlauf bewertet ({st['kontexte_je_welt']} Kontexte)")
    if not expl.empty:
        zeilen += _bewerte_explorativ(cfg, haupt, expl)
        ausgabe(f"explorativ: {len(expl)} Läufe bewertet")
    df = pd.DataFrame(zeilen)
    vorne = ["phase", "welt", "kontext", "n_beispiele", "bedingung", "status", "auroc", "auroc_lr", "auroc_rf",
             "auroc_ohne_kopien", "lr_konvergiert", "n_zeilen", "kopien", "duplikate", "praevalenz",
             "praevalenz_prompt", "gueltig_quote", "tokens_je_zeile", "aufrufe", "minuten"]
    df = df[[c for c in vorne if c in df] + sorted(c for c in df if c not in vorne)]
    ziel = pfad(cfg, "ergebnisse", "messwerte.csv")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ziel, index=False)
    ausgabe(f"→ {ziel.relative_to(pfad(cfg))} ({len(df)} Zeilen)")
    return df


def _bewerte_explorativ(cfg: dict, haupt: pd.DataFrame, expl: pd.DataFrame) -> list[dict]:
    st, ex = cfg["studie"], cfg["explorativ"]
    zeilen = []
    for welt in st["gegenwelt"]:
        spalten, items = merkmale(cfg, welt), zusammenhaenge(cfg, welt)
        test = lade(cfg, welt, "holdout")
        for i in range(ex["kontexte"]):
            ctx = kontext(cfg, welt, "haupt", i)
            for n in sorted({x for x in ex["n_beispiele"] if x > 0} | {st["n_train"]}):
                train = teilmenge(ctx, n)
                kopf = {"phase": "explorativ", "welt": welt, "kontext": i, "n_beispiele": n}
                zeilen += _referenzen(cfg, kopf, train, test, spalten, items, ex["n_synth"])
                for arm in ("splus", "s0"):
                    if n == st["n_train"]:  # aus dem Hauptlauf: die ersten n_synth Zeilen
                        zeilen.append(_arm(cfg, {**kopf, "bedingung": arm}, "haupt", f"{welt}/ctx{i:02d}_{arm}",
                                           haupt, train, test, spalten, items, ex["n_synth"]))
                    else:
                        zeilen.append(_arm(cfg, {**kopf, "bedingung": arm}, "explorativ",
                                           f"{welt}/ctx{i:02d}_n{n:03d}_{arm}", expl, train, test, spalten, items))
    leer = None
    for fam in ex["ohne_daten"] if 0 in ex["n_beispiele"] else []:
        for welt in [w for w in st["welten"] if familie(w) == fam]:
            spalten, items = merkmale(cfg, welt), zusammenhaenge(cfg, welt)
            test = lade(cfg, welt, "holdout")
            leer = pd.DataFrame(columns=[n for n, _, _ in spalten] + [ZIEL])
            for i in range(ex["kontexte"]):
                for arm in ("splus", "s0"):
                    kopf = {"phase": "explorativ", "welt": welt, "kontext": i, "n_beispiele": 0, "bedingung": arm}
                    z = _arm(cfg, kopf, "explorativ", f"{fam}/ctx{i:02d}_n000_{arm}", expl, leer, test, spalten, items)
                    if z["status"] != "fehlt":
                        zeilen.append(z)
    return zeilen
