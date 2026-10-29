"""Analyse: vorab festgelegte Hypothesen, Sensitivitäten, explorativer Teil und Bericht.

Liest ergebnisse/messwerte.csv und schreibt
  ergebnisse/bericht.md        alle Ergebnisse in einem Dokument, Kernaussagen zuerst
  ergebnisse/kennzahlen.json   dieselben Zahlen maschinenlesbar (für Tabellen der Arbeit)
  ergebnisse/abb1_semantikeffekt.png ... abb4_zusammenhaenge.png

Konfirmatorisch (Konzept, Kapitel 3 und 9):
  H1  S+ - S0 gleichgewichtet über die plausiblen Welten (Welch-Satterthwaite), α = 0,05, Relevanzgrenze δ
  H2  (S+ - S0)_P - (S+ - S0)_K, gepaart, α = 0,025, Relevanzgrenze δ, ohne Äquivalenz    Zweig A
  V   nur nach positivem H2: Δ_K < 0 und Z_K > 0 (je 97,5-%-KI); Konsistenz über Z_P       Zweig A
  H3  S+ - NB über die plausiblen Welten, α = 0,025, Relevanzgrenze δ                       Zweig B
Explorativ (ohne Tests, nur Schätzer mit 95-%-KI): Lernkurven über n, Modell ohne Daten, Zusammenhänge.
"""
from __future__ import annotations

import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as t_vert  # noqa: E402

from daten import pfad  # noqa: E402

NAMEN = {"adult": "Adult", "osi": "Online Shoppers", "simkredit_p": "SimKredit-P", "simkredit_k": "SimKredit-K"}
BED = {"real": "REAL", "nb": "NB", "s0": "S0", "splus": "S+"}
NAN = float("nan")
# Farben: jede Bedingung hat in allen Abbildungen dieselbe Farbe
FARBE = {"s0": "#2a78d6", "splus": "#eb6834", "real": "#1baf7a", "nb": "#eda100"}
FORM = {"s0": "o", "splus": "s", "real": "^", "nb": "D"}
TINTE, TINTE2, LEISE, GITTER, ACHSE, FLAECHE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


# ---------------------------------------------------------------------------------------------- Statistik
def gepoolt(d: dict[str, np.ndarray]) -> tuple:
    """Gleichgewichtetes Mittel über Welten; Standardfehler und Freiheitsgrade nach Welch-Satterthwaite."""
    W, mittel, terme, dfs, n = len(d), [], [], [], {}
    for w, x in d.items():
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        n[w] = int(len(x))
        if len(x) < 2:
            return NAN, NAN, NAN, n
        mittel.append(x.mean())
        terme.append(x.var(ddof=1) / (W ** 2 * len(x)))
        dfs.append(len(x) - 1)
    se2 = float(np.sum(terme))
    nenner = float(np.sum([v ** 2 / k for v, k in zip(terme, dfs)]))
    return float(np.mean(mittel)), float(np.sqrt(se2)), se2 ** 2 / nenner if nenner > 0 else float(sum(dfs)), n


def gepaart(x) -> tuple:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else NAN), NAN, NAN, int(len(x))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), float(len(x) - 1), int(len(x))


def ki(wert, se, df, niveau) -> tuple[float, float]:
    if not np.all(np.isfinite([wert, se, df])):
        return NAN, NAN
    if se == 0:
        return wert, wert
    q = t_vert.ppf(0.5 + niveau / 2, df)
    return wert - q * se, wert + q * se


def kategorie(lo, hi, lo2, hi2, delta) -> str:
    """Sechs Entscheidungskategorien (Konzept, Tabelle 3.2), gespiegelt für negative Effekte.
    lo/hi: (1 - α)-KI; lo2/hi2: (1 - 2α)-KI für die Äquivalenzprüfung (TOST)."""
    if not np.isfinite(lo):
        return "nicht schätzbar"
    if lo > delta:
        return "relevant positiv"
    if lo > 0:
        return "positiv, aber vernachlässigbar" if hi2 < delta else "positiv, Größe offen"
    if hi < -delta:
        return "relevant negativ"
    if hi < 0:
        return "negativ, aber vernachlässigbar" if lo2 > -delta else "negativ, Größe offen"
    if lo2 > -delta and hi2 < delta:
        return "äquivalent"
    return "inkonklusiv"


def schaetzer(name, wert, se, df, n, alpha, delta=None) -> dict:
    k1, k2 = ki(wert, se, df, 1 - alpha), ki(wert, se, df, 1 - 2 * alpha)
    if delta is not None:
        kat = kategorie(*k1, *k2, delta)
    elif not np.isfinite(k1[0]):
        kat = "nicht schätzbar"
    else:
        kat = "positiv" if k1[0] > 0 else "negativ" if k1[1] < 0 else "nicht von 0 verschieden"
    return {"name": name, "wert": wert, "se": se, "df": df, "n": n, "alpha": alpha, "ki": k1, "ki_tost": k2,
            "kategorie": kat}


# ---------------------------------------------------------------------------------------------- Konfirmatorisch
def _tabelle(m: pd.DataFrame, spalte: str) -> pd.DataFrame:
    """Hauptlauf: Zeilen (Welt, Kontext), Spalten je Bedingung plus ok_<bedingung>."""
    h = m[m.phase == "haupt"].set_index(["welt", "kontext", "bedingung"])
    t = h[spalte].unstack("bedingung")
    ok = h["status"].unstack("bedingung").eq("ok")
    ok.columns = [f"ok_{c}" for c in ok.columns]
    return t.join(ok)


def _arm(t: pd.DataFrame, welt: str, arm: str, modus: str = "vollstaendig") -> np.ndarray:
    """Werte eines LLM-Arms je Kontext. Ausfall: fehlt (vollständige Paare) oder NB des Kontexts (S2)."""
    w = t.loc[welt].sort_index()
    v = w[arm].to_numpy(float).copy()
    ok = w[f"ok_{arm}"].fillna(False).to_numpy(bool)
    v[~ok] = w["nb"].to_numpy(float)[~ok] if modus == "s2" else NAN
    return v


def hypothesen(m: pd.DataFrame, cfg: dict, spalte: str = "auroc", modus: str = "vollstaendig") -> dict:
    a, st = cfg["auswertung"], cfg["studie"]
    t = _tabelle(m, spalte)
    wp, wk = st["gegenwelt"]

    def delta(w):
        return _arm(t, w, "splus", modus) - _arm(t, w, "s0", modus)

    h1 = schaetzer("H1", *gepoolt({w: delta(w) for w in st["plausible_welten"]}), a["alpha_h1"], a["delta"])
    h2 = schaetzer("H2", *gepaart(delta(wp) - delta(wk)), a["alpha_zweig"], a["delta"])
    if h2["kategorie"] == "äquivalent":  # für H2 wird keine Äquivalenz beansprucht (Konzept, Kapitel 9)
        h2["kategorie"] = "inkonklusiv"
    h3 = schaetzer("H3", *gepoolt({w: _arm(t, w, "splus", modus) - t.loc[w].sort_index()["nb"].to_numpy(float)
                                   for w in st["plausible_welten"]}), a["alpha_zweig"], a["delta"])
    return {"H1": h1, "H2": h2, "H3": h3}


def zug(m: pd.DataFrame, cfg: dict, welt: str, phase: str = "haupt", n: int | None = None) -> np.ndarray:
    """Z je Kontext: mittlere Verschiebung der Zusammenhänge von S0 zu S+ in Richtung Alltagserwartung.
    Z > 0 in K heißt: S+ zieht die Daten gegenüber S0 zum Vorwissen, obwohl die Beispiele das Gegenteil zeigen."""
    vorz = cfg["zusammenhaenge"]["simkredit"]
    g = m[(m.phase == phase) & (m.welt == welt) & (m.status == "ok")]
    if n is not None:
        g = g[g.n_beispiele == n]
    sp, s0 = (g[g.bedingung == a].set_index("kontext") for a in ("splus", "s0"))
    out = []
    for i in sorted(set(g.kontext.dropna().astype(int))) if n is not None else range(cfg["studie"]["kontexte_je_welt"]):
        if i in sp.index and i in s0.index:
            d = [s * (sp.at[i, f"r:{it}"] - s0.at[i, f"r:{it}"]) for it, s in vorz.items()]
            d = [x for x in d if np.isfinite(x)]
            out.append(float(np.mean(d)) if d else NAN)
        else:
            out.append(NAN)
    return np.array(out, float)


def vorwissen(m: pd.DataFrame, cfg: dict, h2: dict, modus: str = "vollstaendig") -> dict:
    """V nach positivem H2: Δ_K < 0 und Z_K > 0 (je 97,5-%-KI); eingeschränkt belegt, wenn das 95-%-KI von Z_P ganz
    unter 0 liegt. Kontexte wie H2: alle vier SimKredit-Läufe gelungen. Unter S2 gehen Δ_P und Δ_K mit NB-Ersatz über
    alle Kontexte ein; Z entsteht nur aus gelungenen Läufen und bleibt wie in der Primäranalyse."""
    a = cfg["auswertung"]
    wp, wk = cfg["studie"]["gegenwelt"]
    t = _tabelle(m, "auroc")
    d_p, d_k = (_arm(t, w, "splus", modus) - _arm(t, w, "s0", modus) for w in (wp, wk))
    voll = np.isfinite(sum(_arm(t, w, arm) for w in (wp, wk) for arm in ("splus", "s0")))
    k = np.isfinite(d_p + d_k)  # primär gleich voll, unter S2 alle Kontexte
    e_dk = schaetzer("Δ_K", *gepaart(d_k[k]), a["alpha_zweig"])
    e_zk = schaetzer("Z_K", *gepaart(zug(m, cfg, wk)[voll]), a["alpha_zweig"])
    e_zp = schaetzer("Z_P", *gepaart(zug(m, cfg, wp)[voll]), 0.05)
    geprueft = bool(h2["ki"][0] > 0)
    belegt = bool(geprueft and e_dk["ki"][1] < 0 and e_zk["ki"][0] > 0)
    eingeschraenkt = bool(belegt and e_zp["ki"][1] < 0)
    kat = ("eingeschränkt belegt" if eingeschraenkt else "belegt" if belegt else
           "nicht belegt" if geprueft else "nicht geprüft")
    return {"geprueft": geprueft, "belegt": belegt, "eingeschraenkt": eingeschraenkt, "kategorie": kat,
            "kontexte": int(voll.sum()), "delta_K": e_dk, "Z_K": e_zk, "Z_P": e_zp,
            "delta_P": schaetzer("Δ_P", *gepaart(d_p[k]), 0.05)}


def ausfaelle(t: pd.DataFrame, cfg: dict) -> dict:
    a = cfg["auswertung"]
    zellen, hinweise = {}, []
    for w in cfg["studie"]["welten"]:
        f = {arm: int((~t.loc[w][f"ok_{arm}"].fillna(False).astype(bool)).sum()) for arm in ("splus", "s0")}
        zellen[w] = f
        hinweise += [f"{NAMEN[w]}/{BED[arm]}: {k} Ausfälle" for arm, k in f.items() if k > a["max_ausfaelle_je_zelle"]]
        if abs(f["splus"] - f["s0"]) > a["max_ausfall_asymmetrie"]:
            hinweise.append(f"{NAMEN[w]}: Ausfallasymmetrie S+ {f['splus']} gegenüber S0 {f['s0']}")
    return {"zellen": zellen, "hinweise": hinweise, "eingeschraenkt": bool(hinweise)}


def analysiere(cfg: dict) -> dict:
    m = pd.read_csv(pfad(cfg, "ergebnisse", "messwerte.csv"))
    st, a = cfg["studie"], cfg["auswertung"]
    wp, wk = st["gegenwelt"]
    res: dict = {"stand": datetime.now().strftime("%d.%m.%Y %H:%M"),
                 "einstellungen": {"delta": a["delta"], "alpha_h1": a["alpha_h1"], "alpha_zweig": a["alpha_zweig"]}}
    res.update(hypothesen(m, cfg))
    res["V"] = vorwissen(m, cfg, res["H2"])
    t = _tabelle(m, "auroc")
    res["je_lerner"] = {"LR": hypothesen(m, cfg, "auroc_lr"), "RF": hypothesen(m, cfg, "auroc_rf")}
    res["lernerdivergenz"] = [h for h in ("H1", "H2", "H3") if _divergent(res["je_lerner"], h, a["delta"] / 2)]
    s2 = hypothesen(m, cfg, "auroc", "s2")
    s2["V"] = vorwissen(m, cfg, s2["H2"], "s2")
    res["sensitiv"] = {"S2: Ausfall durch NB ersetzt": s2,
                       "S5: ohne exakte Kopien": hypothesen(m, cfg, "auroc_ohne_kopien")}
    # robust gegenüber Ausfällen: Primäranalyse und S2 ergeben dieselbe Kategorie (Konzept, Kapitel 9)
    res["robust"] = {h: res[h]["kategorie"] == s2[h]["kategorie"] for h in ("H1", "H2", "H3", "V")}
    res["ausfaelle"] = ausfaelle(t, cfg)
    res["welten"] = _welten(m, t, cfg)
    res["lernbarkeit"] = {c: {"P": _mittel_sd(t.loc[wp][c]), "K": _mittel_sd(t.loc[wk][c]),
                              "P_minus_K": schaetzer(f"{c} P−K", *gepaart(t.loc[wp].sort_index()[c].to_numpy(float)
                                                                         - t.loc[wk].sort_index()[c].to_numpy(float)),
                                                     0.05)} for c in ("real", "nb")}
    res["diagnosen"] = _diagnosen(m)
    res["zusammenhaenge"] = _zusammenhaenge(m, cfg)
    res["explorativ"] = _explorativ(m, cfg)
    res["aussagen"] = _aussagen(res, cfg)
    return res


def _divergent(je_lerner: dict, h: str, mindest: float) -> bool:
    a, b = je_lerner["LR"][h]["wert"], je_lerner["RF"][h]["wert"]
    return bool(np.isfinite(a) and np.isfinite(b) and np.sign(a) != np.sign(b) and max(abs(a), abs(b)) >= mindest)


def _mittel_sd(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"mittel": float(x.mean()) if len(x) else NAN, "sd": float(x.std(ddof=1)) if len(x) > 1 else NAN}


def _welten(m, t, cfg) -> dict:
    out = {}
    for w in cfg["studie"]["welten"]:
        d = _arm(t, w, "splus") - _arm(t, w, "s0")
        out[w] = {**{c: _mittel_sd(_arm(t, w, c) if c in ("splus", "s0") else t.loc[w][c]) for c in BED},
                  "delta": schaetzer("Δ", *gepaart(d), 0.05), "sd_delta": _mittel_sd(d)["sd"]}
    return out


def _diagnosen(m: pd.DataFrame) -> pd.DataFrame:
    h = m[(m.phase == "haupt") & m.bedingung.isin(["splus", "s0"])].copy()
    h["prav_abw"] = (h["praevalenz"] - h["praevalenz_prompt"]).abs()
    spalten = ["gueltig_quote", "tokens_je_zeile", "aufrufe", "minuten", "kopien", "duplikate", "prav_abw"]
    return h.groupby(["welt", "bedingung"])[spalten].mean().round(4)


def _zusammenhaenge(m: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Je Welt und Zusammenhang: Population, Prompt-Zeilen, S0, S+ (Hauptlauf) und S+ ohne Daten (n = 0)."""
    zeilen = []
    for w in cfg["studie"]["welten"]:
        g = m[m.welt == w]
        for sp in [c for c in m.columns if c.startswith("r:")]:
            if g[sp].notna().sum() == 0:
                continue
            h = g[(g.phase == "haupt") & (g.status == "ok")]
            werte = {b: h[h.bedingung == b].set_index("kontext")[sp] for b in ("real", "s0", "splus")}
            ks = sorted(set(werte["splus"].dropna().index) & set(werte["s0"].dropna().index))
            diff = schaetzer("S+−S0", *gepaart(werte["splus"].loc[ks] - werte["s0"].loc[ks]), 0.05)
            n0 = g[(g.phase == "explorativ") & (g.n_beispiele == 0) & (g.bedingung == "splus") & (g.status == "ok")]
            zeilen.append({
                "welt": w, "zusammenhang": sp[2:], "population": float(g[g.phase == "population"][sp].mean()),
                "prompt": float(werte["real"].mean()), "s0": float(werte["s0"].mean()),
                "splus": float(werte["splus"].mean()), "verschiebung": diff["wert"], "ki_lo": diff["ki"][0],
                "ki_hi": diff["ki"][1],
                "verstaerkung_splus": float((werte["splus"].abs() - werte["real"].abs()).mean()),
                "verstaerkung_s0": float((werte["s0"].abs() - werte["real"].abs()).mean()),
                "ohne_daten": float(n0[sp].mean()) if len(n0) else NAN})
    return pd.DataFrame(zeilen)


# ---------------------------------------------------------------------------------------------- Explorativ
def _explorativ(m: pd.DataFrame, cfg: dict) -> dict | None:
    e = m[(m.phase == "explorativ") & (m.status == "ok")]
    if e.empty:
        return None
    kurven = []
    for (w, n, b), g in e.groupby(["welt", "n_beispiele", "bedingung"]):
        wert, se, df, k = gepaart(g["auroc"])
        kurven.append({"welt": w, "n": int(n), "bedingung": b, "mittel": wert, "ki_lo": ki(wert, se, df, .95)[0],
                       "ki_hi": ki(wert, se, df, .95)[1], "k": k})
    kurven = pd.DataFrame(kurven)
    unterschiede = []
    for w in cfg["studie"]["gegenwelt"]:
        for n in sorted(e[e.welt == w].n_beispiele.unique()):
            g = e[(e.welt == w) & (e.n_beispiele == n)]
            sp, s0 = (g[g.bedingung == a].set_index("kontext")["auroc"] for a in ("splus", "s0"))
            ks = sorted(set(sp.index) & set(s0.index))
            d = schaetzer("S+−S0", *gepaart(sp.loc[ks] - s0.loc[ks]), 0.05)
            z = schaetzer("Z", *gepaart(zug(m, cfg, w, "explorativ", int(n))), 0.05)
            unterschiede.append({"welt": w, "n": int(n), "delta": d["wert"], "delta_lo": d["ki"][0],
                                 "delta_hi": d["ki"][1], "z": z["wert"], "z_lo": z["ki"][0], "z_hi": z["ki"][1],
                                 "k": d["n"]})
    unterschiede = pd.DataFrame(unterschiede)
    return {"kurven": kurven, "unterschiede": unterschiede, "zeilenwert": _zeilenwert(kurven, cfg),
            "kipppunkt": _kipppunkt(kurven, cfg)}


def _zeilenwert(kurven: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wie viele echte Zeilen bräuchte S0, um so gut zu sein wie S+ mit n Zeilen? (lineare Interpolation)"""
    zeilen = []
    for w in cfg["studie"]["gegenwelt"]:
        k = kurven[kurven.welt == w].pivot(index="n", columns="bedingung", values="mittel")
        if not {"splus", "s0"} <= set(k.columns):
            continue
        ns, s0 = k.index.to_numpy(float), k["s0"].to_numpy(float)
        for n, ziel in k["splus"].items():
            aeq = NAN
            if np.isfinite(ziel):
                for j in range(len(ns) - 1):
                    a, b = s0[j], s0[j + 1]
                    if np.isfinite(a) and np.isfinite(b) and min(a, b) <= ziel <= max(a, b) and a != b:
                        aeq = ns[j] + (ziel - a) / (b - a) * (ns[j + 1] - ns[j])
                        break
            text = (f"≈ {aeq:.0f}" if np.isfinite(aeq) else
                    "über dem Bereich" if np.isfinite(ziel) and ziel > np.nanmax(s0) else
                    "unter S0 ohne Daten" if np.isfinite(ziel) and ziel < np.nanmin(s0) else "–")
            zeilen.append({"welt": w, "n": int(n), "splus": ziel, "s0_gleichwertig_bei": aeq, "text": text})
    return pd.DataFrame(zeilen)


def _kipppunkt(kurven: pd.DataFrame, cfg: dict) -> dict:
    """Kleinstes n, ab dem S+ in der Gegenwelt besser als Raten ist bzw. S0 einholt."""
    k = kurven[kurven.welt == cfg["studie"]["gegenwelt"][1]].pivot(index="n", columns="bedingung", values="mittel")
    if not {"splus", "s0"} <= set(k.columns):
        return {}
    ueber = [int(n) for n, v in k["splus"].items() if v > 0.5]
    gleich = [int(n) for n in k.index if k.at[n, "splus"] >= k.at[n, "s0"]]
    return {"splus_ueber_0_5_ab": ueber[0] if ueber else None, "splus_mindestens_s0_ab": gleich[0] if gleich else None}


# ---------------------------------------------------------------------------------------------- Aussagen
def _aussagen(res: dict, cfg: dict) -> list[str]:
    d = cfg["auswertung"]["delta"]
    c1, out = res["H1"]["kategorie"], []
    if c1 == "äquivalent":
        out.append("**Semantikeffekt (H1):** Für das untersuchte Modell, diese Datensätze und diese TSTR-Auswertung "
                   "ist ein praktisch relevanter Nutzen echter gegenüber neutralisierter Schemainformation "
                   f"ausgeschlossen (±{_z(d, 2)}).")
    elif c1 == "inkonklusiv":
        out.append("**Semantikeffekt (H1):** inkonklusiv – weder ein Effekt noch seine Abwesenheit ist belegt.")
    elif c1 == "nicht schätzbar":
        out.append("**Semantikeffekt (H1):** nicht schätzbar (zu wenige vollständige Paare in einer Welt).")
    else:
        out.append(f"**Semantikeffekt (H1):** {c1} ({_z(res['H1']['wert'], 3, True)} AUROC, "
                   f"95-%-KI {_ki_text(res['H1']['ki'])}).")
    h2 = res["H2"]
    out.append("**Kontextabhängigkeit (H2):** " + (
        "nicht schätzbar (weniger als zwei Kontexte mit allen vier gelungenen SimKredit-Läufen)."
        if h2["kategorie"] == "nicht schätzbar" else
        f"{h2['kategorie']}: Der Effekt echter Namen ist in der plausiblen Welt größer als in der Gegenwelt – allein "
        "noch kein Beleg für ein Überschreiben der Daten (siehe V)." if h2["ki"][0] > 0 else
        f"{h2['kategorie']}, also umgekehrt: Der Effekt echter Namen ist in der Gegenwelt größer als in der "
        "plausiblen Welt (V nicht geprüft)." if h2["ki"][1] < 0 else
        f"nicht nachgewiesen; vereinbar mit Unterschieden bis {_z(h2['ki'][1], 3, True)} AUROC."))
    v = res["V"]
    fehlt = [b for b, ok in (("Schaden in K (Δ_K < 0)", v["delta_K"]["ki"][1] < 0),
                             ("Zug zum Vorwissen (Z_K > 0)", v["Z_K"]["ki"][0] > 0)) if not ok]
    out.append("**Vorwissensverzerrung (V):** " + (
        "nur eingeschränkt belegt – die Regel ist erfüllt, aber Z_P liegt unter 0 (Abschwächung statt Zug zum "
        "Vorwissen nicht auszuschließen)." if v["eingeschraenkt"] else
        "belegt für diese kalibrierte Gegenwelt: Echte Namen schaden dort, und die erzeugten Zusammenhänge "
        "verschieben sich gegenüber S0 zum Alltagswissen." if v["belegt"] else
        f"nicht belegt – nicht nachgewiesen (97,5-%-KI): {' und '.join(fehlt)}." if v["geprueft"] else
        "nicht geprüft (feste Reihenfolge: H2 nicht positiv)."))
    c3 = res["H3"]["kategorie"]
    out.append("**Mehrwert gegenüber NB (H3):** " + ("kein praktisch relevanter Unterschied (äquivalent)."
                                                    if c3 == "äquivalent" else f"{c3}."))
    if res["ausfaelle"]["eingeschraenkt"]:  # Aussagen nur, wo Primäranalyse und S2 übereinstimmen (Konzept, Kap. 9)
        s2 = res["sensitiv"]["S2: Ausfall durch NB ersetzt"]
        for i, h in enumerate(("H1", "H2", "V", "H3")):  # Reihenfolge der Aussagen oben
            if not res["robust"][h]:
                titel = out[i][:out[i].index(":**") + 3]
                out[i] = f"{titel} keine Aussage – Primäranalyse „{res[h]['kategorie']}“, S2 „{s2[h]['kategorie']}“."
        out.append("**Hinweis Ausfälle:** " + "; ".join(res["ausfaelle"]["hinweise"]) +
                   " – Aussagen nur, wo Primäranalyse und S2 übereinstimmen.")
    if res["lernerdivergenz"]:
        out.append(f"**Hinweis Lerner:** LR und RF zeigen bei {', '.join(res['lernerdivergenz'])} entgegengesetzte "
                   "Richtungen; im Text getrennt diskutieren.")
    return out


# ---------------------------------------------------------------------------------------------- Bericht
def _z(x, stellen=3, vorzeichen=False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    x = 0.0 if round(x, stellen) == 0 else x  # kein "-0,000"
    s = f"{x:+.{stellen}f}" if vorzeichen else f"{x:.{stellen}f}"
    return s.replace("-", "−").replace(".", ",")


def _p(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f} %".replace(".", ",")


def _ki_text(k, vorzeichen: bool = True) -> str:
    return "–" if not np.isfinite(k[0]) else f"[{_z(k[0], 3, vorzeichen)}; {_z(k[1], 3, vorzeichen)}]"


def _md(df: pd.DataFrame) -> list[str]:
    zeilen = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return zeilen + ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in df.itertuples(index=False)]


def schreibe_bericht(res: dict, cfg: dict) -> None:
    ziel = pfad(cfg, "ergebnisse")
    abb = _abbildungen(res, cfg)
    a = cfg["auswertung"]
    L = ["# Ergebnisbericht – Semantik oder Statistik?", "",
         f"Stand {res['stand']} · δ = {_z(a['delta'], 2)} AUROC · α(H1) = {_z(a['alpha_h1'], 2)} · "
         f"α(Zweige A und B) = {_z(a['alpha_zweig'], 3)}", "", "## Kernaussagen", ""]
    L += [f"- {s}" for s in res["aussagen"]] + [""]
    L += ["## 1 Mittelwerte je Welt", "", "AUROC auf dem Holdout (Mittel aus LR und RF; S+ und S0 nur erfolgreiche "
          "Läufe), Δ = S+ − S0 mit 95-%-KI über Kontexte.", ""]
    tab = [{"Welt": NAMEN[w], **{BED[c]: _z(v[c]["mittel"]) for c in BED},
            "Δ = S+ − S0": _z(v["delta"]["wert"], 3, True), "95-%-KI": _ki_text(v["delta"]["ki"]),
            "n": v["delta"]["n"]} for w, v in res["welten"].items()]
    L += _md(pd.DataFrame(tab)) + ["", "Holdout-Status: Adult und Online Shoppers – Unabhängigkeit von den Testzeilen "
                                   "der Vorarbeiten nicht belegbar (diese sind verloren); SimKredit – neuer Seed, "
                                   "unbelastet.", "", f"![Semantikeffekt je Welt]({abb[0]})", ""]
    L += ["## 2 Hypothesen", "", "| | Schätzer | KI (1−α) | KI (1−2α) | α | Ergebnis | n |",
          "|---|---|---|---|---|---|---|"]
    for h in ("H1", "H2", "H3"):
        e = res[h]
        n = "/".join(map(str, e["n"].values())) if isinstance(e["n"], dict) else e["n"]
        L.append(f"| {h} | {_z(e['wert'], 3, True)} | {_ki_text(e['ki'])} | {_ki_text(e['ki_tost'])} | "
                 f"{_z(e['alpha'], 3)} | {e['kategorie']} | {n} |")
    if res["ausfaelle"]["eingeschraenkt"]:
        nicht = [h for h, ok in res["robust"].items() if not ok]
        L += ["", "**Ausfallgrenzen überschritten:** Aussagen nur, wo Primäranalyse und S2 dieselbe Kategorie ergeben "
                  f"(Abschnitt 3); nicht robust: {', '.join(nicht) if nicht else 'keine'}."]
    v = res["V"]
    L += ["", f"**V (Vorwissensverzerrung):** geprüft = {'ja' if v['geprueft'] else 'nein'}, belegt = "
              f"{'ja' if v['belegt'] else 'nein'}{' (eingeschränkt)' if v['eingeschraenkt'] else ''}. "
              "Regel: H2 > 0, Δ_K < 0 und Z_K > 0 (je 97,5-%-KI). Kontexte, in denen alle vier SimKredit-Läufe "
              f"gelungen sind: {v['kontexte']} von {cfg['studie']['kontexte_je_welt']}.", "",
          f"- Δ_K = {_z(v['delta_K']['wert'], 3, True)} {_ki_text(v['delta_K']['ki'])} (97,5 %, "
          f"n = {v['delta_K']['n']})",
          f"- Z_K = {_z(v['Z_K']['wert'], 3, True)} {_ki_text(v['Z_K']['ki'])} (97,5 %, n = {v['Z_K']['n']})",
          f"- Z_P = {_z(v['Z_P']['wert'], 3, True)} {_ki_text(v['Z_P']['ki'])} (95 %, Konsistenzprüfung, "
          f"n = {v['Z_P']['n']})",
          f"- Δ_P = {_z(v['delta_P']['wert'], 3, True)} {_ki_text(v['delta_P']['ki'])} (95 %, beschreibend, "
          f"n = {v['delta_P']['n']})", "",
          f"![Gegenwelt]({abb[1]})", ""]
    L += ["## 3 Robustheit", "", "| Variante | H1 | H2 | H3 | V |", "|---|---|---|---|---|"]
    varianten = {"Primär (Mittel LR/RF)": res, "nur logistische Regression": res["je_lerner"]["LR"],
                 "nur Random Forest": res["je_lerner"]["RF"], **res["sensitiv"]}
    for name, r in varianten.items():
        zellen = [f"{_z(r[h]['wert'], 3, True)} {_ki_text(r[h]['ki'])}<br>{r[h]['kategorie']}"
                  for h in ("H1", "H2", "H3")]
        zellen.append(f"Δ_K {_z(r['V']['delta_K']['wert'], 3, True)} {_ki_text(r['V']['delta_K']['ki'])}<br>"
                      f"{r['V']['kategorie']}" if "V" in r else "–")
        L.append(f"| {name} | " + " | ".join(zellen) + " |")
    f = res["ausfaelle"]
    je_welt = ", ".join(f"{NAMEN[w]} {c['splus']} / {c['s0']}" for w, c in f["zellen"].items())
    grenzen = ("Grenzen eingehalten." if not f["eingeschraenkt"] else
               f"**Grenzen überschritten:** {'; '.join(f['hinweise'])}.")
    robust = ", ".join(f"{h} {'ja' if ok else 'nein'}" for h, ok in res["robust"].items())
    L += ["", f"Ausfälle je Welt (S+ / S0): {je_welt}. {grenzen} Robust gegenüber Ausfällen (gleiche Kategorie wie "
              f"unter S2; bei V ändert S2 nur H2 und Δ_K): {robust}.", ""]
    lb = res["lernbarkeit"]
    L += ["## 4 Lernbarkeit der Gegenwelt und erreichte Präzision", "",
          " · ".join(f"{BED[c]}: P {_z(lb[c]['P']['mittel'])} (SD {_z(lb[c]['P']['sd'])}) / K "
                     f"{_z(lb[c]['K']['mittel'])} (SD {_z(lb[c]['K']['sd'])}), Differenz "
                     f"{_z(lb[c]['P_minus_K']['wert'], 3, True)}, 95-%-KI {_ki_text(lb[c]['P_minus_K']['ki'])}"
                     for c in ("real", "nb")), "",
          "Streuung von Δ je Welt (SD über Kontexte): " + ", ".join(f"{NAMEN[w]} {_z(v['sd_delta'])}"
                                                                     for w, v in res["welten"].items())
          + " · halbe Breite der (1−α)-Intervalle: "
          + ", ".join(f"{h} {_z((res[h]['ki'][1] - res[h]['ki'][0]) / 2)}" for h in ("H1", "H2", "H3")), ""]
    dg = res["diagnosen"].reset_index()
    dg = pd.DataFrame({"Welt": dg.welt.map(NAMEN), "Arm": dg.bedingung.map(BED),
                       "gültige Zeilen": dg.gueltig_quote.map(_p), "Tokens je Zeile": dg.tokens_je_zeile.map(
                           lambda x: _z(x, 1)), "Aufrufe": dg.aufrufe.map(lambda x: _z(x, 1)),
                       "Minuten": dg.minuten.map(lambda x: _z(x, 1)), "Kopien": dg.kopien.map(_p),
                       "Duplikate": dg.duplikate.map(_p), "Prävalenz Δ (Betrag)": dg.prav_abw.map(_z)})
    L += ["## 5 Diagnosen je Arm (Hauptlauf)", ""] + _md(dg) + [""]
    L += _bericht_explorativ(res, abb) + ["", "---", "Erzeugt mit `python run.py analyse` aus "
                                          "`ergebnisse/messwerte.csv`."]
    (ziel / "bericht.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (ziel / "kennzahlen.json").write_text(json.dumps(_json(res), indent=2, ensure_ascii=False), encoding="utf-8")


def _bericht_explorativ(res: dict, abb: list[str]) -> list[str]:
    L = ["## 6 Explorativ: Wohin verschiebt die Semantik die Zusammenhänge?", "",
         "Korrelation von Merkmal bzw. Indikator mit dem Ziel. Prompt = die 100 echten Zeilen; "
         "Verschiebung = S+ − S0 (95-%-KI über Kontexte); Verstärkung = |r| der synthetischen Daten minus |r| der "
         "Prompt-Zeilen. Ohne Daten = S+ ohne Beispielzeilen (Weltbild des Modells).", ""]
    zh = res["zusammenhaenge"].copy()
    if len(zh):
        zh["welt"] = zh["welt"].map(NAMEN)
        tab = pd.DataFrame({"Welt": zh.welt, "Zusammenhang": zh.zusammenhang, "Population": zh.population.map(_z),
                            "Prompt": zh.prompt.map(_z), "S0": zh.s0.map(_z), "S+": zh.splus.map(_z),
                            "S+ − S0": [f"{_z(a, 3, True)} {_ki_text((b, c))}" for a, b, c in
                                        zip(zh.verschiebung, zh.ki_lo, zh.ki_hi)],
                            "Verstärkung S+ / S0": [f"{_z(a, 3, True)} / {_z(b, 3, True)}" for a, b in
                                                    zip(zh.verstaerkung_splus, zh.verstaerkung_s0)],
                            "ohne Daten": zh.ohne_daten.map(_z)})
        L += _md(tab) + ["", f"![Zusammenhänge]({abb[3]})", ""]
    ex = res["explorativ"]
    L += ["## 7 Explorativ: Was weiß das Modell ohne Daten?", ""]
    if ex is None:
        return L + ["Noch keine explorativen Läufe (`python run.py explorativ`).", ""]
    k = ex["kurven"]
    null, zeilen = k[k.n == 0], []
    for w in [w for w in NAMEN if w in set(null.welt)]:
        g = null[null.welt == w].set_index("bedingung")
        sp = (f"{_z(g.at['splus', 'mittel'])} {_ki_text((g.at['splus', 'ki_lo'], g.at['splus', 'ki_hi']), False)}"
              if "splus" in g.index else "–")
        zeilen.append({"Welt": NAMEN[w], "S+ ohne Daten": sp,
                       "S0 ohne Daten": _z(g.at["s0", "mittel"]) if "s0" in g.index else "–",
                       **{f"{BED[c]} mit 100 Zeilen": _z(res["welten"][w][c]["mittel"]) if w in res["welten"] else "–"
                          for c in BED}})
    L += ["AUROC auf dem Holdout. Ohne Daten heißt: Der Prompt beschreibt nur die Spalten, er enthält keine einzige "
          "echte Zeile (5 Wiederholungen, 95-%-KI). Zum Vergleich die Mittelwerte des Hauptlaufs.", ""]
    L += _md(pd.DataFrame(zeilen)) + ["", "## 8 Explorativ: Wie viele Zeilen ist ein Name wert?", "",
                                      "AUROC nach Zahl der echten Beispielzeilen im Prompt (5 Kontexte, 300 Zeilen je "
                                      "Lauf; n = 100 sind die ersten 300 Zeilen der Hauptläufe).", ""]
    for w in [w for w in NAMEN if w in set(k[k.n > 0].welt)]:
        g = k[k.welt == w].pivot(index="n", columns="bedingung", values="mittel")
        g = g[[c for c in BED if c in g.columns]].rename(columns=BED).map(_z).reset_index()
        L += [f"**{NAMEN[w]}**", ""] + _md(g.rename(columns={"n": "Beispielzeilen"})) + [""]
    u = ex["unterschiede"]
    if len(u):
        u = u.assign(Welt=u.welt.map(NAMEN), Δ=[f"{_z(a, 3, True)} {_ki_text((b, c))}" for a, b, c in
                                               zip(u.delta, u.delta_lo, u.delta_hi)],
                     Z=[f"{_z(a, 3, True)} {_ki_text((b, c))}" for a, b, c in zip(u.z, u.z_lo, u.z_hi)])
        L += ["S+ − S0 und Zug zum Vorwissen Z je Zahl der Beispielzeilen:", ""]
        L += _md(u[["Welt", "n", "Δ", "Z", "k"]].rename(columns={"n": "Beispielzeilen", "k": "Kontexte"})) + [""]
    zw = ex["zeilenwert"]
    if len(zw):
        L += ["Zeilenwert: Mit wie vielen echten Zeilen erreicht S0 die Güte von S+ (lineare Interpolation)?", ""]
        L += _md(pd.DataFrame({"Welt": zw.welt.map(NAMEN), "S+ mit n Zeilen": zw.n, "AUROC S+": zw.splus.map(_z),
                               "S0 gleich gut bei": zw.text})) + [""]
    kp = ex["kipppunkt"]
    if kp:
        a, b = kp["splus_ueber_0_5_ab"], kp["splus_mindestens_s0_ab"]
        L += ["Kipppunkt in der Gegenwelt (Mittelwerte, ohne Test): S+ ist "
              + (f"ab {a} Beispielzeilen besser als Raten" if a is not None else
                 "bei keiner Zeilenzahl besser als Raten")
              + (f" und ab {b} Zeilen mindestens so gut wie S0." if b is not None else
                 " und bei keiner Zeilenzahl so gut wie S0."), ""]
    return L + [f"![Dosis-Wirkung]({abb[2]})", ""]


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return _json(x.reset_index().to_dict(orient="records") if x.index.name or isinstance(x.index, pd.MultiIndex)
                     else x.to_dict(orient="records"))
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------------------------------------- Abbildungen
KOMMA = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))


def _stil(ax, raster="x"):
    ax.set_facecolor(FLAECHE)
    (ax.xaxis if raster == "x" else ax.yaxis).set_major_formatter(KOMMA)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ACHSE)
    ax.tick_params(colors=TINTE2, labelsize=9)
    ax.grid(axis=raster, color=GITTER, linewidth=0.8)
    ax.set_axisbelow(True)


def _abbildungen(res: dict, cfg: dict) -> list[str]:
    ziel = pfad(cfg, "ergebnisse")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": TINTE, "axes.labelcolor": TINTE2,
                         "figure.facecolor": FLAECHE, "savefig.facecolor": FLAECHE})
    namen = ["abb1_semantikeffekt.png", "abb2_gegenwelt.png", "abb3_dosis_wirkung.png", "abb4_zusammenhaenge.png"]
    d = cfg["auswertung"]["delta"]

    # 1 Semantikeffekt je Welt und gepoolt (H1)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    _stil(ax)
    zeilen = [(NAMEN[w], res["welten"][w]["delta"], w in cfg["studie"]["plausible_welten"])
              for w in cfg["studie"]["welten"]]
    zeilen.append(("H1 (gepoolt, plausibel)", res["H1"], True))
    ax.axvspan(-d, d, color=GITTER, alpha=0.6, lw=0)
    ax.axvline(0, color=ACHSE, lw=1)
    for i, (name, e, plaus) in enumerate(zeilen):
        y = len(zeilen) - 1 - i
        farbe = TINTE if plaus else LEISE
        ax.plot(e["ki"], [y, y], color=farbe, lw=2, solid_capstyle="round")
        ax.plot(e["wert"], y, "D" if name.startswith("H1") else "o", color=farbe, ms=8 if name.startswith("H1") else 6,
                mec=FLAECHE, mew=1.5)
    ax.set_yticks(range(len(zeilen)), [z[0] + ("" if z[2] else " (nicht in H1)") for z in zeilen][::-1])
    ax.set_xlabel(f"S+ − S0 (AUROC), 95-%-KI · grau hinterlegt: ±δ = {_z(d, 2)}")
    fig.tight_layout()
    fig.savefig(ziel / namen[0], dpi=200)
    plt.close(fig)

    # 2 Gegenwelt: Δ und Z je Kontext in P und K
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    v = res["V"]
    for ax, schl, titel in ((axes[0], ("delta_P", "delta_K"), "S+ − S0 (AUROC)"),
                            (axes[1], ("Z_P", "Z_K"), "Zug zum Vorwissen Z")):
        _stil(ax, "y")
        ax.axhline(0, color=ACHSE, lw=1)
        for x, s in enumerate(schl):
            e = v[s]
            ax.plot([x, x], e["ki"], color=TINTE, lw=2, solid_capstyle="round")
            ax.plot(x, e["wert"], "o", color=TINTE, ms=7, mec=FLAECHE, mew=1.5)
        ax.set_xticks([0, 1], ["SimKredit-P", "SimKredit-K"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(titel, fontsize=9, color=TINTE, loc="left")
    fig.tight_layout()
    fig.savefig(ziel / namen[1], dpi=200)
    plt.close(fig)

    # 3 Dosis-Wirkung (explorativ)
    ex = res["explorativ"]
    if ex is not None:
        welten = cfg["studie"]["gegenwelt"]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
        k = ex["kurven"]
        ns = sorted(k[k.welt.isin(welten)].n.unique())
        for ax, w in zip(axes, welten):
            _stil(ax, "y")
            ax.axhline(0.5, color=ACHSE, lw=1)
            for b in ("real", "nb", "s0", "splus"):
                g = k[(k.welt == w) & (k.bedingung == b)].sort_values("n")
                if g.empty:
                    continue
                x = [ns.index(n) for n in g.n]
                ax.fill_between(x, g.ki_lo, g.ki_hi, color=FARBE[b], alpha=0.10, lw=0)
                ax.plot(x, g.mittel, color=FARBE[b], lw=2, marker=FORM[b], ms=6, mec=FLAECHE, mew=1.2, label=BED[b])
            ax.set_xticks(range(len(ns)), [str(n) for n in ns])
            ax.set_xlabel("echte Beispielzeilen im Prompt")
            ax.set_title(NAMEN[w], fontsize=9, color=TINTE, loc="left")
        axes[0].set_ylabel("AUROC (Holdout)")
        axes[1].legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(ziel / namen[2], dpi=200)
        plt.close(fig)

    # 4 Zusammenhänge je Welt (ein Feld je Welt)
    zh = res["zusammenhaenge"]
    if len(zh):
        welten = [w for w in cfg["studie"]["welten"] if w in set(zh.welt)]
        fig, axes = plt.subplots(len(welten), 1, figsize=(6.4, 1.9 * len(welten)), squeeze=False)
        for ax, w in zip(axes[:, 0], welten):
            g = zh[zh.welt == w].reset_index(drop=True)
            _stil(ax)
            ax.axvline(0, color=ACHSE, lw=1)
            y = np.arange(len(g))[::-1]
            ax.scatter(g.population, y, marker="|", s=160, color=TINTE, lw=2, label="Population", zorder=3)
            for spalte, b, offen in (("prompt", "real", False), ("s0", "s0", False), ("splus", "splus", False),
                                     ("ohne_daten", "splus", True)):
                if g[spalte].notna().any():
                    ax.scatter(g[spalte], y, marker=FORM[b], s=34, zorder=4, linewidths=1.4,
                               facecolors="none" if offen else FARBE[b], edgecolors=FARBE[b] if offen else FLAECHE,
                               label={"prompt": "Prompt-Zeilen", "s0": "S0", "splus": "S+",
                                      "ohne_daten": "S+ ohne Daten"}[spalte])
            ax.set_yticks(y, [z.replace("|", "/") for z in g.zusammenhang])
            ax.set_title(NAMEN[w], fontsize=9, color=TINTE, loc="left")
        griffe, namen_l = axes[0, 0].get_legend_handles_labels()
        fig.legend(griffe, namen_l, frameon=False, fontsize=8, ncol=5, loc="upper center")
        axes[-1, 0].set_xlabel("Korrelation mit dem Ziel")
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (1.9 * len(welten))))
        fig.savefig(ziel / namen[3], dpi=200)
        plt.close(fig)
    return namen
