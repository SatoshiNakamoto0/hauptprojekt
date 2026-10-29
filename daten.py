"""Daten: echte Datensätze laden, SimKredit simulieren, Holdout und Kontexte festlegen.

Alles ist aus festen Seeds reproduzierbar. Ergebnis in daten/:
  roh/                 Downloads aus dem UCI-Archiv (Adult, Online Shoppers)
  <welt>_pool.csv      Zeilen, aus denen die Kontexte stammen
  <welt>_holdout.csv   Testdaten; werden erst nach dem Hauptlauf benutzt
  kontexte.csv         je Kontext die Zeilen-IDs in Prompt-Reihenfolge (Haupt- und Pilotkontexte)
  s0_codes.csv         neutraler Code je Kategorie (Arm S0)
"""
from __future__ import annotations

import hashlib
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ZIEL = "target"  # interne Zielspalte (0/1); im Prompt heißt sie je nach Arm anders

UCI = {  # Archiv-URL und benötigte Dateien
    "adult": ("https://archive.ics.uci.edu/static/public/2/adult.zip", ["adult.data", "adult.test"]),
    "osi": ("https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
            ["online_shoppers_intention.csv"]),
}
ADULT_SPALTEN = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
                 "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week",
                 "native-country", "income"]


# ---------------------------------------------------------------------------------------------- Hilfen
def pfad(cfg: dict, *teile: str) -> Path:
    """Pfad im Projektordner. Probeläufe mit dem Ersatzmodell schreiben laeufe/ und ergebnisse/ nach probelauf/."""
    wurzel = Path(cfg["_wurzel"])
    if cfg.get("_probelauf") and teile and teile[0] in ("laeufe", "ergebnisse"):
        wurzel = wurzel / "probelauf"
    return wurzel.joinpath(*teile)


def stable_seed(*teile) -> int:
    """Deterministischer 32-Bit-Seed aus beliebigen Bestandteilen."""
    return int(hashlib.sha256("|".join(map(str, teile)).encode()).hexdigest()[:8], 16)


def runde(x, stellen: int = 0):
    """Kaufmännisch runden (0,5 aufwärts) für Zahlen und Arrays."""
    m = 10.0 ** stellen
    return np.floor(np.asarray(x, dtype=float) * m + 0.5) / m + 0.0


def familie(welt: str) -> str:
    """simkredit_p und simkredit_k teilen Merkmale, Kontexte und S0-Codes."""
    return "simkredit" if welt.startswith("simkredit") else welt


def merkmale(cfg: dict, welt: str) -> list[tuple[str, str, int]]:
    """Merkmale in Prompt-Reihenfolge als (Name, Typ, Nachkommastellen); Typ ist int, float oder cat."""
    out = []
    for name, typ in cfg["datensaetze"][familie(welt)]["merkmale"].items():
        typ = str(typ)
        out.append((name, "float", int(typ.split(":")[1])) if typ.startswith("float") else (name, typ, 0))
    return out


_CACHE: dict = {}


def _lies(p: Path, kategorial: list[str], **kw) -> pd.DataFrame:
    schluessel = (str(p), p.stat().st_mtime_ns)
    if schluessel not in _CACHE:
        _CACHE[schluessel] = pd.read_csv(p, dtype={k: str for k in kategorial}, keep_default_na=False, **kw)
    return _CACHE[schluessel]


def lade(cfg: dict, welt: str, teil: str) -> pd.DataFrame:
    """Pool oder Holdout einer Welt (teil = 'pool' oder 'holdout'; Index = row_id)."""
    kat = [n for n, t, _ in merkmale(cfg, welt) if t == "cat"]
    return _lies(pfad(cfg, "daten", f"{welt}_{teil}.csv"), kat, index_col="row_id")


def kontext(cfg: dict, welt: str, phase: str, i: int) -> pd.DataFrame:
    """Die Zeilen eines Kontexts in Prompt-Reihenfolge (phase = 'haupt' oder 'pilot')."""
    k = _lies(pfad(cfg, "daten", "kontexte.csv"), [])
    ids = k[(k.phase == phase) & (k.welt == welt) & (k.kontext == i)].sort_values("position")["row_id"]
    return lade(cfg, welt, "pool").loc[ids.to_numpy()]


def kontext_seed(cfg: dict, welt: str, phase: str, i: int) -> int:
    k = _lies(pfad(cfg, "daten", "kontexte.csv"), [])
    return int(k[(k.phase == phase) & (k.welt == welt) & (k.kontext == i)]["seed"].iloc[0])


def teilmenge(ctx: pd.DataFrame, n: int) -> pd.DataFrame:
    """Geschachtelte, geschichtete Teilmenge eines Kontexts für den explorativen Teil.

    Nimmt die ersten Positiven und Negativen in Prompt-Reihenfolge; die 10 Zeilen liegen in den 25, diese in den 50.
    """
    if n >= len(ctx):
        return ctx
    if n == 0:
        return ctx.iloc[:0]
    n_pos = int(min(max(runde(n * ctx[ZIEL].mean()), 1), n - 1))
    behalten = set(ctx.index[ctx[ZIEL] == 1][:n_pos]) | set(ctx.index[ctx[ZIEL] == 0][:n - n_pos])
    return ctx[ctx.index.isin(behalten)]


def s0_codes(cfg: dict, fam: str) -> dict[str, dict[str, str]]:
    """Je kategoriale Spalte: Kategorie -> neutraler Code (c1, c2, ...)."""
    t = _lies(pfad(cfg, "daten", "s0_codes.csv"), ["familie", "spalte", "kategorie", "code"])
    t = t[t.familie == fam]
    return {s: dict(zip(g.kategorie, g.code)) for s, g in t.groupby("spalte")}


# ---------------------------------------------------------------------------------------------- SimKredit
def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def simkredit_merkmale(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Merkmale wie im Konzept (Anhang B); liefert X, Risikoterm r(x) und die gemeinsame Zufallszahl u."""
    rng = np.random.default_rng(seed)

    def ziehe(logits, labels):
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        u = rng.random((len(p), 1))
        return np.array(labels)[(u > p.cumsum(1)).sum(1)]

    age = np.clip(np.round(rng.normal(44, 13, n)), 21, 75)
    emp_logits = np.log([0.60, 0.12, 0.20, 0.08]) + np.zeros((n, 1))
    emp_logits[:, 2] += 0.8 * (age < 30)
    emp_logits[:, 0] -= 0.2 * (age < 30)
    emp_logits[:, 3] += 0.6 * (age > 60)
    emp = ziehe(emp_logits, ["permanent", "self_employed", "temporary", "unemployed"])
    log_inc = (7.55 + 0.25 * (emp == "permanent") + 0.35 * (emp == "self_employed")
               - 0.9 * (emp == "unemployed") + 0.008 * (age - 21) + rng.normal(0, 0.35, n))
    z_inc = (log_inc - log_inc.mean()) / log_inc.std()
    income = np.round(np.exp(log_inc) / 10) * 10
    h_logits = np.stack([-1 + 0.05 * (age - 44) + 0.5 * z_inc, 0.6 * z_inc - 0.02 * (age - 44),
                         np.full(n, 0.5), -3 - 0.8 * z_inc], axis=1)
    housing = ziehe(h_logits, ["owner", "mortgage", "rent", "no_fixed_address"])
    debt = np.clip(np.round(60 * rng.beta(2, 5, n) + 8 * (housing == "mortgage")
                            - 4 * (housing == "owner") + rng.normal(0, 3, n)), 0, 60)
    savings = np.clip(np.round(60 * rng.beta(2, 5, n) + 5 * z_inc - 0.15 * (debt - 17)
                               + rng.normal(0, 3, n)), 0, 60)
    missed = np.minimum(rng.poisson(np.exp(-1.0 + 0.03 * (debt - 17) + 0.8 * (emp == "unemployed")
                                           + 0.4 * (emp == "temporary"))), 8)
    on_time = np.minimum(rng.poisson(np.exp(0.3 + 0.025 * (age - 21))), 8)
    r = (0.045 * (debt - 17) - 0.04 * (savings - 17) + 0.55 * missed - 0.25 * on_time
         + 1.0 * (emp == "unemployed") + 0.5 * (emp == "temporary") - 0.4 * (housing == "owner")
         + 0.9 * (housing == "no_fixed_address") - 0.25 * z_inc + 0.6 * ((missed >= 2) & (debt > 30)))
    u = rng.random(n)
    X = pd.DataFrame({
        "age": age.astype(int), "employment_status": emp, "monthly_income_eur": income.astype(int),
        "housing": housing, "debt_to_income_pct": debt.astype(int), "savings_rate_pct": savings.astype(int),
        "missed_payments_24m": missed.astype(int), "loans_repaid_on_time": on_time.astype(int)})
    return X, r, u


def simkredit(n: int, seed: int, a_k: float, c_k: float) -> dict[str, pd.DataFrame]:
    """Welt P (plausibel) und Welt K (konträr) mit identischen Merkmalen und derselben Zufallszahl je Zeile."""
    X, r, u = simkredit_merkmale(n, seed)
    out = {}
    for welt, p in (("P", _sig(-2.0 + r)), ("K", _sig(c_k - a_k * r))):
        df = X.copy()
        df[ZIEL] = (u < p).astype(int)
        df.index.name = "row_id"
        out[welt] = df
    return out


def oracle_auroc(p: np.ndarray) -> float:
    """Erwartete AUROC der wahren Wahrscheinlichkeiten (ohne Ziehungsrauschen)."""
    p = np.sort(np.asarray(p, float))
    w0 = 1 - p
    return float((p * (np.cumsum(w0) - w0)).sum() / (p.sum() * w0.sum()))


# ---------------------------------------------------------------------------------------------- Rohdaten
def _hole(url: str) -> bytes:
    try:
        import certifi  # kommt mit mlx-lm; behebt fehlende Zertifikate der python.org-Installation
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Hauptprojekt)"})
    with urllib.request.urlopen(req, context=ctx, timeout=120) as r:
        return r.read()


def _aus_zip(daten: bytes, name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(daten)) as z:
        for n in z.namelist():
            if n.endswith(name):
                return z.read(n)
        for n in z.namelist():  # verschachtelte Archive
            if n.endswith(".zip"):
                try:
                    return _aus_zip(z.read(n), name)
                except FileNotFoundError:
                    continue
    raise FileNotFoundError(name)


def lade_herunter(cfg: dict, ausgabe=print) -> None:
    roh = pfad(cfg, "daten", "roh")
    roh.mkdir(parents=True, exist_ok=True)
    familien = {familie(w) for w in cfg["studie"]["welten"]} - {"simkredit"}
    for fam in sorted(familien):
        url, dateien = UCI[fam]
        if all((roh / d).exists() for d in dateien):
            continue
        ausgabe(f"Lade {fam} aus dem UCI-Archiv …")
        try:
            archiv = _hole(url)
        except Exception as e:
            raise RuntimeError(f"Download von {url} fehlgeschlagen ({e}). Datei(en) {dateien} von "
                               f"https://archive.ics.uci.edu manuell laden und in {roh} ablegen.") from e
        for d in dateien:
            (roh / d).write_bytes(_aus_zip(archiv, d))


def _kanonisch(cfg: dict, fam: str, roh: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Merkmale auswählen, Zeilen mit fehlenden Werten entfernen, Typen und Rundung festlegen."""
    sp = merkmale(cfg, fam)
    df = pd.DataFrame({n: roh[n].astype(str).str.strip() for n, _, _ in sp})
    df[ZIEL] = y.astype(int).to_numpy()
    df = df[~df[[n for n, _, _ in sp]].isin(["?", "", "nan", "NaN"]).any(axis=1)].reset_index(drop=True)
    for n, typ, st in sp:
        if typ == "int":
            df[n] = runde(pd.to_numeric(df[n])).astype(int)
        elif typ == "float":
            df[n] = runde(pd.to_numeric(df[n]), st)
    df.index.name = "row_id"
    return df


def tabelle(cfg: dict, fam: str) -> pd.DataFrame:
    roh = pfad(cfg, "daten", "roh")
    if fam == "adult":
        teile = [pd.read_csv(roh / d, header=None, names=ADULT_SPALTEN, skipinitialspace=True, comment="|",
                             dtype=str, keep_default_na=False) for d in UCI["adult"][1]]
        r = pd.concat(teile, ignore_index=True)
        return _kanonisch(cfg, fam, r, r["income"].str.strip().str.rstrip(".").eq(">50K"))
    if fam == "osi":
        r = pd.read_csv(roh / UCI["osi"][1][0], dtype=str, keep_default_na=False)
        r["Month"] = r["Month"].replace({"June": "Jun"})  # wie die anderen Monate; Qwen schreibt sonst "Jun" (Pilot)
        return _kanonisch(cfg, fam, r, r["Revenue"].str.strip().str.upper().isin(["TRUE", "1"]))
    raise ValueError(fam)


# ---------------------------------------------------------------------------------------------- Aufteilung
def _holdout(cfg: dict, welt: str, df: pd.DataFrame) -> np.ndarray:
    if familie(welt) == "simkredit":
        return df.index[:cfg["simkredit"]["n_test"]].to_numpy()
    n_hold = int(runde(cfg["studie"]["holdout_anteil"] * len(df)))
    n_pos = int(runde(n_hold * df[ZIEL].mean()))
    rng = np.random.default_rng(stable_seed(cfg["seeds"]["holdout"], welt))
    pos = rng.choice(df.index[df[ZIEL] == 1].to_numpy(), n_pos, replace=False)
    neg = rng.choice(df.index[df[ZIEL] == 0].to_numpy(), n_hold - n_pos, replace=False)
    return np.sort(np.concatenate([pos, neg]))


def _geschichtet(pool: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    n_pos = int(min(max(runde(n * pool[ZIEL].mean()), 1), n - 1))
    rng = np.random.default_rng(seed)
    pos = rng.choice(pool.index[pool[ZIEL] == 1].to_numpy(), n_pos, replace=False)
    neg = rng.choice(pool.index[pool[ZIEL] == 0].to_numpy(), n - n_pos, replace=False)
    return np.concatenate([pos, neg])


def _reihenfolge(ids, fam: str, seed: int) -> list[int]:
    rng = np.random.default_rng(stable_seed("order", fam, seed))
    return [int(ids[i]) for i in rng.permutation(len(ids))]


def _kontexte(cfg: dict, pools: dict[str, pd.DataFrame], phase: str, start: int, anzahl: int) -> pd.DataFrame:
    """Adult und Online Shoppers: geschichtet. SimKredit: dieselben Zeilen für P und K, mit mindestens
    min_positive Positiven in beiden Welten (sonst nächster Seed)."""
    n, zeilen = cfg["studie"]["n_train"], []
    sk = [w for w in pools if familie(w) == "simkredit"]
    for welt in [w for w in pools if familie(w) != "simkredit"]:
        for i in range(anzahl):
            ids = _reihenfolge(_geschichtet(pools[welt], n, start + i), welt, start + i)
            zeilen += [(phase, welt, i, start + i, pos, rid) for pos, rid in enumerate(ids)]
    seed, i = start, 0
    while sk and i < anzahl:
        ids = np.random.default_rng(seed).choice(pools[sk[0]].index.to_numpy(), n, replace=False)
        if all(pools[w].loc[ids, ZIEL].sum() >= cfg["simkredit"]["min_positive"] for w in sk):
            ids = _reihenfolge(ids, "simkredit", seed)
            for w in sk:
                zeilen += [(phase, w, i, seed, pos, rid) for pos, rid in enumerate(ids)]
            i += 1
        seed += 1
    return pd.DataFrame(zeilen, columns=["phase", "welt", "kontext", "seed", "position", "row_id"])


def _s0_codes(cfg: dict, tabellen: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Zufällige, feste Codes je Kategorie; kein Code verrät die alphabetische Position."""
    zeilen = []
    for welt, df in tabellen.items():
        fam = familie(welt)
        if any(z[0] == fam for z in zeilen):
            continue
        for name, typ, _ in merkmale(cfg, fam):
            if typ != "cat":
                continue
            kat = sorted(df[name].astype(str).unique())
            rng = np.random.default_rng(stable_seed(cfg["seeds"]["s0_codes"], fam, name))
            perm = rng.permutation(len(kat))
            while len(kat) > 1 and (perm == np.arange(len(kat))).any():
                perm = rng.permutation(len(kat))
            zeilen += [(fam, name, k, f"c{p + 1}") for k, p in zip(kat, perm)]
    return pd.DataFrame(zeilen, columns=["familie", "spalte", "kategorie", "code"])


def bereite_vor(cfg: dict, ausgabe=print) -> None:
    """Rohdaten holen und daten/ vollständig schreiben."""
    # daten/ ist auch im Probelauf das echte: Der echte Hauptlauf sperrt immer, ein Probelauf nur sich selbst
    if any(pfad(c, "laeufe", "haupt", "status.csv").exists() for c in (cfg, {**cfg, "_probelauf": False})):
        raise RuntimeError("Der Hauptlauf hat begonnen – Daten und Kontexte bleiben unverändert.")
    lade_herunter(cfg, ausgabe)
    ziel = pfad(cfg, "daten")
    welten = cfg["studie"]["welten"]
    tabellen = {}
    for welt in welten:
        if familie(welt) == "simkredit":
            if welt not in tabellen:
                s = cfg["simkredit"]
                sk = simkredit(s["n_test"] + s["n_pool"], s["seed"], s["a_k"], s["c_k"])
                tabellen.update({w: sk[w[-1].upper()] for w in welten if familie(w) == "simkredit"})
        else:
            tabellen[welt] = tabelle(cfg, welt)
    pools = {}
    ausgabe(f"{'Welt':12s} {'Zeilen':>7s} {'Pool':>7s} {'Holdout':>8s} {'positiv':>8s}")
    for welt in welten:
        df = tabellen[welt]
        hold = _holdout(cfg, welt, df)
        pools[welt] = df.drop(index=hold)
        pools[welt].to_csv(ziel / f"{welt}_pool.csv")
        df.loc[hold].to_csv(ziel / f"{welt}_holdout.csv")
        ausgabe(f"{welt:12s} {len(df):7d} {len(pools[welt]):7d} {len(hold):8d} {df[ZIEL].mean():8.3f}")
    _s0_codes(cfg, tabellen).to_csv(ziel / "s0_codes.csv", index=False)
    k = pd.concat([_kontexte(cfg, pools, "haupt", cfg["seeds"]["kontexte"], cfg["studie"]["kontexte_je_welt"]),
                   _kontexte(cfg, pools, "pilot", cfg["seeds"]["pilot"], 2)])
    k.to_csv(ziel / "kontexte.csv", index=False)
    h = k[k.phase == "haupt"]
    sk = set(h[h.welt.map(familie) == "simkredit"].seed.astype(int))
    ersetzt = sorted(set(range(cfg["seeds"]["kontexte"], max(sk, default=0) + 1)) - sk)
    ausgabe(f"Kontexte: {h.groupby('welt').kontext.nunique().sum()} im Hauptlauf, "
            f"{k[k.phase == 'pilot'].groupby('welt').kontext.nunique().sum()} im Pilot; übersprungene "
            f"SimKredit-Seeds (weniger als {cfg['simkredit']['min_positive']} Positive): {ersetzt or 'keine'}")
