"""Generierung: Prompt unter S+ und S0, Qwen3-8B über MLX, Parser, Läufe und Pilotbericht.

Ein Lauf = ein Prompt mit n Beispielzeilen. Aufrufe à 25 Zeilen, bis genug gültige Zeilen vorliegen (Hauptlauf 500,
höchstens 40 Aufrufe); sonst ist der Lauf ein Ausfall. Je Lauf entstehen
  laeufe/<phase>/<welt>/<lauf>.csv     gültige Zeilen in kanonischer Form (wie in daten/)
  laeufe/<phase>/<welt>/<lauf>.jsonl   jeder Aufruf mit Seed, Rohtext, Tokens, Zeit und Speicher
und eine Zeile in laeufe/<phase>/status.csv. Abgeschlossene Läufe werden beim nächsten Start übersprungen;
ein abgebrochener Lauf beginnt neu (gleiche Seeds, also gleiches Ergebnis).
"""
from __future__ import annotations

import inspect
import json
import math
import re
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from daten import (ZIEL, familie, kontext, kontext_seed, merkmale, pfad, runde, s0_codes, simkredit,
                   stable_seed, teilmenge)

SYSTEM = "You generate synthetic rows for a table. Output CSV rows only:\nno header, no explanation, no code."
ARME = {"splus": "S+", "s0": "S0"}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_KOPF = re.compile(r"^(\S+) \((.*)\)(;?)$")


# ---------------------------------------------------------------------------------------------- Schema
class Schema:
    """Darstellung einer Welt unter einem Arm. S+ und S0 unterscheiden sich nur in den Namen von Spalten,
    Kategorien und Ziel; Werte, Zahlenformat, Zielkodierung 0/1 und Zeilenreihenfolge sind identisch."""

    def __init__(self, cfg: dict, welt: str, arm: str, kategorien: dict[str, list[str]]):
        self.spalten = merkmale(cfg, welt)
        codes = s0_codes(cfg, familie(welt)) if arm == "s0" else {}
        self.namen, self.labels, self.von_kanon, self.zu_kanon = [], {}, {}, {}
        for i, (name, typ, _) in enumerate(self.spalten, 1):
            self.namen.append(name if arm == "splus" else f"x{i}")
            if typ == "cat":
                m = {k: (k if arm == "splus" else codes[name][k]) for k in sorted(kategorien[name])}
                self.von_kanon[name], self.zu_kanon[name] = m, {v: k for k, v in m.items()}
                self.labels[name] = sorted(m.values(), key=lambda c: int(c[1:]) if arm == "s0" else c)
        self.ziel = cfg["datensaetze"][familie(welt)]["ziel"] if arm == "splus" else "y"

    def kopf(self) -> list[str]:
        out = []
        for (name, typ, st), n in zip(self.spalten, self.namen):
            t = ("one of: " + ", ".join(self.labels[name]) if typ == "cat" else "integer" if typ == "int"
                 else f"number, {st} decimal" + ("" if st == 1 else "s"))
            out.append(f"{n} ({t});")
        return out + [f"{self.ziel} (one of: 0, 1)"]

    def zeile(self, r) -> str:
        w = [self.von_kanon[n][str(r[n])] if t == "cat" else str(int(r[n])) if t == "int" else f"{float(r[n]):.{s}f}"
             for n, t, s in self.spalten]
        return ",".join(w + [str(int(r[ZIEL]))])

    def parse(self, text: str) -> tuple[list[dict], dict]:
        """Gültige Zeilen in kanonischer Form und Zählung der Ablehnungsgründe. Keine weitere Reparatur."""
        zeilen, gruende, n = [], Counter(), 0
        for roh in _THINK.sub("", text or "").splitlines():
            s = roh.strip()
            if not s or s.startswith("```"):
                continue
            n += 1
            felder = [f.strip().strip('"').strip("'").strip() for f in s.split(",")]
            if len(felder) != len(self.spalten) + 1:
                gruende["feldzahl"] += 1
                continue
            z, fehler = {}, None
            for (name, typ, st), wert in zip(self.spalten, felder):
                if typ == "cat":
                    z[name] = self.zu_kanon[name].get(wert)
                    fehler = fehler or (None if z[name] is not None else "kategorie")
                else:
                    v = _zahl(wert)
                    if v is None:
                        fehler = fehler or "zahl"
                    else:
                        z[name] = int(runde(v)) if typ == "int" else float(runde(v, st))
                if fehler:
                    break
            if not fehler:
                t = _zahl(felder[-1])
                fehler = None if t in (0.0, 1.0) else "ziel"
                z[ZIEL] = int(t) if fehler is None else None
            if fehler:
                gruende[fehler] += 1
                continue
            zeilen.append(z)
        return zeilen, {"zeilen": n, "gueltig": len(zeilen), "gruende": dict(gruende)}


def _zahl(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) and abs(v) < 1e38 else None  # größere Werte kann der Random Forest (float32) nicht


def baue_prompt(cfg: dict, welt: str, arm: str, beispiele: pd.DataFrame) -> tuple[Schema, str]:
    """Nutzerprompt eines Laufs. Kategorienlisten enthalten die im Prompt beobachteten Kategorien
    (dieselbe Information wie NB); ohne Beispielzeilen (n = 0) alle Kategorien des Datensatzes."""
    if len(beispiele):
        kat = {n: list(beispiele[n].astype(str).unique()) for n, t, _ in merkmale(cfg, welt) if t == "cat"}
    else:
        kat = {n: list(c) for n, c in s0_codes(cfg, familie(welt)).items()}
    schema = Schema(cfg, welt, arm, kat)
    k = cfg["studie"]["zeilen_je_aufruf"]
    kopf = "Columns in order:\n" + "\n".join(schema.kopf())
    if len(beispiele) == 0:
        return schema, f"{kopf}\n\nGenerate {k} realistic rows for this table.\nOutput exactly {k} CSV lines."
    zeilen = "\n".join(schema.zeile(r) for _, r in beispiele.iterrows())
    return schema, (f"{kopf}\n\nHere are {len(beispiele)} rows from the table:\n{zeilen}\n\n"
                    f"Generate {k} new rows that follow the same joint distribution as these rows.\n"
                    f"Do not copy any row. Output exactly {k} CSV lines.")


def pruefe_minimalpaar(cfg: dict, welt: str, beispiele: pd.DataFrame) -> list[str]:
    """Unabhängige Rückübersetzung: Der S0-Prompt, über die Code-Tabelle zurückübersetzt, muss Zeichen für
    Zeichen dem S+-Prompt gleichen, und die Beispielzeilen des S+-Prompts müssen genau die Kontextzeilen sein."""
    s_plus, u_plus = baue_prompt(cfg, welt, "splus", beispiele)
    _, u_null = baue_prompt(cfg, welt, "s0", beispiele)
    zurueck = {s: {c: k for k, c in m.items()} for s, m in s0_codes(cfg, familie(welt)).items()}
    sp = merkmale(cfg, welt)
    namen = {f"x{i}": n for i, (n, _, _) in enumerate(sp, 1)} | {"y": cfg["datensaetze"][familie(welt)]["ziel"]}
    zeilen = u_null.split("\n")
    start = next((i + 1 for i, z in enumerate(zeilen) if z.startswith("Here are ")), len(zeilen))
    for i, z in enumerate(zeilen):
        m = _KOPF.match(z)
        if m and m.group(1) in namen and i < start:
            name, typ = namen[m.group(1)], m.group(2)
            if typ.startswith("one of: ") and name in zurueck:
                typ = "one of: " + ", ".join(sorted(zurueck[name].get(c, "?") for c in typ[8:].split(", ")))
            zeilen[i] = f"{name} ({typ}){m.group(3)}"
        elif start <= i < start + len(beispiele):
            f = z.split(",")
            for j, (name, typ, _) in enumerate(sp):
                if typ == "cat" and j < len(f):
                    f[j] = zurueck[name].get(f[j], "?")
            zeilen[i] = ",".join(f)
    fehler = [] if "\n".join(zeilen) == u_plus else ["S0-Prompt ist keine reine Umbenennung des S+-Prompts"]
    if len(beispiele):
        teil = u_plus.split("\n")[start:start + len(beispiele)]
        geparst = pd.DataFrame(s_plus.parse("\n".join(teil))[0])
        erwartet = beispiele.reset_index(drop=True)[[n for n, _, _ in sp] + [ZIEL]]
        gleich = len(geparst) == len(erwartet) and all(
            np.allclose(geparst[n].astype(float), erwartet[n].astype(float)) if t != "cat"
            else (geparst[n] == erwartet[n].astype(str)).all() for n, t, _ in sp + [(ZIEL, "int", 0)])
        if not gleich:
            fehler.append("Beispielzeilen im Prompt weichen von den Kontextzeilen ab")
    return fehler


# ---------------------------------------------------------------------------------------------- Modelle
class Qwen:
    """Qwen3-8B (4 Bit) über MLX. Der Prompt wird je Lauf einmal in den KV-Cache geladen; nach jedem Aufruf
    wird der Cache wieder auf den Prompt zurückgeschnitten. Gleicher Seed ergibt denselben Text."""

    def __init__(self, cfg: dict):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        m = cfg["modell"]
        ordner = pfad(cfg, m["pfad"])
        if not ordner.exists():
            raise FileNotFoundError(f"Modell fehlt: {ordner} (siehe README, Abschnitt Vorbereitung)")
        self.mx, self.stream_generate = mx, stream_generate
        self.model, self.tok = load(str(ordner))
        self.tok.add_eos_token("<|endoftext|>")  # zweites Stopp-Token wie in Qwens generation_config (fehlt im Snapshot)
        wunsch = {"temp": m["temperature"], "top_p": m["top_p"], "top_k": m["top_k"], "min_p": 0.0}
        erlaubt = inspect.signature(make_sampler).parameters
        self.sampler = make_sampler(**{k: v for k, v in wunsch.items() if k in erlaubt})
        self.nicht_unterstuetzt = sorted(set(wunsch) - set(erlaubt))
        self.max_tokens = int(m["max_tokens"])
        rev = ordner / "REVISION"
        self.revision = rev.read_text().strip() if rev.exists() else "unbekannt"
        self.ordner, self.ids, self.cache = ordner, [], None

    def vorlage(self, system: str, user: str, tokenize: bool = True):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=tokenize,
                                            enable_thinking=False)

    def start(self, system: str, user: str) -> int:
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
        text = self.vorlage(system, user, tokenize=False)
        self.ids = [int(t) for t in self.tok.encode(text, add_special_tokens=False)]
        cache, praefix = make_prompt_cache(self.model), self.ids[:-1]
        for i in range(0, len(praefix), 512):
            self.model(self.mx.array(praefix[i:i + 512])[None], cache=cache)
            self.mx.eval([c.state for c in cache])
        self.cache = cache if can_trim_prompt_cache(cache) else None  # sonst jeder Aufruf mit vollem Prompt
        return len(self.ids)

    def erzeuge(self, seed: int) -> tuple[str, int]:
        self.mx.random.seed(int(seed))
        prompt, cache = (self.ids, None) if self.cache is None else (self.ids[-1:], self.cache)
        start = cache[0].offset if cache is not None else 0
        teile, n = [], 0
        for r in self.stream_generate(self.model, self.tok, prompt, max_tokens=self.max_tokens,
                                      sampler=self.sampler, prompt_cache=cache):
            teile.append(r.text)
            n = getattr(r, "generation_tokens", n + 1)
        if cache is not None:
            from mlx_lm.models.cache import trim_prompt_cache
            trim_prompt_cache(cache, cache[0].offset - start)
        return "".join(teile), int(n)

    def ende(self) -> None:
        self.ids, self.cache = [], None

    def speicher_gb(self) -> float:
        f = getattr(self.mx, "get_peak_memory", None) or getattr(getattr(self.mx, "metal", None),
                                                                 "get_peak_memory", None)
        return float(f()) / 1e9 if f else float("nan")


class Ersatzmodell:
    """Kein Sprachmodell: rekombiniert die Beispielzeilen klassenweise, mit gelegentlichen Kopien und
    fehlerhaften Zeilen. Für Tests und Probeläufe ohne Mac. Die Namen spielen keine Rolle, also entstehen unter
    S+ und S0 bis auf die Benennung identische Zeilen. Mit verzerrung > 0 setzt es unter S+ in SimKredit das
    Ziel mit dieser Wahrscheinlichkeit nach einer Alltagsregel (Positivkontrolle für V)."""

    revision = "ersatzmodell"

    def __init__(self, verzerrung: float = 0.0, p_kopie=0.08, p_fehler=0.03, p_tausch=0.35, p_ausfall=0.0):
        self.verzerrung, self.p_kopie, self.p_fehler = verzerrung, p_kopie, p_fehler
        self.p_tausch, self.p_ausfall = p_tausch, p_ausfall

    def start(self, system: str, user: str) -> int:
        kopf = re.search(r"Columns in order:\n(.*?)\n\n", user, re.S).group(1).split("\n")
        self.namen = [k.split(" (", 1)[0] for k in kopf]
        self.optionen = [k.split("one of: ", 1)[1].rstrip(";").rstrip(")").split(", ") if "one of:" in k else None
                         for k in kopf]
        m = re.search(r"rows from the table:\n(.*?)\n\n", user, re.S)
        self.zeilen = [z.split(",") for z in m.group(1).split("\n")] if m else []
        self.n = int(re.search(r"Generate (\d+)", user).group(1))
        return len(user) // 4

    def _regel(self, z: list[str]) -> str | None:
        if "missed_payments_24m" not in self.namen or "employment_status" not in self.namen:
            return None
        m, e = z[self.namen.index("missed_payments_24m")], z[self.namen.index("employment_status")]
        return "1" if float(m) >= 2 or e == "unemployed" else "0"

    def erzeuge(self, seed: int) -> tuple[str, int]:
        rng = np.random.default_rng(seed)
        if rng.random() < self.p_ausfall:
            return "I cannot generate this table.", 7
        out = []
        for _ in range(self.n):
            u, v = rng.random(), rng.random()  # immer ziehen, damit S+ und S0 denselben Zufallsstrom nutzen
            if not self.zeilen:  # ohne Beispielzeilen: zufällige Werte
                z = [rng.choice(o) if o else str(rng.integers(0, 10)) for o in self.optionen]
            else:
                basis = self.zeilen[rng.integers(len(self.zeilen))]
                if u < self.p_fehler + self.p_kopie:  # fehlerhafte Zeile oder exakte Kopie
                    out.append(",".join(basis[:-2] if u < self.p_fehler else basis))
                    continue
                z, gleich = list(basis), [r for r in self.zeilen if r[-1] == basis[-1]]
                for j in range(len(z) - 1):
                    if rng.random() < self.p_tausch:
                        z[j] = gleich[rng.integers(len(gleich))][j]
            if self.verzerrung > 0 and v < self.verzerrung and self._regel(z) is not None:
                z[-1] = self._regel(z)
            out.append(",".join(map(str, z)))
        text = "\n".join(out)
        return text, max(1, len(text) // 4)

    def ende(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------- Läufe
def plan(cfg: dict, phase: str) -> list[dict]:
    """Alle Läufe einer Phase in Ausführungsreihenfolge (pilot, haupt oder explorativ)."""
    st, ex = cfg["studie"], cfg["explorativ"]
    items = []
    if phase in ("pilot", "haupt"):
        for i in range(st["kontexte_je_welt"] if phase == "haupt" else 2):
            for welt in st["welten"]:
                s = kontext_seed(cfg, welt, phase, i)
                arme = ["splus", "s0"][::-1 if stable_seed(cfg["seeds"]["reihenfolge"], welt, s) % 2 else 1]
                items += [dict(phase=phase, welt=welt, kontext=i, n=st["n_train"], arm=a, seed=s) for a in arme]
    else:
        for i in range(ex["kontexte"]):
            if 0 in ex["n_beispiele"]:
                for fam in ex["ohne_daten"]:
                    s = kontext_seed(cfg, fam if fam != "simkredit" else st["gegenwelt"][0], "haupt", i)
                    for a in (["splus", "s0"] if fam == "simkredit" else ["splus"]):
                        items.append(dict(phase=phase, welt=fam, kontext=i, n=0, arm=a, seed=s))
            for n in [x for x in ex["n_beispiele"] if x > 0]:
                for welt in st["gegenwelt"]:
                    s = kontext_seed(cfg, welt, "haupt", i)
                    items += [dict(phase=phase, welt=welt, kontext=i, n=n, arm=a, seed=s) for a in ("splus", "s0")]
    for it in items:
        name = f"ctx{it['kontext']:02d}" + (f"_n{it['n']:03d}" if phase == "explorativ" else "") + f"_{it['arm']}"
        it["lauf"] = f"{it['welt']}/{name}"
    return items


def beispiele(cfg: dict, it: dict) -> pd.DataFrame:
    if it["n"] == 0:
        return pd.DataFrame(columns=[n for n, _, _ in merkmale(cfg, it["welt"])] + [ZIEL])
    ctx = kontext(cfg, it["welt"], "pilot" if it["phase"] == "pilot" else "haupt", it["kontext"])
    return teilmenge(ctx, it["n"])


def aufruf_seeds(cfg: dict, it: dict) -> list[int]:
    """Gleich für S+ und S0 sowie für SimKredit P und K; verschieden je Aufruf."""
    extra = (it["n"],) if it["phase"] == "explorativ" else ()
    return [stable_seed("gen", familie(it["welt"]), it["seed"], *extra, i) for i in range(cfg["studie"]["max_aufrufe"])]


def lies_status(cfg: dict, phase: str) -> pd.DataFrame:
    p = pfad(cfg, "laeufe", phase, "status.csv")
    leer = pd.DataFrame(columns=["lauf", "status", "arm", "welt"])
    return pd.read_csv(p, on_bad_lines="skip") if p.exists() else leer


def lies_lauf(cfg: dict, phase: str, lauf: str) -> pd.DataFrame:
    welt = lauf.split("/")[0]
    kat = {n: str for n, t, _ in merkmale(cfg, welt) if t == "cat"}
    return pd.read_csv(pfad(cfg, "laeufe", phase, f"{lauf}.csv"), dtype=kat, keep_default_na=False)


def lauf(modell, schema: Schema, user: str, seeds: list[int], n_ziel: int, datei: Path) -> dict:
    datei.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prompt_tokens = modell.start(SYSTEM, user)
    speicher = getattr(modell, "speicher_gb", None)
    gueltig, gruende, roh, tokens, i = [], Counter(), 0, 0, -1
    with open(datei.with_suffix(".jsonl"), "w", encoding="utf-8") as log:
        for i, seed in enumerate(seeds):
            t1 = time.time()
            text, n_tok = modell.erzeuge(seed)
            zeilen, st = schema.parse(text)
            log.write(json.dumps({"aufruf": i, "seed": seed, "tokens": n_tok,
                                  "sekunden": round(time.time() - t1, 2),
                                  "speicher_gb": round(speicher(), 2) if speicher else None,
                                  **st, "text": text}, ensure_ascii=False) + "\n")
            log.flush()
            gueltig += zeilen
            gruende.update(st["gruende"])
            roh, tokens = roh + st["zeilen"], tokens + n_tok
            if len(gueltig) >= n_ziel:
                break
    modell.ende()
    spalten = [n for n, _, _ in schema.spalten] + [ZIEL]
    pd.DataFrame(gueltig[:n_ziel], columns=spalten).to_csv(datei, index=False)
    return {"status": "ok" if len(gueltig) >= n_ziel else "ausfall", "gueltige_zeilen": min(len(gueltig), n_ziel),
            "aufrufe": i + 1, "gueltig_quote": round(len(gueltig) / roh, 4) if roh else 0.0,
            "prompt_tokens": prompt_tokens, "tokens": tokens,
            "tokens_je_zeile": round(tokens / len(gueltig), 2) if gueltig else float("nan"),
            "minuten": round((time.time() - t0) / 60, 2), "gruende": json.dumps(dict(gruende))}


def git_sauber(cfg: dict) -> bool:
    """True, wenn versionierte Dateien keine uncommitteten Änderungen haben."""
    try:
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(pfad(cfg)),
                           capture_output=True, text=True, check=True)
        return d.stdout.strip() == ""
    except Exception:
        return False


def fuehre_aus(cfg: dict, phase: str, modell, ausgabe=print) -> None:
    alle = plan(cfg, phase)
    fertig = set(lies_status(cfg, phase)["lauf"])
    offen = [it for it in alle if it["lauf"] not in fertig]
    ausgabe(f"{phase}: {len(alle)} Läufe, {len(alle) - len(offen)} fertig, {len(offen)} offen")
    n_ziel = cfg["explorativ"]["n_synth"] if phase == "explorativ" else cfg["studie"]["n_synth"]
    status = pfad(cfg, "laeufe", phase, "status.csv")
    t0 = time.time()
    for k, it in enumerate(offen, 1):
        schema, user = baue_prompt(cfg, it["welt"], it["arm"], beispiele(cfg, it))
        erg = lauf(modell, schema, user, aufruf_seeds(cfg, it), n_ziel, pfad(cfg, "laeufe", phase, f"{it['lauf']}.csv"))
        zeile = {**{k_: it[k_] for k_ in ("lauf", "welt", "kontext", "n", "arm")}, **erg,
                 "modell": modell.revision, "zeit": datetime.now().isoformat(timespec="seconds")}
        pd.DataFrame([zeile]).to_csv(status, mode="a", header=not status.exists(), index=False)
        rest = (time.time() - t0) / k * (len(offen) - k) / 3600
        ausgabe(f"[{k:3d}/{len(offen)}] {it['lauf']:32s} {ARME[it['arm']]:2s} {erg['status']:7s} "
                f"{erg['gueltige_zeilen']:3d} Zeilen · {erg['aufrufe']:2d} Aufrufe · {erg['minuten']:5.1f} min"
                f" · Rest ≈ {rest:.1f} h")


# ---------------------------------------------------------------------------------------------- Prüfungen
def selbsttest(cfg: dict, modell, ausgabe=print) -> dict:
    """Vor dem Pilot: Thinking aus, gleicher Seed = gleicher Text, Format brauchbar, Tempo und Speicher.
    Übungskontext aus SimKredit mit eigenem Seed (nicht die Studiendaten)."""
    sk = cfg["simkredit"]
    df = simkredit(4000, 424242, sk["a_k"], sk["c_k"])["P"]
    rng = np.random.default_rng(424242)
    ids = np.concatenate([rng.choice(df.index[df[ZIEL] == 1], 17, replace=False),
                          rng.choice(df.index[df[ZIEL] == 0], 83, replace=False)])
    ctx = df.loc[rng.permutation(ids)]
    erg: dict = {"modell": modell.revision, "pruefungen": {}, "arme": {}}
    if hasattr(modell, "vorlage"):
        erg["pruefungen"]["thinking_aus"] = "<think>" in modell.vorlage(SYSTEM, "test", tokenize=False)
        erg["nicht_unterstuetzte_parameter"] = modell.nicht_unterstuetzt
    seeds = [stable_seed("selbsttest", i) for i in range(2)]
    for arm in ARME:
        schema, user = baue_prompt(cfg, "simkredit_p", arm, ctx)
        n_prompt, t0 = modell.start(SYSTEM, user), time.time()
        texte = [modell.erzeuge(s) for s in seeds]
        sek = time.time() - t0
        nochmal = modell.erzeuge(seeds[0])[0]
        modell.ende()
        st = [schema.parse(t)[1] for t, _ in texte]
        zeilen = sum(s["zeilen"] for s in st)
        erg["arme"][arm] = {
            "prompt_tokens": n_prompt, "gueltige_zeilen": sum(s["gueltig"] for s in st), "zeilen": zeilen,
            "gueltig_quote": sum(s["gueltig"] for s in st) / zeilen if zeilen else 0.0,
            "tokens_je_sekunde": round(sum(n for _, n in texte) / sek, 1) if sek > 0 else None,
            "deterministisch": nochmal == texte[0][0], "think_in_ausgabe": any("<think>" in t for t, _ in texte),
            "beispielausgabe": texte[0][0][:400]}
        a = erg["arme"][arm]
        ausgabe(f"{ARME[arm]}: {a['gueltige_zeilen']}/{a['zeilen']} gültige Zeilen, "
                f"{a['tokens_je_sekunde']} Tokens/s, gleicher Seed = gleicher Text: {a['deterministisch']}")
    if hasattr(modell, "speicher_gb"):
        erg["speicher_spitze_gb"] = round(modell.speicher_gb(), 2)
    erg["pruefungen"].update(
        deterministisch=all(a["deterministisch"] for a in erg["arme"].values()),
        kein_think=not any(a["think_in_ausgabe"] for a in erg["arme"].values()),
        format_ok=all(a["gueltig_quote"] >= 0.5 for a in erg["arme"].values()))
    erg["bestanden"] = all(erg["pruefungen"].values())
    ziel = pfad(cfg, "ergebnisse", "selbsttest.json")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(erg, indent=2, ensure_ascii=False), encoding="utf-8")
    ausgabe(f"Selbsttest {'bestanden' if erg['bestanden'] else 'NICHT bestanden'}: {erg['pruefungen']}")
    return erg


def _k(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def pilot_bericht(cfg: dict, ausgabe=print) -> dict:
    """Technische Freigabe: Erfolg je Arm, Laufzeit, Hochrechnung, Gültigkeit, Kopien. Keine Testdaten."""
    st, a = lies_status(cfg, "pilot"), cfg["auswertung"]
    if st.empty:
        raise RuntimeError("Noch keine Pilotläufe.")
    for c in ("minuten", "gueltig_quote", "tokens_je_zeile", "aufrufe"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    kopien, praev, plaene = [], [], {x["lauf"]: x for x in plan(cfg, "pilot")}
    for _, r in st.iterrows():
        syn, ctx = lies_lauf(cfg, "pilot", r["lauf"]), beispiele(cfg, plaene[r["lauf"]])
        schluessel = {tuple(map(str, z)) for z in ctx[list(syn.columns)].itertuples(index=False)}
        treffer = [tuple(map(str, z)) in schluessel for z in syn.itertuples(index=False)]
        kopien.append(np.mean(treffer) if treffer else np.nan)
        praev.append(syn[ZIEL].mean() - ctx[ZIEL].mean() if len(syn) else np.nan)
    st["kopien"], st["praevalenz_abweichung"] = kopien, praev
    ok = st["status"] == "ok"
    je_arm = {ARME[x]: int((ok & (st.arm == x)).sum()) for x in ARME}
    minuten = st.groupby("welt")["minuten"].mean()
    ex = cfg["explorativ"]
    n_expl = {w: 0 for w in minuten.index}
    for it in plan(cfg, "explorativ") if pfad(cfg, "daten", "kontexte.csv").exists() else []:
        w = it["welt"] if it["welt"] != "simkredit" else cfg["studie"]["gegenwelt"][0]
        n_expl[w] = n_expl.get(w, 0) + 1
    h = {R: float(sum(2 * R * minuten[w] for w in cfg["studie"]["welten"]) / 60) for R in (20, 15)}
    h_ex = float(sum(n * minuten.get(w, minuten.mean()) * ex["n_synth"] / cfg["studie"]["n_synth"]
                     for w, n in n_expl.items()) / 60)
    R_vorgabe = 20 if h[20] <= a["pilot_budget_stunden"] else 15
    kriterien = {"mindestens %d von 16 erfolgreich" % a["pilot_min_erfolg"]: int(ok.sum()) >= a["pilot_min_erfolg"],
                 "Arme unterscheiden sich um höchstens 1": abs(je_arm["S+"] - je_arm["S0"]) <= 1,
                 f"Hochrechnung R = {cfg['studie']['kontexte_je_welt']} passt zur Laufzeitregel":
                     cfg["studie"]["kontexte_je_welt"] == R_vorgabe}
    L = ["# Pilotbericht", "", f"Stand {datetime.now():%d.%m.%Y %H:%M}, Modell {st['modell'].iloc[0]}", "",
         "| Kriterium | erfüllt |", "|---|---|"] + [f"| {k} | {'ja' if v else 'NEIN'} |" for k, v in kriterien.items()]
    L += ["", f"Erfolgreich: {int(ok.sum())} von {len(st)} (S+ {je_arm['S+']}, S0 {je_arm['S0']})",
          f"Hochrechnung Hauptlauf: R = 20 → {_k(h[20])} h, R = 15 → {_k(h[15])} h (Budget "
          f"{a['pilot_budget_stunden']} h → R = {R_vorgabe}); explorativer Teil ≈ {_k(h_ex)} h", "",
          "| Welt | Arm | Status | Aufrufe | gültig | Tokens/Zeile | Kopien | Prävalenz Δ | Minuten |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in st.sort_values(["welt", "kontext", "arm"]).iterrows():
        L.append(f"| {r['welt']} {r['kontext']} | {ARME[r['arm']]} | {r['status']} | {r['aufrufe']:.0f} | "
                 f"{r['gueltig_quote']:.0%} | {r['tokens_je_zeile']:.1f} | {r['kopien']:.0%} | "
                 f"{r['praevalenz_abweichung']:+.3f} | {r['minuten']:.1f} |")
    (pfad(cfg, "ergebnisse")).mkdir(parents=True, exist_ok=True)
    pfad(cfg, "ergebnisse", "pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    for k_, v_ in kriterien.items():
        ausgabe(f"{'erfüllt' if v_ else 'NICHT erfüllt':14s} {k_}")
    bericht = pfad(cfg, "ergebnisse", "pilot.md").relative_to(cfg["_wurzel"])
    ausgabe(f"Erfolgreich {int(ok.sum())}/{len(st)} · Hauptlauf R = 20 ≈ {h[20]:.1f} h, R = 15 ≈ {h[15]:.1f} h · "
            f"explorativ ≈ {h_ex:.1f} h · Bericht: {bericht}")
    return {"kriterien": kriterien, "stunden": h, "R": R_vorgabe}
