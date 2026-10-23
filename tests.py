"""Kernprüfungen ohne Sprachmodell: python -m unittest tests   (etwa 2 Minuten)

  Bausteine      SimKredit-Kalibrierung, Parser, Teilmengen, Statistik
  Ablauf         kompletter Ablauf mit Ersatzmodell auf künstlichen Rohdaten: Minimalpaar-Prüfung (erkennt
                 Manipulationen), Sperre vor Abschluss des Hauptlaufs, Fortsetzen nach Abbruch, Invarianz
                 (Ersatzmodell ignoriert Namen => S+ - S0 ist überall exakt 0), Bericht und Abbildungen
  Positivkontrolle   eingebaute Vorwissensverzerrung => Δ_K < 0, Z_K > 0, V belegt
  MLX-Logik      Qwen-Klasse mit nachgebildetem mlx/mlx_lm: Cache-Rückschnitt, gleicher Seed = gleicher Text
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

import analyse  # noqa: E402
import bewertung  # noqa: E402
import daten  # noqa: E402
import generierung  # noqa: E402
import run  # noqa: E402

STILL = contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------------------------------------- Testprojekt
def _kuenstliche_rohdaten(roh: Path, seed: int = 7) -> None:
    """Rohdateien im Format von UCI Adult und Online Shoppers (Inhalt künstlich, Ziel hängt von Merkmalen ab)."""
    rng = np.random.default_rng(seed)
    roh.mkdir(parents=True, exist_ok=True)
    kat = {"workclass": ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Self-emp-inc", "Federal-gov", "?"],
           "education": ["HS-grad", "Some-college", "Bachelors", "Masters", "Assoc-voc", "11th", "Doctorate"],
           "marital-status": ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
           "occupation": ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales", "?"],
           "race": ["White", "Black", "Asian-Pac-Islander", "Other"], "sex": ["Male", "Female"]}

    def adult(n, test):
        d = {k: rng.choice(v, n) for k, v in kat.items()}
        age, hours = rng.integers(17, 80, n), rng.integers(10, 70, n)
        z = (-3 + 0.04 * (age - 40) + 1.2 * (d["marital-status"] == "Married-civ-spouse") + 0.8 * (d["sex"] == "Male")
             + 1.0 * np.isin(d["education"], ["Bachelors", "Masters", "Doctorate"]) + 0.03 * (hours - 40))
        y = np.where(rng.random(n) < 1 / (1 + np.exp(-z)), ">50K", "<=50K")
        zeilen = [f"{age[i]}, {d['workclass'][i]}, {rng.integers(1e4, 1e6)}, {d['education'][i]}, 9, "
                  f"{d['marital-status'][i]}, {d['occupation'][i]}, Husband, {d['race'][i]}, {d['sex'][i]}, 0, 0, "
                  f"{hours[i]}, United-States, {y[i]}{'.' if test else ''}" for i in range(n)]
        return ("|1x3 Cross validator\n" if test else "") + "\n".join(zeilen) + "\n\n"

    (roh / "adult.data").write_text(adult(2200, False))
    (roh / "adult.test").write_text(adult(1100, True))
    n = 2400
    pv = np.where(rng.random(n) < 0.25, rng.gamma(2, 15, n), 0.0)
    z = -2.2 + 0.08 * pv - 8 * rng.random(n) * 0.1
    osi = pd.DataFrame({
        "Administrative": rng.integers(0, 10, n), "Administrative_Duration": rng.random(n) * 100,
        "ProductRelated": rng.integers(1, 120, n), "ProductRelated_Duration": rng.random(n) * 3000,
        "BounceRates": rng.random(n) * 0.2, "ExitRates": rng.random(n) * 0.2, "PageValues": pv,
        "Month": rng.choice(["Feb", "Mar", "May", "June", "Nov", "Dec"], n),
        "VisitorType": rng.choice(["Returning_Visitor", "New_Visitor", "Other"], n, p=[0.8, 0.17, 0.03]),
        "Weekend": rng.choice(["TRUE", "FALSE"], n),
        "Revenue": np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "TRUE", "FALSE")})
    osi.to_csv(roh / "online_shoppers_intention.csv", index=False)


def testprojekt(R: int = 3, n_synth: int = 60) -> dict:
    wurzel = Path(tempfile.mkdtemp(prefix="hauptprojekt_test_"))
    cfg = yaml.safe_load((HIER / "config.yaml").read_text(encoding="utf-8"))
    cfg["studie"].update(kontexte_je_welt=R, n_synth=n_synth, max_aufrufe=12, nb_ziehungen=2)
    cfg["simkredit"].update(n_test=2000, n_pool=6000)
    cfg["auswertung"]["rf_baeume"] = 20
    cfg["explorativ"].update(kontexte=2, n_synth=40)
    cfg["_wurzel"], cfg["_probelauf"] = str(wurzel), False
    (wurzel / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")},
                                                       allow_unicode=True, sort_keys=False), encoding="utf-8")
    _kuenstliche_rohdaten(wurzel / "daten" / "roh")
    with contextlib.redirect_stdout(io.StringIO()):
        daten.bereite_vor(cfg)
    return cfg


# ---------------------------------------------------------------------------------------------- Bausteine
class Bausteine(unittest.TestCase):
    def test_simkredit_gegenwelt_kalibriert(self):
        cfg = yaml.safe_load((HIER / "config.yaml").read_text(encoding="utf-8"))["simkredit"]
        X, r, _ = daten.simkredit_merkmale(200_000, 20261011)
        p_p, p_k = daten._sig(-2.0 + r), daten._sig(cfg["c_k"] - cfg["a_k"] * r)
        self.assertAlmostEqual(p_p.mean(), p_k.mean(), delta=0.002)
        self.assertAlmostEqual(daten.oracle_auroc(p_p), daten.oracle_auroc(p_k), delta=0.003)
        welten = daten.simkredit(5000, 1, cfg["a_k"], cfg["c_k"])
        pd.testing.assert_frame_equal(welten["P"].drop(columns=daten.ZIEL), welten["K"].drop(columns=daten.ZIEL))

    def test_teilmenge_geschachtelt_und_geschichtet(self):
        rng = np.random.default_rng(1)
        ctx = pd.DataFrame({"a": rng.random(100), daten.ZIEL: (np.arange(100) % 6 == 0).astype(int)})
        t10, t25, t50 = (daten.teilmenge(ctx, n) for n in (10, 25, 50))
        self.assertEqual([len(t10), len(t25), len(t50)], [10, 25, 50])
        self.assertTrue(set(t10.index) <= set(t25.index) <= set(t50.index))
        self.assertEqual(int(t10[daten.ZIEL].sum()), 2)
        self.assertEqual(list(t25.index), [i for i in ctx.index if i in set(t25.index)])  # Prompt-Reihenfolge

    def test_statistik(self):
        self.assertEqual(analyse.kategorie(0.03, 0.05, 0.031, 0.049, 0.02), "relevant positiv")
        self.assertEqual(analyse.kategorie(0.005, 0.015, 0.006, 0.014, 0.02), "positiv, aber vernachlässigbar")
        self.assertEqual(analyse.kategorie(-0.01, 0.01, -0.008, 0.008, 0.02), "äquivalent")
        self.assertEqual(analyse.kategorie(-0.01, 0.04, -0.008, 0.035, 0.02), "inkonklusiv")
        self.assertEqual(analyse.kategorie(-0.05, -0.03, -0.049, -0.031, 0.02), "relevant negativ")
        a, b = np.array([0.01, 0.03, 0.02, 0.04]), np.array([0.0, -0.02, 0.01, 0.03, 0.02])
        wert, se, df, n = analyse.gepoolt({"a": a, "b": b})
        se_hand = np.sqrt(a.var(ddof=1) / (4 * 4) + b.var(ddof=1) / (4 * 5))
        self.assertAlmostEqual(wert, (a.mean() + b.mean()) / 2)
        self.assertAlmostEqual(se, se_hand)
        self.assertTrue(min(3, 4) <= df <= 7)

    def test_statistik_simuliert(self):
        """Fehler 1. Art von H1 unter der Nullhypothese nahe 5 % (Toleranz: drei Simulations-Standardfehler)."""
        rng = np.random.default_rng(5)
        treffer = []
        for _ in range(600):
            d = {w: rng.normal(0, s, 20) for w, s in (("a", 0.03), ("b", 0.05), ("c", 0.02))}
            e = analyse.schaetzer("H1", *analyse.gepoolt(d), 0.05, 0.02)
            treffer.append(not (e["ki"][0] <= 0 <= e["ki"][1]))
        self.assertLess(abs(np.mean(treffer) - 0.05), 3 * np.sqrt(0.05 * 0.95 / 600))


class Parser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = testprojekt(R=1)
        ctx = daten.kontext(cls.cfg, "simkredit_k", "haupt", 0)
        cls.schema, cls.user = generierung.baue_prompt(cls.cfg, "simkredit_k", "s0", ctx)

    def test_gueltige_und_ungueltige_zeilen(self):
        code = self.schema.labels["employment_status"][0]
        haus = self.schema.labels["housing"][0]
        text = ("<think>x</think>\n```csv\n"
                f"40,{code},2500,{haus},20,10,1,3,0\n"            # gültig
                f"41,{code},2500.4,{haus},20,10,1,3,1\n"          # gültig, wird gerundet
                f"40,{code},2500,{haus},20,10,1,3\n"              # Feldzahl
                f"40,unemployed,2500,{haus},20,10,1,3,0\n"        # S+-Name unter S0 = unbekannte Kategorie
                f"40,{code},viel,{haus},20,10,1,3,0\n"            # Zahl
                f"40,{code},1e39,{haus},20,10,1,3,0\n"            # Zahl außerhalb des float32-Bereichs
                f"40,{code},2500,{haus},20,10,1,3,2\n```")        # Ziel
        zeilen, st = self.schema.parse(text)
        self.assertEqual(st["gueltig"], 2)
        self.assertEqual(st["gruende"], {"feldzahl": 1, "kategorie": 1, "zahl": 2, "ziel": 1})
        self.assertEqual(zeilen[1]["monthly_income_eur"], 2500)

    def test_prompt_format(self):
        self.assertIn("Here are 100 rows from the table:", self.user)
        self.assertIn("y (one of: 0, 1)", self.user)
        self.assertNotIn("default_12m", self.user)
        _, ohne = generierung.baue_prompt(self.cfg, "simkredit", "splus", generierung.beispiele(
            self.cfg, {"n": 0, "welt": "simkredit", "phase": "explorativ", "kontext": 0}))
        self.assertIn("Generate 25 realistic rows", ohne)
        self.assertIn("employment_status (one of: permanent, self_employed, temporary, unemployed);", ohne)


# ---------------------------------------------------------------------------------------------- Ablauf
class Abbruchmodell(generierung.Ersatzmodell):
    def __init__(self, nach: int):
        super().__init__()
        self.rest = nach

    def erzeuge(self, seed):
        self.rest -= 1
        if self.rest < 0:
            raise KeyboardInterrupt
        return super().erzeuge(seed)


class Ablauf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = testprojekt(R=3)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.cfg["_wurzel"], ignore_errors=True)

    def test_1_minimalpaar(self):
        with STILL:
            self.assertEqual(run.pruefe_alle_prompts(self.cfg), 0)
        ctx = daten.kontext(self.cfg, "adult", "haupt", 0)
        original = generierung.baue_prompt

        def manipuliert(cfg, welt, arm, beispiele):
            schema, user = original(cfg, welt, arm, beispiele)
            return schema, (re.sub(r",1\n", ",0\n", user, count=1) if arm == "s0" else user)

        generierung.baue_prompt = manipuliert
        try:
            self.assertTrue(generierung.pruefe_minimalpaar(self.cfg, "adult", ctx))
        finally:
            generierung.baue_prompt = original

    def test_2_ablauf_invarianz_bericht(self):
        cfg = self.cfg
        with STILL:
            generierung.fuehre_aus(cfg, "pilot", generierung.Ersatzmodell())
            bericht = generierung.pilot_bericht(cfg)
            self.assertTrue(list(bericht["kriterien"].values())[0])
            with self.assertRaises(RuntimeError):  # Sperre: keine Bewertung vor Abschluss des Hauptlaufs
                bewertung.bewerte(cfg)
            with self.assertRaises(KeyboardInterrupt):  # Abbruch mitten im Lauf
                generierung.fuehre_aus(cfg, "haupt", Abbruchmodell(nach=20))
            halb = len(generierung.lies_status(cfg, "haupt"))
            generierung.fuehre_aus(cfg, "haupt", generierung.Ersatzmodell())
            generierung.fuehre_aus(cfg, "explorativ", generierung.Ersatzmodell())
            m = bewertung.bewerte(cfg)
            res = analyse.analysiere(cfg)
            analyse.schreibe_bericht(res, cfg)
        st = generierung.lies_status(cfg, "haupt")
        self.assertLess(halb, len(st))
        self.assertEqual(len(st), st["lauf"].nunique())
        self.assertEqual(len(st), len(generierung.plan(cfg, "haupt")))
        # derselbe Lauf noch einmal erzeugt = identische Zeilen (Grundlage des Fortsetzens)
        it = generierung.plan(cfg, "haupt")[0]
        schema, user = generierung.baue_prompt(cfg, it["welt"], it["arm"], generierung.beispiele(cfg, it))
        datei = Path(cfg["_wurzel"]) / "nochmal.csv"
        generierung.lauf(generierung.Ersatzmodell(), schema, user, generierung.aufruf_seeds(cfg, it),
                         cfg["studie"]["n_synth"], datei)
        pd.testing.assert_frame_equal(pd.read_csv(datei), pd.read_csv(Path(cfg["_wurzel"]) / "laeufe" / "haupt" /
                                                                      f"{it['lauf']}.csv"))
        aufruf = json.loads(datei.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(aufruf["seed"], generierung.aufruf_seeds(cfg, it)[0])
        # Invarianz: Das Ersatzmodell ignoriert Namen, also sind S+ und S0 bis auf die Benennung gleich
        h = m[(m.phase == "haupt") & m.bedingung.isin(["splus", "s0"])]
        breit = h.pivot_table(index=["welt", "kontext"], columns="bedingung", values=["auroc", "kopien"])
        self.assertTrue(np.allclose(breit["auroc"]["splus"], breit["auroc"]["s0"]))
        self.assertTrue(np.allclose(breit["kopien"]["splus"], breit["kopien"]["s0"]))
        self.assertAlmostEqual(res["H1"]["wert"], 0.0)
        self.assertEqual(res["H1"]["kategorie"], "äquivalent")
        self.assertFalse(res["V"]["geprueft"])
        # explorativer Teil vollständig
        ex = res["explorativ"]
        self.assertEqual(sorted(ex["kurven"][ex["kurven"].welt == "simkredit_k"].n.unique()), [0, 10, 25, 50, 100])
        self.assertTrue((ex["kurven"].query("welt == 'adult' and n == 0").bedingung == "splus").all())
        ergebnisse = Path(cfg["_wurzel"]) / "ergebnisse"
        text = (ergebnisse / "bericht.md").read_text(encoding="utf-8")
        for teil in ("## Kernaussagen", "## 2 Hypothesen", "Wie viele Zeilen ist ein Name wert?", "Zeilenwert"):
            self.assertIn(teil, text)
        for abb in ("abb1_semantikeffekt.png", "abb2_gegenwelt.png", "abb3_dosis_wirkung.png",
                    "abb4_zusammenhaenge.png"):
            self.assertTrue((ergebnisse / abb).stat().st_size > 10_000, abb)

    def test_3_kommandozeile(self):
        konfig = str(Path(self.cfg["_wurzel"]) / "config.yaml")
        puffer = io.StringIO()
        with contextlib.redirect_stdout(puffer):
            self.assertEqual(run.main(["prompt", "adult", "--arm", "splus", "--n", "10", "--config", konfig]), 0)
            self.assertEqual(run.main(["status", "--config", konfig]), 0)
        self.assertIn("income_above_50k (one of: 0, 1)", puffer.getvalue())
        self.assertIn("Here are 10 rows", puffer.getvalue())


class Positivkontrolle(unittest.TestCase):
    def test_vorwissensverzerrung_wird_erkannt(self):
        cfg = testprojekt(R=8, n_synth=100)
        cfg["studie"]["welten"] = ["simkredit_p", "simkredit_k", "adult", "osi"]
        try:
            with STILL:
                generierung.fuehre_aus(cfg, "haupt", generierung.Ersatzmodell(verzerrung=0.6))
                bewertung.bewerte(cfg)
                res = analyse.analysiere(cfg)
            v = res["V"]
            self.assertTrue(v["geprueft"] and v["belegt"], v)
            self.assertLess(v["delta_K"]["ki"][1], 0)
            self.assertGreater(v["Z_K"]["ki"][0], 0)
        finally:
            shutil.rmtree(cfg["_wurzel"], ignore_errors=True)


# ---------------------------------------------------------------------------------------------- MLX-Logik
class _Cache:
    def __init__(self):
        self.tokens: list[int] = []

    offset = property(lambda self: len(self.tokens))
    state = property(lambda self: list(self.tokens))


class _Tokenizer:
    def __init__(self):
        self.zusatz_eos: list[str] = []

    def add_eos_token(self, token):
        self.zusatz_eos.append(token)

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, enable_thinking=True):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        text += "" if enable_thinking else "<think>\n\n</think>\n\n"
        return self.encode(text) if tokenize else text


def _installiere_mlx_attrappe() -> dict:
    zustand = {"seed": 0}

    class Modell:
        layers = [0, 1]

        def __call__(self, x, cache=None):
            for c in cache:
                c.tokens.extend(int(t) for t in np.asarray(x).reshape(-1))

    class Antwort(types.SimpleNamespace):
        pass

    def stream_generate(model, tok, prompt, max_tokens=256, sampler=None, prompt_cache=None):
        cache = prompt_cache if prompt_cache is not None else [_Cache() for _ in model.layers]
        for c in cache:
            c.tokens.extend(int(t) for t in prompt)
        kontext = tok.decode(cache[0].tokens)
        m = re.search(r"rows from the table:\n(.*?)\n\n", kontext, re.S)
        rng = np.random.default_rng([zustand["seed"], len(kontext)])  # hängt vom Cache ab: prüft den Rückschnitt
        zeilen = [z for z in m.group(1).split("\n")] if m else ["?"]
        text = "\n".join(zeilen[rng.integers(len(zeilen))] for _ in range(25))
        for i, ch in enumerate(text[:max_tokens], 1):
            for c in cache:
                c.tokens.append(ord(ch))
            yield Antwort(text=ch, generation_tokens=i)

    core = types.ModuleType("mlx.core")
    core.array = np.array
    core.eval = lambda *a, **k: None
    core.random = types.SimpleNamespace(seed=lambda s: zustand.update(seed=int(s)))
    core.get_peak_memory = lambda: 6.1e9
    lm = types.ModuleType("mlx_lm")
    lm.load = lambda p: (Modell(), _Tokenizer())
    lm.stream_generate = stream_generate
    su = types.ModuleType("mlx_lm.sample_utils")
    su.make_sampler = lambda temp=0.0, top_p=0.0, min_p=0.0, min_tokens_to_keep=1, top_k=0: None
    ca = types.ModuleType("mlx_lm.models.cache")
    ca.make_prompt_cache = lambda model: [_Cache() for _ in model.layers]
    ca.can_trim_prompt_cache = lambda cache: True
    ca.trim_prompt_cache = lambda cache, n: [c.tokens.__delitem__(slice(len(c.tokens) - n, None)) for c in cache]
    module = {"mlx": types.ModuleType("mlx"), "mlx.core": core, "mlx_lm": lm, "mlx_lm.sample_utils": su,
              "mlx_lm.models": types.ModuleType("mlx_lm.models"), "mlx_lm.models.cache": ca}
    sys.modules.update(module)
    return module


class MLXLogik(unittest.TestCase):
    def test_qwen_cache_und_selbsttest(self):
        module = _installiere_mlx_attrappe()
        cfg = testprojekt(R=1)
        try:
            (Path(cfg["_wurzel"]) / cfg["modell"]["pfad"]).mkdir(parents=True)
            q = generierung.Qwen(cfg)
            self.assertEqual(q.nicht_unterstuetzt, [])
            self.assertEqual(q.tok.zusatz_eos, ["<|endoftext|>"])
            ctx = daten.kontext(cfg, "simkredit_p", "haupt", 0)
            schema, user = generierung.baue_prompt(cfg, "simkredit_p", "s0", ctx)
            n = q.start(generierung.SYSTEM, user)
            laenge = q.cache[0].offset
            self.assertEqual(laenge, n - 1)
            a, b, a2 = q.erzeuge(1)[0], q.erzeuge(2)[0], q.erzeuge(1)[0]
            self.assertEqual(q.cache[0].offset, laenge)       # Cache nach jedem Aufruf zurückgeschnitten
            self.assertEqual(a, a2)
            self.assertNotEqual(a, b)
            self.assertEqual(schema.parse(a)[1]["gueltig"], 25)
            with STILL:
                self.assertTrue(generierung.selbsttest(cfg, q)["bestanden"])
        finally:
            for k in module:
                sys.modules.pop(k, None)
            shutil.rmtree(cfg["_wurzel"], ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
