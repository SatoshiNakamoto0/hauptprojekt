"""Kernprüfungen ohne Sprachmodell: python -m unittest tests   (etwa 2 Minuten)

  Bausteine      SimKredit-Kalibrierung, Parser, Teilmengen, Statistik, Konvergenzprotokoll der LR
  Ablauf         kompletter Ablauf mit Ersatzmodell auf künstlichen Rohdaten: Minimalpaar-Prüfung (erkennt
                 Manipulationen), Sperre vor Abschluss des Hauptlaufs (auch im Probelauf), Fortsetzen nach Abbruch,
                 Invarianz (Ersatzmodell ignoriert Namen => S+ - S0 ist überall exakt 0), Bericht und Abbildungen
  Positivkontrolle   eingebaute Vorwissensverzerrung => Δ_K < 0, Z_K > 0, V belegt; mit 3 Ausfällen werden genau
                 die Aussagen ersetzt, die unter S2 eine andere Kategorie haben (Bericht wird mit erzeugt)
  G5 Analysecode   simulierte Kontexttabellen mit bekannten Effekten (R = 20): Abdeckung, Fehler 1. Art, falsche
                 V-Behauptungen in fünf Szenarien ohne Vorwissensverzerrung höchstens α + Toleranz, "relevant
                 positiv" und V bei eingebauten Effekten, Äquivalenz, Konsistenzprüfung über Z_P, Ausfallgrenzen,
                 Kontexte und Paarung für H2 und V, Intervallniveaus, Kernaussagen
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
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from scipy.stats import t as t_vert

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
        self.assertEqual(analyse.kategorie(-0.025, 0.015, -0.018, 0.012, 0.02), "äquivalent")  # TOST: (1-2α)-KI
        e = analyse.schaetzer("x", 0.0, 0.01, 30, 31, 0.05, 0.02)
        self.assertAlmostEqual(e["ki"][1], t_vert.ppf(0.975, 30) * 0.01)       # (1-α)-KI
        self.assertAlmostEqual(e["ki_tost"][1], t_vert.ppf(0.95, 30) * 0.01)   # (1-2α)-KI für die Äquivalenz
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

    def test_lr_konvergenz_protokolliert(self):
        cfg = yaml.safe_load((HIER / "config.yaml").read_text(encoding="utf-8"))
        cfg["auswertung"]["rf_baeume"] = 5
        rng = np.random.default_rng(3)
        df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.choice(["x", "y"], 200)})
        df[daten.ZIEL] = (df["a"] + rng.normal(size=200) > 0).astype(int)
        spalten = [("a", "float", 2), ("b", "cat", None)]
        self.assertTrue(bewertung.tstr(df, df, spalten, cfg)["lr_konvergiert"])
        lr = bewertung.LogisticRegression  # ein Iterationsschritt: lbfgs meldet keine Konvergenz
        with mock.patch.object(bewertung, "LogisticRegression", lambda **k: lr(**{**k, "max_iter": 1})):
            self.assertFalse(bewertung.tstr(df, df, spalten, cfg)["lr_konvergiert"])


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
            probe = {**cfg, "_probelauf": True}
            with self.assertRaises(RuntimeError):  # echter Hauptlauf begonnen: daten/ auch im Probelauf gesperrt
                daten.bereite_vor(probe)
            status = daten.pfad(probe, "laeufe", "haupt", "status.csv")  # Probelauf fertig, echter Hauptlauf nicht
            status.parent.mkdir(parents=True)
            pd.DataFrame({"lauf": [it["lauf"] for it in generierung.plan(cfg, "haupt")]}).to_csv(status, index=False)
            with self.assertRaises(RuntimeError):  # Bewertung bleibt gesperrt
                bewertung.bewerte(probe)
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
            # 3 Ausfälle in SimKredit-K/S+ überschreiten die Grenzen: Aussagen, die unter S2 eine andere Kategorie
            # ergeben, werden durch "keine Aussage" ersetzt, die übrigen bleiben
            datei = daten.pfad(cfg, "ergebnisse", "messwerte.csv")
            m = pd.read_csv(datei)
            m.loc[(m.welt == "simkredit_k") & (m.bedingung == "splus") & (m.kontext < 3), "status"] = "ausfall"
            m.to_csv(datei, index=False)
            res = analyse.analysiere(cfg)
            s2 = res["sensitiv"]["S2: Ausfall durch NB ersetzt"]
            self.assertTrue(res["ausfaelle"]["eingeschraenkt"])
            self.assertFalse(all(res["robust"].values()))
            self.assertEqual(s2["H2"]["n"], cfg["studie"]["kontexte_je_welt"])  # S2: Ausfälle durch NB ersetzt
            for aussage, h in zip(res["aussagen"], ("H1", "H2", "V", "H3")):
                ersetzt = aussage.split(":** ", 1)[1].startswith("keine Aussage")
                self.assertEqual(ersetzt, not res["robust"][h], aussage)
                if ersetzt:
                    self.assertIn(f"„{res[h]['kategorie']}“, S2 „{s2[h]['kategorie']}“", aussage)
            analyse.schreibe_bericht(res, cfg)
            text = daten.pfad(cfg, "ergebnisse", "bericht.md").read_text(encoding="utf-8")
            self.assertIn("nicht robust: " + ", ".join(h for h, ok in res["robust"].items() if not ok), text)
            self.assertIn(f"H2 {analyse._z((res['H2']['ki'][1] - res['H2']['ki'][0]) / 2)}", text)  # halbe Breite
        finally:
            shutil.rmtree(cfg["_wurzel"], ignore_errors=True)


# ---------------------------------------------------------------------------------------------- G5 Analysecode
def _messwerte(cfg: dict, rng, effekt: dict, ausfall: dict | None = None, sd: float = 0.04) -> pd.DataFrame:
    """Simulierte Kontexttabelle im Format von messwerte.csv (Hauptlauf): je Welt und Kontext NB, S0 und S+ mit
    S+ - S0 ~ N(effekt[welt], sd); in SimKredit dazu die Korrelationen r:, die sich von S0 zu S+ im Mittel um
    effekt['zug_p'] bzw. effekt['zug_k'] zur Alltagserwartung verschieben. ausfall: {(welt, arm): [kontexte]}."""
    R, vorz = cfg["studie"]["kontexte_je_welt"], cfg["zusammenhaenge"]["simkredit"]
    zeilen = []
    for w in cfg["studie"]["welten"]:
        basis = rng.normal(0.75, 0.03, R)
        s0 = basis + rng.normal(0, 0.02, R)
        auroc = {"nb": basis + rng.normal(0, 0.01, R), "s0": s0, "splus": s0 + effekt.get(w, 0) + rng.normal(0, sd, R)}
        r = {}
        if w.startswith("simkredit"):
            r["s0"] = rng.normal(0, 0.1, (R, len(vorz)))
            zug = effekt.get("zug_k" if w == "simkredit_k" else "zug_p", 0) + rng.normal(0, 0.05, r["s0"].shape)
            r["splus"] = r["s0"] + np.array(list(vorz.values())) * zug
        for b, u in auroc.items():
            for i in range(R):
                ok = i not in (ausfall or {}).get((w, b), [])
                zeilen.append({"phase": "haupt", "welt": w, "kontext": i, "bedingung": b,
                               "status": "ok" if ok else "ausfall", "auroc": u[i] if ok else np.nan,
                               **({f"r:{it}": r[b][i, j] for j, it in enumerate(vorz)} if b in r else {})})
    return pd.DataFrame(zeilen)


class G5Analysecode(unittest.TestCase):
    """Gate G5 (Konzept, Kapitel 10) auf simulierten Kontexttabellen; Toleranz: drei Simulationsstandardfehler."""
    N = 500  # Wiederholungen je Szenario
    SZENARIEN = {  # S+ - S0 je Welt und Zug zur Alltagserwartung in P und K; nicht genannt = 0
        "kein Effekt": {},
        "Nutzen nur in P": {"simkredit_p": 0.05},
        "Schaden in K ohne Zug": {"simkredit_k": -0.05},
        "eingebaute Effekte": {"adult": 0.06, "osi": 0.06, "simkredit_p": 0.06, "simkredit_k": -0.05,
                               "zug_p": 0.03, "zug_k": 0.03},
        "Abschwächung in P": {"simkredit_p": 0.06, "simkredit_k": -0.05, "zug_p": -0.03, "zug_k": 0.03},
        "Zug ohne Schaden": {"simkredit_p": 0.05, "zug_k": 0.03},                             # bindet V-Bedingung (2)
        "Schaden in P und K mit Zug": {"simkredit_p": -0.05, "simkredit_k": -0.05, "zug_k": 0.03}}  # bindet (1)

    @classmethod
    def setUpClass(cls):
        cls.cfg = cfg = yaml.safe_load((HIER / "config.yaml").read_text(encoding="utf-8"))
        cfg["studie"]["kontexte_je_welt"] = 20  # G5 prüft den Analysecode, nicht die Studiengröße (R = 15 nach G2)
        rng, cls.erg = np.random.default_rng(2026), {}
        for name, eff in cls.SZENARIEN.items():
            theta1 = np.mean([eff.get(w, 0) for w in cfg["studie"]["plausible_welten"]])
            theta2 = eff.get("simkredit_p", 0) - eff.get("simkredit_k", 0)
            zeilen = []
            for _ in range(cls.N):
                m = _messwerte(cfg, rng, eff)
                h = analyse.hypothesen(m, cfg)
                v = analyse.vorwissen(m, cfg, h["H2"])
                zeilen.append({**{k: h[k]["kategorie"] for k in ("H1", "H2", "H3")},
                               "H1_deckt": h["H1"]["ki"][0] <= theta1 <= h["H1"]["ki"][1],
                               "H2_deckt": h["H2"]["ki"][0] <= theta2 <= h["H2"]["ki"][1],
                               "V": v["belegt"], "V_kat": v["kategorie"]})
            cls.erg[name] = pd.DataFrame(zeilen)

    @staticmethod
    def toleranz(p, n):
        return 3 * np.sqrt(p * (1 - p) / n)

    def test_abdeckung_und_fehler_erster_art(self):
        a, alle = self.cfg["auswertung"], pd.concat(self.erg.values())
        for spalte, soll in (("H1_deckt", 1 - a["alpha_h1"]), ("H2_deckt", 1 - a["alpha_zweig"])):
            self.assertLess(abs(alle[spalte].mean() - soll), self.toleranz(soll, len(alle)), spalte)
        null = pd.concat([self.erg["kein Effekt"], self.erg["Schaden in K ohne Zug"]])  # H1: wahrer Effekt 0
        self.assertLess(abs(1 - null["H1_deckt"].mean() - a["alpha_h1"]), self.toleranz(a["alpha_h1"], len(null)))

    def test_v_regel(self):
        a = self.cfg["auswertung"]["alpha_zweig"]
        for name in ("kein Effekt", "Nutzen nur in P", "Schaden in K ohne Zug", "Zug ohne Schaden",
                     "Schaden in P und K mit Zug"):  # ohne Vorwissensverzerrung
            self.assertLessEqual(self.erg[name]["V"].mean(), a + self.toleranz(a, self.N), name)
        self.assertGreaterEqual(self.erg["eingebaute Effekte"]["V"].mean(), 0.9)

    def test_konsistenzpruefung(self):  # Z_P ganz unter 0: Abschwächung statt Zug zum Vorwissen nicht auszuschließen
        self.assertGreaterEqual((self.erg["Abschwächung in P"]["V_kat"] == "eingeschränkt belegt").mean(), 0.9)
        self.assertFalse((self.erg["eingebaute Effekte"]["V_kat"] == "eingeschränkt belegt").any())

    def test_kategorien(self):
        self.assertGreaterEqual((self.erg["kein Effekt"]["H1"] == "äquivalent").mean(), 0.9)
        for h in ("H1", "H2", "H3"):
            self.assertGreaterEqual((self.erg["eingebaute Effekte"][h] == "relevant positiv").mean(), 0.9, h)
        self.assertNotIn("äquivalent", set(pd.concat(self.erg.values())["H2"]))  # für H2 keine Äquivalenz

    def test_ausfallgrenzen_und_kontexte(self):
        cfg, rng, R = self.cfg, np.random.default_rng(3), self.cfg["studie"]["kontexte_je_welt"]

        def eingeschraenkt(ausfall):
            t = analyse._tabelle(_messwerte(cfg, rng, {}, ausfall), "auroc")
            return analyse.ausfaelle(t, cfg)["eingeschraenkt"]

        self.assertFalse(eingeschraenkt({}))
        self.assertFalse(eingeschraenkt({("adult", "splus"): [0, 1], ("adult", "s0"): [2]}))  # 2 je Zelle, Differenz 1
        self.assertTrue(eingeschraenkt({("osi", "splus"): [0, 1, 2], ("osi", "s0"): [3, 4, 5]}))  # 3 in einer Zelle
        self.assertTrue(eingeschraenkt({("simkredit_k", "splus"): [4, 9]}))  # Differenz 2
        # H2 und V auf den Kontexten mit allen vier SimKredit-Läufen; unter S2 alle Kontexte, Z wie primär
        m = _messwerte(cfg, rng, {}, {("simkredit_p", "splus"): [0, 1], ("simkredit_k", "s0"): [5]})
        h, s2 = analyse.hypothesen(m, cfg), analyse.hypothesen(m, cfg, modus="s2")
        v, v2 = analyse.vorwissen(m, cfg, h["H2"]), analyse.vorwissen(m, cfg, s2["H2"], "s2")
        self.assertEqual([h["H2"]["n"], v["delta_K"]["n"], v["Z_K"]["n"], v["Z_P"]["n"]], [R - 3] * 4)
        self.assertEqual([s2["H2"]["n"], v2["delta_K"]["n"], v2["Z_K"]["n"]], [R, R, R - 3])
        self.assertEqual(v2["Z_K"]["wert"], v["Z_K"]["wert"])
        self.assertEqual(v["kontexte"], R - 3)
        a = cfg["auswertung"]
        self.assertEqual([v[g]["alpha"] for g in ("delta_K", "Z_K", "Z_P", "delta_P")],
                         [a["alpha_zweig"], a["alpha_zweig"], 0.05, 0.05])  # V-Regel 97,5 %, Konsistenzprüfung 95 %
        # Paarung: Mit Δ_K = Δ_P - d, d = ±0,001 je Kontext, ist das H2-Intervall nur bei richtiger Paarung schmal;
        # es liegt ganz in ±δ, trotzdem ist H2 nicht "äquivalent"
        m = _messwerte(cfg, rng, {})
        p, k = (m[m.welt == w].pivot(index="kontext", columns="bedingung", values="auroc")
                for w in cfg["studie"]["gegenwelt"])
        neu = (k["s0"] + p["splus"] - p["s0"]).to_numpy() - np.where(np.arange(R) % 2, 0.001, -0.001)
        m.loc[(m.welt == "simkredit_k") & (m.bedingung == "splus"), "auroc"] = neu
        h2 = analyse.hypothesen(m, cfg)["H2"]
        self.assertLess(h2["se"], 0.001)
        self.assertLess(max(abs(x) for x in h2["ki_tost"]), a["delta"])
        self.assertEqual(h2["kategorie"], "inkonklusiv")

    def test_kernaussagen(self):
        """H2: Richtung, Intervall um 0 mit oberer Grenze, nicht schätzbar; V: die nicht nachgewiesene Bedingung."""
        v = {"eingeschraenkt": False, "belegt": False, "geprueft": True,
             "delta_K": {"ki": (-0.05, -0.01)}, "Z_K": {"ki": (-0.002, 0.03)}}
        res = {"H1": {"kategorie": "inkonklusiv"}, "V": v, "H3": {"kategorie": "inkonklusiv"},
               "ausfaelle": {"eingeschraenkt": False}, "lernerdivergenz": []}
        for ki, kat, text in (((0.03, 0.09), "relevant positiv", "in der plausiblen Welt größer"),
                              ((-0.09, -0.03), "relevant negativ", "also umgekehrt"),
                              ((-0.01, 0.05), "inkonklusiv", "vereinbar mit Unterschieden bis +0,050 AUROC"),
                              ((np.nan, np.nan), "nicht schätzbar", "nicht schätzbar")):
            aussagen = analyse._aussagen({**res, "H2": {"ki": ki, "kategorie": kat}}, self.cfg)
            self.assertIn(text, aussagen[1])
        self.assertIn("nicht nachgewiesen (97,5-%-KI): Zug zum Vorwissen (Z_K > 0).", aussagen[2])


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
