"""Einstiegspunkt der Studie: python run.py <schritt>. Reihenfolge und Dauer stehen in der README.

  daten        Rohdaten laden; Holdouts, Pools, Kontexte und S0-Codes schreiben; alle Prompt-Paare prüfen
  prompt       einen Prompt ansehen, z. B.  python run.py prompt simkredit_k --arm s0 --kontext 3 --n 25
  selbsttest   Modell prüfen: Thinking aus, gleicher Seed = gleicher Text, Format, Tempo, Speicher
  pilot        16 Pilotläufe und Pilotbericht (technische Freigabe vor dem Freeze)
  haupt        Hauptlauf, 160 Läufe; mit Ctrl-C unterbrechbar, derselbe Befehl setzt fort
  explorativ   explorative Läufe (Modell ohne Daten, Dosis-Wirkung)
  status       Fortschritt aller Phasen
  bewerten     TSTR, Referenzen und Diagnosen -> ergebnisse/messwerte.csv (erst nach komplettem Hauptlauf)
  analyse      Hypothesen, explorativer Teil, Abbildungen -> ergebnisse/bericht.md

Mit --ersatzmodell laufen pilot, haupt und explorativ ohne Qwen (nur zum Ausprobieren); Läufe und Ergebnisse landen
getrennt in probelauf/. bewerten liest auch dann die echten Holdouts und geht erst nach dem kompletten Hauptlauf.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

SCHRITTE = ["daten", "prompt", "selbsttest", "pilot", "haupt", "explorativ", "status", "bewerten", "analyse"]


def lade_config(datei: str = "config.yaml", probelauf: bool = False) -> dict:
    p = Path(datei).resolve()
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_wurzel"], cfg["_probelauf"] = str(p.parent), probelauf
    return cfg


def _modell(cfg: dict, args):
    import generierung
    return generierung.Ersatzmodell(verzerrung=args.verzerrung) if args.ersatzmodell else generierung.Qwen(cfg)


def pruefe_alle_prompts(cfg: dict) -> int:
    """Minimalpaar-Prüfung für jeden Prompt, der später gesendet wird (Haupt, Pilot, explorative Teilmengen)."""
    from daten import kontext, teilmenge
    from generierung import pruefe_minimalpaar
    st, ex = cfg["studie"], cfg["explorativ"]
    geprueft, fehler = 0, []
    for phase, anzahl in (("haupt", st["kontexte_je_welt"]), ("pilot", 2)):
        for welt in st["welten"]:
            for i in range(anzahl):
                ctx = kontext(cfg, welt, phase, i)
                ns = [len(ctx)]
                if phase == "haupt" and welt in st["gegenwelt"] and i < ex["kontexte"]:
                    ns += [n for n in ex["n_beispiele"] if n > 0]
                for n in ns:
                    geprueft += 1
                    probleme = pruefe_minimalpaar(cfg, welt, teilmenge(ctx, n))
                    fehler += [f"{welt} {phase} {i} n={n}: {f}" for f in probleme]
    print(f"Minimalpaar-Prüfung: {geprueft} Prompt-Paare, "
          + ("alle unterscheiden sich nur in den Namen." if not fehler else f"{len(fehler)} FEHLER:"))
    for f in fehler[:10]:
        print("  " + f)
    return len(fehler)


def zeige_status(cfg: dict) -> None:
    from generierung import lies_status, plan
    for phase in ("pilot", "haupt", "explorativ"):
        alle, st = plan(cfg, phase), lies_status(cfg, phase)
        if st.empty:
            print(f"{phase:10s} noch nicht gestartet ({len(alle)} Läufe geplant)")
            continue
        offen = len(alle) - st["lauf"].nunique()
        minuten = pd.to_numeric(st["minuten"], errors="coerce").mean()
        ok = int((st.status == "ok").sum())
        print(f"{phase:10s} {ok} ok · {len(st) - ok} Ausfälle · {offen} offen · "
              f"⌀ {minuten:.1f} min je Lauf · Rest ≈ {offen * minuten / 60:.1f} h")
        tab = st.groupby(["welt", "arm"])["status"].agg(lambda s: f"{(s == 'ok').sum()}/{len(s)}").unstack()
        tab = tab.rename(columns={"splus": "S+", "s0": "S0"}).fillna("–").rename_axis(index=None, columns=None)
        print("           " + tab.to_string().replace("\n", "\n           "))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("schritt", choices=SCHRITTE)
    p.add_argument("welt", nargs="?", default="simkredit_p", help="nur für 'prompt'")
    p.add_argument("--arm", default="s0", choices=["splus", "s0"])
    p.add_argument("--kontext", type=int, default=0)
    p.add_argument("--n", type=int, default=None, help="Zahl der Beispielzeilen (nur 'prompt')")
    p.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    p.add_argument("--ersatzmodell", action="store_true", help="Probelauf ohne Qwen (Läufe, Ergebnisse in probelauf/)")
    p.add_argument("--verzerrung", type=float, default=0.0, help="nur Ersatzmodell: eingebaute Vorwissensverzerrung")
    p.add_argument("--ohne-freeze", action="store_true", help="Hauptlauf ohne sauberen Git-Stand starten")
    args = p.parse_args(argv)
    cfg = lade_config(args.config, probelauf=args.ersatzmodell)
    try:
        if args.schritt == "daten":
            from daten import bereite_vor
            bereite_vor(cfg)
            return 1 if pruefe_alle_prompts(cfg) else 0
        if args.schritt == "prompt":
            from daten import kontext, teilmenge
            from generierung import SYSTEM, baue_prompt
            ctx = kontext(cfg, args.welt, "haupt", args.kontext)
            _, user = baue_prompt(cfg, args.welt, args.arm, teilmenge(ctx, len(ctx) if args.n is None else args.n))
            print(f"SYSTEM:\n{SYSTEM}\n\nUSER:\n{user}")
            return 0
        if args.schritt == "status":
            zeige_status(cfg)
            return 0
        if args.schritt in ("selbsttest", "pilot", "haupt", "explorativ"):
            import generierung
            if args.schritt == "haupt" and not (args.ersatzmodell or args.ohne_freeze):
                if not generierung.git_sauber(cfg):
                    print("Erst einfrieren: alle Änderungen committen und taggen (README, Schritt Freeze). "
                          "Git-Stand nicht sauber.")
                    return 1
            modell = _modell(cfg, args)
            if args.schritt == "selbsttest":
                return 0 if generierung.selbsttest(cfg, modell)["bestanden"] else 1
            generierung.fuehre_aus(cfg, args.schritt, modell)
            if args.schritt == "pilot":
                generierung.pilot_bericht(cfg)
            return 0
        if args.schritt == "bewerten":
            from bewertung import bewerte
            bewerte(cfg)
            return 0
        if args.schritt == "analyse":
            from analyse import analysiere, schreibe_bericht
            res = analysiere(cfg)
            schreibe_bericht(res, cfg)
            from daten import pfad
            print("\n".join(s.replace("**", "") for s in res["aussagen"]))
            print(f"→ {pfad(cfg, 'ergebnisse', 'bericht.md').relative_to(cfg['_wurzel'])}")
            return 0
    except KeyboardInterrupt:
        print("\nUnterbrochen. Derselbe Befehl setzt beim nächsten offenen Lauf fort.")
        return 130
    except (RuntimeError, FileNotFoundError) as e:
        print(f"Abbruch: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
