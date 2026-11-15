# Semantik oder Statistik? – Hauptprojekt

Ein lokales Sprachmodell (Qwen3-8B, 4 Bit, über MLX) erzeugt aus 100 echten Tabellenzeilen 500 synthetische Zeilen –
einmal mit echten Spalten- und Kategorienamen (**S+**), einmal mit neutralen Codes (**S0**), sonst identisch.
Gemessen wird, wie gut ein darauf trainiertes Modell auf echten Testdaten abschneidet (TSTR-AUROC). Eine simulierte
Kreditwelt mit umgekehrten Zusammenhängen (**SimKredit-K**) zeigt, ob das Modell sein Vorwissen gegen die Daten
durchsetzt. Grundlage ist das vorab festgelegte Konzept mit den Änderungen in
[`AENDERUNGEN.md`](AENDERUNGEN.md).

| Datei | Aufgabe |
|---|---|
| `config.yaml` | alle Parameter (Welten, Seeds, Modell, Auswertung, explorativer Teil) |
| `run.py` | Einstieg: `python run.py <schritt>` |
| `daten.py` | Datensätze laden, SimKredit simulieren, Holdout und Kontexte festlegen |
| `generierung.py` | Prompts unter S+ und S0, Qwen über MLX, Parser, Läufe, Selbsttest, Pilotbericht |
| `bewertung.py` | TSTR (logistische Regression, Random Forest), Referenzen NB und REAL, Diagnosen |
| `analyse.py` | Hypothesen H1, H2 → V, H3, Robustheit, explorativer Teil, Bericht und Abbildungen |
| `tests.py` | Prüfungen ohne Modell (Minimalpaar, Invarianz, Positivkontrolle, Fortsetzen, MLX-Logik, G5 Analysecode) |

## 1 Einrichtung

Voraussetzungen: Mac mit Apple Silicon (für MLX), Python 3.12 und Git.

```bash
git clone https://github.com/SatoshiNakamoto0/hauptprojekt.git
cd hauptprojekt
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Modell in fester Version (≈ 4,6 GB):

```bash
REV=$(python -c "from huggingface_hub import HfApi; print(HfApi().model_info('mlx-community/Qwen3-8B-4bit').sha)")
hf download mlx-community/Qwen3-8B-4bit --revision $REV --local-dir models/qwen3-8b-4bit
echo $REV > models/qwen3-8b-4bit/REVISION
```

Tests ohne Modell (etwa 1–2 Minuten): `python -m unittest tests`

Adult und Online Shoppers lädt `python run.py daten` aus dem UCI-Archiv. Schlägt der Download fehl, die Dateien
`adult.data`, `adult.test` und `online_shoppers_intention.csv` von archive.ics.uci.edu nach `daten/roh/` legen.

## 2 Ablauf

| # | Schritt | Befehl | Dauer | Ergebnis |
|---|---|---|---|---|
| 1 | Daten | `python run.py daten` | 1 min | `daten/`, Prüfung aller Prompt-Paare |
| 2 | Sichtprüfung | `python run.py prompt simkredit_k --arm s0` | – | Prompt im Terminal |
| 3 | Selbsttest | `python run.py selbsttest` | 5 min | `ergebnisse/selbsttest.json` |
| 4 | Pilot | `caffeinate -i python run.py pilot` | ≈ 4,5 h | `ergebnisse/pilot.md` |
| 5 | Freeze | siehe unten | – | Git-Tag `freeze` |
| 6 | Hauptlauf | `caffeinate -i python run.py haupt` | 33,2 h (gemessen) | `laeufe/haupt/` |
| 7 | Explorativ | `caffeinate -i python run.py explorativ` | ≈ 11 h | `laeufe/explorativ/` |
| 8 | Bewerten | `python run.py bewerten` | 10–20 min | `ergebnisse/messwerte.csv` |
| 9 | Analyse | `python run.py analyse` | Sekunden | `ergebnisse/bericht.md` und Abbildungen |

- `python run.py status` zeigt jederzeit den Fortschritt. Läufe lassen sich mit Ctrl-C unterbrechen; derselbe Befehl
  macht beim nächsten offenen Lauf weiter.
- `caffeinate -i` hält den Mac während langer Läufe wach.
- Rechnet der Pilot für 20 Kontexte mehr als 60 h hoch, in `config.yaml` `kontexte_je_welt: 15` setzen und
  `python run.py daten` erneut ausführen (die ersten 15 Kontexte bleiben gleich). Bei vielen Ausfällen die Rohtexte in
  `laeufe/pilot/<welt>/*.jsonl` prüfen. Vor einem erneuten Pilot `laeufe/pilot/` umbenennen (etwa in
  `laeufe/pilot_alt/`), sonst überspringt `run.py pilot` alle fertigen Läufe.
- **Freeze** (nach bestandenem Pilot, vor dem Hauptlauf):
  ```bash
  .venv/bin/python -m pip freeze > requirements.lock
  git add -A && git commit -m "Freeze: Pilot bestanden" && git tag freeze
  ```
  `python run.py haupt` startet nur mit sauberem Git-Stand und schreibt die Modellversion in jeden Lauf.

## 3 Ordner und Ausgaben

```
daten/        roh/ (Downloads), <welt>_pool.csv, <welt>_holdout.csv, kontexte.csv, s0_codes.csv
laeufe/       <phase>/status.csv          eine Zeile je fertigem Lauf (Status, Zeilen, Aufrufe, Tokens, Minuten)
              <phase>/<welt>/ctx07_splus.csv    die synthetischen Zeilen eines Laufs
              <phase>/<welt>/ctx07_splus.jsonl  jeder Aufruf mit Seed, Rohtext und Ablehnungsgründen
ergebnisse/   selbsttest.json, pilot.md
              messwerte.csv     eine Zeile je synthetischem Datensatz bzw. Referenz – Grundlage aller Zahlen
              bericht.md        Kernaussagen, Hypothesen, Robustheit, Diagnosen, explorativer Teil
              kennzahlen.json   alle Schätzer maschinenlesbar
              abb1_semantikeffekt.png, abb2_gegenwelt.png, abb3_dosis_wirkung.png, abb4_zusammenhaenge.png
```

## 4 Regeln ab dem Freeze

- Keine Änderungen an `config.yaml`, Prompts, Seeds, Modell oder Auswertung. Erlaubt sind nur Korrekturen am
  Parser, die beide Arme gleich betreffen – jede mit Datum und Grund in `AENDERUNGEN.md`, Teil C.
- Keine Zwischenauswertung: `bewerten` läuft erst, wenn alle 160 Läufe des Hauptlaufs fertig sind.
- Ausgefallene Läufe (keine 500 gültigen Zeilen nach 40 Aufrufen) werden nicht wiederholt; sie gehen nach den
  festgelegten Ausfallregeln in die Auswertung ein.

## 5 Probelauf ohne Modell

`--ersatzmodell` ersetzt Qwen durch ein einfaches Rekombinationsmodell und schreibt Läufe und Ergebnisse nach
`probelauf/` (`daten/` bleibt das echte Verzeichnis). So lassen sich die Läufe in wenigen Minuten ausprobieren; die
Zahlen sind bedeutungslos.

```bash
python run.py pilot --ersatzmodell
python run.py haupt --ersatzmodell
python run.py explorativ --ersatzmodell
```

`bewerten` liest auch im Probelauf die echten Holdouts in `daten/`. Es läuft deshalb erst nach dem kompletten echten
Hauptlauf, `analyse` braucht sein Ergebnis; bis dahin prüfen die Tests den Weg bis zum Bericht auf künstlichen Daten.
Danach zeigt `python run.py bewerten --ersatzmodell && python run.py analyse --ersatzmodell` den Probelauf. Für die
Positivkontrolle vorher `probelauf/` löschen und `python run.py haupt --ersatzmodell --verzerrung 0.3` neu laufen
lassen (fertige Läufe werden sonst übersprungen): Das Ersatzmodell baut dann unter S+ in SimKredit eine
Vorwissensverzerrung ein, und der Bericht muss V als belegt zeigen.
