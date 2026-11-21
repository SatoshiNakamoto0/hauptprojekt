# Explorative Zusatzanalysen nach dem Freeze

Stand: 21.11.2026. Alle Analysen sind **nachträglich und explorativ**. Sie berichten Schätzer mit 95-%-Konfidenzintervall und enthalten keine Tests. Neue LLM-Läufe gibt es **nur in der Replikation mit einem zweiten Modell** (`zweitmodell/`, zweite Prüfrunde). Alle übrigen Analysen beruhen auf den 160 Hauptläufen, den Kontexten, Pools und Holdouts in `daten/` sowie `ergebnisse/messwerte.csv`. Die konfirmatorische Auswertung (Tag `freeze`) bleibt unangetastet. Tags: `explorativ-1` (erste Runde) und `explorativ-2` (zweite Runde); beide sind in `AENDERUNGEN.md`, Teil C, eingetragen.

Konventionen wie im Projekt:
- Kontexte sind die Einheiten. Über mehrere Ziehungen eines Generators wird je Kontext zuerst gemittelt.
- Über die plausiblen Welten wird mit `gepoolt` aus `analyse.py` gemittelt: gleich gewichtet, Welch-Satterthwaite. Je Welt gilt ein gepaartes t-Intervall.
- Gemessen wird TSTR mit dem Projektprotokoll: Mittel aus logistischer Regression und Random Forest, AUROC auf dem Holdout. Ein Lauf mit nur einer Zielklasse zählt als AUROC 0,5.
- Die Standardwerte von REAL, NB, S+ und S0 stammen aus der unabhängigen Neubewertung `recompute_main.csv`. Bei LR ist sie identisch mit `messwerte.csv`, bei RF weicht sie höchstens um 0,0025 ab.

## Skripte

| Datei | Inhalt | Laufzeit (2 Kerne) |
|---|---|---|
| `lib.py` | Laden, TSTR, neue Generatoren: NB mit fester Positivzahl, SMOTE-NC, Gauß-Copula unbedingt und je Klasse; Zusammenhänge r; Risikoterm von SimKredit | – |
| `check_lib.py` | Plausibilitätstests der Generatoren; Risikoterm gegen den Generator (Korrelation 0,9999998) | 1 min |
| `run_batch.py` | A1, A2, A8, A9; je Welt und Kontext eine CSV in `ergebnisse/batch/` | 72 min |
| `a5_tuned_gb.py` | A5: getuntes Gradient Boosting als zweiter Evaluator | 30 min |
| `a4_abstaende.py` | A4: Kopien und Abstände | 2 min |
| `a7_power.py` | A7: δ-Sensitivität und minimal nachweisbare Effekte | Sekunden |
| `a10_prior.py`, `a10_robust.py`, `a10_loo.py` | A10: Vorwissen gegen Abschwächung, mit Robustheitsprüfungen | 1 min |
| `auswertung.py` | Aggregation aller Tabellen | Sekunden |
| `figures.py` | `fig_decomposition`, `fig_prior` (englisch, 12,2 cm breit) | Sekunden |
| `verify.py` | Konsistenzprüfungen gegen die offiziellen Werte | Sekunden |

Reihenfolge: `check_lib.py`, `run_batch.py`, `a5_tuned_gb.py`, `a4_abstaende.py`, dann `auswertung.py`, `a7_power.py`, `a10_prior.py baselines`, `a10_prior.py extra`, `a10_robust.py baselines`, `a10_loo.py`, `figures.py` und `verify.py`. Die Pfade stehen oben in `lib.py`.

## Konsistenzprüfungen (`verify.py`): alle bestanden

- NB mit LLM-Prävalenz hat in allen 160 Läufen genau so viele Positive wie der LLM-Lauf.
- REAL ist identisch mit der Neubewertung.
- Die Zusammenhänge r der LLM-Läufe stimmen mit `messwerte.csv` überein (größte Abweichung 2·10⁻¹⁴).
- Die NB-Ziehungen sind die offiziellen Ziehungen 2101–2110.
- Die Kürzung auf 300 Zeilen reproduziert die explorativen Werte bei n = 100: LR identisch, RF bis 0,0017.
- Die Zerlegung in A10 gewinnt bekannte Steigungen und Verschiebungen exakt zurück.
- Alle nicht-semantischen Generatoren liefern einen Prior-Zug von π ≈ 0.

## Ergebnisse

### A1: Weitere einfache Baselines (je 10 Ziehungen, 500 Zeilen)

Mittlere TSTR-AUROC:

| Welt | REAL | NB | Copula je Klasse | SMOTE | Copula (SDV-artig) | S+ | S0 |
|---|---|---|---|---|---|---|---|
| Adult | 0,827 | 0,817 | 0,822 | 0,795 | 0,709 | 0,788 | 0,714 |
| OSI | 0,851 | 0,843 | 0,837 | 0,835 | 0,761 | 0,737 | 0,651 |
| SimKredit-P | 0,741 | 0,751 | 0,734 | 0,713 | 0,680 | 0,721 | 0,679 |
| SimKredit-K | 0,737 | 0,748 | 0,723 | 0,714 | 0,642 | 0,560 | 0,533 |

Abstände, gepoolt über die plausiblen Welten:

| Vergleich | Abstand [95-%-KI] |
|---|---|
| S+ − NB | −0,055 [−0,076; −0,033] |
| S+ − SMOTE | −0,032 [−0,055; −0,010] |
| S+ − Copula je Klasse | −0,049 [−0,070; −0,027] |
| S+ − Copula (SDV-artig) | +0,032 [+0,011; +0,053] |

H3 hängt also nicht an NB: Drei von vier Standard-Baselines schlagen S+. Nur die unbedingte Copula ist schwächer, weil sie die Zusammenhänge mit dem Ziel stark abschwächt (Steigung 0,35 in A10).

### A2: Wie viel des Rückstands zu NB ist Prävalenz?

NB wird mit exakt so vielen Positiven gezogen, wie der jeweilige LLM-Lauf erzeugt hat (NB@Präv). Gesamtabstand = (NB@Präv − NB) + (S+ − NB@Präv).

| | Adult | OSI | SimKredit-P | SimKredit-K | gepoolt (plausibel) |
|---|---|---|---|---|---|
| S+ − NB gesamt | −0,029 | −0,106 | −0,030 | −0,188 | −0,055 [−0,076; −0,033] |
| davon Prävalenz | −0,001 | −0,084 | −0,010 | −0,062 | −0,032 [−0,051; −0,013] |
| davon Rest | −0,028 | −0,022 (KI schließt 0 ein) | −0,019 | −0,126 | −0,023 [−0,035; −0,011] |

Über die plausiblen Welten erklärt die geschrumpfte Minderheitsklasse rund 58 % des Rückstands, in OSI fast alles. In Adult spielt die Prävalenz keine Rolle. In SimKredit-K überwiegt der Rest: Dort stimmt der Zusammenhang selbst nicht (A3b). Der Namenseffekt H1 ist kein Prävalenzeffekt (Prävalenzteil +0,011 [−0,020; +0,041]).

### A3: Prävalenz und Label-Treue

- Verhältnis von erzeugter zu Prompt-Prävalenz, Median: OSI 0,09 (S+) und 0,06 (S0); SimKredit-K 0,10 (S+) und 0,77 (S0); SimKredit-P 0,56 und 0,59; Adult 1,22 und 1,80 (überproduziert).
- In OSI hängt die AUROC stark an der Zahl der Positiven (Spearman 0,65 für S+, 0,72 für S0).
- Label-Treue, gemessen als AUROC des wahren Risikoterms für die erzeugten Labels (Population 0,81):

  | Welt | Prompt | S+ | S0 | NB | SMOTE | Copula je Klasse |
  |---|---|---|---|---|---|---|
  | P | 0,81 | **0,93** | 0,68 | 0,84 | 0,86 | 0,82 |
  | K | 0,78 | **0,64** | 0,53 | 0,80 | 0,81 | 0,78 |

  In P macht S+ die Labels „sauberer“ als die Wirklichkeit. In K folgen sie der Gegenwelt nur schwach. Die einfachen Generatoren halten die Label-Treue in beiden Welten. Die Gegenwelt ist also für Generatoren nicht an sich schwerer, die Schwäche ist LLM-spezifisch.

### A10: Vorwissen gegen Abschwächung (SimKredit)

Je Kontext wird eine Gerade y = β·x + π über 7 Zusammenhänge × 2 Welten angepasst. Dabei gilt x = e·r(Prompt) und y = e·r(erzeugt), mit e = Vorzeichen der Alltagserwartung. β ist der Anteil des Prompt-Musters, den der Generator wiedergibt. π ist die Verschiebung zur Alltagserwartung, die nicht vom Prompt abhängt, also der Prior-Zug.

| Generator (Hauptlauf, n = 100) | β | π |
|---|---|---|
| S+ | 0,92 [0,75; 1,10] | **+0,111 [+0,089; +0,132]** |
| S0 | 0,34 [0,24; 0,44] | +0,026 [+0,011; +0,040] |
| NB | 0,92 | +0,001 |
| SMOTE | 1,15 | +0,003 |
| Copula (SDV-artig) | 0,35 | +0,003 |
| Copula je Klasse | 0,97 | +0,000 |

- **Namenseffekt** (S+ − S0, gepaart, 16 Kontexte): Δπ = +0,083 [+0,055; +0,112], Δβ = +0,55 [+0,38; +0,71].
- **Mit den vorab definierten Z-Werten:** Es gilt Z_P = Δβ·x̄_P + Δπ und Z_K = Δβ·x̄_K + Δπ, mit x̄_K < 0. Daraus folgen (Z_P + Z_K)/2 = **+0,098 [+0,069; +0,127]** (Prior-Zug der Namen) und (Z_P − Z_K)/2 = +0,127 [+0,099; +0,154] (bessere Wiedergabe des Prompts). Z_K ≈ 0 entsteht, weil sich beide Effekte in K aufheben.
- **Beschreibend:** S+ überzeichnet in P die plausiblen Zusammenhänge (Mittel 0,207 → 0,285) und dämpft in K die konträren auf rund ein Drittel (−0,166 → −0,050).
- **Robustheit:**
  - Mit dem prävalenzunabhängigen Maß Somers' D ergibt sich π(S+) = +0,139 [+0,095; +0,182] und Δπ = +0,106 [+0,044; +0,169].
  - Mit Populations- statt Prompt-Zusammenhängen ist π(S+) = +0,128.
  - Lässt man je einen Zusammenhang weg, bleibt π(S+) zwischen 0,097 und 0,123.
- **S0:** π(S0) > 0 hängt allein an `missed_payments_24m`; ohne diesen Zusammenhang ist π = −0,008 [−0,023; +0,007]. Mit Codes bekommt die Zahl verpasster Zahlungen in beiden Welten einen positiven Zusammenhang mit dem Ausfall. Ob Wertsemantik dahintersteckt (Zählwerte 0–8) oder eine allgemeine Heuristik, lässt sich ohne einen wertneutralen Arm nicht trennen.
- **Dosis-Wirkung** (explorativ, 5 Kontexte, 300 Zeilen): π(S+) sinkt von 0,52 bei 0 Zeilen auf 0,16, 0,14, 0,13 und 0,13 bei 10, 25, 50 und 100 Zeilen. β(S+) steigt von 0,07 auf 0,92. Der Prior-Zug sinkt also stark, verschwindet aber nicht.

### A4: Kopien und Abstände

Abstand zur nächsten Prompt-Zeile (Gower) relativ zu echten, ungesehenen Zeilen (Median = 1):

| Generator | Median-Abstand | Anteil naher Kopien (echte Zeilen: 5 %) |
|---|---|---|
| S+ | 0,70–0,81 | 5–15 % |
| S0 | 0,38–0,89 | 9–17 % |
| SMOTE | 0,22–0,54 | 19–46 % |
| NB, Copulas | > 1 | unter 6 % |

Die LLM-Daten liegen näher an den Prompt-Zeilen als neue echte Zeilen, kopieren aber deutlich weniger als SMOTE. Der grobe Indikator für Nähe zum Holdout ohne Nähe zum Prompt liegt in Adult für S+ nicht über S0 (0,061 gegen 0,070). Das spricht nicht für eine namensspezifische Memorisierung. Die Prüfung mit dem Modell selbst (A6) steht aus.

### A5: Zweiter Evaluator (getuntes Gradient Boosting, 3-fach-CV auf den Trainingsdaten)

| Vergleich | Abstand [95-%-KI] |
|---|---|
| H1-Analogon S+ − S0 | +0,063 [+0,032; +0,093] |
| H3-Analogon S+ − NB | −0,073 [−0,096; −0,049] |

Gleiche Richtungen, der Rückstand zu NB ist sogar größer.

### A7: δ-Sensitivität und Power (Projektschätzer)

- H1 bleibt „relevant positiv“ bis δ = 0,040.
- H3 bleibt „relevant negativ“ nur bis δ = 0,029; bei δ = 0,03 gilt „negativ, Größe offen“.
- H2 ist bei jedem δ inkonklusiv.
- Minimal nachweisbare Effekte bei 80 % Power (≠ 0): H1 0,038, H2 0,087, H3 0,034, Δ_K 0,082, Z_K 0,049.
- Äquivalenz bei δ = 0,02 war für H2 mit 20 Kontexten unerreichbar (halbe TOST-Breite 0,046).
- Für einen Nachweis einer Interaktion von 0,05 bräuchte H2 56 Kontexte.

### A8: Zerlegung und Stichprobengröße

Abbildung `fig_decomposition`: Sie zeigt je Welt die Bedingungen „nur Namen“ (0 Zeilen, explorativ), „Codes + Zeilen“, „Namen + Zeilen“, NB und REAL. Die Kürzung von 500 auf 300 erzeugte Zeilen kostet im Mittel 0,008 (S+) bzw. 0,020 (S0). Der Vergleich mit den Null-Zeilen-Läufen (300 Zeilen) ist damit leicht konservativ.

### A9: Augmentierung (100 echte + 500 synthetische Zeilen, gegen REAL allein)

| Daten | gepoolt (plausibel) |
|---|---|
| S+ | +0,001 [−0,003; +0,006] |
| NB | −0,001 |
| S0 | −0,018 |
| SMOTE | −0,018 |
| Copula je Klasse | −0,009 |
| Copula (SDV-artig) | −0,045 |

In SimKredit-K kostet die Augmentierung mit S+ −0,053 [−0,069; −0,037]. Als Augmentierung liegt S+ gleichauf mit NB (+0,002 [−0,002; +0,007]) und vor SMOTE (+0,020 [+0,014; +0,025]). Den echten Zeilen allein fügt es nichts hinzu.

## Grenzen

- Alles ist nachträglich und explorativ, mit nur einem Modell.
- Die Zerlegung in A10 nimmt einen linearen Zusammenhang auf der Korrelationsskala an. Die Kontrollen (π ≈ 0 für alle nicht-semantischen Generatoren, auch für die stark abschwächende Copula) und Somers' D stützen sie, beweisen sie aber nicht.
- Die explorative Dosis-Wirkung beruht auf 5 Kontexten; bei 10 Zeilen sind 2 von 5 S+-Läufen einklassig.
- Nicht ohne das Modell möglich: Memorisierungsprüfung (A6), klassenbedingte Generierung (E1) und ein wertneutraler Arm (E2).

# Zweite Prüfrunde nach dem Freeze (16. bis 21.11.2026)

Wieder explorativ. B1 bis B9 kommen ohne neue LLM-Läufe aus. Neue Läufe gibt es nur für das Zweitmodell (60 Läufe mit Llama 3.1 8B am 19. und 20.11.2026). Tag `explorativ-2`.

| Datei | Inhalt |
|---|---|
| `b1_b2_checks.py` | Minimalpaar aller 160 Prompts, Datenaufteilung und Leckagen |
| `b3_treue.py`, `b3b_merkmale.py` | Treue jenseits von TSTR: Randverteilungen, auch innerhalb der Positiven; paarweise Zusammenhänge; je Merkmal; Häufung runder Zahlen |
| `b4_b5_zusammenhaenge.py` | Stärke der erzeugten Zusammenhänge relativ zum Prompt, je Welt und Generator; Geschlecht in Adult |
| `b9_holdout_bootstrap.py` | Unsicherheit durch den festen Holdout (200 Resamples) |
| `zweitmodell.py`, `zweitmodell_auswertung.py` | Replikation mit einem zweiten Modell: SimKredit P und K sowie Adult, 10 Kontexte, S+ und S0, also 60 Läufe. Neue Läufe, explorativ. Prompt, Seeds, Parser und Lauf-Schleife des Projekts unverändert. Mit `--probelauf` ohne Modell getestet, inklusive Positivkontrolle (`--verzerrung 0.6`); `--test` prüft das echte Modell vorab mit einem Aufruf je Arm. Ausgabe in `zweitmodell/<name>/`. Gestartet mit `zweitmodell_start.command` (Download mit Commit-Hash, Selbsttest, 60 Läufe unter `caffeinate`, Auswertung; Protokoll in `lauf.log`). Die Auswertung behandelt Ausfälle wie `analyse.py` als fehlend (Differenzen nur über Kontexte mit beiden Armen ok) und meldet ihre Zahl. Sensitivitätsprüfung, weil Llama in einem Teil der Aufrufe bis zum Tokenlimit statt 25 Zeilen schreibt: zusätzlich nur die ersten 25 gültigen Zeilen je Aufruf (Zuordnung über die `.jsonl` des Laufs) und als Kontrolle zufällige Teilmengen gleicher Zeilenzahl (Mittel über 10 Ziehungen). |
| `zweitmodell_diagnose.py` | Datenprüfung der Zweitmodell-Läufe neben Qwen: Kopien von Prompt-Zeilen, Werte außerhalb des Bereichs im Pool, S+ − S0 ohne Kopien (wie S5); Ausgabe `zweitmodell/<name>/diagnose.csv` (Sekunden) |
| `figures.py` | zusätzlich `fig_ratio`: Asymmetrie P gegen K je Generator |

## Ergebnisse

**B1 Minimalpaar.** Alle 160 Prompt-Paare unterscheiden sich nur in den Namen, geprüft mit `pruefe_minimalpaar` des Projekts. Der Prompt enthält keine Beschreibung der Domäne. Die Kategorienlisten zeigen nur die im Prompt beobachteten Kategorien und enthalten damit dieselbe Information, die NB bekommt. Der S+-Prompt ist 1,4- bis 2,5-mal so lang (Adult: 7 763 gegen 3 164 Zeichen). Das gehört zur Manipulation selbst, sollte aber erwähnt werden.

**B2 Aufteilung.**
- Holdout und Pool sind in allen Welten disjunkt, und die Kontexte stammen nur aus dem Pool.
- Adult- und OSI-Kontexte sind exakt auf 25 % bzw. 15 % Prävalenz geschichtet; SimKredit schwankt zwischen 9 und 23 %.
- P und K haben identische Zeilen in identischer Reihenfolge; die Labels stimmen zu 76,2 % überein.
- Kontexte überlappen im Mittel in 0,1 bis 1,1 Zeilen.

**B3 Treue jenseits von TSTR** (Mittel über 20 Kontexte; Randverteilung = mittlere TV- bzw. KS-Distanz zum Holdout):

| Welt | 500 neue echte Zeilen | Prompt (100) | NB | Copula je Klasse | SMOTE | S+ | S0 |
|---|---|---|---|---|---|---|---|
| Adult | 0,033 | 0,076 | 0,101 | 0,084 | 0,154 | 0,180 | 0,262 |
| OSI | 0,034 | 0,070 | 0,096 | 0,085 | 0,108 | 0,310 | 0,322 |
| SimKredit-P | 0,031 | 0,065 | 0,072 | 0,074 | 0,099 | 0,167 | 0,187 |
| SimKredit-K | 0,029 | 0,065 | 0,064 | 0,073 | 0,101 | 0,166 | 0,183 |

- Die LLM-Daten verzerren die Randverteilungen deutlich stärker als alle einfachen Generatoren und stärker als die 100 Prompt-Zeilen selbst.
- Am stärksten betroffen sind die numerischen Merkmale in OSI (KS 0,36–0,46) und `education`/`occupation` in Adult.
- `hours-per-week` ist bei S+ zu 88 % ein Vielfaches von 10, im Holdout zu 70 %.
- Bei den paarweisen Zusammenhängen liegt das LLM auf dem Niveau der Baselines: Adult 0,044 gegen 0,041, OSI 0,075 gegen 0,073, SimKredit 0,11 gegen 0,09.

**B4/B5 Stärke der erzeugten Zusammenhänge relativ zum Prompt** (Alltagsrichtung, Mittel über die 7 Zusammenhänge; 1 = wie der Prompt):

| Generator | Adult | OSI | SimKredit-P | SimKredit-K |
|---|---|---|---|---|
| S+ | 1,30 [1,18; 1,42] | 0,71 [0,57; 0,83] | **1,37 [1,14; 1,60]** | **0,26 [0,11; 0,41]** |
| S0 | 0,60 | 0,53 | 0,40 | 0,07 |
| NB | 0,81 | 0,96 | 0,92 | 0,91 |
| SMOTE | 1,36 | 1,10 | 1,14 | 1,10 |
| Copula je Klasse | 0,99 | 1,00 | 0,96 | 0,95 |

- Ohne Vorwissen ist das Verhältnis in P und K gleich, wie bei NB, SMOTE und Copula.
- S+ überzeichnet in P und dämpft in K. Das ist der anschaulichste Beleg für den Prior-Zug (Abbildung `fig_ratio`).

**Geschlecht in Adult** (20 Kontexte):

| | Einkommenslücke Männer − Frauen | Korrelation Geschlecht–Familienstand | Korrelation Geschlecht–Stunden |
|---|---|---|---|
| Prompt | +0,178 [+0,146; +0,208] | 0,42 | 0,22 |
| S+ | −0,016 [−0,063; +0,025] | 0,05 | 0,07 |
| S0 | +0,122 [+0,008; +0,223] | 0,13 | 0,07 |

- S+ löscht die Lücke aus den Prompt-Zeilen (−0,194 [−0,239; −0,150]) und entkoppelt das Geschlecht von den übrigen Merkmalen.
- Bildungs-, Berufs- und Stundenzusammenhänge überzeichnet S+ dagegen.
- Ohne Daten erzeugt S+ den Geschlechterzusammenhang durchaus (r = 0,236).
- Das ist für Fairness-Analysen mit synthetischen Daten relevant. Ein Modell, explorativ, kein Mechanismus belegt.

**B9 Fester Holdout.** Zieht man den Holdout neu (200 Resamples), streut H1 um 0,0020 und H3 um 0,0021. Das sind 2 % bzw. 4 % der Gesamtvarianz neben dem berichteten SE (0,0129 bzw. 0,0104). Die Intervalle würden um etwa 1 % bzw. 2 % breiter. Vernachlässigbar.

**Validierung der Zerlegung aus A10 mit dem Ersatzmodell des Projekts.**
- Ohne eingebauten Prior: π(S+) = π(S0) = +0,006.
- Mit Alltagsregel unter S+ (`verzerrung = 0.6`): π(S+) = +0,137 [+0,126; +0,149], π(S0) = +0,006.
- Die Zerlegung findet also einen bekannten Prior und erfindet keinen.

**Generierungseinstellungen.**
- Temperatur 0,7, top_p 0,8, top_k 20 entsprechen der Empfehlung von Qwen für den Modus ohne Thinking.
- Die für quantisierte Modelle zusätzlich empfohlene Presence Penalty (1,5) wurde nicht gesetzt. Für Duplikate (Adult-S0 20 %) ist das eine mögliche Mitursache.

**Zweitmodell: Llama 3.1 8B Instruct** (`mlx-community/Llama-3.1-8B-Instruct-4bit`, Revision `90215b2`; Tabellen in `zweitmodell/llama31_8b/auswertung.md` und `diagnose.csv`).
- **Umfang:** SimKredit-P, SimKredit-K und Adult, jeweils die ersten 10 Kontexte des Hauptlaufs unter S+ und S0. Das sind 60 Läufe mit 10,4 h Generierung am 19. und 20.11.2026.
- **Wie im Hauptlauf:** Prompt, Seeds, Parser, Lauf-Schleife und Sampling (Temperatur 0,7, top_p 0,8, top_k 20, höchstens 1600 Tokens). Das Sampling ist die Empfehlung für Qwen und nicht eigens auf Llama abgestimmt.
- **Läufe:**
  - Alle 60 Läufe erreichten 500 gültige Zeilen. Es gab keine Ausfälle und keine einklassigen Läufe.
  - Die Gültigkeit lag unter S+ bei mindestens 0,99 und unter S0 bei 0,66 bis 1,00; meist fehlten Spalten.
  - Adult-S0 fiel im ersten Selbsttest durch (0 von 24 gültigen Zeilen), im Lauf nicht.
  - Nach 10 Läufen wurde der Lauf unterbrochen und am nächsten Tag fortgesetzt. Der unterbrochene Lauf wurde mit denselben Seeds vollständig neu erzeugt.

Vergleich mit Qwen3-8B auf denselben 10 Kontexten (deshalb weichen die Qwen-Werte von denen über 20 Kontexte ab):

| | Llama 3.1 8B | Qwen3-8B |
|---|---|---|
| S+ − S0 Adult | +0,061 [+0,022; +0,100] | +0,070 [+0,051; +0,090] |
| S+ − S0 SimKredit-P | +0,003 [−0,029; +0,036] | +0,032 [+0,007; +0,057] |
| S+ − S0 SimKredit-K | +0,040 [−0,033; +0,113] | +0,019 [−0,080; +0,119] |
| S+ − NB (P / K / Adult) | −0,084 / −0,159 / −0,082 | −0,023 / −0,205 / −0,021 |
| Zusammenhangsstärke / Prompt unter S+ (P / K / Adult) | 0,44 / 0,20 / 0,53 | 1,57 / 0,17 / 1,36 |
| β unter S+ (SimKredit) | 0,33 [0,23; 0,42] | 0,89 [0,62; 1,17] |
| π unter S+ (SimKredit) | +0,022 [+0,008; +0,036] | +0,120 [+0,092; +0,149] |
| Prävalenz S+ (P / K / Adult) | 1,8 / 1,5 / 12,6 % | 13,1 / 5,1 / 31,2 % |
| Prävalenz S0 (P / K / Adult) | 3,7 / 4,0 / 14,8 % | 20,8 / 19,5 / 39,5 % |

- **Namenseffekt:** In Adult zeigt Llama ihn in ähnlicher Größe wie Qwen, in SimKredit-P nicht. In K ist er bei beiden Modellen nicht von 0 verschieden. Ohne Kopien von Prompt-Zeilen bleibt S+ − S0 in Adult bei +0,061 [+0,025; +0,097].
- **Abstand zu NB:** Beide Modelle liegen in allen drei Welten unter NB, Llama in P und Adult deutlich stärker.
- **Zusammenhänge:** Llama schwächt die Zusammenhänge der Prompt-Zeilen auch unter S+ ab (Verhältnis unter 1), Qwen überzeichnet sie in P und Adult. Llama übernimmt das Muster der Prompt-Zeilen nur zu etwa einem Drittel (β) und zeigt höchstens einen schwachen Prior-Zug (π).
- **Prävalenz:** Llama erzeugt deutlich zu wenige Positive; in den Prompt-Zeilen sind es 18,2 / 17,1 / 25 %. Das drückt den AUROC, einklassige Läufe gibt es trotzdem nicht.
- **Geschlecht in Adult:** Die Einkommenslücke verschwindet unter S+ auch bei Llama, sie beträgt +0,021 [−0,032; +0,074] gegenüber +0,187 in den Prompt-Zeilen.
- **Datenqualität:**
  - Bis zu 3 % der Zeilen enthalten Werte außerhalb des Bereichs im Pool, zum Beispiel Alter 13 oder ein Einkommen von 120 €. Bei Qwen sind es in SimKredit 0 %. Der Parser des Projekts prüft für beide Modelle keine Bereiche.
  - In Adult-S+ sind 5,9 % der Zeilen exakte Kopien von Prompt-Zeilen (Qwen 0,7 %).
- **Sensitivität:**
  - Etwa 20 % der S+-Aufrufe schreiben bis zum Tokenlimit statt 25 Zeilen, unter S0 höchstens 3,4 %.
  - Mit nur den ersten 25 gültigen Zeilen je Aufruf bleiben unter S+ 347 / 346 / 390 Zeilen je Lauf.
  - AUROC und S+ − S0 ändern sich dadurch um höchstens 0,011.
  - Die Zusammenhangsstärke unter S+ steigt leicht (Adult 0,53 auf 0,60, Kontrolle mit gleicher Zeilenzahl 0,53). Die Aussagen bleiben gleich.
- **Einordnung:** ein weiteres Modell, 10 Kontexte, explorativ. Die Replikation stützt den Namenseffekt in Adult. Den Prior-Zug aus B4/B5 und A10 zeigt Llama kaum.
