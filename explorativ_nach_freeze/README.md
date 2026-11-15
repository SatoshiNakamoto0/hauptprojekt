# Explorative Zusatzanalysen nach dem Freeze

Stand: 15.11.2026. Alle Analysen sind **nachträglich und explorativ**. Sie berichten Schätzer mit 95-%-Konfidenzintervall und enthalten keine Tests. Es gab **keine neuen LLM-Läufe**. Grundlage sind die 160 Hauptläufe, die Kontexte, Pools und Holdouts in `daten/` sowie `ergebnisse/messwerte.csv`. Die konfirmatorische Auswertung (Tag `freeze`) bleibt unangetastet. Für das Repository gehört dieser Ordner unter einen eigenen Tag, zum Beispiel `explorativ-1`, mit einem Eintrag in `AENDERUNGEN.md`, Teil B.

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
