# Änderungen gegenüber dem Konzept

Unverändert bleiben Forschungsfrage, Hypothesen (H1, H2 → V, H3), Outcome (TSTR-AUROC, Mittel aus LR und RF),
δ = 0,02, α-Aufteilung, die vier Welten, die Arme S+ und S0, 100 Beispielzeilen, 500 Zeilen je Lauf, 20 Kontexte
je Welt, Modell, Sampling-Parameter, Prompt und Ausfallregeln. Geändert wurde, was keine Aussage trägt oder nicht
mehr umsetzbar ist; präzisiert wurde, was das Konzept offenlässt. Neu ist ein explorativer Teil.

## A Gestrichen, vereinfacht oder präzisiert (vor dem Freeze)

| Bereich | Konzept | jetzt | Begründung |
|---|---|---|---|
| Pilot | Bank Marketing (4 Kontexte mit TSTR) und ein Trockenlauf je Welt | 2 Pilotkontexte je Hauptwelt (16 Läufe), ohne Testdaten; Kriterien unverändert (≥ 15/16, Arme ±1, Laufzeit ≤ 60 h, sonst R = 15) | Der Pilot prüft Technik und Laufzeit. Die Präzision wird ohnehin aus den Hauptdaten berichtet (Power nur als Szenario). Ein fünfter Datensatz trägt dazu nichts bei. |
| Holdout-Unabhängigkeit | Abgleich mit exportierten Testzeilen der Vorarbeiten | Holdout aus festem Seed; Status für Adult und Online Shoppers: „Unabhängigkeit nicht belegbar“, offen in der Arbeit | Die Testzeilen der Vorarbeiten sind nicht mehr vorhanden. Das Risiko ist gering: Keine Entscheidung dieser Studie beruht auf diesen Holdouts, und alle Hypothesen sind Kontraste auf demselben Holdout. SimKredit (neuer Seed) ist vollständig unbelastet. |
| Freeze | FREEZE.json mit Hashes von Konfiguration, Code, Manifesten, Modell und Umgebung | Git-Commit mit Tag `freeze`, `requirements.lock`, Modellversion in `REVISION`; jeder Lauf protokolliert das Modell | Gleiche Nachweiskraft mit Standardwerkzeugen. |
| Protokoll je Aufruf | Prompt-Hash, Seed, Rohantwort, Parse-Status mit Ablehnungsgrund, Tokens, Laufzeit und Speicher (Kap. 6, Nr. 9) | wie im Konzept, ohne Prompt-Hash | Der Prompt ergibt sich eindeutig aus Code, `config.yaml` und `daten/`; `python run.py prompt` zeigt ihn an. |
| Freigabekriterien G1–G6 | eigene Prüfmaschinerie | Pilotbericht (G1, G2), Prüfung aller Prompt-Paare bei `daten` (G3), Selbsttest und Tests (G4, G5), Sperre der Bewertung bis zum Ende des Hauptlaufs (G6) | Inhalt bleibt, eigene Infrastruktur entfällt. |
| NULL-Referenz | 10 Ziehungen je Kontext | entfällt | Reine Diagnose ohne Hypothese. Die Rolle „Generator ohne Information“ übernimmt S0 ohne Beispielzeilen im explorativen Teil. |
| Diagnosen | D1–D7 | D1 (Gültigkeit, Tokens, Aufrufe), D2 (exakte Kopien, Duplikate), D3 (Prävalenz), D5a (Zusammenhänge mit Zug Z) | Gestrichen: Beinahe-Kopien, D4 (Annäherung an die Population), D5b (LR-Projektion, nur Arbeitsmodell), D6 (keine Nullerwartung), D7 (Zufallstreffer bei groben Merkmalen nicht von Erinnerung zu trennen). |
| Sensitivitäten | S1–S6 | S2 (Ausfall → NB), S3 (LR und RF getrennt), S5 (ohne exakte Kopien) | Gestrichen: S1 (hypothetisches 0,5-Szenario), S4 (Average Precision), S6 (Bootstrap statt t-Intervall). |
| Sekundäre Outcomes | AUPRC, AUROC je Lerner, Erfolgsquote (Kap. 8) | AUROC je Lerner (S3) und Erfolgsquote (D1); AUPRC entfällt | Mit S4 entfällt die einzige vorab festgelegte Verwendung; keine Hypothese stützt sich auf AUPRC. |
| Fortsetzen nach Abbruch | mitten im Lauf | fertige Läufe werden übersprungen, ein abgebrochener Lauf beginnt neu | Gleiche Seeds ergeben dasselbe Ergebnis; verloren geht höchstens ein Lauf (≈ 15 min). |
| Präfix-Cache | trim, copy, none, auto | trim, sonst ohne Cache | Der Selbsttest prüft den Rückschnitt über den Determinismus. |
| Umfang des Codes | 24 Module, 7 Testdateien, 3 Konfigurationsdateien | 5 Module, 1 Testdatei, 1 Konfiguration | Überblick und Nachvollziehbarkeit. |
| S0-Codes | feste Tabelle (Anhang B, Seed 20261011) | je Spalte zufällig aus Seed 20261011 gezogen, ohne Fixpunkt: kein Code entspricht der alphabetischen Position seiner Kategorie (`daten/s0_codes.csv`) | Die Codes sollen die echten Namen auch nicht über deren alphabetische Reihenfolge verraten; die feste Tabelle hatte Fixpunkte (etwa sex: Female c1, Male c2). |
| Gültige Zeile | endliche Zahlen | endliche Zahlen mit Betrag unter 10³⁸, sonst ungültig (Grund „zahl“); für beide Arme gleich | Größere Werte kann der Random Forest (float32) nicht verarbeiten; `bewerten` bräche sonst nach dem Hauptlauf ab. Kein Clipping: Die Zeile wird verworfen, nicht verändert. |
| S2 für V | S2 ersetzt einen Ausfall durch Ū(NB) des Kontexts; wie V unter S2 entsteht, ist offen | V auch unter S2: H2, Δ_P und Δ_K mit NB-Ersatz über alle Kontexte; Z_K und Z_P wie primär (Kontexte, in denen alle vier SimKredit-Läufe gelungen sind). S2 verändert bei V also die Bedingungen H2 > 0 und Δ_K < 0. Der Bericht zeigt je Aussage (H1–H3, V), ob Primäranalyse und S2 dieselbe Kategorie ergeben (für V: belegt, eingeschränkt belegt, nicht belegt, nicht geprüft); bei überschrittenen Ausfallgrenzen ersetzt er abweichende Aussagen durch „keine Aussage“ mit beiden Kategorien | Die Ausfallregel (Aussagen nur, wo Primäranalyse und S2 übereinstimmen) braucht für V einen S2-Wert. Z misst die Verschiebung von S0 zu S+ zwischen zwei gelungenen LLM-Läufen; ein NB-Ersatz ist dafür nicht möglich. Z bleibt auf denselben Kontexten wie primär, damit S2 bei V allein den NB-Ersatz prüft. |
| OSI-Monatsnamen | Kategorien wie im UCI-Datensatz | „June“ heißt „Jun“ wie die übrigen neun Monate (Feb, Mar, … Dec) | Im Pilot schrieb Qwen unter S+ statt „June“ durchweg „Jun“; der Parser verwarf diese Zeilen (79 Zeilen, 13 % in `osi/ctx01_splus`, nur S+). 18 von 20 OSI-Hauptkontexten enthalten Juni-Zeilen; ohne Änderung fielen in S+ systematisch die Juni-Zeilen weg. Holdout, Kontexte und S0-Codes bleiben unverändert (gleiche Sortierstelle, weiter `c1`). Der Pilot wurde nicht wiederholt: G1 und G2 waren mit Abstand erfüllt (16/16, 33,6 h), und die Änderung betrifft nur die Beschriftung im S+-Prompt. |

## B Neu: explorativer Teil

Läuft nach dem Hauptlauf und ändert an der konfirmatorischen Auswertung nichts. Berichtet werden nur Schätzer mit
95-%-Konfidenzintervall, ohne Tests. Zusätzliche Rechenzeit: etwa 11 Stunden (80 Läufe à 300 Zeilen).

| Teil | Frage | Umsetzung |
|---|---|---|
| E1 Ohne Daten | Was weiß das Modell, bevor es eine einzige echte Zeile sieht? Wie brauchbar sind Daten aus reinem Vorwissen? | S+ ohne Beispielzeilen für Adult, Online Shoppers und SimKredit (5 Wiederholungen); SimKredit zusätzlich S0 als Generator ohne jede Information. Erwartung: in K schlechter als Raten. |
| E2 Dosis-Wirkung | Ab wie vielen Zeilen übertönen die Daten das Vorwissen? Wie viele echte Zeilen ist ein Spaltenname wert? | SimKredit P und K mit 0, 10, 25, 50 und 100 Beispielzeilen (geschachtelte Teilmengen der ersten 5 Hauptkontexte; 100 = Hauptlauf), S+ und S0, dazu REAL und NB. Kennzahlen: Lernkurven, Kipppunkt in K, „Zeilenwert“ der Namen. |
| E3 Zusammenhänge | Wohin schiebt die Semantik einzelne Merkmal-Ziel-Zusammenhänge – verstärkt S+ etwa die Einkommenslücke nach Geschlecht in Adult? | Keine zusätzlichen Läufe: Korrelation je Merkmal in Population, Prompt-Zeilen, S0 und S+ sowie die Verschiebung S+ − S0. |

## C Abweichungen nach dem Freeze

Code, Konfiguration, Läufe und konfirmatorische Auswertung unverändert. Nachträglich ergänzt am 15.11.2026, explorativ und ohne neue LLM-Läufe: Ordner explorativ_nach_freeze/ mit weiteren Baselines (SMOTE, Gauß-Copula), Zerlegung des Rückstands nach Prävalenz, zweitem Evaluator, Augmentierung, Abstandsanalyse sowie Zerlegung von Datentreue und Prior-Zug; Ergebnisse im dortigen README. Hinweise: Der „Zeilenwert“ in ergebnisse/bericht.md (≈ 87 für P, ≈ 19 für K) ist nicht belastbar, weil er auf einer flachen bzw. nicht monotonen S0-Kurve interpoliert ist. Der Hauptlauf dauerte 33,2 h, nicht ≈ 44 h. Tag `explorativ-1`.

Zweite Runde, ergänzt vom 16. bis 21.11.2026, explorativ, Tag `explorativ-2`:
- **Ohne neue LLM-Läufe (B1 bis B9):** Minimalpaar der Prompts und Datenaufteilung, Treue jenseits von TSTR, Stärke der erzeugten Zusammenhänge relativ zum Prompt, Geschlecht in Adult und Unsicherheit durch den festen Holdout.
- **Mit neuen LLM-Läufen, als einzige Ausnahme:** Replikation mit einem zweiten Modell (Llama 3.1 8B Instruct, 4 Bit, MLX, Revision 90215b2). Dazu kamen 60 Läufe am 19. und 20.11.2026: SimKredit-P, SimKredit-K und Adult, je 10 Kontexte unter S+ und S0.
  - Prompt, Seeds, Parser, Sampling und Lauf-Schleife sind wie im Hauptlauf.
  - Die Ausgabe liegt nur in explorativ_nach_freeze/zweitmodell/. Die Läufe in laeufe/ und die konfirmatorischen Ergebnisse sind unverändert.

Ergebnisse im README von explorativ_nach_freeze/.
