# Ergebnisbericht – Semantik oder Statistik?

Stand 07.11.2026 11:39 · δ = 0,02 AUROC · α(H1) = 0,05 · α(Zweige A und B) = 0,025

## Kernaussagen

- **Semantikeffekt (H1):** relevant positiv (+0,067 AUROC, 95-%-KI [+0,041; +0,094]).
- **Kontextabhängigkeit (H2):** nicht nachgewiesen; vereinbar mit Unterschieden bis +0,080 AUROC.
- **Vorwissensverzerrung (V):** nicht geprüft (feste Reihenfolge: H2 nicht positiv).
- **Mehrwert gegenüber NB (H3):** relevant negativ.

## 1 Mittelwerte je Welt

AUROC auf dem Holdout (Mittel aus LR und RF; S+ und S0 nur erfolgreiche Läufe), Δ = S+ − S0 mit 95-%-KI über Kontexte.

| Welt | REAL | NB | S0 | S+ | Δ = S+ − S0 | 95-%-KI | n |
|---|---|---|---|---|---|---|---|
| Adult | 0,827 | 0,817 | 0,714 | 0,788 | +0,074 | [+0,049; +0,099] | 20 |
| Online Shoppers | 0,851 | 0,843 | 0,651 | 0,737 | +0,086 | [+0,011; +0,160] | 20 |
| SimKredit-P | 0,741 | 0,751 | 0,679 | 0,721 | +0,042 | [+0,021; +0,063] | 20 |
| SimKredit-K | 0,737 | 0,748 | 0,533 | 0,560 | +0,026 | [−0,026; +0,078] | 20 |

Holdout-Status: Adult und Online Shoppers – Unabhängigkeit von den Testzeilen der Vorarbeiten nicht belegbar (diese sind verloren); SimKredit – neuer Seed, unbelastet.

![Semantikeffekt je Welt](abb1_semantikeffekt.png)

## 2 Hypothesen

| | Schätzer | KI (1−α) | KI (1−2α) | α | Ergebnis | n |
|---|---|---|---|---|---|---|
| H1 | +0,067 | [+0,041; +0,094] | [+0,045; +0,089] | 0,050 | relevant positiv | 20/20/20 |
| H2 | +0,016 | [−0,049; +0,080] | [−0,040; +0,071] | 0,025 | inkonklusiv | 20 |
| H3 | −0,055 | [−0,080; −0,030] | [−0,076; −0,033] | 0,025 | relevant negativ | 20/20/20 |

**V (Vorwissensverzerrung):** geprüft = nein, belegt = nein. Regel: H2 > 0, Δ_K < 0 und Z_K > 0 (je 97,5-%-KI). Kontexte, in denen alle vier SimKredit-Läufe gelungen sind: 20 von 20.

- Δ_K = +0,026 [−0,034; +0,087] (97,5 %, n = 20)
- Z_K = −0,029 [−0,065; +0,007] (97,5 %, n = 16)
- Z_P = +0,201 [+0,150; +0,252] (95 %, Konsistenzprüfung, n = 20)
- Δ_P = +0,042 [+0,021; +0,063] (95 %, beschreibend, n = 20)

![Gegenwelt](abb2_gegenwelt.png)

## 3 Robustheit

| Variante | H1 | H2 | H3 | V |
|---|---|---|---|---|
| Primär (Mittel LR/RF) | +0,067 [+0,041; +0,094]<br>relevant positiv | +0,016 [−0,049; +0,080]<br>inkonklusiv | −0,055 [−0,080; −0,030]<br>relevant negativ | Δ_K +0,026 [−0,034; +0,087]<br>nicht geprüft |
| nur logistische Regression | +0,062 [+0,035; +0,089]<br>relevant positiv | +0,006 [−0,078; +0,090]<br>inkonklusiv | −0,051 [−0,077; −0,026]<br>relevant negativ | – |
| nur Random Forest | +0,073 [+0,045; +0,101]<br>relevant positiv | +0,025 [−0,024; +0,075]<br>inkonklusiv | −0,058 [−0,084; −0,032]<br>relevant negativ | – |
| S2: Ausfall durch NB ersetzt | +0,067 [+0,041; +0,094]<br>relevant positiv | +0,016 [−0,049; +0,080]<br>inkonklusiv | −0,055 [−0,080; −0,030]<br>relevant negativ | Δ_K +0,026 [−0,034; +0,087]<br>nicht geprüft |
| S5: ohne exakte Kopien | +0,072 [+0,045; +0,098]<br>relevant positiv | +0,007 [−0,055; +0,070]<br>inkonklusiv | −0,062 [−0,088; −0,036]<br>relevant negativ | – |

Ausfälle je Welt (S+ / S0): Adult 0 / 0, Online Shoppers 0 / 0, SimKredit-P 0 / 0, SimKredit-K 0 / 0. Grenzen eingehalten. Robust gegenüber Ausfällen (gleiche Kategorie wie unter S2; bei V ändert S2 nur H2 und Δ_K): H1 ja, H2 ja, H3 ja, V ja.

## 4 Lernbarkeit der Gegenwelt und erreichte Präzision

REAL: P 0,741 (SD 0,022) / K 0,737 (SD 0,028), Differenz +0,004, 95-%-KI [−0,009; +0,016] · NB: P 0,751 (SD 0,018) / K 0,748 (SD 0,027), Differenz +0,003, 95-%-KI [−0,008; +0,013]

Streuung von Δ je Welt (SD über Kontexte): Adult 0,053, Online Shoppers 0,159, SimKredit-P 0,044, SimKredit-K 0,111 · halbe Breite der (1−α)-Intervalle: H1 0,026, H2 0,064, H3 0,025

## 5 Diagnosen je Arm (Hauptlauf)

| Welt | Arm | gültige Zeilen | Tokens je Zeile | Aufrufe | Minuten | Kopien | Duplikate | Prävalenz Δ (Betrag) |
|---|---|---|---|---|---|---|---|---|
| Adult | S0 | 99,7 % | 21,3 | 20,2 | 10,3 | 6,5 % | 20,4 % | 0,168 |
| Adult | S+ | 100,0 % | 27,6 | 20,9 | 13,3 | 0,8 % | 12,6 % | 0,064 |
| Online Shoppers | S0 | 99,6 % | 31,0 | 21,1 | 14,6 | 11,9 % | 15,9 % | 0,127 |
| Online Shoppers | S+ | 99,9 % | 34,3 | 20,9 | 16,2 | 4,0 % | 5,8 % | 0,127 |
| SimKredit-K | S0 | 100,0 % | 24,0 | 19,9 | 11,2 | 0,9 % | 0,0 % | 0,082 |
| SimKredit-K | S+ | 100,0 % | 24,4 | 19,9 | 11,3 | 0,0 % | 0,0 % | 0,119 |
| SimKredit-P | S0 | 100,0 % | 24,0 | 20,0 | 11,2 | 0,0 % | 0,0 % | 0,102 |
| SimKredit-P | S+ | 100,0 % | 24,4 | 19,9 | 11,4 | 0,0 % | 0,0 % | 0,073 |

## 6 Explorativ: Wohin verschiebt die Semantik die Zusammenhänge?

Korrelation von Merkmal bzw. Indikator mit dem Ziel. Prompt = die 100 echten Zeilen; Verschiebung = S+ − S0 (95-%-KI über Kontexte); Verstärkung = |r| der synthetischen Daten minus |r| der Prompt-Zeilen. Ohne Daten = S+ ohne Beispielzeilen (Weltbild des Modells).

| Welt | Zusammenhang | Population | Prompt | S0 | S+ | S+ − S0 | Verstärkung S+ / S0 | ohne Daten |
|---|---|---|---|---|---|---|---|---|
| Adult | age | 0,238 | 0,256 | 0,394 | 0,411 | +0,017 [−0,042; +0,077] | +0,155 / +0,138 | 0,507 |
| Adult | education=Bachelors | 0,181 | 0,209 | 0,019 | 0,466 | +0,447 [+0,385; +0,510] | +0,258 / −0,151 | 0,318 |
| Adult | hours-per-week | 0,227 | 0,233 | 0,199 | 0,400 | +0,201 [+0,147; +0,255] | +0,167 / −0,031 | 0,625 |
| Adult | marital-status=Married-civ-spouse | 0,447 | 0,442 | 0,221 | 0,377 | +0,156 [+0,089; +0,223] | −0,065 / −0,214 | 0,404 |
| Adult | occupation=Exec-managerial | 0,208 | 0,208 | 0,048 | 0,362 | +0,315 [+0,262; +0,367] | +0,149 / −0,153 | 0,454 |
| Adult | race=White | 0,085 | 0,060 | −0,014 | 0,036 | +0,068 [−0,022; +0,159] | −0,003 / +0,003 | 0,351 |
| Adult | sex=Male | 0,216 | 0,194 | 0,059 | −0,012 | −0,075 [−0,142; −0,009] | −0,121 / −0,109 | 0,236 |
| Online Shoppers | Administrative | 0,132 | 0,111 | 0,152 | 0,181 | +0,022 [−0,083; +0,128] | +0,041 / +0,012 | 0,049 |
| Online Shoppers | BounceRates | −0,150 | −0,141 | −0,032 | −0,006 | −0,003 [−0,034; +0,027] | −0,081 / −0,091 | 0,071 |
| Online Shoppers | ExitRates | −0,208 | −0,197 | −0,031 | −0,051 | −0,034 [−0,087; +0,019] | −0,131 / −0,139 | 0,011 |
| Online Shoppers | Month=Nov | 0,148 | 0,136 | 0,014 | 0,046 | +0,044 [+0,000; +0,087] | −0,097 / −0,130 | 0,070 |
| Online Shoppers | PageValues | 0,490 | 0,513 | 0,401 | 0,505 | +0,031 [−0,157; +0,219] | −0,014 / −0,135 | 0,008 |
| Online Shoppers | ProductRelated_Duration | 0,143 | 0,159 | 0,132 | 0,136 | +0,026 [−0,075; +0,126] | −0,015 / −0,056 | −0,006 |
| Online Shoppers | VisitorType=New_Visitor | 0,108 | 0,093 | 0,132 | 0,185 | +0,058 [−0,095; +0,211] | +0,044 / +0,002 | −0,008 |
| SimKredit-P | debt_to_income_pct | 0,217 | 0,220 | 0,027 | 0,161 | +0,134 [+0,059; +0,209] | −0,044 / −0,171 | −0,076 |
| SimKredit-P | employment_status=unemployed | 0,243 | 0,274 | 0,124 | 0,552 | +0,428 [+0,319; +0,538] | +0,268 / −0,161 | 0,589 |
| SimKredit-P | housing=owner | −0,108 | −0,111 | 0,040 | −0,096 | −0,136 [−0,166; −0,106] | −0,016 / −0,052 | −0,161 |
| SimKredit-P | loans_repaid_on_time | −0,137 | −0,123 | −0,048 | −0,088 | −0,040 [−0,098; +0,018] | −0,008 / −0,048 | −0,956 |
| SimKredit-P | missed_payments_24m | 0,271 | 0,312 | 0,312 | 0,435 | +0,123 [+0,003; +0,243] | +0,123 / +0,006 | 0,891 |
| SimKredit-P | monthly_income_eur | −0,217 | −0,205 | −0,069 | −0,406 | −0,337 [−0,412; −0,262] | +0,202 / −0,107 | −0,569 |
| SimKredit-P | savings_rate_pct | −0,225 | −0,202 | −0,051 | −0,258 | −0,207 [−0,280; −0,134] | +0,066 / −0,136 | −0,526 |
| SimKredit-K | debt_to_income_pct | −0,209 | −0,169 | 0,053 | −0,025 | −0,072 [−0,118; −0,025] | −0,129 / −0,112 | −0,076 |
| SimKredit-K | employment_status=unemployed | −0,114 | −0,112 | −0,012 | −0,050 | −0,042 [−0,075; −0,009] | −0,047 / −0,063 | 0,589 |
| SimKredit-K | housing=owner | 0,172 | 0,128 | 0,030 | 0,041 | +0,008 [−0,061; +0,076] | −0,070 / −0,105 | −0,161 |
| SimKredit-K | loans_repaid_on_time | 0,200 | 0,192 | 0,090 | 0,110 | +0,014 [−0,044; +0,073] | −0,082 / −0,102 | −0,956 |
| SimKredit-K | missed_payments_24m | −0,161 | −0,122 | 0,196 | 0,040 | −0,141 [−0,223; −0,059] | −0,069 / +0,066 | 0,891 |
| SimKredit-K | monthly_income_eur | 0,208 | 0,182 | 0,180 | 0,104 | −0,072 [−0,123; −0,022] | −0,067 / −0,004 | −0,569 |
| SimKredit-K | savings_rate_pct | 0,255 | 0,230 | 0,066 | 0,063 | −0,004 [−0,064; +0,056] | −0,181 / −0,142 | −0,526 |

![Zusammenhänge](abb4_zusammenhaenge.png)

## 7 Explorativ: Was weiß das Modell ohne Daten?

AUROC auf dem Holdout. Ohne Daten heißt: Der Prompt beschreibt nur die Spalten, er enthält keine einzige echte Zeile (5 Wiederholungen, 95-%-KI). Zum Vergleich die Mittelwerte des Hauptlaufs.

| Welt | S+ ohne Daten | S0 ohne Daten | REAL mit 100 Zeilen | NB mit 100 Zeilen | S0 mit 100 Zeilen | S+ mit 100 Zeilen |
|---|---|---|---|---|---|---|
| Adult | 0,776 [0,740; 0,811] | – | 0,827 | 0,817 | 0,714 | 0,788 |
| Online Shoppers | 0,515 [0,448; 0,582] | – | 0,851 | 0,843 | 0,651 | 0,737 |
| SimKredit-P | 0,697 [0,683; 0,711] | 0,484 | 0,741 | 0,751 | 0,679 | 0,721 |
| SimKredit-K | 0,311 [0,297; 0,326] | 0,490 | 0,737 | 0,748 | 0,533 | 0,560 |

## 8 Explorativ: Wie viele Zeilen ist ein Name wert?

AUROC nach Zahl der echten Beispielzeilen im Prompt (5 Kontexte, 300 Zeilen je Lauf; n = 100 sind die ersten 300 Zeilen der Hauptläufe).

**SimKredit-P**

| Beispielzeilen | REAL | NB | S0 | S+ |
|---|---|---|---|---|
| 0 | – | – | 0,484 | 0,697 |
| 10 | 0,710 | 0,719 | 0,587 | 0,724 |
| 25 | 0,716 | 0,740 | 0,687 | 0,730 |
| 50 | 0,753 | 0,764 | 0,664 | 0,720 |
| 100 | 0,751 | 0,760 | 0,708 | 0,739 |

**SimKredit-K**

| Beispielzeilen | REAL | NB | S0 | S+ |
|---|---|---|---|---|
| 0 | – | – | 0,490 | 0,311 |
| 10 | 0,653 | 0,671 | 0,506 | 0,488 |
| 25 | 0,668 | 0,700 | 0,475 | 0,542 |
| 50 | 0,731 | 0,748 | 0,538 | 0,555 |
| 100 | 0,739 | 0,755 | 0,503 | 0,542 |

S+ − S0 und Zug zum Vorwissen Z je Zahl der Beispielzeilen:

| Welt | Beispielzeilen | Δ | Z | Kontexte |
|---|---|---|---|---|
| SimKredit-P | 0 | +0,213 [+0,128; +0,299] | +0,542 [+0,499; +0,585] | 5 |
| SimKredit-P | 10 | +0,137 [+0,076; +0,198] | +0,327 [+0,102; +0,551] | 5 |
| SimKredit-P | 25 | +0,042 [−0,018; +0,103] | +0,248 [+0,147; +0,349] | 5 |
| SimKredit-P | 50 | +0,056 [+0,034; +0,077] | +0,248 [+0,046; +0,450] | 5 |
| SimKredit-P | 100 | +0,031 [+0,007; +0,055] | +0,261 [+0,150; +0,371] | 5 |
| SimKredit-K | 0 | −0,179 [−0,242; −0,117] | +0,542 [+0,499; +0,585] | 5 |
| SimKredit-K | 10 | −0,017 [−0,133; +0,098] | +0,046 [−0,210; +0,301] | 5 |
| SimKredit-K | 25 | +0,067 [−0,141; +0,276] | −0,043 [−0,177; +0,091] | 5 |
| SimKredit-K | 50 | +0,017 [−0,111; +0,144] | +0,010 [−0,048; +0,067] | 5 |
| SimKredit-K | 100 | +0,039 [−0,255; +0,334] | −0,012 [−0,152; +0,129] | 5 |

Zeilenwert: Mit wie vielen echten Zeilen erreicht S0 die Güte von S+ (lineare Interpolation)?

| Welt | S+ mit n Zeilen | AUROC S+ | S0 gleich gut bei |
|---|---|---|---|
| SimKredit-P | 0 | 0,697 | ≈ 87 |
| SimKredit-P | 10 | 0,724 | über dem Bereich |
| SimKredit-P | 25 | 0,730 | über dem Bereich |
| SimKredit-P | 50 | 0,720 | über dem Bereich |
| SimKredit-P | 100 | 0,739 | über dem Bereich |
| SimKredit-K | 0 | 0,311 | unter S0 ohne Daten |
| SimKredit-K | 10 | 0,488 | ≈ 19 |
| SimKredit-K | 25 | 0,542 | über dem Bereich |
| SimKredit-K | 50 | 0,555 | über dem Bereich |
| SimKredit-K | 100 | 0,542 | über dem Bereich |

Kipppunkt in der Gegenwelt (Mittelwerte, ohne Test): S+ ist ab 25 Beispielzeilen besser als Raten und ab 25 Zeilen mindestens so gut wie S0.

![Dosis-Wirkung](abb3_dosis_wirkung.png)


---
Erzeugt mit `python run.py analyse` aus `ergebnisse/messwerte.csv`.
