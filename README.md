# Semantics or Statistics? – Main Project

A local language model (Qwen3-8B, 4-bit, via MLX) generates 500 synthetic rows from 100 real table rows – once with the
real column and category names (**S+**), once with opaque codes (**S0**), a one-to-one recoding of all names; the
prompts are otherwise identical except for the order of the category options, which both arms sort by the
displayed name (alphabetically under S+, by code number under S0; A14 in `explorativ_nach_freeze/README.md`).
We measure how well a model trained on these rows performs on real test data (TSTR
AUROC). A simulated credit world with reversed relationships (**SimKredit-K**, called SimCredit-C in the paper) shows
whether the model imposes its prior knowledge against the data. The study follows the pre-specified concept with the
changes listed in [`AENDERUNGEN.md`](AENDERUNGEN.md).

| File | Purpose |
|---|---|
| `config.yaml` | all parameters (worlds, seeds, model, analysis, exploratory part) |
| `run.py` | entry point: `python run.py <step>` |
| `daten.py` | load data sets, simulate SimKredit, fix holdout and contexts |
| `generierung.py` | prompts under S+ and S0, Qwen via MLX, parser, runs, self-test, pilot report |
| `bewertung.py` | TSTR (logistic regression, random forest), references NB and REAL, diagnostics |
| `analyse.py` | hypotheses H1, H2 → V, H3, robustness, exploratory part, report and figures |
| `tests.py` | checks without the model (minimal pair, invariance, positive control, resuming, MLX logic, G5 analysis code) |

The pre-specified code keeps its original German identifiers, comments and file names, so that it stays identical to
the state at the Git tag `freeze`. Section 8 translates the names.

## 1 Setup

Requirements: Mac with Apple silicon (for MLX), Python 3.12 and Git.

```bash
git clone https://github.com/SatoshiNakamoto0/hauptprojekt.git
cd hauptprojekt
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
```

`requirements.lock` holds the exact package versions of the frozen state (tag `freeze`) and is the environment for
reproducing the paper; `requirements.txt` only gives minimum versions for development. The Python patch version of
the main run was not recorded.

Model at the revision used in the main run (≈ 4.6 GB; every run in `laeufe/haupt/status.csv` records it):

```bash
REV=545dc4251c05440727734bcd94334791f6ab0192
hf download mlx-community/Qwen3-8B-4bit --revision $REV --local-dir models/qwen3-8b-4bit
echo $REV > models/qwen3-8b-4bit/REVISION
```

Tests without the model (about 1–2 minutes): `python -m unittest tests`

`python run.py daten` downloads Adult and Online Shoppers from the UCI archive. If the download fails, place
`adult.data`, `adult.test` and `online_shoppers_intention.csv` from archive.ics.uci.edu in `daten/roh/`.

## 2 Workflow

| # | Step | Command | Duration | Output |
|---|---|---|---|---|
| 1 | Data | `python run.py daten` | 1 min | `daten/`, check of all prompt pairs |
| 2 | Visual check | `python run.py prompt simkredit_k --arm s0` | – | prompt in the terminal |
| 3 | Self-test | `python run.py selbsttest` | 5 min | `ergebnisse/selbsttest.json` |
| 4 | Pilot | `caffeinate -i python run.py pilot` | ≈ 4.5 h | `ergebnisse/pilot.md` |
| 5 | Freeze | see below | – | Git tag `freeze` |
| 6 | Main run | `caffeinate -i python run.py haupt` | 33.2 h (measured) | `laeufe/haupt/` |
| 7 | Exploratory | `caffeinate -i python run.py explorativ` | ≈ 11 h | `laeufe/explorativ/` |
| 8 | Evaluate | `python run.py bewerten` | 10–20 min | `ergebnisse/messwerte.csv` |
| 9 | Analysis | `python run.py analyse` | seconds | `ergebnisse/bericht.md` and figures |

- `python run.py status` shows the progress at any time. Runs can be interrupted with Ctrl-C; the same command
  continues with the next open run.
- `caffeinate -i` keeps the Mac awake during long runs.
- If the pilot projects more than 60 h for 20 contexts, set `kontexte_je_welt: 15` in `config.yaml` and run
  `python run.py daten` again (the first 15 contexts stay the same). With many failures, check the raw texts in
  `laeufe/pilot/<welt>/*.jsonl`. Before repeating the pilot, rename `laeufe/pilot/` (for example to
  `laeufe/pilot_alt/`); otherwise `run.py pilot` skips all finished runs.
- **Freeze** (after the pilot has passed, before the main run):
  ```bash
  .venv/bin/python -m pip freeze > requirements.lock
  git add -A && git commit -m "Freeze: Pilot bestanden" && git tag freeze
  ```
  `python run.py haupt` only starts from a clean Git state and writes the model revision into every run. It checks
  for uncommitted changes, not for the tag itself, and `--ohne-freeze` skips the check. The runs do not record the Git
  commit; the history shows no commit between `freeze` (29 October 2026) and the commit that added the main runs.

## 3 Folders and outputs

```
daten/        roh/ (downloads), <welt>_pool.csv, <welt>_holdout.csv, kontexte.csv, s0_codes.csv
laeufe/       <phase>/status.csv          one row per finished run (status, rows, calls, tokens, minutes)
              <phase>/<welt>/ctx07_splus.csv    the synthetic rows of one run
              <phase>/<welt>/ctx07_splus.jsonl  every call with seed, raw text and rejection reasons
ergebnisse/   selbsttest.json, pilot.md
              messwerte.csv     one row per synthetic data set or reference – the basis of all numbers
              bericht.md        key results, hypotheses, robustness, diagnostics, exploratory part (German)
              kennzahlen.json   all estimates, machine-readable
              abb1_semantikeffekt.png, abb2_gegenwelt.png, abb3_dosis_wirkung.png, abb4_zusammenhaenge.png
```

`bericht.md` and the figures `abb1`–`abb4` are written by the frozen `analyse.py` and are therefore in German; the
figures used in the paper are listed in Section 7.

## 4 Rules from the freeze on

- No changes to `config.yaml`, prompts, seeds, model or analysis. Only parser corrections that affect both arms
  equally are allowed – each with date and reason in `AENDERUNGEN.md`, Part C.
- No interim analysis: `bewerten` runs only after all 160 runs of the main run are finished.
- Failed runs (fewer than 500 valid rows after 40 calls) are not repeated; they enter the analysis according to the
  pre-specified failure rules.

## 5 Dry run without the model

`--ersatzmodell` replaces Qwen with a simple recombination model and writes runs and results to `probelauf/`
(`daten/` remains the real directory). This lets you try the runs within a few minutes; the numbers are meaningless.

```bash
python run.py pilot --ersatzmodell
python run.py haupt --ersatzmodell
python run.py explorativ --ersatzmodell
```

Even in the dry run, `bewerten` reads the real holdouts in `daten/`. It therefore runs only after the complete real
main run, and `analyse` needs its result; until then, the tests check the path up to the report on artificial data.
Afterwards, `python run.py bewerten --ersatzmodell && python run.py analyse --ersatzmodell` shows the dry run. For the
positive control, first delete `probelauf/` and rerun `python run.py haupt --ersatzmodell --verzerrung 0.3` (finished
runs are skipped otherwise): the stand-in model then builds a prior bias into S+ in SimKredit, and the report must
show V as supported.

## 6 Exploratory analyses after the freeze

All analyses beyond the pre-specified ones are in [`explorativ_nach_freeze/`](explorativ_nach_freeze/README.md). They
are exploratory, report estimates with 95% confidence intervals and contain no tests. They leave the frozen code, the
main runs and the confirmatory results unchanged; each round is listed with date and tag in `AENDERUNGEN.md`, Part C.

## 7 Figures and tables of the paper

| Paper | File | Script |
|---|---|---|
| Hypotheses and confirmatory results | `ergebnisse/bericht.md`, `ergebnisse/kennzahlen.json` | `analyse.py` |
| Post hoc checks of H1 to H3: Bonferroni adjustment, holdout rows that repeat an example | `explorativ_nach_freeze/ergebnisse/bonferroni_check_output.csv`, `holdout_duplicates_check_output.txt` | `explorativ_nach_freeze/bonferroni_check.py`, `holdout_duplicates_check.py` |
| TSTR AUROC per world | `paper/figures/fig2_utility.pdf`, data in `paper/figures/src/fig2_utility_data.csv` | `paper/figures/src/fig2_utility_data.py`, then `paper/figures/src/fig2_utility.py` |
| Strength ratio of the generated associations | `explorativ_nach_freeze/ergebnisse/fig_ratio_somersD.pdf` | `explorativ_nach_freeze/a11_somersD.py` |
| Generator profiles | `explorativ_nach_freeze/ergebnisse/a1_*.csv`, `a3b_label_treue.csv`, `a11_zerlegung.csv` | `explorativ_nach_freeze/auswertung.py`, `a11_somersD.py` |
| Fidelity and prior pull, split of Z, positive control | `explorativ_nach_freeze/ergebnisse/a11_zerlegung.csv`, `a11_verhaeltnisse.csv`, `a11_z.csv`, `a11_positivkontrolle.csv` | `explorativ_nach_freeze/a11_somersD.py` |
| Income gap by sex in Adult | `explorativ_nach_freeze/ergebnisse/a12_geschlecht.csv` | `explorativ_nach_freeze/a12_geschlecht.py` |
| Further Somers' D values (leave-one-out, population x, dose-response, labels without rows, spread between draws, strength ratio in Adult and OSI, second model) | `explorativ_nach_freeze/ergebnisse/a13_somersD_zusatz.csv` | `explorativ_nach_freeze/a13_somersD_zusatz.py` |
| Order of the category options in the prompt pairs | `explorativ_nach_freeze/ergebnisse/a14_optionslisten.csv` | `explorativ_nach_freeze/a14_optionsreihenfolge.py` |
| Second model | `explorativ_nach_freeze/ergebnisse/a11_zweitmodell.csv`, `explorativ_nach_freeze/zweitmodell/llama31_8b/` | `zweitmodell_auswertung.py`, `a11_somersD.py` |

The oracle AUROC in the generator profiles (`a3b_label_treue.csv`) ranks the targets of each example or generated table
by the SimCredit risk term `lib.risk_term` of its recorded features, with the sign reversed in SimCredit-C. Income is
floored at 10 EUR, and log income is standardized with the simulator moments in
`explorativ_nach_freeze/ergebnisse/simkredit_loginc_moments.json`. `fig2_utility_data.py` and the two post hoc checks
take the repository root as their only argument, for example `python3 explorativ_nach_freeze/bonferroni_check.py .`,
and `fig2_utility.py` needs no argument.

## 8 Names in the code and data

| Name | Meaning |
|---|---|
| `daten`, `laeufe`, `ergebnisse` | data, runs, results |
| `explorativ_nach_freeze` | exploratory analyses after the freeze |
| `haupt`, `pilot`, `explorativ` | main run, pilot, exploratory runs (phases) |
| `welt`, `kontext`, `bedingung`, `arm` | world, context (100 example rows), condition, prompt arm |
| `splus`, `s0` | labels arm S+, codes arm S0 |
| `real`, `nb` | references: learners on the 100 real rows (TRTR), class-conditional independence sampler |
| `adult`, `osi` | Adult, Online Shoppers (OSI) |
| `simkredit_p`, `simkredit_k` | SimCredit-P (plausible), SimCredit-C (counterfactual; K = kontrafaktisch) |
| `n_beispiele`, `praevalenz`, `kopien`, `duplikate` | number of example rows, prevalence, exact copies of prompt rows, duplicates |
| `gueltig_quote`, `aufrufe`, `zeit`, `minuten` | share of valid rows, model calls, time stamp, minutes |
| `Ersatzmodell`, `probelauf`, `verzerrung` | stand-in model, dry run, built-in prior bias (positive control) |
| `zerlegung`, `verhaeltnisse`, `ziehung` | decomposition, ratios, draw |
| `zug` (Z), `V` | association shift Z, prior bias V (both pre-specified) |

## 9 License and data

The code and all files created in this project are released under the MIT License (see [`LICENSE`](LICENSE)). The
Adult and Online Shoppers data in `daten/` are derived from the UCI Machine Learning Repository and remain under
CC BY 4.0: Becker, B., Kohavi, R.: Adult (1996), doi:10.24432/C5XW20; Sakar, C., Kastro, Y.: Online Shoppers
Purchasing Intention Dataset (2018), doi:10.24432/C5F88Q.

The model weights are not part of this repository. The main runs were generated with Qwen3-8B (Apache License
2.0), the replication in `explorativ_nach_freeze/zweitmodell/llama31_8b/` with Llama 3.1 8B Instruct, which is
licensed under the Llama 3.1 Community License Agreement.
