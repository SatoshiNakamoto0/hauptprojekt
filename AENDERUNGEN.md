# Changes relative to the concept

Unchanged are the research question, hypotheses (H1, H2 → V, H3), outcome (TSTR AUROC, mean of LR and RF),
δ = 0.02, the split of α, the four worlds, the arms S+ and S0, 100 example rows, 500 rows per run, 20 contexts per
world, the model, the sampling parameters, the prompt and the failure rules. Changed was what carries no claim or can no
longer be implemented; specified was what the concept leaves open. New is an exploratory part.

## A Removed, simplified or specified (before the freeze)

| Area | Concept | Now | Reason |
|---|---|---|---|
| Pilot | Bank Marketing (4 contexts with TSTR) and one dry run per world | 2 pilot contexts per main world (16 runs), without test data; criteria unchanged (≥ 15/16, arms ±1, run time ≤ 60 h, otherwise R = 15) | The pilot checks the technology and the run time. Precision is reported from the main data anyway (power only as a scenario). A fifth data set adds nothing to this. |
| Holdout independence | comparison with exported test rows of earlier work | holdout from a fixed seed; status for Adult and Online Shoppers: "independence cannot be shown", stated as open in the thesis | The test rows of the earlier work no longer exist. The risk is small: no decision of this study rests on these holdouts, and all hypotheses are contrasts on the same holdout. SimKredit (new seed) is entirely unaffected. |
| Freeze | FREEZE.json with hashes of configuration, code, manifests, model and environment | Git commit with tag `freeze`, `requirements.lock`, model revision in `REVISION`; every run logs the model | Same evidential value with standard tools. |
| Log per call | prompt hash, seed, raw response, parse status with rejection reason, tokens, run time and memory (Ch. 6, no. 9) | as in the concept, without prompt hash | The prompt follows uniquely from the code, `config.yaml` and `daten/`; `python run.py prompt` shows it. |
| Release criteria G1–G6 | dedicated checking machinery | pilot report (G1, G2), check of all prompt pairs in `daten` (G3), self-test and tests (G4, G5), lock of the evaluation until the main run has finished (G6) | The content remains; the extra infrastructure is dropped. |
| NULL reference | 10 draws per context | dropped | Pure diagnostic without a hypothesis. The role of a "generator without information" is taken by S0 without example rows in the exploratory part. |
| Diagnostics | D1–D7 | D1 (validity, tokens, calls), D2 (exact copies, duplicates), D3 (prevalence), D5a (associations with shift Z) | Removed: near copies, D4 (approach to the population), D5b (LR projection, working model only), D6 (no null expectation), D7 (chance hits on coarse features cannot be separated from recall). |
| Sensitivity analyses | S1–S6 | S2 (failure → NB), S3 (LR and RF separately), S5 (without exact copies) | Removed: S1 (hypothetical 0.5 scenario), S4 (average precision), S6 (bootstrap instead of t-interval). |
| Secondary outcomes | AUPRC, AUROC per learner, success rate (Ch. 8) | AUROC per learner (S3) and success rate (D1); AUPRC dropped | With S4, the only pre-specified use is dropped; no hypothesis relies on AUPRC. |
| Resuming after an interruption | in the middle of a run | finished runs are skipped, an interrupted run starts again | The same seeds give the same result; at most one run (≈ 15 min) is lost. |
| Prefix cache | trim, copy, none, auto | trim, otherwise no cache | The self-test checks the trimming through determinism. |
| Size of the code | 24 modules, 7 test files, 3 configuration files | 5 modules, 1 test file, 1 configuration | Overview and traceability. |
| S0 codes | fixed table (Appendix B, seed 20261011) | drawn at random per column from seed 20261011, without fixed points: no code matches the alphabetical position of its category (`daten/s0_codes.csv`) | The codes should not reveal the real names through their alphabetical order either; the fixed table had fixed points (for example sex: Female c1, Male c2). |
| Valid row | finite numbers | finite numbers with an absolute value below 10³⁸, otherwise invalid (reason "zahl"); the same for both arms | The random forest (float32) cannot handle larger values; `bewerten` would otherwise fail after the main run. No clipping: the row is discarded, not changed. |
| S2 for V | S2 replaces a failure by Ū(NB) of the context; how V arises under S2 is open | V also under S2: H2, Δ_P and Δ_K with NB replacement over all contexts; Z_K and Z_P as in the primary analysis (contexts in which all four SimKredit runs succeeded). For V, S2 thus changes the conditions H2 > 0 and Δ_K < 0. For each claim (H1–H3, V), the report shows whether the primary analysis and S2 give the same category (for V: supported, partly supported, not supported, not tested); if the failure limits are exceeded, it replaces diverging claims by "no claim" with both categories | The failure rule (claims only where the primary analysis and S2 agree) needs an S2 value for V. Z measures the shift from S0 to S+ between two successful LLM runs; an NB replacement is not possible for it. Z stays on the same contexts as in the primary analysis, so that S2 tests only the NB replacement for V. |
| OSI month names | categories as in the UCI data set | "June" is called "Jun" like the other nine months (Feb, Mar, … Dec) | In the pilot, Qwen consistently wrote "Jun" instead of "June" under S+; the parser rejected these rows (79 rows, 13% in `osi/ctx01_splus`, only S+). 18 of 20 OSI main contexts contain June rows; without the change, the June rows would have been dropped systematically in S+. Holdout, contexts and S0 codes stay unchanged (same sort position, still `c1`). The pilot was not repeated: G1 and G2 were met by a wide margin (16/16, 33.6 h), and the change only affects the label in the S+ prompt. |

## B New: exploratory part

Runs after the main run and changes nothing in the confirmatory analysis. Only estimates with 95% confidence intervals
are reported, without tests. Additional computing time: about 11 hours (80 runs of 300 rows each).

| Part | Question | Implementation |
|---|---|---|
| E1 Without data | What does the model know before it sees a single real row? How usable are data from prior knowledge alone? | S+ without example rows for Adult, Online Shoppers and SimKredit (5 repetitions); for SimKredit also S0 as a generator without any information. Expectation: worse than guessing in K. |
| E2 Dose–response | From how many rows on do the data override the prior knowledge? How many real rows is a column name worth? | SimKredit P and K with 0, 10, 25, 50 and 100 example rows (nested subsets of the first 5 main contexts; 100 = main run), S+ and S0, plus REAL and NB. Measures: learning curves, tipping point in K, "row value" of the names. |
| E3 Associations | Where does semantics push individual feature–target associations – does S+, for example, amplify the gender income gap in Adult? | No additional runs: correlation per feature in the population, the prompt rows, S0 and S+, and the shift S+ − S0. |

## C Deviations after the freeze

Code, configuration, runs and confirmatory analysis unchanged. Added on 15 November 2026, exploratory and without new
LLM runs: folder explorativ_nach_freeze/ with further baselines (SMOTE, Gaussian copula), decomposition of the gap by
prevalence, a second evaluator, augmentation, a distance analysis and a decomposition into data fidelity and prior
pull; results in the README there. Notes: the "row value" in ergebnisse/bericht.md (≈ 87 for P, ≈ 19 for K) is not
reliable, because it is interpolated on a flat or non-monotonic S0 curve. The main run took 33.2 h, not ≈ 44 h. Tag
`explorativ-1`.

Second round, added from 16 to 21 November 2026, exploratory, tag `explorativ-2`:
- **Without new LLM runs (B1 to B9):** minimal pair of the prompts and data split, fidelity beyond TSTR, strength of
  the generated associations relative to the prompt, gender in Adult and uncertainty due to the fixed holdout.
- **With new LLM runs, as the only exception:** replication with a second model (Llama 3.1 8B Instruct, 4-bit, MLX,
  revision 90215b22ec18e72f623dde2ea7af4097025160e2). This added 60 runs on 19 and 20 November 2026: SimKredit-P,
  SimKredit-K and Adult, 10 contexts each under S+ and S0.
  - Prompt, seeds, parser, sampling and run loop are as in the main run.
  - The output is only in explorativ_nach_freeze/zweitmodell/. The runs in laeufe/ and the confirmatory results are
    unchanged.

Third round, added on 26 November 2026, exploratory and without new LLM runs, tag `explorativ-3`: `a11_somersD.py`
recomputes all association analyses on Somers' D(X|Y) = 2·AUROC − 1, which does not depend on prevalence: the
decomposition into fidelity and prior pull (baselines now averaged over all 10 draws), the strength ratio (figure
`fig_ratio_somersD`), the model-free split of Z, the comparison with the second model and a positive control with
160 runs of the project's stand-in model (`zweitmodell/pk20_v0`, `zweitmodell/pk20_v06`).

Fourth round, added on 26 November 2026, exploratory and without new LLM runs, tag `explorativ-4`:
`a12_geschlecht.py` adds the paired contrasts S+ − S0 and S0 − prompt for the income gap by sex in Adult, with
bootstrap and t-intervals in one output file. `figures.py` uses the terms of the paper (labels, SimCredit-C), draws the
exploratory points without example rows smaller, grey and hollow, and gives the actual numbers of contexts in the
legend of `fig_prior`; the data are unchanged. The README pins the model revision of the main run and installs the
exact package versions from `requirements.lock`.

Fifth round, added on 26 November 2026, exploratory and without new LLM runs, tag `explorativ-5`:
`a13_somersD_zusatz.py` computes the remaining Somers' D values of the paper plan (leave-one-out, population x,
dose-response, labels without rows, spread between draws, strength ratio in Adult and OSI, second model) with the
definitions of A11. `a14_optionsreihenfolge.py` documents that both arms sort the category options by the displayed
name, so that their order differs between S+ and S0; the frozen check `pruefe_minimalpaar` compares the options as
sets. The README names the model licenses and corrects the half TOST width for H2 (0.055, not 0.046); `figures.py`
labels the x-axis of `fig_decomposition` as AUROC, because the figure also shows REAL (TRTR).

Sixth round, added on 7 December 2026, post hoc and without new LLM runs, tag `explorativ-6`: `bonferroni_check.py`
repeats H1 to H3 with α = 0.05/3 for every hypothesis, and `holdout_duplicates_check.py` repeats H1 and H3 without the
holdout rows that repeat all features of a main-run example. `a11_somersD.py` adds the row `Qwen - Llama (S+ - S0)` to
`a11_zweitmodell.csv`, `paper/figures/src/` holds the data and the script of Fig. 2 of the paper, and the output of
the fifth round, `ergebnisse/a13_somersD_zusatz.csv`, is now archived. The frozen code and the confirmatory results
are unchanged. Note on `daten.oracle_auroc`: its denominator includes each borrower's pair with itself, which earns no
credit. With half credit for that tie, the expected AUROC is 0.8079876 in P and 0.8080011 in C instead of 0.8079841 and
0.8079974. All four values round to the reported 0.808, so the frozen function stays as it is.

Results in the README of explorativ_nach_freeze/. German original of this file: Git tag `explorativ-2`.
