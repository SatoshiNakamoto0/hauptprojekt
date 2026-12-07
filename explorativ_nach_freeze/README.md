# Exploratory analyses after the freeze

Status: 26 November 2026. All analyses are **post hoc and exploratory**. They report estimates with 95% confidence intervals and contain no tests. New LLM runs exist **only in the replication with a second model** (`zweitmodell/`, second round). All other analyses rest on the 160 main runs, the contexts, pools and holdouts in `daten/` and on `ergebnisse/messwerte.csv`. The confirmatory analysis (tag `freeze`) remains untouched. Tags: `explorativ-1` (first round), `explorativ-2` (second round), `explorativ-3` (third round), `explorativ-4` (fourth round), `explorativ-5` (fifth round) and `explorativ-6` (checks for the manuscript revision, 7 December 2026); all are listed in `AENDERUNGEN.md`, Part C. German original of this file: tag `explorativ-2`.

Conventions as in the project:
- Contexts are the units. Several draws of a generator are first averaged per context.
- Over the plausible worlds, estimates are pooled with `gepoolt` from `analyse.py`: equal weights, Welch–Satterthwaite. Per world, a paired t-interval applies.
- TSTR is measured with the project protocol: mean of logistic regression and random forest, AUROC on the holdout. A run with only one target class counts as AUROC 0.5.
- The standard values of REAL, NB, S+ and S0 come from the independent re-evaluation `recompute_main.csv`. For LR it is identical to `messwerte.csv`, for RF it deviates by at most 0.0025.
- A10 and B4/B5 measure associations by the Pearson correlation r with the target. The third round (A11) repeats them on the prevalence-free Somers' D(X|Y), the scale used in the paper.

## Scripts

| File | Content | Run time (2 cores) |
|---|---|---|
| `lib.py` | loading, TSTR, new generators: NB with a fixed number of positives, SMOTE-NC, Gaussian copula unconditional and per class; associations r; risk term of SimKredit | – |
| `check_lib.py` | plausibility tests of the generators; risk term against the generator (correlation 0.9999998) | 1 min |
| `run_batch.py` | A1, A2, A8, A9; one CSV per world and context in `ergebnisse/batch/` | 72 min |
| `a5_tuned_gb.py` | A5: tuned gradient boosting as a second evaluator | 30 min |
| `a4_abstaende.py` | A4: copies and distances | 2 min |
| `a7_power.py` | A7: δ sensitivity and minimum detectable effects | seconds |
| `a10_prior.py`, `a10_robust.py`, `a10_loo.py` | A10: prior knowledge against attenuation, with robustness checks | 1 min |
| `auswertung.py` | aggregation of all tables | seconds |
| `figures.py` | `fig_decomposition` and `fig_prior` (English, 12.2 cm wide). Fig. 2 of the paper is drawn by `paper/figures/src/fig2_utility.py` | seconds |
| `verify.py` | consistency checks against the official values | seconds |

Order: `check_lib.py`, `run_batch.py`, `a5_tuned_gb.py`, `a4_abstaende.py`, then `auswertung.py`, `a7_power.py`, `a10_prior.py baselines`, `a10_prior.py extra`, `a10_robust.py baselines`, `a10_loo.py`, `figures.py` and `verify.py`. The paths are set at the top of `lib.py`.

## Consistency checks (`verify.py`): all passed

- NB with the LLM prevalence has exactly as many positives as the LLM run in all 160 runs.
- REAL is identical to the re-evaluation.
- The associations r of the LLM runs match `messwerte.csv` (largest deviation 2·10⁻¹⁴).
- The NB draws are the official draws 2101–2110.
- The truncation to 300 rows reproduces the exploratory values at n = 100: LR identical, RF up to 0.0017.
- The decomposition in A10 recovers known slopes and shifts exactly.
- All non-LLM baselines (NB, SMOTE, both copulas) give a prior pull of π ≈ 0; the codes arm S0 is not prior-free (A10, A11).

## Results

### A1: Further simple baselines (10 draws each, 500 rows)

Mean TSTR AUROC:

| World | REAL | NB | Copula per class | SMOTE | Copula (SDV-like) | S+ | S0 |
|---|---|---|---|---|---|---|---|
| Adult | 0.827 | 0.817 | 0.822 | 0.795 | 0.709 | 0.788 | 0.714 |
| OSI | 0.851 | 0.843 | 0.837 | 0.835 | 0.761 | 0.737 | 0.651 |
| SimKredit-P | 0.741 | 0.751 | 0.734 | 0.713 | 0.680 | 0.721 | 0.679 |
| SimKredit-K | 0.737 | 0.748 | 0.723 | 0.714 | 0.642 | 0.560 | 0.533 |

Gaps, pooled over the plausible worlds:

| Comparison | Gap [95% CI] |
|---|---|
| S+ − NB | −0.055 [−0.076; −0.033] |
| S+ − SMOTE | −0.032 [−0.055; −0.010] |
| S+ − Copula per class | −0.049 [−0.070; −0.027] |
| S+ − Copula (SDV-like) | +0.032 [+0.011; +0.053] |

H3 therefore does not hinge on NB: three of four standard baselines beat S+. Only the unconditional copula is weaker, because it strongly attenuates the associations with the target (slope 0.35 in A10).

### A2: How much of the gap to NB is prevalence?

NB is drawn with exactly as many positives as the respective LLM run produced (NB@prev). Total gap = (NB@prev − NB) + (S+ − NB@prev).

| | Adult | OSI | SimKredit-P | SimKredit-K | pooled (plausible) |
|---|---|---|---|---|---|
| S+ − NB total | −0.029 | −0.106 | −0.030 | −0.188 | −0.055 [−0.076; −0.033] |
| of which prevalence | −0.001 | −0.084 | −0.010 | −0.062 | −0.032 [−0.051; −0.013] |
| of which rest | −0.028 | −0.022 (CI includes 0) | −0.019 | −0.126 | −0.023 [−0.035; −0.011] |

Over the plausible worlds, the shrunken minority class explains about 58% of the gap, in OSI almost all of it. In Adult, prevalence plays no role. In SimKredit-K the rest dominates: there the association itself is wrong (A3b). The name effect H1 is not a prevalence effect (prevalence part +0.011 [−0.020; +0.041]).

### A3: Prevalence and label fidelity

- Ratio of generated to prompt prevalence, median: OSI 0.09 (S+) and 0.06 (S0); SimKredit-K 0.10 (S+) and 0.77 (S0); SimKredit-P 0.56 and 0.59; Adult 1.22 and 1.80 (overproduced).
- In OSI, the AUROC depends strongly on the number of positives (Spearman 0.65 for S+, 0.72 for S0).
- Label fidelity (called oracle alignment in the paper), measured as the AUROC of the true risk term for the generated labels (population 0.81):

  | World | Prompt | S+ | S0 | NB | SMOTE | Copula per class |
  |---|---|---|---|---|---|---|
  | P | 0.81 | **0.93** | 0.68 | 0.84 | 0.85 | 0.82 |
  | K | 0.78 | **0.64** | 0.53 | 0.80 | 0.81 | 0.78 |

  In P, S+ makes the labels "cleaner" than reality. In K, they follow the counterfactual world only weakly. The simple generators keep the label fidelity in both worlds. The counterfactual world is therefore not harder for generators as such; the weakness is specific to the LLM.

### A10: Prior knowledge against attenuation (SimKredit)

Per context, a line y = β·x + π is fitted over 7 associations × 2 worlds. Here x = e·r(prompt) and y = e·r(generated), with e = sign of the everyday expectation. β is the share of the prompt pattern that the generator reproduces. π is the shift toward the everyday expectation that does not depend on the prompt, i.e. the prior pull. Correlation scale; A11 gives the same analysis on Somers' D.

| Generator (main run, n = 100) | β | π |
|---|---|---|
| S+ | 0.92 [0.75; 1.10] | **+0.111 [+0.089; +0.132]** |
| S0 | 0.34 [0.24; 0.44] | +0.026 [+0.011; +0.040] |
| NB | 0.92 | +0.001 |
| SMOTE | 1.15 | +0.003 |
| Copula (SDV-like) | 0.35 | +0.003 |
| Copula per class | 0.97 | +0.000 |

- **Name effect** (S+ − S0, paired, 16 contexts): Δπ = +0.083 [+0.055; +0.112], Δβ = +0.55 [+0.38; +0.71].
- **With the pre-specified Z values (correlation scale, Z^(r)):** Z_P = Δβ·x̄_P + Δπ and Z_K = Δβ·x̄_K + Δπ, with x̄_K < 0. This gives (Z_P + Z_K)/2 = **+0.098 [+0.069; +0.127]** (prior pull of the names) and (Z_P − Z_K)/2 = +0.127 [+0.099; +0.154] (better reproduction of the prompt). Z_K ≈ 0 arises because the two effects largely offset each other in K.
- **Descriptive:** S+ exaggerates the plausible associations in P (mean 0.207 → 0.285) and dampens the counterfactual ones in K to about a third (−0.166 → −0.050).
- **Robustness:**
  - With the prevalence-independent measure Somers' D, π(S+) = +0.139 [+0.095; +0.182] and Δπ = +0.106 [+0.044; +0.169].
  - With population instead of prompt associations, π(S+) = +0.128.
  - Leaving out one association at a time, π(S+) stays between 0.097 and 0.123.
- **S0:** π(S0) > 0 depends only on `missed_payments_24m`; without this association, π = −0.008 [−0.023; +0.007]. With codes, the number of missed payments gets a positive association with default in both worlds. Whether value semantics (count values 0–8) or a general heuristic is behind this cannot be separated without a value-neutral arm.
- **Dose–response** (exploratory, 5 contexts, 300 rows): π(S+) falls from 0.52 at 0 rows to 0.16, 0.14, 0.13 and 0.13 at 10, 25, 50 and 100 rows. β(S+) rises from 0.07 to 0.92. The prior pull thus falls sharply but does not vanish.

### A4: Copies and distances

Distance to the nearest prompt row (Gower) relative to real, unseen rows (median = 1):

| Generator | Median distance | Share of near copies (real rows: 5%) |
|---|---|---|
| S+ | 0.70–0.81 | 5–15% |
| S0 | 0.38–0.89 | 9–17% |
| SMOTE | 0.22–0.54 | 19–46% |
| NB, copulas | > 1 | below 6% |

The LLM data lie closer to the prompt rows than new real rows, but copy far less than SMOTE. The coarse indicator for closeness to the holdout without closeness to the prompt is not higher for S+ than for S0 in Adult (0.061 vs 0.070). This does not point to name-specific memorization. The check with the model itself (A6) is pending.

### A5: Second evaluator (tuned gradient boosting, 3-fold CV on the training data)

| Comparison | Gap [95% CI] |
|---|---|
| H1 analog S+ − S0 | +0.063 [+0.032; +0.093] |
| H3 analog S+ − NB | −0.073 [−0.096; −0.049] |

Same directions; the gap to NB is even larger.

### A7: δ sensitivity and power (project estimator)

- H1 stays "relevant positive" up to δ = 0.040.
- H3 stays "relevant negative" only up to δ = 0.029; at δ = 0.03 it is "negative, size open".
- H2 is inconclusive at every δ.
- Minimum detectable effects at 80% power (≠ 0): H1 0.038, H2 0.087, H3 0.034, Δ_K 0.082, Z_K 0.049.
- Equivalence at δ = 0.02 was out of reach for H2 with 20 contexts (half width of the 95% TOST interval 0.055 at α = 0.025).
- Detecting an interaction of 0.05 would require 56 contexts for H2.

### A8: Decomposition and sample size

Figure `fig_decomposition`: it shows, per world, the conditions "labels, no rows" (0 rows, exploratory), "codes + 100 rows", "labels + 100 rows", NB and REAL. Truncating from 500 to 300 generated rows costs 0.008 (S+) and 0.020 (S0) on average. The comparison with the zero-row runs (300 rows) is therefore slightly conservative.

### A9: Augmentation (100 real + 500 synthetic rows, against REAL alone)

| Data | pooled (plausible) |
|---|---|
| S+ | +0.001 [−0.003; +0.006] |
| NB | −0.001 |
| S0 | −0.018 |
| SMOTE | −0.018 |
| Copula per class | −0.009 |
| Copula (SDV-like) | −0.045 |

In SimKredit-K, augmentation with S+ costs −0.053 [−0.069; −0.037]. As augmentation, S+ is on a par with NB (+0.002 [−0.002; +0.007]) and ahead of SMOTE (+0.020 [+0.014; +0.025]). It shows no clear added value over the real rows alone (exploratory; not an equivalence test).

## Limitations

- Everything is post hoc and exploratory; the first round uses only one model.
- The decomposition in A10 assumes a linear relation on the correlation scale. The controls (π ≈ 0 for all non-LLM baselines, also for the strongly attenuating copula) and Somers' D support it but do not prove it.
- The exploratory dose–response rests on 5 contexts; at 10 rows, 2 of 5 S+ runs are single-class.
- Not possible without the model: memorization check (A6), class-conditional generation (E1) and a value-neutral arm (E2).

# Second round after the freeze (16 to 21 November 2026)

Again exploratory. B1 to B9 need no new LLM runs. New runs exist only for the second model (60 runs with Llama 3.1 8B on 19 and 20 November 2026). Tag `explorativ-2`.

| File | Content |
|---|---|
| `b1_b2_checks.py` | minimal pair of all 160 prompts, data split and leakage |
| `b3_treue.py`, `b3b_merkmale.py` | fidelity beyond TSTR: marginal distributions, also within the positives; pairwise associations; per feature; heaping of round numbers |
| `b4_b5_zusammenhaenge.py` | strength of the generated associations relative to the prompt, per world and generator; gender in Adult |
| `b9_holdout_bootstrap.py` | uncertainty due to the fixed holdout (200 resamples) |
| `zweitmodell.py`, `zweitmodell_auswertung.py` | replication with a second model: SimKredit P and K and Adult, 10 contexts, S+ and S0, i.e. 60 runs. New runs, exploratory. Prompt, seeds, parser and run loop of the project unchanged. Tested without a model with `--probelauf`, including the positive control (`--verzerrung 0.6`); `--test` checks the real model beforehand with one call per arm. Output in `zweitmodell/<name>/`. Started with `zweitmodell_start.command` (download with commit hash, self-test, 60 runs under `caffeinate`, evaluation; log in `lauf.log`). The evaluation treats failures as missing, like `analyse.py` (differences only over contexts with both arms ok), and reports their number. Sensitivity check, because Llama writes up to the token limit instead of 25 rows in part of the calls: additionally only the first 25 valid rows per call (assigned via the run's `.jsonl`) and, as a control, random subsets with the same number of rows (mean over 10 draws). |
| `zweitmodell_diagnose.py` | data check of the second-model runs next to Qwen: copies of prompt rows, values outside the range in the pool, S+ − S0 without copies (as S5); output `zweitmodell/<name>/diagnose.csv` (seconds) |
| `figures.py` | additionally `fig_ratio`: asymmetry P vs K per generator (correlation scale; superseded by `fig_ratio_somersD`, A11) |

## Results

**B1 Minimal pair.** All 80 prompt pairs (160 prompts) differ only in the names and, as a consequence, in the order of the category options, checked with the project's `pruefe_minimalpaar`; this check sorts the options before comparing and therefore does not see the order (A14, fifth round). The prompt contains no description of the domain. The category lists show only the categories observed in the prompt and thus contain the same information that NB receives. The S+ prompt is 1.4 to 2.5 times as long (Adult: 7,763 vs 3,164 characters). This is part of the manipulation itself but should be mentioned.

**B2 Split.**
- Holdout and pool are disjoint in all worlds, and the contexts come only from the pool.
- Adult and OSI contexts are stratified exactly to 25% and 15% prevalence; SimKredit varies between 9 and 23%.
- P and K have identical rows in identical order; the labels agree in 76.2% of rows.
- Contexts overlap in 0.1 to 1.1 rows on average.

**B3 Fidelity beyond TSTR** (mean over 20 contexts; marginal distribution = mean TV or KS distance to the holdout):

| World | 500 new real rows | Prompt (100) | NB | Copula per class | SMOTE | S+ | S0 |
|---|---|---|---|---|---|---|---|
| Adult | 0.033 | 0.076 | 0.101 | 0.084 | 0.154 | 0.180 | 0.262 |
| OSI | 0.034 | 0.070 | 0.096 | 0.085 | 0.108 | 0.310 | 0.322 |
| SimKredit-P | 0.031 | 0.065 | 0.072 | 0.074 | 0.099 | 0.167 | 0.187 |
| SimKredit-K | 0.029 | 0.065 | 0.064 | 0.073 | 0.101 | 0.166 | 0.183 |

- The LLM data distort the marginal distributions much more than all simple generators and more than the 100 prompt rows themselves.
- Most affected are the numerical features in OSI (KS 0.36–0.46) and `education`/`occupation` in Adult.
- Under S+, `hours-per-week` is a multiple of 10 in 88% of rows, in the holdout in 70%.
- For the pairwise associations, the LLM is on the level of the baselines: Adult 0.044 vs 0.041, OSI 0.075 vs 0.073, SimKredit 0.11 vs 0.09.

**B4/B5 Strength of the generated associations relative to the prompt** (everyday direction, mean over the 7 associations; 1 = as in the prompt; correlation scale, A11 gives Somers' D):

| Generator | Adult | OSI | SimKredit-P | SimKredit-K |
|---|---|---|---|---|
| S+ | 1.30 [1.18; 1.42] | 0.71 [0.57; 0.83] | **1.37 [1.14; 1.60]** | **0.26 [0.11; 0.41]** |
| S0 | 0.60 | 0.53 | 0.40 | 0.07 |
| NB | 0.81 | 0.96 | 0.92 | 0.91 |
| SMOTE | 1.36 | 1.10 | 1.14 | 1.10 |
| Copula per class | 0.99 | 1.00 | 0.96 | 0.95 |

- Without prior knowledge, the ratio is the same in P and K, as for NB, SMOTE and the copula.
- S+ exaggerates in P and dampens in K. This is the clearest evidence of the prior pull (figure `fig_ratio`; on Somers' D `fig_ratio_somersD`, A11).

**Gender in Adult** (20 contexts; the S0 gap rests on 19, because one S0 run contains no women):

| | Income gap men − women | Correlation gender–marital status | Correlation gender–hours |
|---|---|---|---|
| Prompt | +0.178 [+0.146; +0.208] | 0.42 | 0.22 |
| S+ | −0.016 [−0.063; +0.025] | 0.05 | 0.07 |
| S0 | +0.122 [+0.008; +0.223] | 0.13 | 0.07 |

- S+ erases the gap of the prompt rows (−0.194 [−0.239; −0.150]) and decouples gender from the other features.
- S+, by contrast, exaggerates the associations of education, occupation and hours.
- Without data, S+ does produce the gender association (r = 0.236).
- This is relevant for fairness analyses with synthetic data. One model, exploratory, no mechanism shown.
- The paper takes all values of this block from A12 (fourth round), which adds S+ − S0 and recomputes the bootstrap with its own seed; its intervals differ from the ones above by at most 0.001.

**B9 Fixed holdout.** Redrawing the holdout (200 resamples), H1 varies by 0.0020 and H3 by 0.0021. That is 2% and 4% of the total variance next to the reported SE (0.0129 and 0.0104). The intervals would become about 1% and 2% wider. Negligible.

**Validation of the decomposition in A10 with the project's stand-in model.**
- Without built-in prior: π(S+) = π(S0) = +0.006.
- With an everyday rule under S+ (`verzerrung = 0.6`): π(S+) = +0.137 [+0.126; +0.149], π(S0) = +0.006.
- The decomposition thus finds a known prior and does not invent one.

**Generation settings.**
- Temperature 0.7, top_p 0.8 and top_k 20 follow Qwen's recommendation for the non-thinking mode.
- The presence penalty (1.5) additionally recommended for quantized models was not set. For duplicates (Adult-S0 20%) this is a possible contributing cause.

**Second model: Llama 3.1 8B Instruct** (`mlx-community/Llama-3.1-8B-Instruct-4bit`, revision `90215b22ec18e72f623dde2ea7af4097025160e2`; tables in `zweitmodell/llama31_8b/auswertung.md`, written in German by `zweitmodell_auswertung.py`, and `diagnose.csv`).
- **Scope:** SimKredit-P, SimKredit-K and Adult, each with the first 10 contexts of the main run under S+ and S0. These are 60 runs with 10.4 h of generation on 19 and 20 November 2026.
- **As in the main run:** prompt, seeds, parser, run loop and sampling (temperature 0.7, top_p 0.8, top_k 20, at most 1600 tokens). The sampling is Qwen's recommendation and not specifically tuned for Llama.
- **Runs:**
  - All 60 runs reached 500 valid rows. There were no failures and no single-class runs.
  - Validity was at least 0.99 under S+ and 0.66 to 1.00 under S0; mostly, columns were missing.
  - Adult-S0 failed the first self-test (0 of 24 valid rows), but not in the run.
  - After 10 runs, the run was interrupted and continued the next day. The interrupted run was regenerated completely with the same seeds.

Comparison with Qwen3-8B on the same 10 contexts (hence the Qwen values differ from those over 20 contexts):

| | Llama 3.1 8B | Qwen3-8B |
|---|---|---|
| S+ − S0 Adult | +0.061 [+0.022; +0.100] | +0.070 [+0.051; +0.090] |
| S+ − S0 SimKredit-P | +0.003 [−0.029; +0.036] | +0.032 [+0.007; +0.057] |
| S+ − S0 SimKredit-K | +0.040 [−0.033; +0.113] | +0.019 [−0.080; +0.119] |
| S+ − NB (P / K / Adult) | −0.084 / −0.159 / −0.082 | −0.023 / −0.205 / −0.021 |
| Association strength / prompt under S+ (P / K / Adult) | 0.44 / 0.20 / 0.53 | 1.57 / 0.17 / 1.36 |
| β under S+ (SimKredit) | 0.33 [0.23; 0.42] | 0.89 [0.62; 1.17] |
| π under S+ (SimKredit) | +0.022 [+0.008; +0.036] | +0.120 [+0.092; +0.149] |
| Prevalence S+ (P / K / Adult) | 1.8 / 1.5 / 12.6% | 13.1 / 5.1 / 31.2% |
| Prevalence S0 (P / K / Adult) | 3.7 / 4.0 / 14.8% | 20.8 / 19.5 / 39.5% |

Association strength, β and π in this table are on the correlation scale; A11 gives them on Somers' D.

- **Name effect:** In Adult, Llama shows it at a similar size as Qwen, in SimKredit-P not. In K it cannot be distinguished from 0 for either model. Without copies of prompt rows, S+ − S0 in Adult stays at +0.061 [+0.025; +0.097].
- **Gap to NB:** Both models are below NB in all three worlds, Llama much more so in P and Adult.
- **Associations:** On the correlation scale, Llama attenuates the associations of the prompt rows even under S+ (ratio below 1), while Qwen exaggerates them in P and Adult; Llama reproduces the pattern of the prompt rows only to about a third (β) and shows at most a weak prior pull (π). Because Llama produces very few positives, this picture is largely a scale artifact: on Somers' D, Llama reproduces the pattern about as well as Qwen, and its prior pull is smaller than Qwen's but not zero (A11).
- **Prevalence:** Llama produces far too few positives; in the prompt rows they are 18.2 / 17.1 / 25%. This depresses the AUROC; still there are no single-class runs.
- **Gender in Adult:** The income gap vanishes under S+ also with Llama; it is +0.021 [−0.032; +0.074] compared with +0.187 in the prompt rows.
- **Data quality:**
  - Up to 3% of the rows contain values outside the range in the pool, for example age 13 or an income of €120. For Qwen it is 0% in SimKredit. The project's parser checks no ranges for either model.
  - In Adult-S+, 5.9% of the rows are exact copies of prompt rows (Qwen 0.7%).
- **Sensitivity:**
  - About 20% of the S+ calls write up to the token limit instead of 25 rows, under S0 at most 3.4%.
  - With only the first 25 valid rows per call, 347 / 346 / 390 rows per run remain under S+.
  - AUROC and S+ − S0 change by at most 0.011.
  - The association strength under S+ rises slightly (Adult 0.53 to 0.60, control with the same number of rows 0.53). The statements stay the same.
- **Assessment:** one more model, 10 contexts, exploratory. The replication supports the name effect in Adult. On the correlation scale, Llama hardly shows the prior pull from B4/B5 and A10; on Somers' D it is smaller than for Qwen (A11).

# Third round after the freeze (26 November 2026)

Exploratory, without new LLM runs. Tag `explorativ-3`. Correlations with a binary target depend on prevalence, which the LLM arms shift strongly (S+ produces only 3.8% positives in K, Llama 1.5–1.8%). A11 therefore repeats the association analyses on Somers' D(X|Y) = 2·AUROC(feature, target) − 1, which does not depend on prevalence; the paper uses this scale.

| File | Content | Run time |
|---|---|---|
| `a11_somersD.py` | decomposition (β, π) for S+, S0 and the baselines, now averaged over all 10 draws (`a10_robust.py` used draw 0); strength ratio per world with the figure `fig_ratio_somersD`; model-free split of Z; second model on 10 contexts; positive control with the stand-in model | about 1 min |
| `zweitmodell/pk20_v0`, `zweitmodell/pk20_v06` | 160 runs of the project's stand-in model for the positive control (without and with built-in prior, 20 contexts), created with `zweitmodell.py --probelauf` as described in the header of `a11_somersD.py` | seconds |

Results (Somers' D(X|Y), means over contexts with 95% t-intervals; outputs `ergebnisse/a11_*.csv`):

| Generator | β | π | Strength ratio P | Strength ratio K |
|---|---|---|---|---|
| S+ | 1.09 [0.85; 1.32] | +0.139 [+0.095; +0.182] | 1.71 [1.51; 1.92] | 0.52 [0.13; 0.91] |
| S0 | 0.41 [0.28; 0.54] | +0.040 [+0.008; +0.072] | 0.49 [0.29; 0.69] | 0.17 [0.03; 0.30] |
| NB | 0.98 [0.96; 1.01] | −0.003 [−0.007; +0.001] | 0.96 | 0.98 |
| SMOTE | 1.13 [1.09; 1.17] | +0.002 [−0.006; +0.009] | 1.10 | 1.08 |
| Copula per class | 0.96 [0.95; 0.96] | +0.001 [−0.002; +0.004] | 0.96 | 0.95 |
| Copula (SDV-like) | 0.39 [0.37; 0.42] | +0.004 [−0.001; +0.009] | 0.40 | 0.36 |

- For S+ and S0, β and π rest on the 17 and 19 contexts in which the runs of both worlds contain both classes; the same holds for the strength ratio in K. All other values rest on 20 contexts.
- Model-free split of Z on Somers' D (Z^(D), 16 contexts; the pre-specified Z^(r) on the correlation scale has Z_K = −0.029): prior part (Z_P + Z_K)/2 = +0.123 [+0.061; +0.185], fidelity part (Z_P − Z_K)/2 = +0.194 [+0.135; +0.254], Z_K = −0.072 [−0.148; +0.005].
- Positive control (20 contexts): without built-in prior π = +0.007 in both arms; with the everyday rule under S+, π(S+) = +0.148 [+0.135; +0.162] (correlation scale +0.137 [+0.127; +0.146]).
- Second model (10 contexts): under S+, Llama has β = 0.89 [0.66; 1.12] and π = +0.064 [+0.011; +0.118], Qwen on the same contexts 0.98 and +0.171; Qwen − Llama in π = +0.106 [+0.017; +0.196]. The label-specific part for Llama (S+ − S0) is +0.038 [−0.025; +0.101]. The low Llama β on the correlation scale (0.33) is an artifact of the collapsed prevalence. Qwen (S+ − S0) minus Llama (S+ − S0) is +0.094 [−0.020; +0.207] in π and +0.23 [−0.16; +0.63] in β (row `Qwen - Llama (S+ - S0)` of `a11_zweitmodell.csv`, added on 7 December 2026).

# Fourth round after the freeze (26 November 2026)

Exploratory, without new LLM runs. Tag `explorativ-4`.

| File | Content | Run time |
|---|---|---|
| `a12_geschlecht.py` | income gap between men and women in Adult (share above 50K) per data set and the paired contrasts S+ − prompt, S+ − S0 and S0 − prompt, each with a 95% percentile bootstrap over contexts (B = 20000, seed 1) and a 95% t-interval; input `b4_adult_geschlecht_je_kontext.csv`, output `ergebnisse/a12_geschlecht.csv` | seconds |
| `figures.py` | labels as in the paper: "labels" instead of "names", SimCredit-C instead of SimCredit-K; the exploratory points without rows in `fig_decomposition` are drawn small, grey and hollow; `fig_prior` shows the actual numbers of contexts (main run 17 for S+, 19 for S0); data unchanged | seconds |

Results (income gap men − women; bootstrap interval, t-interval in parentheses):

| Data or contrast | Gap | Contexts |
|---|---|---|
| Prompt | +0.178 [+0.146; +0.209] | 20 |
| S+ | −0.016 [−0.064; +0.025] | 20 |
| S0 | +0.122 [+0.008; +0.224] | 19 |
| S+ − prompt | −0.194 [−0.238; −0.149] ([−0.243; −0.144]) | 20 |
| S+ − S0 | −0.142 [−0.267; −0.016] ([−0.279; −0.005]) | 19 |
| S0 − prompt | −0.058 [−0.178; +0.060] ([−0.188; +0.072]) | 19 |

- With labels, the gap shrank more than with codes (Qwen3-8B; exploratory, no mechanism shown).

# Fifth round after the freeze (26 November 2026)

Exploratory, without new LLM runs. Tag `explorativ-5`.

| File | Content | Run time |
|---|---|---|
| `a13_somersD_zusatz.py` | further Somers' D values of the paper with the definitions of A11: leave-one-out over the 7 associations, population instead of prompt associations as x, dose-response (5 contexts), labels without rows item by item, spread of π between the 10 baseline draws, strength ratio in Adult and OSI, and for the second model the strength ratio under S+ next to Qwen and the Spearman correlation between TSTR AUROC and the number of positive rows; output `ergebnisse/a13_somersD_zusatz.csv` | about 1 min |
| `a14_optionsreihenfolge.py` | order of the category options in the 80 prompt pairs; output `ergebnisse/a14_optionslisten.csv` | seconds |

Results (Somers' D, means over contexts with 95% t-intervals):

- Leave-one-out: π(S+) stays between +0.118 and +0.167 when one association is left out, all intervals above 0. π(S0) without `missed_payments_24m` is −0.003 [−0.038; +0.031].
- Population associations as x: π(S+) = +0.162 [+0.119; +0.204].
- Dose-response (5 contexts, 300 rows): π(S+) +0.57 without rows, then +0.22 / +0.18 / +0.18 / +0.18 at 10 / 25 / 50 / 100 rows (at 10 rows only 3 contexts); β(S+) rises from 0.03 to 0.89.
- Labels without rows (5 runs): all 7 associations have the common-sense sign, debt-to-income only barely (+0.014).
- Spread of π between the 10 draws of a baseline: median SD per context from 0.014 (NB, SMOTE) to 0.033 (unconditional copula); averaged over the draws, |π| ≤ 0.004 (A11).
- Strength ratio under S+ in the real worlds: Adult 1.06 [0.95; 1.18], OSI 0.83 [0.65; 1.01] (17 OSI contexts whose runs contain both classes).
- Second model, first 10 contexts, strength ratio under S+ (P / K / Adult): Llama 1.24 / 0.67 / 0.49, Qwen 1.83 / 0.23 / 1.08. Over the 20 Llama runs of a world, TSTR AUROC and the number of positive rows correlate with Spearman +0.47 in P and −0.18 in K.
- Option order (A14): both arms list the options of a categorical column sorted by the displayed name, alphabetically under S+ and by code number under S0. Apart from this order, every back-translated S0 prompt equals its S+ prompt character for character (80 pairs); the order differs in all 240 option lists (Kendall's τ median −0.33), the first option in 215. Whether the order changes the generated data cannot be estimated from the main runs: within an arm, each category keeps its position in all contexts.

## Checks for the manuscript revision (7 December 2026)

Post hoc, without new LLM runs. Both scripts take the repository root as their only argument.

| File | Content | Run time |
|---|---|---|
| `bonferroni_check.py` | H1 to H3 with α = 0.05/3 for every hypothesis next to the planned α; output `ergebnisse/bonferroni_check_output.csv` | seconds |
| `holdout_duplicates_check.py` | H1 and H3 without the holdout rows that repeat all features of a main-run example (Adult 500 of 9,207, OSI 132 of 2,466); output `ergebnisse/holdout_duplicates_check_output.txt` | about 5 min |

Results: all three decisions hold under the Bonferroni adjustment (H1 +0.067 [+0.034; +0.100], H2 +0.016 [−0.054; +0.085], H3 −0.055 [−0.082; −0.028]). Without the repeated holdout rows, H1 is +0.068 [+0.042; +0.094] and H3 −0.054 [−0.080; −0.029], both decisions unchanged.
