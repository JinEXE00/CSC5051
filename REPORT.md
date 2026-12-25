# Inference-Time Scaling: Accuracy, Cost, and Latency

## Executive summary

This report analyzes the full-run records in `results/full/experiments.jsonl`. The run covers 90 frozen questions across GSM8K, MATH-500, and AIME, with 1,710 method records.

The main observations are:

- Scaling self-consistency from 4 to 8 candidates (M1 to M2) raises overall recorded accuracy from 56.3% to 59.3%, while approximately doubling method cost. The gain is uneven: +2.2 percentage points on GSM8K, +6.7 points on MATH-500, and 0 points on AIME.
- The verifiers show a negative-returns pattern against M1. M3 is 3.7 points less accurate at 2.1 times the cost; M4 is 3.3 points less accurate at 5.8 times the cost. This is an observed **Verifier Paradox**, not evidence that verification is universally harmful: the question-level bootstrap intervals are wide and overlap, and the grading pipeline has substantial ungradable-answer issues.
- M6 is an accuracy-cost trade-off point. It is 2.6 points above M1 for 45.6% more method cost, and is 0.4 points below M2 while costing 26.9% less. M6 is much slower than either fixed-vote method because its fallback path runs two generation waves sequentially; its advantage is cost versus accuracy, not latency.
- M6 early stopping is strongly difficulty-dependent: 94.4% on GSM8K, 34.4% on MATH-500, and 5.6% on AIME.
- Reflection rarely changes the result: 2 of 126 initially wrong runs became correct (1.6% repair rate), while 3 of 144 initially correct runs became wrong (2.1% regression rate).

The numerical results below use the labels recorded during the experiment. The grading pipeline marked 160 of 1,710 records ungradable and counted them as incorrect; 34 final answers had extraction failures. These limitations materially affect interpretation, especially on MATH-500 and AIME.

## 1. Research question and methods

The experiment compares inference-time strategies at fixed model parameters. The primary question is whether additional candidate generation and selection improve accuracy enough to justify extra API cost and end-to-end latency.

| Method | Procedure |
|---|---|
| M0 | One deterministic generation; use its answer directly. |
| M1 | Generate 4 candidates and select by majority vote. |
| M2 | Generate 8 candidates and select by majority vote. |
| M3 | Reuse M1's 4 candidates; score each candidate independently with the Weak Verifier and select the highest score. |
| M4 | Reuse M1's 4 candidates; score each candidate independently with the Strong Verifier and select the highest score. |
| M5 | Generate an initial answer, request one reflection, and grade the revised response. |
| M6 | Reuse M2 candidates 0–6. Stop after candidates 0–2 only when all three extracted answers parse and are mathematically equivalent; otherwise vote across candidates 0–6. Ties go to the smallest sample index. |

Generation requests are shared by actual request identity. M1, M3, and M4 use the same first four candidates; M2 uses eight; M6 adds no generation calls and reuses M2's first seven. M3 and M4 use pointwise verification: four independent verifier requests per question/run, one for each candidate, subject to configured concurrency.

Method-level cost assigns shared generation cost to each method that uses the candidates. Therefore, summing the method cost column double-counts shared calls. The budget ledger's settled system spend was **$0.883537**.

## 2. Data and experimental configuration

The frozen evaluation set contains 30 questions per operational difficulty tier:

| Tier | Subset and source | Selection |
|---|---|---|
| Easy | GSM8K test split (`openai/gsm8k`, main config) | 30 records selected with SHA-256 ranking, seed 5051. |
| Medium | MATH-500 test split (`HuggingFaceH4/MATH-500`) | 15 Level 4 and 15 Level 5 records, SHA-256 ranking, seed 5051. |
| Hard | AIME I from 2023 and 2024 (`AI-MO/aimo-validation-aime`, source split `train`) | All 15 problems from each listed session. |

These are this study's operational tiers, not a shared official difficulty scale. The question list and source hashes are recorded in `data/source_manifest.json`.

The experiment used run IDs 11, 22, and 33, with configured seeds 42, 2027, and 5051. M0 ran once per question; M1–M6 ran three times per question. The generator was Qwen2.5-14B-Instruct; the Weak Verifier used the same model, and the Strong Verifier used DeepSeek V4.1 Flash. Generation used temperature 0.7, top-p 0.95, and a 2,048-token output cap (M0 temperature 0). Verifiers used temperature 0 and top-p 1; the Strong Verifier had thinking disabled. Prompt versions were generation v1, system v1, Weak Verifier v1, Strong Verifier v3, and reflection v1.

Configured prices, recorded 2026-12-15, were $0.10/$0.10 per million input/output tokens for Qwen and $0.30/$1.20 for DeepSeek. These are the experiment's configured accounting rates.

## 3. Overall results

Accuracy is computed over method records: 90 records for M0 and 270 for each other method. The 95% intervals use a question-cluster bootstrap with 5,000 replicates and seed 5051; run outcomes were averaged within each question before resampling, so repeated runs are not treated as independent questions.

| Method | Records | Accuracy | Question-bootstrap 95% CI | Mean method cost/question | Mean end-to-end latency |
|---|---:|---:|---:|---:|---:|
| M0 | 90 | 51.1% | 41.1–61.1% | $0.000078 | 19.20 s |
| M1 | 270 | 56.3% | 46.7–65.6% | $0.000298 | 23.23 s |
| M2 | 270 | 59.3% | 49.3–68.9% | $0.000593 | 25.38 s |
| M3 | 270 | 52.6% | 43.7–61.9% | $0.000624 | 24.69 s |
| M4 | 270 | 53.0% | 43.7–62.6% | $0.001728 | 24.12 s |
| M5 | 270 | 53.0% | 43.7–61.9% | $0.000187 | 31.37 s |
| M6 | 270 | 58.9% | 48.9–68.1% | $0.000433 | 38.55 s |

The intervals are broad and overlap substantially. Treat the point estimates as exploratory results, not as conclusive evidence of small differences.

Mean recorded tokens per method record:

| Method | Input tokens | Output tokens |
|---|---:|---:|
| M0 | 144 | 640 |
| M1 | 578 | 2,400 |
| M2 | 1,155 | 4,772 |
| M3 | 3,764 | 2,478 |
| M4 | 4,134 | 2,709 |
| M5 | 924 | 943 |
| M6 | 782 | 3,552 |

The question-bootstrap interval source is `results/full/analysis/overall_accuracy_bootstrap_ci.csv`.

## 4. Results by difficulty tier

Each tier contains 30 questions. M0 has 30 records per tier; other methods have 90 records per tier (three runs per question). Cost and latency are means over those method records.

### GSM8K / Easy

| Method | n | Accuracy | Mean cost/question | Mean latency |
|---|---:|---:|---:|---:|
| M0 | 30 | 90.0% | $0.000039 | 11.68 s |
| M1 | 90 | 93.3% | $0.000156 | 14.06 s |
| M2 | 90 | 95.6% | $0.000312 | 15.92 s |
| M3 | 90 | 91.1% | $0.000341 | 15.72 s |
| M4 | 90 | 94.4% | $0.001094 | 14.87 s |
| M5 | 90 | 92.2% | $0.000094 | 20.51 s |
| M6 | 90 | 95.6% | $0.000126 | 14.63 s |

### MATH-500 / Medium

| Method | n | Accuracy | Mean cost/question | Mean latency |
|---|---:|---:|---:|---:|
| M0 | 30 | 46.7% | $0.000078 | 20.02 s |
| M1 | 90 | 55.6% | $0.000307 | 25.55 s |
| M2 | 90 | 62.2% | $0.000616 | 27.79 s |
| M3 | 90 | 48.9% | $0.000642 | 26.93 s |
| M4 | 90 | 50.0% | $0.001747 | 26.39 s |
| M5 | 90 | 52.2% | $0.000189 | 33.22 s |
| M6 | 90 | 61.1% | $0.000452 | 43.79 s |

### AIME / Hard

| Method | n | Accuracy | Mean cost/question | Mean latency |
|---|---:|---:|---:|---:|
| M0 | 30 | 16.7% | $0.000118 | 25.90 s |
| M1 | 90 | 20.0% | $0.000430 | 30.08 s |
| M2 | 90 | 20.0% | $0.000850 | 32.43 s |
| M3 | 90 | 17.8% | $0.000889 | 31.43 s |
| M4 | 90 | 14.4% | $0.002341 | 31.12 s |
| M5 | 90 | 14.4% | $0.000277 | 40.38 s |
| M6 | 90 | 20.0% | $0.000722 | 57.25 s |

![Accuracy, cost, and latency by difficulty subset](results/full/analysis/difficulty_metrics.png)

CSV source for these values: `results/full/analysis/difficulty_metrics.csv`.

## 5. Candidate scaling and marginal returns

| Tier | M1 accuracy (N=4) | M2 accuracy (N=8) | Change | Added mean cost/question |
|---|---:|---:|---:|---:|
| GSM8K / Easy | 93.3% | 95.6% | +2.2 pp | $0.000156 |
| MATH-500 / Medium | 55.6% | 62.2% | +6.7 pp | $0.000310 |
| AIME / Hard | 20.0% | 20.0% | 0.0 pp | $0.000420 |
| Overall | 56.3% | 59.3% | +3.0 pp | $0.000295 |

Doubling the candidate budget approximately doubles cost for a 3.0-point overall gain. The observed marginal gain is zero on AIME and small on GSM8K, while MATH-500 is a clear exception with a 6.7-point gain. Thus the results support weak returns at the harder AIME tier and modest overall returns, but do **not** establish a monotonic diminishing-returns law across all three tiers from only one N=4-to-N=8 step.

The candidate-pool oracle upper bound, using the original answer extraction and grading semantics, is 53.3% for sample 0, 61.5% for Pass@4, and 66.3% for Pass@8 over 270 question/run pools. These are theoretical perfect-selection bounds, not deployable method accuracies; they inherit the original grader's limitations.

## 6. Verifier Paradox: verifier selection has negative observed returns

M3 and M4 score the exact candidate prefix used by M1, making M1 the matched comparison. Despite added selection work, both verifier methods have lower overall recorded accuracy:

| Comparison | Accuracy change vs M1 | Cost ratio vs M1 | Latency change vs M1 |
|---|---:|---:|---:|
| M3 Weak Verifier | −3.7 pp | 2.09× | +1.46 s |
| M4 Strong Verifier | −3.3 pp | 5.80× | +0.89 s |

By tier, M3 changes accuracy by −2.2 pp on GSM8K, −6.7 pp on MATH-500, and −2.2 pp on AIME. M4 changes it by +1.1 pp, −5.6 pp, and −5.6 pp respectively. This is the observed **Verifier Paradox**: a verifier can spend substantially more while selecting answers that score worse than simple majority voting. The point estimates do not show a consistent benefit from the Strong Verifier.

This is not a causal or universal claim. The verifier intervals overlap the M1 interval, and the original grading audit found unsupported answer forms. M4 also had four malformed verifier JSON responses (out of 1,080 pointwise scores); those assessments were assigned a fallback score of zero and may have changed four selections. A follow-up should inspect verifier calibration and the affected candidates before attributing the full difference to model judgment.

## 7. M6 Adaptive-SC cost/accuracy and latency trade-off

M6 has a favorable position on the **cost-versus-accuracy** trade-off, but not on latency:

- Against M1, M6 records +2.6 pp accuracy for +45.6% method cost.
- Against M2, M6 is only 0.4 pp lower in accuracy while using 26.9% less method cost.
- M6's mean latency is 38.55 s, versus 25.38 s for M2 and 23.23 s for M1. The sequential 3+4 fallback path explains why adaptive compute can save candidate cost without improving wall-clock latency.

![Accuracy-cost Pareto plot](results/full/figures/fig1_pareto_cost.png)

![Accuracy-latency Pareto plot](results/full/figures/fig2_pareto_latency.png)

The early-stop rate falls sharply with difficulty:

| Tier | Early stops | M6 runs | Early-stop rate |
|---|---:|---:|---:|
| GSM8K / Easy | 85 | 90 | 94.4% |
| MATH-500 / Medium | 31 | 90 | 34.4% |
| AIME / Hard | 5 | 90 | 5.6% |

![M6 early-stop rate by difficulty](results/full/analysis/m6_early_stop_by_difficulty.png)

The high Easy stop rate supports M6's cost efficiency there. On AIME, early agreement is rare and M6 pays the sequential fallback latency in nearly all runs. M6 should therefore be described as a cost/accuracy option whose value depends on difficulty, not as a general latency improvement.

## 8. M5 Reflection transitions

Initial-answer correctness was computed from the stored M5 `initial_answer` using the grading semantics used for this experiment; final correctness is the recorded `is_correct` field. There are 270 M5 run records.

| Transition | Count | Denominator | Rate |
|---|---:|---:|---:|
| Wrong → Correct | 2 | 126 initially wrong | 1.6% repair rate |
| Wrong → Wrong | 124 | 126 initially wrong | 98.4% |
| Correct → Wrong | 3 | 144 initially correct | 2.1% regression rate |
| Correct → Correct | 141 | 144 initially correct | 97.9% |

The initial answer was correct in 144/270 runs (53.3%); the final reflection answer was correct in 143/270 (53.0%). In this run, reflection caused one net fewer correct result. The very small repair count does not support reflection as a reliable correction step under this prompt/model setup.

![M5 Reflection correctness transitions](results/full/analysis/m5_reflection_transitions.png)

## 9. Failure and grading audit

- The full result contains 1,710 experiment records with the expected method counts: M0 = 90 and M1–M6 = 270 each. Each subset has 30 distinct questions.
- There were four budget-state `WinError 5` request log entries. Each later had a successful request with the same request identity, and all experiment records reference responses. These errors left duplicate failed-attempt rows but no missing experiment outcome.
- The grading pipeline recorded 34 final-answer extraction failures. In total, 160 records were marked ungradable and treated as incorrect: M0 14, M1 10, M2 7, M3 32, M4 41, M5 49, and M6 7. Twenty-four M1/M2/M6 records had no valid vote after candidate filtering.
- M4 had four verifier JSON parse failures. This is separate from final-answer grading and is included as a limitation of the recorded M4 selection outcomes.

These counts describe the limitations of the grading pipeline used for this experiment. The ungradable rate means the reported accuracy—especially for MATH-500 and AIME—should be read as the run's recorded metric, not as a clean estimate of true mathematical correctness.

## 10. Limitations and conclusion

The evaluation has 30 questions per tier and only three repeated runs for stochastic methods. The bootstrap intervals are wide. The AIME subset is limited to 2023 and 2024 AIME I, and public benchmark contamination cannot be ruled out. The ungradable-answer rate and four M4 JSON failures further weaken fine-grained comparisons.

Within these limits, M2 gives the highest recorded overall accuracy, but its gain over M1 costs roughly twice as much. M3/M4 show a negative observed verifier trade-off. M6 preserves nearly all M2 accuracy at lower method cost, especially on Easy, while its sequential fallback makes it slow on Medium and Hard. Reflection produces few repairs and slightly more regressions than repairs. Additional work should prioritize grader coverage, verifier calibration, and a larger difficulty-stratified evaluation before making broad claims.

