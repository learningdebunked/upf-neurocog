# Analysis plan: UPF-NeuroCog v2.0 (NHANES)

Written on 2026-12-04, **before** the final analysis run. Any later change goes in the
"Deviations" section with a reason.

## 1. Question
Is a higher share of energy from ultra-processed food (UPF) associated with higher odds of
frequent tiredness or trouble concentrating among US adults? This is a cross-sectional
association question. The study does not test causation.

## 2. Data and cohort
- NHANES 2017 to March 2020 pre-pandemic release (combined file; the 2017-2018 cycle is not added again).
- Adults aged 18 or older, with a reliable day-1 dietary recall (status 1) and a positive dietary day-1 weight.
- Flow (from `nhanes_pipeline.py`): 14,300 in the dietary file, 8,965 adults, 8,092 with a reliable recall.

## 3. Exposure: UPF energy share
- `upf_energy_pct` = 100 x energy from foods classified NOVA 4 / total energy from day-1 foods.
- NOVA classes come from an LLM applied to NHANES food descriptions: `openai/gpt-oss-120b` through the
  Groq OpenAI-compatible API, run completed in December 2026, reasoning effort low, with the prompt and
  other settings exactly as committed in `nova_llm_classifier.py`. All 5,281 unique food codes were
  classified before any association was estimated. Foods without a class stay in the denominator; their
  energy share is reported.
- The classifier is **frozen before** any association is estimated. Its settings are chosen from
  accuracy on a development sample and never from the association results.
- Validation: 200 foods hand-labelled by a single rater, the analyst (100 highest-energy foods and 100
  random others), independently and before looking at any LLM label. Report accuracy and UPF-vs-not
  sensitivity, specificity and precision with 95% confidence intervals, by sampling stratum. With one
  rater there is no inter-rater agreement statistic; this is reported as a limitation.
- Acceptance rule: UPF-vs-not accuracy on the consensus gold set of at least 0.85. If not met,
  report it as a limitation. Do not retune the classifier after seeing the association.

## 4. Outcomes (PHQ-9 items, past 2 weeks, scored 0 to 3)
- Primary: `fatigue_symptom` = DPQ040 (tired or little energy) >= 2 **or** DPQ070 (trouble concentrating) >= 2.
- Secondary: `tired_often` (DPQ040 >= 2) and `concentration_often` (DPQ070 >= 2).
- Refused and don't-know answers are missing. The self-harm item is not used.

## 5. Primary analysis
- Survey-weighted logistic regression (dietary day-1 weight), UPF per 10 percentage points.
- Primary model M2: age, sex, race/ethnicity, poverty ratio, education.
- Variance: Taylor linearisation with NHANES strata and PSUs; t distribution with (#PSU - #strata) df.
- Complete cases per model.
- Secondary: UPF quartiles with a trend test; M1 (unadjusted); M3 (M2 plus BMI and total energy, which
  may lie on the causal path, so M3 is not primary).

## 6. Prediction check
Gradient-boosted trees, 5-fold cross-validation, out-of-fold AUROC with and without UPF share, and a
paired bootstrap interval for the difference. No metric is computed on training data.

## 7. Sensitivity analyses
- Rule-based versus LLM NOVA classification.
- If time allows, and reported if run: outcome threshold of >= 1; excluding implausible energy
  intake (< 500 or > 5,000 kcal); an E-value for the primary estimate.

## 8. Population-level equity analysis (descriptive, BRFSS 2023)
- Stress-behaviour score from 5 components (the 2023 file has no fruit or vegetable items); it is a
  researcher-defined index, not a validated instrument.
- Survey-weighted means by race/ethnicity and by state SVI quartile; state-level correlation across the
  49 states in the public file. Ecological, so no individual-level claims.

## 9. EEG
Not part of this submission. Described as planned future validation on an open dataset (to be
confirmed with Kapil Sir).

## 10. Additional datasets
Any further dataset (for example NHANES 2011-2014 with objective cognitive tests, or a longitudinal cohort)
is added only with its own pre-specified protocol written before the data are analysed, and is reported
whatever it shows. It is not part of this submission.

## 11. Reporting
All analyses above are reported whatever they show. No causal language. Limitations to state: cross-sectional
design, a single 24-hour recall, self-reported symptoms, residual confounding, NOVA classification from food
descriptions, single-rater gold labels, state-level SVI.

## Deviations (add dated entries with reasons)
- 2026-12-07: An interim score of the classifier against the first 101 hand labels was run and seen before labelling was complete (UPF-vs-not accuracy 0.86). The pre-specified evaluation will use all 200 labels. No change was made to the classifier, the prompt or the labelling rules in response. This full plan text was committed to the repo after that interim scoring.
- 2026-12-10: BRFSS and SDOH results are reported separately from the NHANES manuscript, and EEG validation is out of scope for this submission (DEAP access not possible).
