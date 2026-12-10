# Handover: UPF-NeuroCog v2.0

Branch: `anjali/submission-prep`. Prepared by Anjali Mahapatra on 2026-12-09.
Working copy: `C:\Users\anjal\projects\upf-neurocog-work`. Environment: conda env `upf-neurocog-v2`
(`environment.yml`). Large data files are not in git (see `.gitignore`).

## Progress
About **85% of the original plan** is complete (about **95% of the current scope**, since the EEG part was
removed from this submission). All of the data analysis is complete. These are estimates of effort, not quality.

| Workstream | Share of plan | Status |
|---|---|---|
| Data acquisition and the NHANES, BRFSS and SDOH pipelines | 30% | done |
| NOVA classification of all foods, 200 hand labels, validation | 25% | done |
| Pre-specified analysis plan, primary analysis, prediction check | 15% | done |
| Manuscript rewrite to the final design | 15% | draft done; references and checks remain |
| README, `run_all.sh`, DEVELOPER cleanup | 5% | README and `run_all.sh` done; `DEVELOPER.md` not |
| EEG validation on an open dataset | 10% | not started (DEAP not accessible; out of scope here) |

## Final results (as produced by the committed code and plan)
- **Cohort:** NHANES 2017-March 2020, 14,300 in the dietary file, 8,965 adults, 8,092 analysed.
- **Exposure:** mean UPF energy share 54.2% (unweighted; SD 25.8), median 55.5%.
- **Classifier validation** (200 hand-labelled foods, single rater, 100 highest-energy plus 100 random):
  UPF-vs-not accuracy 0.85 (95% CI 0.794 to 0.893); sensitivity 0.888 (0.818 to 0.933); specificity 0.798
  (0.700 to 0.870); precision 0.858 (0.785 to 0.910); four-class accuracy 0.75 (0.686 to 0.805). The acceptance
  rule (>= 0.85) is met with no margin. The keyword baseline scored 0.69, sensitivity 0.50.
- **Primary analysis** (frequent tiredness or trouble concentrating, 19.5% weighted prevalence), OR per 10
  percentage points of UPF share: unadjusted 1.054 (1.016 to 1.094), p = 0.007; primary model M2 **1.033 (0.994 to
  1.074), p = 0.091**; M3 1.023 (0.981 to 1.066), p = 0.273. Quartile trend p = 0.32.
- **Prediction check:** weighted out-of-fold AUROC 0.6365 without UPF share, 0.6383 with it (difference +0.002, 95%
  CI -0.005 to 0.008).
- **Reading:** the unadjusted association shrinks with adjustment and is not distinguishable from no association; UPF
  share adds almost nothing to prediction. The data are cross-sectional, so no causal claim is possible.
- **BRFSS and SDOH (separate, descriptive):** 433,323 respondents; state-level SVI shows no clear gradient
  (Spearman 0.23, p = 0.11, 49 states); race and ethnicity differences are larger. The stress score has 5 components.

## Done
- Pipelines: `analysis/nhanes_pipeline.py`, `brfss_pipeline.py`, `sdoh_equity.py`.
- NOVA: `nova_prepare_input.py`, `nova_llm_classifier.py` (model `openai/gpt-oss-120b` via Groq; all 5,281 unique
  foods classified; `data/nova_classified.csv`), keyword baseline `data/nova_rule.csv`.
- Validation: `label_gold.py`, `gold_agreement.py`, `data/labelling_rules.md`, `data/gold_to_label.csv` (200 of
  200 labelled), `results/gold_validation.json`.
- Analysis: `upf_fatigue_analysis.py` and its final outputs (`results/upf_fatigue_final_*`,
  `figures/upf_fatigue_final_*`).
- `ANALYSIS_PLAN.md` (pre-specified, committed before the final run), with one logged deviation: an interim score on the
  first 101 labels was seen before labelling finished; nothing was changed in response.
- Manuscript draft (`manuscript/manuscript_v2_upf_neurocog_jbhi.md`) and `README.md` rewritten to the final design.
  `run_all.sh` lists the working order but has not been run end to end.
- Files starting `upf_fatigue_dev_rule` are a development run on the keyword baseline: do not report or commit them.

## Not done
1. Manuscript: report the two secondary outcomes (`tired_often`, `concentration_often`), which the plan
   promises (table: `results/upf_fatigue_final_odds_ratios.csv`); label the UPF mean as unweighted or add a
   weighted mean; add the sensitivity, specificity and precision CIs above; add the reference list; add cohort
   characteristics from the actual output; remove the "Items to verify" section when resolved; journal formatting.
2. Regenerate or delete `manuscript/manuscript_v2_upf_neurocog_jbhi.tex`; it still holds the old text.
3. Update `DEVELOPER.md` (it still describes the old integration, DEAP and model-training steps). Move the obsolete
   scripts `integration_pipeline.py`, `model_training.py` and `deap_eeg_pipeline.py` to `analysis/deprecated/`: the first
   two build the label from its own inputs and assign EEG values from the risk score, so they must not be reused.
4. Log in the "Deviations" section of `ANALYSIS_PLAN.md` that BRFSS/SDOH results are reported separately and
   that EEG is out of scope for this submission.
5. EEG validation: not started. DEAP's license needs a permanent academic position. An open alternative (COG-BCI,
   Zenodo) was proposed and not begun.
6. Optional sensitivity analyses listed in the plan (alternative threshold, plausible-energy restriction,
   E-value) were not run. If run later, report them whatever they show.

## Open decisions with Kapil Sir (no reply when this was written)
Approval of the plan; reporting the Groq model; the 0.85 threshold; EEG as future work; extra datasets only under their
own written plan.

## Practical notes
- Set `GROQ_API_KEY` in your own shell to rerun the classifier (never commit a key).
- BRFSS `LLCP2023.XPT` extracts from the CDC zip with a trailing space in the name; rename it.
- Reproduce with `bash run_all.sh` from the repo root.
