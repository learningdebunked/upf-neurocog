# Handover: UPF-NeuroCog v2.0

Branch: `anjali/submission-prep`. Prepared by Anjali Mahapatra on 2026-12-07.
Environment: conda env `upf-neurocog-v2` (`environment.yml`). Data files are not in git (see `.gitignore`).

## Done
- **NHANES** (`analysis/nhanes_pipeline.py`): combined 2017-March 2020 release, as Kapil Sir decided. Adults with a
  reliable day-1 recall: 14,300 in the dietary file, 8,965 adults, 8,092 analysed. Survey weights, strata and PSUs
  carried through. PHQ-9 outcomes added: `tired_often` 17.1%, `concentration_often` 6.2%, `fatigue_symptom` 19.5%
  (weighted prevalence).
- **BRFSS 2023** (`analysis/brfss_pipeline.py`): 433,323 respondents. The stress score has 5 components, because
  the 2023 file has no fruit or vegetable items.
- **SDOH** (`analysis/sdoh_equity.py`): state-level SVI (no county identifier in the public BRFSS file), 425,106
  respondents matched. Q4-Q1 gap 0.61 points; state Spearman 0.229 (p = 0.113, 49 states). Race and ethnicity
  differences are larger than the SVI differences.
- **NOVA classification**: `nova_prepare_input.py` (5,281 unique foods), `nova_llm_classifier.py` (model
  `openai/gpt-oss-120b` via Groq; all 5,281 foods classified, `data/nova_classified.csv`), and a keyword baseline
  (`data/nova_rule.csv`, for comparison only).
- **Validation tools**: `label_gold.py`, `gold_agreement.py`, `data/labelling_rules.md`. `data/gold_to_label.csv`
  has 101 of 200 foods labelled. An interim score on those 101 (UPF-vs-not accuracy 0.861) was run early and is
  recorded as a deviation in `ANALYSIS_PLAN.md`.
- **Analysis script**: `analysis/upf_fatigue_analysis.py` (survey-weighted logistic regression plus a
  cross-validated prediction check). Tested on synthetic data. A development run on the keyword baseline exists
  and must not be reported.
- **`ANALYSIS_PLAN.md`**: the pre-specified plan, committed to the repo.
- `run_all.sh`: written but not run end to end.

## Not done (in this order)
1. Label the remaining 99 foods in `data/gold_to_label.csv` using `data/labelling_rules.md`. Use one person, and the
   same rules. If anyone other than Anjali labels them, record that as a dated deviation in `ANALYSIS_PLAN.md`.
   Command: `cd analysis; python label_gold.py --file ../data/gold_to_label.csv` (type only 1, 2, 3 or 4, then Enter).
2. Score all 200 labels once (the output must say `n = 200`):
   `python gold_agreement.py --rater1 ../data/gold_to_label.csv --pred ../data/nova_classified.csv --pred_rule ../data/nova_rule.csv --min_upf_accuracy 0.85`
   Per the plan, do not change the classifier or its prompt after scoring. If 0.85 is not met, report it as a limitation.
3. Only after step 2: add the UPF share to the cohort and run the analysis.
   `python nhanes_pipeline.py --cycles 2019 --outdir ../data/nhanes --nova_csv ../data/nova_classified.csv`
   `python upf_fatigue_analysis.py --cohort ../data/nhanes/nhanes_2017_2020_merged.csv --tag final`
4. Update the manuscript (`manuscript/manuscript_v2_upf_neurocog_jbhi.md` and `.tex`). The draft still describes the
   old design: about 18,000 NHANES participants, DEAP EEG, a "risk label" built from its own inputs, and an AUROC
   target of 0.840. It must match what the code now computes. Use association wording only (cross-sectional data).
5. Update `README.md` and `DEVELOPER.md`. Their command examples do not match the scripts; `run_all.sh` has the
   working order.
6. EEG validation is not included. DEAP could not be obtained (its license needs a permanent academic position).
   An open alternative (COG-BCI, Zenodo) was proposed but not started.

## Open decisions with Kapil Sir (no reply yet when this was written)
Approval of the plan; reporting the Groq model; the 0.85 threshold; EEG as future work; extra datasets only under
their own written plan.

## Practical notes
- Set `GROQ_API_KEY` in your own shell for the classifier (never commit a key).
- BRFSS `LLCP2023.XPT` extracts from the CDC zip with a trailing space in the name; rename it.
- The dead NHANES and USDA links in the old download script were replaced; USDA Food Access Atlas is not used.
- Large data files stay out of git.
