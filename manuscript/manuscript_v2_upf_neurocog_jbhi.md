# UPF-NeuroCog v2.0: LLM-Based NOVA Food Classification and Its Association with Cognitive Fatigue in U.S. Adults Using NHANES 2017–March 2020

**Target journal:** IEEE Journal of Biomedical and Health Informatics (JBHI)  
**Manuscript status:** Working draft; references, tables, and journal formatting require final verification.

---

## Abstract

**Background:** Ultra-processed food (UPF) intake is a potentially relevant dietary exposure for population health research. Estimating UPF intake from large dietary-recall datasets requires food-level classification, and manual NOVA coding can be resource intensive. This study developed an LLM-assisted food-classification workflow and examined the cross-sectional association between UPF energy share and self-reported fatigue-related symptoms among U.S. adults.

**Methods:** Food descriptions from the National Health and Nutrition Examination Survey (NHANES) 2017–March 2020 pre-pandemic release were classified using an LLM-based NOVA workflow. The classifier processed 5,281 unique food codes. A single analyst independently labelled a 200-item validation sample comprising 100 high-energy items and 100 randomly selected additional items. The pre-specified validation criterion was at least 0.85 accuracy for classifying foods as UPF versus not UPF. The analytical NHANES cohort included adults aged 18 years or older with a reliable first-day dietary recall and a positive dietary sample weight. UPF energy share was calculated as the percentage of total first-day energy contributed by NOVA group 4 foods. The primary outcome was a composite fatigue symptom indicator based on selected PHQ-9 items. Survey-weighted logistic regression estimated odds ratios per 10-percentage-point increase in UPF energy share.

**Results:** The final analytical cohort included 8,092 adults. The LLM classifier achieved 0.75 four-class accuracy and 0.85 UPF-versus-not-UPF accuracy (sensitivity 0.888, specificity 0.798, and precision 0.858) in the 200-item single-rater validation. The pre-specified binary accuracy threshold was met. Mean UPF energy share was 54.15% (SD 25.84) among 8,090 participants with calculable exposure. In the unadjusted model, each 10-percentage-point increase in UPF energy share was associated with higher odds of the primary fatigue symptom outcome (OR 1.054, 95% CI 1.016–1.094; p=0.007). The association was attenuated after sociodemographic adjustment (OR 1.033, 95% CI 0.994–1.074; p=0.091) and further adjustment for BMI and total energy intake (OR 1.023, 95% CI 0.981–1.066; p=0.273). In five-fold cross-validation, adding UPF energy share changed the weighted AUROC from 0.6365 to 0.6383 (difference 0.0019; 95% CI −0.0045 to 0.0079).

**Conclusions:** The LLM-assisted workflow met the pre-specified binary UPF classification accuracy threshold in a 200-item, single-rater validation sample. In NHANES, the unadjusted association between UPF energy share and fatigue symptoms was attenuated and was not statistically significant after sociodemographic adjustment. The small change in cross-validated AUROC indicates little incremental predictive contribution from UPF energy share in the evaluated model. These cross-sectional findings do not establish causality. Independent multi-rater validation and replication in other datasets are needed.

**Keywords:** ultra-processed food; NOVA; large language model; NHANES; dietary recall; fatigue; PHQ-9; survey-weighted logistic regression; prediction; model validation.

---

## 1. Introduction

Ultra-processed foods (UPFs) are commonly identified using the NOVA classification system, which groups foods according to the nature, extent, and purpose of industrial processing. NOVA group 4 comprises ultra-processed food products. Estimating UPF intake in population datasets requires assigning food descriptions or food codes to NOVA groups and combining those classifications with dietary intake information.

Large national dietary surveys provide an opportunity to examine dietary exposures and health-related outcomes in population samples. However, applying NOVA classification to extensive food-code inventories can require substantial manual effort. Large language models (LLMs) may provide a scalable way to classify food descriptions, but their performance should be evaluated against independently assigned human labels before their outputs are used in downstream analyses.

Fatigue and concentration difficulties are relevant self-reported symptoms that can be examined using items from the Patient Health Questionnaire-9 (PHQ-9) in NHANES. The relationship between dietary patterns and these symptoms is complex and may be influenced by sociodemographic and health-related factors. Cross-sectional analyses can estimate associations but cannot establish temporal ordering or causation.

This study had two primary objectives:

1. To develop and evaluate an LLM-assisted workflow for assigning NOVA categories to NHANES food codes, with particular attention to distinguishing NOVA group 4 foods from non-UPF foods.
2. To estimate the cross-sectional association between UPF energy share and fatigue-related symptoms among U.S. adults in the NHANES 2017–March 2020 pre-pandemic dataset.

A secondary objective was to evaluate whether UPF energy share improved out-of-fold prediction of the primary symptom outcome beyond the other model features. BRFSS/SDOH analyses are separate descriptive work and are not part of the NHANES individual-level analysis reported in this manuscript.

---

## 2. Data and Methods

### 2.1 Study design and data source

This study used the NHANES 2017–March 2020 pre-pandemic release. NHANES is a complex, multistage survey designed to represent the civilian, noninstitutionalized U.S. population. The present analysis used first-day dietary recall information and relevant demographic, examination, and questionnaire variables.

The source dietary day-1 file contained 14,300 records. The analysis was restricted to adults aged 18 years or older, participants with a reliable first-day dietary recall, and participants with a positive first-day dietary sample weight.

### 2.2 Analytical cohort

The cohort selection flow was:

| Cohort step | Participants |
|---|---:|
| First-day dietary file | 14,300 |
| Age 18 years or older | 8,965 |
| Reliable day-1 dietary recall | 8,092 |
| Positive day-1 dietary sample weight | 8,092 |

The final analytical cohort therefore included 8,092 adults. The number with a calculable UPF energy share was 8,090 because exposure values were unavailable for two records.

### 2.3 LLM-assisted NOVA food classification

The classification workflow assigned food descriptions to one of the four NOVA groups:

- **NOVA 1:** Unprocessed or minimally processed foods.
- **NOVA 2:** Processed culinary ingredients.
- **NOVA 3:** Processed foods.
- **NOVA 4:** Ultra-processed food products.

The LLM classifier used the `openai/gpt-oss-120b` model through the Groq API. The model and prompt configuration were defined in the project classifier implementation. The workflow classified 5,281 unique food codes before estimating the dietary-outcome associations.

Food descriptions were classified individually. The classifier was frozen before the association analyses; the association results were not used to retune the classifier or its prompt.

### 2.4 Manual validation sample

A 200-item gold-label sample was created for validation. It consisted of 100 high-energy food items and 100 randomly selected additional items. One analyst assigned the reference NOVA labels independently of the LLM predictions.

The gold-label distribution was:

| NOVA group | Gold-labelled items |
|---|---:|
| NOVA 1 | 43 |
| NOVA 2 | 2 |
| NOVA 3 | 39 |
| NOVA 4 | 116 |
| **Total** | **200** |

The primary validation target was binary UPF status: NOVA group 4 versus NOVA groups 1–3. The pre-specified acceptance criterion was an accuracy of at least 0.85 for this binary classification. Four-class accuracy was also reported. Sensitivity, specificity, and precision were calculated for the binary classification.

Because the reference labels were assigned by one analyst, this validation does not provide an inter-rater reliability estimate. The sample's two selection strata should be considered when interpreting the validation results; estimates from this sample should not automatically be interpreted as unbiased estimates of performance across all possible food descriptions.

### 2.5 UPF energy share

The primary dietary exposure was the percentage of total first-day energy contributed by NOVA group 4 foods:

\[
\text{UPF energy share (\%)} =
100 \times
\frac{\text{Energy from NOVA 4 foods}}
{\text{Total first-day energy}}
\]

Foods without an assigned NOVA classification were retained in the total-energy denominator and were not counted as NOVA 4 energy. The pipeline reported a mean unclassified energy share of 0.0% in the merged analytical dataset.

The exposure was analysed continuously, with odds ratios expressed per 10-percentage-point increase. Quartiles of UPF energy share were also examined as a secondary analysis.

### 2.6 Outcomes

The symptom variables were derived from PHQ-9 items in NHANES. The two relevant items were:

- **DPQ040:** Feeling tired or having little energy.
- **DPQ070:** Trouble concentrating on things, such as reading the newspaper or watching television.

Responses were recorded on the PHQ-9 frequency scale. The primary binary outcome, `fatigue_symptom`, was defined as a response of at least 2 (“more than half the days”) on either DPQ040 or DPQ070.

Two secondary outcomes were analysed separately:

- `tired_often`: DPQ040 response of at least 2.
- `concentration_often`: DPQ070 response of at least 2.

Refused and “don't know” responses were treated as missing. The self-harm item was not used in this study.

### 2.7 Statistical analysis

Survey-weighted logistic regression was used to estimate the association between UPF energy share and the primary binary symptom outcome. The first-day dietary sample weight was used. NHANES strata and primary sampling units were incorporated, with Taylor-series linearization used for variance estimation. The analysis used the survey design degrees of freedom based on the number of primary sampling units minus the number of strata. Complete-case observations were used for each model.

Three models were specified:

- **M1 (unadjusted):** UPF energy share only.
- **M2 (primary adjusted model):** UPF energy share, age, sex, race/ethnicity, poverty-income ratio, and education.
- **M3 (additional adjustment):** M2 covariates plus BMI and total energy intake.

M2 was the primary adjusted model. M3 was treated as an additional model because BMI and total energy intake may be related to pathways connecting diet and health outcomes; adjustment for these variables may therefore change the estimand.

Secondary analyses examined UPF energy-share quartiles and a test for linear trend. The two individual symptom outcomes were also examined separately.

### 2.8 Predictive analysis

A separate predictive analysis compared out-of-fold performance for a base model and a model that additionally included UPF energy share. Five-fold cross-validation was used. The primary reported metric was the area under the receiver operating characteristic curve (AUROC). Weighted and unweighted AUROC values were reported. The difference in weighted AUROC was accompanied by a paired interval estimate.

Predictive performance was treated as an exploratory assessment of incremental prediction, not as evidence of a causal dietary effect. SHAP feature rankings, where reported, were interpreted descriptively rather than causally.

### 2.9 Separate BRFSS/SDOH work

BRFSS 2023 and social-determinants-of-health data were not pooled with NHANES at the participant level and were not included in the NHANES fatigue regression models reported here. A separate descriptive analysis plan concerns a researcher-defined five-component stress-behaviour score and state-level or group-level SDOH comparisons. Because this is a distinct analysis with a different dataset and unit of analysis, its results should be reported separately and should not be described as an extension of the NHANES individual-level cohort.


### 2.10 Research integrity and analysis deviations

An interim validation score was observed after 101 items had been labelled. The final validation reported here uses the complete 200-item gold-label sample. The classifier, prompt, and labelling rules were not changed in response to the interim score. The final validation was evaluated against the pre-specified binary accuracy threshold of 0.85.

---

## 3. Results

### 3.1 Cohort and UPF energy share

The final NHANES analytical cohort included 8,092 adults. UPF energy share was calculable for 8,090 participants. The mean UPF energy share was 54.15% (SD 25.84), with a median of 55.47% and an interquartile range from 35.10% to 74.03%. The observed range was 0% to 100%.

### 3.2 LLM classifier validation

In the 200-item single-rater gold-label sample, the LLM classifier achieved four-class NOVA accuracy of 0.75 (95% CI 0.686–0.805). For the binary distinction between NOVA group 4 and groups 1–3, accuracy was 0.85 (95% CI 0.794–0.893), meeting the pre-specified acceptance threshold.

Binary performance was:

| Metric | LLM classifier | 95% CI |
|---|---:|---:|
| UPF-versus-not-UPF accuracy | 0.850 | 0.794–0.893 |
| Sensitivity | 0.888 | Not available in current output |
| Specificity | 0.798 | Not available in current output |
| Precision | 0.858 | Not available in current output |

The rule-based baseline achieved four-class accuracy of 0.535 (95% CI 0.466–0.603) and binary UPF-versus-not-UPF accuracy of 0.690 (95% CI 0.623–0.750). Its sensitivity was 0.500, specificity 0.952, and precision 0.935. The LLM classifier therefore had higher overall binary accuracy and sensitivity than the rule baseline in this validation sample, while the rule baseline had higher specificity and precision.

No inter-rater agreement statistic is reported because only one analyst produced the reference labels.

### 3.3 Prevalence of symptom outcomes

The weighted prevalence estimates from the NHANES pipeline were:

| Outcome | Participants with observed outcome | Weighted prevalence |
|---|---:|---:|
| Primary fatigue symptom composite | 7,800 | 19.5% |
| Frequent tiredness (`tired_often`) | 7,801 | 17.1% |
| Frequent concentration difficulty (`concentration_often`) | 7,804 | 6.2% |

The regression analysis sample sizes differ slightly from the outcome-observation counts because model-specific covariates were also required.

### 3.4 Association between UPF energy share and fatigue symptoms

In the unadjusted model (M1), each 10-percentage-point increase in UPF energy share was associated with higher odds of the primary fatigue symptom outcome (OR 1.054, 95% CI 1.016–1.094; p=0.007; n=7,798; 1,551 events).

After adjustment for sociodemographic covariates in M2, the estimated association was attenuated and was not statistically significant (OR 1.033, 95% CI 0.994–1.074; p=0.091; n=6,507; 1,297 events).

After additional adjustment for BMI and total energy intake in M3, the estimate was further attenuated (OR 1.023, 95% CI 0.981–1.066; p=0.273; n=6,452; 1,277 events).

| Model | Adjustment | OR per 10-percentage-point increase | 95% CI | p-value | n |
|---|---|---:|---:|---:|---:|
| M1 | Unadjusted | 1.054 | 1.016–1.094 | 0.007 | 7,798 |
| M2 | Sociodemographic covariates | 1.033 | 0.994–1.074 | 0.091 | 6,507 |
| M3 | M2 + BMI + total energy | 1.023 | 0.981–1.066 | 0.273 | 6,452 |

The quartile analysis in M2 did not show statistically significant differences from the reference quartile. The odds ratios were 1.058 for Q2 (95% CI 0.759–1.475; p=0.728), 1.127 for Q3 (95% CI 0.958–1.326; p=0.143), and 1.171 for Q4 (95% CI 0.855–1.602; p=0.311). The p-value for trend was 0.319.

### 3.5 Incremental predictive performance

In five-fold cross-validation, the weighted base-model AUROC was 0.6365. The weighted AUROC after adding UPF energy share was 0.6383, a difference of 0.0019 (95% CI −0.0045 to 0.0079). The corresponding unweighted AUROCs were 0.6241 for the base model and 0.6255 for the model including UPF energy share.

The interval for the weighted AUROC difference included zero. These results do not demonstrate a clear improvement in discrimination from adding UPF energy share to the evaluated model.

---

## 4. Discussion

### 4.1 Principal findings

This study developed an LLM-assisted workflow to classify NHANES food codes according to NOVA and evaluated its performance using a 200-item, single-rater reference sample. The classifier achieved 0.85 accuracy for the binary distinction between NOVA group 4 and non-UPF foods, meeting the pre-specified acceptance threshold. Four-class accuracy was lower, at 0.75, indicating that distinguishing among all four NOVA categories remains more challenging than the binary UPF classification.

In the NHANES analytical cohort, mean UPF energy share was 54.15%. The unadjusted model showed a positive association between UPF energy share and the primary fatigue symptom composite. However, the estimate was attenuated after adjustment for sociodemographic factors and was not statistically significant in the primary adjusted model. Additional adjustment for BMI and total energy intake attenuated the estimate further.

The predictive analysis also showed only a very small change in AUROC after UPF energy share was added to the base model. The confidence interval for this change included zero. Taken together, the adjusted association and predictive results do not support a strong claim that UPF energy share independently explains or predicts fatigue symptoms in this analysis.

### 4.2 LLM-assisted NOVA classification

The validation results suggest that an LLM can support food-code classification at scale, particularly for a binary UPF-versus-not-UPF task. However, the validation has important limitations. The gold sample contained only 200 items, the reference labels came from one analyst, and the sample intentionally included high-energy items alongside randomly selected items. The observed accuracy should therefore be interpreted in the context of this sampling design.

Future validation should include multiple independent raters, adjudication of disagreements, transparent reporting of performance by sampling stratum and NOVA class, and evaluation on an external set of food descriptions. The lower four-class accuracy also indicates that the model should not be treated as a substitute for expert review in ambiguous cases.

### 4.3 Interpretation of the dietary association

The positive unadjusted association was attenuated after sociodemographic adjustment. This change indicates that measured sociodemographic characteristics account for part of the crude association in this sample. The primary adjusted estimate was compatible with both a small inverse association and a modest positive association at the 95% confidence level.

Because the data are cross-sectional, the analysis cannot determine whether dietary intake preceded the reported symptoms. A single 24-hour dietary recall may not represent usual intake, and self-reported symptom measures are not equivalent to a clinical diagnosis or objective cognitive assessment. Residual confounding and measurement error may also affect the estimates.

### 4.4 Predictive analysis

The difference in weighted AUROC between the base model and the model including UPF energy share was small, and its interval included zero. Therefore, the current results do not establish that UPF energy share meaningfully improves prediction of the primary symptom outcome. Prediction and association answer different questions: a variable can have an estimated association without materially improving model discrimination, and neither result establishes causality.

Any feature-importance analysis should be presented as descriptive model interpretation. SHAP values, if included in a later version, should not be interpreted as causal effects or evidence of biological mechanisms.

### 4.5 BRFSS and SDOH scope

The present manuscript reports the NHANES individual-level analysis. BRFSS and SDOH analyses use separate data structures and should be described in a separate analysis or manuscript after their results and methods have been fully checked. State-level associations, if reported, are ecological and cannot be used to infer individual-level relationships.


---

## 5. Limitations

This study has several limitations.

1. **Cross-sectional design:** The analysis estimates associations and cannot establish temporal order or causality.
2. **Dietary measurement:** A single first-day 24-hour recall may not represent an individual's usual dietary intake.
3. **Food classification:** NOVA assignment depends on the available food descriptions. Ambiguous or incomplete descriptions may lead to classification error.
4. **Single-rater validation:** The 200-item gold sample was labelled by one analyst, so inter-rater reliability could not be estimated.
5. **Validation sample design:** The sample combined high-energy items and randomly selected items. Its performance estimates may not directly represent the distribution of all food codes.
6. **Outcome measurement:** Fatigue and concentration symptoms were derived from self-reported PHQ-9 items and are not objective cognitive performance measures or clinical diagnoses.
7. **Residual confounding:** Unmeasured or imperfectly measured factors may influence both dietary intake and reported symptoms.
8. **Complete-case analysis:** The number of observations varied across regression models because of missing outcome or covariate data.
9. **Generalizability:** The findings are based on the NHANES 2017–March 2020 pre-pandemic release and may not generalize to other populations or periods.

---

## 6. Conclusion

An LLM-assisted workflow classified 5,281 unique NHANES food codes and achieved 0.85 accuracy for binary UPF-versus-not-UPF classification in a 200-item, single-rater validation sample, meeting the pre-specified threshold. In the NHANES adult cohort, the unadjusted association between UPF energy share and fatigue symptoms was attenuated after sociodemographic adjustment and was not statistically significant in the primary adjusted model. Adding UPF energy share produced only a small change in cross-validated AUROC, with an interval that included no improvement.

These findings support the feasibility of LLM-assisted NOVA coding as a research workflow, while highlighting the need for stronger multi-rater validation. They do not establish a causal relationship between UPF intake and fatigue. Independent replication, improved dietary measurement, and external classifier validation are warranted.

---

## Data and Code Availability

NHANES data are publicly available from the U.S. Centers for Disease Control and Prevention National Health and Nutrition Examination Survey website: https://wwwn.cdc.gov/nchs/nhanes/.

The project code repository is: https://github.com/learningdebunked/upf-neurocog.

The manuscript should identify the exact public-data files, software versions, classifier configuration, and any restrictions on redistribution in the final `DATA_AVAILABILITY.md` statement.

---

## Items to verify before journal submission

1. Add and verify the complete reference list. The references in the previous draft were not retained because the supplied manuscript did not include a bibliography that could be checked against its claims.
2. Confirm the exact NHANES variable names, survey design variables, dietary weight variable, and coding of the PHQ-9 response categories against the final analysis scripts.
3. Export the final regression and validation tables directly from the saved result files and confirm all confidence intervals and denominators.
4. Add descriptive characteristics for the final analytical cohort from the actual analysis output; do not reuse the earlier unverified cohort values.
5. Report sensitivity and specificity confidence intervals only if they are available from the validation output. They were not present in the supplied terminal results.
6. Decide whether the BRFSS/SDOH work belongs in a separate manuscript or a clearly separated supplementary analysis. Do not combine its sample size with NHANES.
8. Check journal-specific requirements for structured abstracts, word limits, ethics statements, funding, conflicts of interest, and author contributions.

