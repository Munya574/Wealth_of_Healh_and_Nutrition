# Behavior Model Improvement and Locked Validation Report

**Project:** Wealth of Health and Nutrition  
**Status:** Local research candidate; no commit, push, pull request, or team-file replacement performed  
**Primary audience:** Project teammates, instructors, and technical reviewers  
**Analysis date:** July 31, 2026

## Executive decision

Keep the new harmonized behavior Random Forest as the leading **course/demo candidate**, but do not describe it as a clinical diagnostic model or a calibrated personal disease probability.

The original 14 behavior fields produced a repeated training-only ROC-AUC of **0.646**. Improving how diet, activity, alcohol, and smoking were represented increased that value to **0.676**. A fully nested comparison then selected Random Forest with an outer-fold ROC-AUC of **0.674**. After the model, features, parameters, and threshold were locked, the frozen test cohort produced ROC-AUC **0.654** (95% bootstrap interval **0.632–0.676**), Recall **0.669**, Specificity **0.557**, and F1 **0.532**.

On the identical 2,370 test participants, the locked v2 model improved ROC-AUC by **0.082** over the prior Random Forest (paired bootstrap 95% interval **+0.058 to +0.107**). The improvement is real and useful for a course demonstration. Important limitations remain: probabilities are systematically too high, triglycerides is poorly predicted from available behaviors, and performance for ages 20–39 is close to random.

## 1. Research question and safeguards

The practical question was: can the project improve metabolic-syndrome prediction using better **modifiable-behavior measurements**, without adding target components, post-outcome information, or demographic shortcuts to the recommendation model?

The following safeguards were used:

1. Frozen training UIDs were selected before target audit, feature engineering, or tuning.
2. The frozen test outcomes were not used during feature ablation, algorithm selection, parameter selection, threshold selection, component analysis, or permutation importance.
3. Median imputation was fitted inside each training fold through a pipeline.
4. Feature sets were compared on identical participants and identical repeated folds.
5. Algorithms were compared with 5-fold outer CV and 3-fold inner parameter selection.
6. A lock manifest containing model, feature list, parameters, threshold, and SHA-256 file hashes was written before the final test script selected test outcomes.
7. No result in this report has been pushed or used to overwrite the team dataset.

The team had already evaluated earlier models on this same frozen test split. Therefore, the final evaluation is a **locked-split holdout check**, not a pristine organizational test set that nobody had ever seen.

## 2. Data and target audit

### 2.1 Cohort integrity

The audit selected all **9,478 frozen training participants** in the exact UID-file order. Supplemental joins did not add, remove, duplicate, or reorder participants. Independently rederived recreation and sedentary fields agreed with the Phase 1 fields for every overlapping observation.

| Audit item | Result |
|---|---:|
| Frozen training participants | 9,478 |
| Reliable Day 2 dietary recalls | 8,240 (86.9%) |
| Current-smoking status observed | 9,474 (99.96%) |
| Harmonized past-year alcohol volume observed | 8,141 (85.9%) |
| Past-year abstainers recovered from questionnaire skips | 1,922 |
| Activity-field rederivation conflicts | 0 |

NHANES collects a second 24-hour dietary recall by telephone several days after the first recall, so a two-day mean can reduce reliance on one unusual day when Day 2 is reliable. See the [CDC Day 2 Total Nutrient Intake documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DR2TOT_J.htm).

### 2.2 Alcohol skip-pattern correction

The original `avg_drinks_per_day` field is not average drinks per calendar day. `ALQ130` asks for drinks **on drinking days** and is legitimately skipped by many past-year abstainers. Treating every skip as ordinary missingness created a strong but misleading `alcohol_missing` predictor.

The rejected diagnostic v1 model used that missing indicator and reached ROC-AUC 0.664. The issue was corrected by reconstructing:

- `estimated_drinks_per_week` from drinks per drinking day and past-year drinking frequency;
- `alcohol_abstinent_past_year` as an explicit state;
- cycle-specific frequency mappings because NHANES changed the adult alcohol questions in 2017–2018.

The final v2 model does not use `alcohol_missing`. CDC documents both the meaning of `ALQ130` and the questionnaire redesign in the [2017–2018 Alcohol Use codebook](https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/datafiles/ALQ_J.htm); the earlier quantity-plus-unit format appears in the [2013–2014 codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/ALQ_H.htm).

### 2.3 Medication-inclusive target sensitivity

The frozen primary label uses the existing five-component project rule. A sensitivity audit additionally treated current blood-pressure medication as a positive BP component and current diabetes medication as a positive glucose/HbA1c component. Cholesterol medication was retained only as an audit proxy because it cannot identify whether HDL or triglycerides is the treated indication.

Among frozen training participants:

- 262 labels changed from 0 to 1;
- 183 labels changed from determinable 0 to unresolved because medication changed one known component and remaining missing components could now affect the result;
- 445 primary target states changed in total (4.70%);
- strict five-observed target status changed for 278 participants (2.93%).

The audit confirms material target-definition sensitivity, but it does **not** justify silently replacing the frozen label. If the team adopts medication-inclusive components, it must rebuild eligibility and the frozen split, retrain every supervised model, and document the revised definition. The harmonized metabolic-syndrome definition recognizes treatment for elevated components; see [Alberti et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19805654/).

## 3. Final behavior feature design

The final 23 fields intentionally exclude age, sex, race/ethnicity, BMI, waist, blood pressure, HbA1c, HDL, triglycerides, and all label-derived columns.

| Domain | Final fields | Purpose |
|---|---|---|
| Diet quality and composition | two-day energy; protein, carbohydrate, total-fat and saturated-fat percent of energy; sugar, fiber, sodium and potassium per 1,000 kcal; sodium-to-potassium ratio | Reduce single-day noise and compare composition at different calorie levels |
| Physical activity | vigorous and moderate work; transportation; vigorous and moderate recreation; total moderate-equivalent minutes; sedentary minutes; active-to-sedentary ratio | Represent activity outside recreation and summarize intensity |
| Sleep | hours; distance below 7 or above 9 hours | Preserve possible nonlinear sleep pattern |
| Alcohol | estimated drinks/week; past-year abstinence | Replace questionnaire skip proxy with interpretable past-year exposure |
| Smoking | current smoking | Replace lifetime history with current modifiable behavior |

The fields are candidate predictors, not treatment prescriptions. In particular, alcohol importance must never be translated into advice to start drinking. Prediction association, causal effect, and safe recommendation are different questions.

## 4. Feature-set ablation

All four Random Forests used the same 9,478 participants, the same 5-fold CV repeated three times, the same preprocessing, and the same estimator settings.

![Feature-set ablation](figures/behavior_feature_ablation_auc.png)

| Feature set | Participant-mean OOF ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|
| Current actionable 14 | 0.646 | 0.449 | 0.229 |
| Two-day diet 14 | 0.650 | 0.455 | 0.228 |
| Full activity 17 | 0.652 | 0.457 | 0.228 |
| Final engineered behavior 23 | **0.676** | **0.492** | **0.222** |

The final 23-field set improved ROC-AUC by **0.030** versus the current 14 fields. The paired participant-bootstrap 95% interval was **+0.022 to +0.039**, and the candidate improved all 15 paired folds. Day 2 alone provided only a small gain; the larger improvement came from combining better diet representation, complete activity, harmonized alcohol, and current smoking.

## 5. Nested algorithm comparison

For each outer fold, parameter selection occurred only inside that fold's training partition. The outer validation partition was then scored once. This prevents parameter selection and performance reporting from using the same observations.

![Algorithm comparison](figures/behavior_algorithm_auc.png)

| Algorithm | Nested OOF ROC-AUC | 95% bootstrap interval | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Random Forest | **0.674** | 0.663–0.684 | **0.488** | 0.221 |
| Extra Trees | 0.672 | 0.660–0.683 | 0.487 | 0.225 |
| Histogram Gradient Boosting | 0.670 | 0.659–0.680 | 0.481 | 0.226 |
| Logistic Regression | 0.655 | 0.644–0.666 | 0.470 | **0.211** |

Extra Trees was statistically indistinguishable from Random Forest in the paired comparison. Boosting did not improve discrimination. Logistic Regression had lower discrimination but better Brier score, indicating better probability calibration.

Random Forest was retained because it was marginally strongest, matched the team's existing implementation, and avoided an unnecessary model-family replacement. Final training-only parameters were:

```text
n_estimators = 500
max_depth = None
max_features = "sqrt"
min_samples_leaf = 25
min_samples_split = 40
class_weight = "balanced"
```

The training-only balanced threshold was **0.47**. Nested OOF results at that threshold were Balanced Accuracy 0.633, Recall 0.687, Specificity 0.578, and F1 0.551.

## 6. Component and target sensitivity

![Component results](figures/behavior_component_auc.png)

| Target | Known training n | OOF ROC-AUC |
|---|---:|---:|
| Waist component | 9,311 | 0.682 |
| HbA1c/glucose proxy component | 9,473 | 0.671 |
| HDL component | 9,427 | 0.639 |
| Blood-pressure component | 9,347 | 0.625 |
| Triglycerides component | 5,233 | **0.551** |

The weak triglycerides result explains part of the ceiling on the combined syndrome label: available behavior variables contain little information for separating triglyceride-positive and triglyceride-negative participants.

Target sensitivity produced ROC-AUC 0.675 for the frozen generalized target, 0.637 for the strict five-observed target, and 0.686 for the medication-augmented generalized target. These values are **not** a head-to-head model contest because the labels and eligible cohorts differ. They show that label construction materially changes apparent predictability.

## 7. Stable predictive importance

Permutation importance was calculated only on held-out training folds. A variable was marked stable when it appeared in the top eight in at least 60% of folds and had positive importance in at least 60% of folds.

![Permutation importance](figures/behavior_permutation_importance.png)

Eight fields met the stability rule: vigorous recreational activity, estimated drinks/week, past-year abstinence, two-day energy, total moderate-equivalent activity, sodium density, active-to-sedentary ratio, and moderate recreational activity.

These results identify fields that help prediction after accounting for the others. They do not show a causal direction, an optimal target, or the effect of changing one behavior for one person. A recommendation system must use separate safety rules and established public-health guidance.

## 8. Locked test validation

The lock manifest was written before the final script selected the 2,370 frozen test participants. No parameter or threshold was changed afterward.

| Locked test metric | Result |
|---|---:|
| Participants | 2,370 |
| Positive cases | 813 (34.3%) |
| ROC-AUC | **0.654** |
| ROC-AUC 95% bootstrap interval | 0.632–0.676 |
| PR-AUC | 0.475 |
| Balanced Accuracy | 0.613 |
| Precision | 0.441 |
| Recall | 0.669 |
| Specificity | 0.557 |
| F1 | 0.532 |
| Brier score | 0.226 |

The prior Random Forest on the same UIDs and labels had ROC-AUC approximately 0.572. The paired locked-v2 improvement was **+0.082** (95% interval **+0.058 to +0.107**); PR-AUC improved by 0.088 and Brier decreased by 0.015.

Raw accuracy was 0.596, below the majority-class accuracy of 0.657, because the locked 0.47 threshold intentionally identifies more positive cases. The majority classifier's Balanced Accuracy is 0.500; the model's is 0.613. Accuracy alone is therefore misleading for this class distribution and operating goal.

## 9. Calibration and subgroup limitations

![Calibration](figures/behavior_test_calibration.png)

The calibration curve lies below the diagonal across all deciles: predicted probabilities are systematically higher than observed positive fractions. The displayed score should not be labeled “your probability of metabolic syndrome.” If the demo needs a number, it should be called a **relative behavior-risk signal**, accompanied by a non-diagnostic disclaimer. True probability output requires calibration and evaluation on new untouched data.

![Age-group validation](figures/behavior_test_age_performance.png)

| Age group | n | Prevalence | ROC-AUC (95% interval) | Recall | Specificity |
|---|---:|---:|---:|---:|---:|
| 20–39 | 824 | 15.5% | **0.523 (0.476–0.575)** | 0.328 | 0.645 |
| 40–59 | 800 | 38.0% | 0.643 (0.605–0.681) | 0.661 | 0.556 |
| 60+ | 746 | 51.1% | 0.622 (0.580–0.664) | 0.790 | 0.392 |

The model does not generalize adequately to ages 20–39. Age was not an input, so this failure is not caused by the model directly reading age; it reflects differing prevalence, sample composition, and behavior-to-outcome relationships. The demo should not show a personalized model score for 20–39-year-olds. It can still provide non-personalized, guideline-based behavior education.

Sex and cycle AUCs were broadly similar. Some race/ethnicity groups were small, so their estimates remain descriptive. No subgroup result establishes clinical fairness.

## 10. K-means status

The existing training-only K-means work remains valid as a **descriptive context segmentation**, not a disease predictor. It compares k=2 through k=6 across five seeds and provisionally selects k=3. The k=3 result has mean silhouette 0.181 and pairwise adjusted Rand index about 0.999.

The very high stability means the assignments are reproducible; the low silhouette means the groups are not sharply separated. Profiles are mainly older/lower-income, middle-aged/higher-income, and younger/lower-income participant groups. K-means should support audience description or exploratory tailoring, but it should not determine diagnosis or override individual behavior inputs.

## 11. Recommendation-system readiness

The project is ready to build a guarded educational recommendation demo using the following separation of responsibilities:

1. **Model signal:** Use the locked RF only as a relative screening signal for participants aged 40 and older. Do not present its output as a calibrated probability.
2. **Behavior profile:** Compare user-entered behavior fields with transparent reference ranges.
3. **Recommendation rules:** Generate suggestions from established health guidance and user behavior gaps, not from the sign or importance of a Random Forest feature.
4. **Safety rules:** Never recommend starting alcohol use; never infer causality; never advise medication changes; route clinical questions to a healthcare professional.
5. **Young-adult fallback:** For ages 20–39, suppress the model-derived score and provide only general educational guidance.
6. **Evidence labels:** Mark each output as measured input, model association, or guideline-based suggestion so users can tell them apart.

## 12. Exact reproduction order

The commands below assume execution from the repository root and replace `/path/to/work` with a local work directory. They do not commit or push anything.

```bash
PYTHONPATH=. python scripts/run_behavior_data_quality_audit.py \
  --data /path/to/work/generalized_recovery/nhanes_clean.csv \
  --raw-dir /path/to/raw \
  --train-uids /path/to/work/generalized_recovery/splits/train_uids.csv \
  --output-dir /path/to/work/behavior_improvement_v2

PYTHONPATH=. python scripts/run_behavior_extension_rf_ablation.py \
  --training-data /path/to/work/behavior_improvement_v2/training_behavior_extensions.csv \
  --output-dir /path/to/work/behavior_improvement_v2

PYTHONPATH=. python scripts/run_nested_behavior_models.py \
  --training-data /path/to/work/behavior_improvement_v2/training_behavior_extensions.csv \
  --output-dir /path/to/work/behavior_improvement_v2

PYTHONPATH=. python scripts/run_model_interpretation_and_sensitivity.py \
  --training-data /path/to/work/behavior_improvement_v2/training_behavior_extensions.csv \
  --target-audit /path/to/work/behavior_improvement_v2/target_medication_audit_rows.csv \
  --model /path/to/work/behavior_improvement_v2/behavior_model_training_only.joblib \
  --run-summary /path/to/work/behavior_improvement_v2/nested_algorithm_run_summary.json \
  --output-dir /path/to/work/behavior_improvement_v2

PYTHONPATH=. python scripts/evaluate_locked_behavior_model.py \
  --clean-data /path/to/work/generalized_recovery/nhanes_clean.csv \
  --training-data /path/to/work/behavior_improvement_v2/training_behavior_extensions.csv \
  --raw-dir /path/to/raw \
  --test-uids /path/to/work/generalized_recovery/splits/test_uids.csv \
  --model /path/to/work/behavior_improvement_v2/behavior_model_training_only.joblib \
  --run-summary /path/to/work/behavior_improvement_v2/nested_algorithm_run_summary.json \
  --output-dir /path/to/work/behavior_improvement_v2/locked_validation
```

## 13. Verification index

| Evidence | File |
|---|---|
| Supplemental/target logic | `src/behavior_extensions.py` |
| Nested candidate logic | `src/model_improvements.py` |
| Data-quality audit | `scripts/run_behavior_data_quality_audit.py` |
| Feature ablation | `scripts/run_behavior_extension_rf_ablation.py` |
| Nested model comparison | `scripts/run_nested_behavior_models.py` |
| Components and importance | `scripts/run_model_interpretation_and_sensitivity.py` |
| Locked test evaluation | `scripts/evaluate_locked_behavior_model.py` |
| Prior-vs-v2 paired comparison | `scripts/compare_locked_to_prior_rf.py` |
| Figure generation | `scripts/build_behavior_improvement_figures.py` |
| Local quantitative outputs | `$WOHN_MODELING_RUN/behavior_improvement_v2/` (internal development artifact root) |
| Lock manifest | `$WOHN_MODELING_RUN/behavior_improvement_v2/locked_validation/locked_model_specification.json` |

## 14. Completion checklist

- [x] Preserve the frozen training/test cohort and UID order
- [x] Audit target sensitivity to current BP/diabetes medication
- [x] Add reliable Day 2 diet
- [x] Add work, transport, and total activity
- [x] Replace lifetime smoking history with current smoking
- [x] Detect and correct the alcohol questionnaire skip-pattern proxy
- [x] Run repeated feature ablation
- [x] Run nested RF/Extra Trees/boosting/LR comparison
- [x] Select threshold using training OOF predictions only
- [x] Run component-specific models
- [x] Run held-out-fold permutation stability
- [x] Lock the specification before test evaluation
- [x] Run frozen-test metrics, calibration, and subgroup validation
- [x] Document the 20–39 failure and recommendation guardrail
- [ ] Team review and decision on whether medication-inclusive components should replace the current label
- [ ] Team review before any commit, push, PR, Drive replacement, or notebook integration
- [ ] Build the separate guarded recommendation-system demo

## 15. Bottom line

The redesign achieved a reproducible and statistically supported improvement without adding demographic variables or syndrome components to the behavior model. It is strong enough to make the course demo more meaningful, but it remains a moderate, uncalibrated research model with a serious young-adult limitation. The correct next step is a guarded recommendation layer, not additional test-driven tuning.
