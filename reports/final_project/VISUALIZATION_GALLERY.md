# Visualization Gallery

Every figure below is generated from the source named in the manifest. Product UI screenshots are added after the local app smoke test.

## P01 — Local MVP welcome/input page

**Question:** Does the first screen state purpose, privacy, modes, and claim limits?

![Local MVP welcome/input page](../../figures/product/welcome_input_page.png)

**Interpretation:** The first interaction sets research purpose, local privacy, and the educational-screening boundary.

**Limitation:** Local course prototype; not deployed, clinically validated, or connected to persistent storage.

## P02 — Local MVP body-supported results page

**Question:** Does the result separate qualitative risk, data support, reasons, and actions?

![Local MVP body-supported results page](../../figures/product/results_page.png)

**Interpretation:** The result shows a qualitative R3 band and Data Support without exposing an exact personal percentage.

**Limitation:** Local course prototype; not deployed, clinically validated, or connected to persistent storage.

## P04 — Future longitudinal tracking concept

**Question:** Future longitudinal tracking concept

![Future longitudinal tracking concept](../../figures/product/progress_tracking_concept.png)

**Interpretation:** Session-only weekly trends and adherence patterns; not a validated outcome model.

**Limitation:** Synthetic concept; not connected to the locked risk model or real monitoring.

## P05 — Future monitoring and governance

**Question:** Future monitoring and governance

![Future monitoring and governance](../../figures/product/monitoring_governance_concept.png)

**Interpretation:** Track missingness, drift, calibration, subgroups, abstention, safety events, and versions.

**Limitation:** Synthetic concept; not connected to the locked risk model or real monitoring.

## S01 — Project evolution timeline

**Question:** How did the research move from behavior prediction to a responsible product?

![Project evolution timeline](../../figures/story/project_evolution_timeline.png)

**Interpretation:** Limited behavior-only prediction led to information tiers, external validation, and separate recommendations.

**Limitation:** Stages use different cohorts and are not a single head-to-head experiment.

## S02 — Data-block architecture

**Question:** Which inputs are actionable, contextual, outcome-adjacent, or direct target evidence?

![Data-block architecture](../../figures/story/data_block_architecture.png)

**Interpretation:** Risk assessment may use richer information; recommendations use only observed actionable gaps.

**Limitation:** Future longitudinal inputs are a concept and are not scored by the locked model.

## S03 — Target-component diagram

**Question:** What does the project label represent?

![Target-component diagram](../../figures/story/target_components.png)

**Interpretation:** A participant is positive when at least three observable components are positive.

**Limitation:** HbA1c proxy and missing-component recovery differ from a complete clinical workup.

## S04 — Cohort and missingness

**Question:** How many participants support each analysis tier?

![Cohort and missingness](../../figures/story/cohort_missingness.png)

**Interpretation:** The cleaned table is not the same as the eligible cohort for every model.

**Limitation:** Counts are not all nested because eligibility depends on required variables.

## S05 — Historical-to-current model evolution

**Question:** How did headline discrimination change across project stages?

![Historical-to-current model evolution](../../figures/story/model_evolution_slope.png)

**Interpretation:** Behavior-only ranking was limited; context, body, and measurements added useful information.

**Limitation:** Metrics are not directly comparable across all stages because cohorts and validation designs differ.

## S06 — Information-tier staircase

**Question:** How does the risk output change with available information?

![Information-tier staircase](../../figures/story/information_tier_staircase.png)

**Interpretation:** More informative tiers support stronger qualitative assessment; unsupported tiers abstain.

**Limitation:** A higher tier does not guarantee correctness for an individual.

## S07 — Food-pattern negative result

**Question:** Did mapped food patterns improve behavior-model ROC-AUC?

![Food-pattern negative result](../../figures/story/food_pattern_negative_result.png)

**Interpretation:** The mapped food domains added no detectable ranking gain in this experiment.

**Limitation:** This does not mean diet lacks health relationships or recommendation value.

## S08 — Diet-component association heatmap

**Question:** Which dietary exposures show component-specific observational associations?

![Diet-component association heatmap](../../figures/story/diet_component_heatmap.png)

**Interpretation:** The overall label can hide different component-specific association patterns.

**Limitation:** All 18 stable-labeled rows came from final Model B fits recorded as nonconverged; treat them as exploratory until refit/verified.

## S09 — Recommendation logic

**Question:** What evidence and gates produce an action?

![Recommendation logic](../../figures/story/recommendation_logic.png)

**Interpretation:** No action is produced from an imputed or unobserved user gap.

**Limitation:** Coverage is not proof that an action changes health outcomes.

## S10 — User journey

**Question:** What happens from first interaction to a responsible result?

![User journey](../../figures/story/user_journey.png)

**Interpretation:** Data support determines the allowed output before recommendation logic runs.

**Limitation:** The local MVP is educational and not deployed.

## S12 — Research conclusion

**Question:** What did the full research program teach us?

![Research conclusion](../../figures/story/research_conclusion.png)

**Interpretation:** Behavior supports action; richer information supports assessment; the product keeps these engines separate.

**Limitation:** The system is educational current-status screening, not diagnosis or future-risk prediction.

## S13 — The original pipeline

**Question:** The original pipeline

![The original pipeline](../../figures/story/original_pipeline.png)

**Interpretation:** A plausible starting design that did not deliver strong discrimination.

**Limitation:** Conceptual graphic; real results are shown in technical figures.

## S14 — Calibration changes score meaning, not ranking

**Question:** Calibration changes score meaning, not ranking

![Calibration changes score meaning, not ranking](../../figures/story/calibration_concept.png)

**Interpretation:** Conceptual illustration: group-average observed frequency should match the score.

**Limitation:** Conceptual graphic; real results are shown in technical figures.

## S15 — Thresholds translate a score into a product policy

**Question:** Thresholds translate a score into a product policy

![Thresholds translate a score into a product policy](../../figures/story/threshold_abstention.png)

**Interpretation:** Low and High require support; the middle or restricted subgroup can remain Inconclusive.

**Limitation:** Conceptual graphic; real results are shown in technical figures.

## T01 — External-cycle ROC curves

**Question:** How well do eligible tiers rank positive above negative participants?

![External-cycle ROC curves](../../figures/technical/validation/external_roc_curves.png)

**Interpretation:** Measurement-supported tiers rank outcomes better than body-supported R3.

**Limitation:** This is temporal/cycle validation, not clinical or prospective validation.

## T02 — External-cycle precision–recall curves

**Question:** How does precision change as more positive cases are captured?

![External-cycle precision–recall curves](../../figures/technical/validation/external_pr_curves.png)

**Interpretation:** Measurement-supported tiers rank outcomes better than body-supported R3.

**Limitation:** This is temporal/cycle validation, not clinical or prospective validation.

## T03 — Development reliability curves

**Question:** Do score groups align with observed group frequencies?

![Development reliability curves](../../figures/technical/validation/development_reliability_curves.png)

**Interpretation:** Selected calibration reduces group-level score mismatch; curves still vary at sparse extremes.

**Limitation:** Calibration describes groups and is not an exact individual probability guarantee.

## T04 — R3 High-vs-not-High confusion matrix

**Question:** Among conclusive participants, how often did the High policy align with the observed label?

![R3 High-vs-not-High confusion matrix](../../figures/technical/validation/r3_high_confusion_matrix.png)

**Interpretation:** Counts are reconstructed directly from band-level positives and negatives.

**Limitation:** Abstained n=1,209 are excluded from this 2×2 matrix but disclosed; this is not the Low-band reassurance question.

## T05 — R4-D3 High-vs-not-High confusion matrix

**Question:** Among conclusive participants, how often did the High policy align with the observed label?

![R4-D3 High-vs-not-High confusion matrix](../../figures/technical/validation/r4_d3_high_confusion_matrix.png)

**Interpretation:** Counts are reconstructed directly from band-level positives and negatives.

**Limitation:** Abstained n=1,479 are excluded from this 2×2 matrix but disclosed; this is not the Low-band reassurance question.

## T06 — External risk-band distribution

**Question:** How often does each tier assign Low, Elevated, High, or Inconclusive?

![External risk-band distribution](../../figures/technical/validation/external_risk_band_distribution.png)

**Interpretation:** Abstention is a visible product output, not a hidden missing case.

**Limitation:** Band prevalence depends on cohort eligibility and locked subgroup restrictions.

## T07 — R3 threshold decision plots

**Question:** Why were the low and high cutoffs not automatically 0.50?

![R3 threshold decision plots](../../figures/technical/validation/r3_threshold_decision_plots.png)

**Interpretation:** Low and High answer different operating questions and were chosen before external evaluation.

**Limitation:** Cutoffs are product-policy choices, not clinical standards.

## T08 — External subgroup ROC-AUC heatmap

**Question:** Does ranking performance differ across age and recorded-sex subgroups?

![External subgroup ROC-AUC heatmap](../../figures/technical/validation/external_subgroup_auc_heatmap.png)

**Interpretation:** Subgroup performance is heterogeneous and supports abstention/monitoring rather than a universal claim.

**Limitation:** Subgroup estimates are descriptive; uncertainty and sample size must be read with the source table.

## T09 — Development cycle-by-cycle ROC-AUC

**Question:** Did discrimination remain similar across development cycles?

![Development cycle-by-cycle ROC-AUC](../../figures/technical/validation/development_cycle_auc.png)

**Interpretation:** Cycle variation is visible and informs stability claims.

**Limitation:** Three development cycles provide limited temporal heterogeneity.

## T10 — Development versus external ROC-AUC

**Question:** Did the locked models retain ranking performance in an earlier untouched cycle?

![Development versus external ROC-AUC](../../figures/technical/validation/development_vs_external_auc.png)

**Interpretation:** Eligible tiers retained or improved ranking on the external cycle, without post-result tuning.

**Limitation:** One external NHANES cycle is not clinical or geographic validation.

## T11 — Behavior RF feature stability

**Question:** Which behavior features repeatedly contributed to held-out ranking?

![Behavior RF feature stability](../../figures/technical/validation/behavior_rf_feature_stability.png)

**Interpretation:** A small set of behavior features ranked consistently, but importance is predictive association, not causation.

**Limitation:** Correlated features can split or distort permutation importance.

## T12 — Exploratory diet association forest plot

**Question:** What were the largest stable-labeled diet–component associations?

![Exploratory diet association forest plot](../../figures/technical/validation/diet_association_forest_exploratory.png)

**Interpretation:** Directions are hypothesis-generating only.

**Limitation:** All 18 final stable-labeled Model B rows have converged=False in association_all_models.csv; do not treat this as publication-ready evidence.

## T13 — Calibration metric comparison

**Question:** How did overall probability error behave across cohorts?

![Calibration metric comparison](../../figures/technical/validation/calibration_metric_comparison.png)

**Interpretation:** Calibration error remained measurable and should be monitored even when ROC-AUC is strong.

**Limitation:** ECE depends on binning and all probability metrics are group-level summaries.
