# Validation Report

## Technical summary

The final eligible tiers use nested whole-cycle development cross-fitting, fold-safe preprocessing and calibration, development-only threshold selection, explicit subgroup abstention, and a one-shot untouched 2011–2012 evaluation. R3 external ROC-AUC was 0.850; R4-D3 was 0.896. These results support temporal external-cycle transport of an educational current-status screen. They do **not** establish diagnosis, future disease risk, clinical validity, prospective utility, or health benefit.

## Split and validation structure

1. **Historical frozen legacy test:** an earlier participant split used for RF/LR course comparison; because the organization had examined it before the v2 redesign, it is not presented as pristine external evidence.
2. **Development cycles (2013–2018):** outer leave-one-cycle-out folds estimate transport across cycles. Preprocessing is learned on each training fold only.
3. **Inner OOF calibration:** calibration is learned without using the outer held-out cycle's outcomes for fitting that fold's map.
4. **Threshold development:** Low/High cutoffs and subgroup restriction checks use cross-fitted development predictions only.
5. **Untouched external cycle (2011–2012):** frozen eligibility, locked models/calibrators/thresholds, one-shot evaluation, and no post-result tuning.

Cycle-based validation is preferable here because NHANES cycles can differ in sampling, measurement, and population mix. Ordinary random k-fold would mix each cycle into every fold and can overstate temporal transport.

## Final external score metrics

| Tier | n | ROC-AUC | PR-AUC | Brier | Log loss | ECE | Calibration slope/intercept | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | 4,123 | 0.650 | 0.435 | 0.202 | 0.593 | 0.035 | 0.977 / -0.085 | research result; all outputs Inconclusive |
| R2 | 4,123 | 0.714 | 0.482 | 0.188 | 0.558 | 0.025 | 0.962 / -0.103 | research result; all outputs Inconclusive |
| R3 | 4,089 | 0.850 | 0.665 | 0.143 | 0.431 | 0.012 | 0.999 / -0.025 | product bands supported |
| R4-D1 | 2,253 | 0.799 | 0.549 | 0.157 | 0.468 | 0.014 | 1.062 / 0.016 | product bands supported |
| R4-D2 | 2,253 | 0.857 | 0.649 | 0.136 | 0.414 | 0.016 | 1.067 / -0.002 | product bands supported |
| R4-D3 | 2,253 | 0.896 | 0.768 | 0.116 | 0.376 | 0.035 | 1.029 / -0.226 | product bands supported |

Bootstrap 95% intervals for every external score/policy metric are preserved in `course_release_v1/locked_artifacts/external_metric_intervals.csv` (500 replicates).

![External ROC curves](../../figures/technical/validation/external_roc_curves.png)

**Interpretation.** R3 and R4 tiers rank positive above negative participants materially better than behavior-only R1/R2. AUC does not determine whether a policy is safe or calibrated.

![External PR curves](../../figures/technical/validation/external_pr_curves.png)

**Interpretation.** PR-AUC is prevalence-sensitive and makes positive-case precision visible; it should be read with each tier's eligibility cohort.

## Locked product-policy metrics

| Tier | Sensitivity | Specificity | PPV | Low-band NPV | Conclusive n | Inconclusive n | Low-band positive harms | High-band negative harms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | — | — | — | — | 0 | 4,123 | 0 | 0 |
| R2 | — | — | — | — | 0 | 4,123 | 0 | 0 |
| R3 | 0.371 | 0.951 | 0.702 | 0.907 | 2,880 | 1,209 | 190 | 107 |
| R4-D1 | 0.395 | 0.914 | 0.568 | 0.959 | 1,555 | 698 | 27 | 104 |
| R4-D2 | 0.464 | 0.927 | 0.647 | 0.957 | 1,555 | 698 | 39 | 88 |
| R4-D3 | 0.685 | 0.935 | 0.758 | 0.963 | 774 | 1,479 | 20 | 39 |

The last two columns are policy-specific harm counts: the source `false_negatives` field means positives assigned **Low**, while `false_positives` means negatives assigned **High**. They are not a single conventional 2×2 matrix.

## Reconciled High-versus-not-High confusion matrices

### R3

| | Predicted not High | Predicted High |
|---|---:|---:|
| Observed negative | 2,093 | 107 |
| Observed positive | 428 | 252 |

Inconclusive participants: **1,209** (not hidden in the matrix).

### R4-D3

| | Predicted not High | Predicted High |
|---|---:|---:|
| Observed negative | 557 | 39 |
| Observed positive | 56 | 122 |

Inconclusive participants: **1,479** (not hidden in the matrix).

![R3 confusion matrix](../../figures/technical/validation/r3_high_confusion_matrix.png)

![R4-D3 confusion matrix](../../figures/technical/validation/r4_d3_high_confusion_matrix.png)

## Calibration and reliability

![Reliability curves](../../figures/technical/validation/development_reliability_curves.png)

Calibration maps score groups to observed group frequencies. It does not improve rank ordering and does not convert an educational score into a verified individual probability. Brier, log loss, ECE, slope, and intercept are all reported because no one summary captures every failure mode.

## Thresholds and abstention

![Threshold audit](../../figures/technical/validation/r3_threshold_decision_plots.png)

Low cutoffs emphasize NPV and minimum band size; High cutoffs emphasize specificity, PPV, and minimum size. Overall selection gates choose the global policy. Subgroup floors are a later safety layer: a globally supported model can still return Inconclusive for an age/recorded-sex group. These are product-policy thresholds, not clinical standards.

![External bands](../../figures/technical/validation/external_risk_band_distribution.png)

R1/R2 preserve their scientific score metrics but force every product output to Inconclusive. R3 and all R4 policies visibly include abstention; no automatic 0.50 fallback exists.

## Cycle stability and external comparison

![Cycle stability](../../figures/technical/validation/development_cycle_auc.png)

![Development versus external](../../figures/technical/validation/development_vs_external_auc.png)

Three development cycles provide limited but meaningful temporal heterogeneity. The external cycle was not used to revise the model, calibrator, cutoff, or restriction.

## Subgroup/fairness audit

![External subgroup audit](../../figures/technical/validation/external_subgroup_auc_heatmap.png)

Age and recorded-sex performance is heterogeneous. The response is visible restriction and monitoring—not a separate causal or biological claim. Subgroup estimates can be noisy and should be interpreted with their n and prevalence.

## Explainability and leakage audit

- Expanded behavior RF uses held-out-fold permutation importance; correlated predictors can split importance and importance does not imply causation.
- Tiered LR coefficients are model associations after preprocessing; they are not treatment effects.
- User-facing reasons describe observed data or tier support and are capped at two.
- Recommendation rationale separates model ranking from guideline direction and safety.
- Target components and derivatives are excluded from R1–R3; R4 is explicitly outcome-adjacent partial-information estimation.
- Preprocessing and calibration are fold-safe according to the locked pipelines and tests; external outcomes were opened only for final evaluation.
- Diet-association outputs are exploratory: all 18 stable-labeled primary fits have `converged=False`, so they are not publication-ready evidence.

## Course-validation coverage

The package includes train/test evaluation, confusion matrices, nested whole-cycle validation, multiple discrimination/calibration/operating metrics, global feature stability, subgroup/fairness auditing, missingness/abstention auditing, and untouched external-cycle evaluation. It therefore exceeds the minimum course rubric while retaining honest limitations.

## Confidence assessment

**Share with caveats.** Predictive and policy results are traceable and reproducible from locked artifacts. The main blockers to stronger claims are the cross-sectional/proxy target, one external cycle, lack of prospective/site validation, no observed intervention outcomes, and exploratory diet-association convergence failures.

## Model-improvement plan without reopening selection

Future research should add prospective follow-up, additional temporal/geographic cohorts, repeated behavior measurements, pre-specified subgroup utility targets, and outcome-impact testing. Any retraining must create a new version and keep the 2011–2012 result locked; it must not tune v3 after the fact.
