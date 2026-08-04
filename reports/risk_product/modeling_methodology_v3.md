# Modeling Methodology v3

## Scope and evidence labels

This document describes the default additive v3 architecture (D1–D14). It keeps five evidence categories separate: prediction ranking, calibration, threshold operating behavior, association evidence, and recommendation coverage. Historical holdout metrics are not mixed with v3 development or external results.

## Data contract

- Development cycles: 2013–2014, 2015–2016, 2017–2018.
- Development population: frozen training UIDs only; n=9,478 for R1/R2, n=9,425 for R3, n=5,048 complete-five for R4.
- R1–R3 target: unchanged generalized deterministic recovery label.
- R4 target: strict complete-five status.
- R5: deterministic 3-of-5 measurement status, not a fitted prediction model.
- Legacy random holdout: never read for model fitting, calibration, calibrator selection, or threshold selection.
- Random seed: 20260803; bootstrap replicates: 500.

## Fold-safe model and calibration procedure

For each eligible tier and each outer NHANES cycle: (1) hold that entire cycle out; (2) use the other two cycles as outer training; (3) leave each of those two cycles out in turn to create inner out-of-fold raw scores; (4) fit uncalibrated, sigmoid, and isotonic calibrators only on inner OOF scores; (5) refit the fixed LR pipeline on all outer-training rows; (6) score and calibrate the untouched outer cycle; (7) concatenate the three outer-cycle predictions. Numeric preprocessing uses fold-fitted median imputation and standardization; categorical preprocessing uses fold-fitted most-frequent imputation and one-hot encoding. This prevents a participant or outer cycle from teaching its own calibration transform.

Calibrator selection follows the predeclared order: Brier, log loss, ECE, slope/intercept, cycle/subgroup stability, an AUC-damage guard of 0.005, and sigmoid preference unless isotonic improves Brier by at least 0.002 stably.

| Tier | Calibrator | n | AUC | PR-AUC | Brier | Log loss | ECE | Slope | Intercept | Exact score supported |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 behavior only | uncalibrated | 9478 | 0.648 | 0.465 | 0.212 | 0.613 | 0.018 | 0.895 | -0.084 | no |
| R2 behavior + age/sex | sigmoid | 9478 | 0.720 | 0.539 | 0.196 | 0.575 | 0.022 | 1.023 | 0.026 | yes |
| R3 body-supported | isotonic | 9425 | 0.838 | 0.676 | 0.154 | 0.467 | 0.009 | 0.942 | -0.002 | yes |
| R4-D1 waist | isotonic | 5048 | 0.770 | 0.542 | 0.174 | 0.519 | 0.018 | 0.861 | -0.043 | yes |
| R4-D2 waist + HbA1c | isotonic | 5048 | 0.827 | 0.642 | 0.154 | 0.476 | 0.016 | 0.836 | -0.041 | yes |
| R4-D3 waist + HbA1c + lipids | sigmoid | 5048 | 0.888 | 0.766 | 0.126 | 0.403 | 0.033 | 0.969 | 0.003 | yes |

## Threshold procedure

Thresholds use only selected calibrated cross-fitted development predictions. Low is the highest eligible cutoff meeting pooled NPV ≥0.90, false-negative and cycle guards. High is the lowest eligible cutoff meeting specificity ≥0.85, PPV at least 0.05 above tier prevalence, minimum size, and cycle guards. The middle is Elevated. After development subgroup abstention, a final utility gate re-checks the remaining Low/High support. This gate rejected the initial R2 policy because only three High cases remained and none were positive. The failed attempt is preserved under `thresholds_attempt1_pre_post_abstention_gate/` (D5–D7).

| Tier | Low cutoff | High cutoff | Policy | Development bands | Operating result | Restriction |
|---|---|---|---|---|---|---|
| R3 body-supported | 0.2766 | 0.5598 | supported | Low 43.7%, Elevated 11.5%, High 12.1%, Inconclusive 32.7% | High sens 0.451, spec 0.917, PPV 0.658; Low NPV 0.901 | age_group=60+ → Inconclusive (High-band specificity 0.647 < 0.80) |
| R2 behavior + age/sex | — | — | unsupported | Inconclusive 100.0% | High band failed PPV or minimum-size gate after subgroup abstention | age_group=40-59 → Inconclusive (Low-band NPV 0.803 < 0.85); age_group=60+ → Inconclusive (Low-band NPV 0.783 < 0.85; High-band specificity 0.453 < 0.80) |
| R1 behavior only | — | — | unsupported | Inconclusive 100.0% | D4 requires R1 LIMITED SUPPORT/INCONCLUSIVE; development ROC-AUC 0.648 < 0.70; no fitted calibrator passed the calibration selection policy | none |
| R4-D1 waist | 0.2143 | 0.5192 | supported | Low 26.0%, Elevated 25.6%, High 14.1%, Inconclusive 34.4% | High sens 0.461, spec 0.869, PPV 0.545; Low NPV 0.946 | age_group=60+ → Inconclusive (Low-band NPV 0.815 < 0.85) |
| R4-D2 waist + HbA1c | 0.2500 | 0.5197 | supported | Low 36.6%, Elevated 14.8%, High 14.3%, Inconclusive 34.4% | High sens 0.523, spec 0.887, PPV 0.611; Low NPV 0.929 | age_group=60+ → Inconclusive (Low-band NPV 0.845 < 0.85) |
| R4-D3 waist + HbA1c + lipids | 0.2490 | 0.3648 | supported | Low 22.9%, Elevated 2.8%, High 8.7%, Inconclusive 65.6% | High sens 0.714, spec 0.918, PPV 0.763; Low NPV 0.933 | age_group=60+ → Inconclusive (Low-band NPV 0.842 < 0.85); sex=1.0 → Inconclusive (High-band specificity 0.789 < 0.80) |

## Router

The router checks complete five flags first (R5), then D3/D2/D1 observed clinical blocks (R4), then observed/derived BMI with age/sex (R3), age/sex (R2), and behavior (R1). Imputed inputs do not count as observed for routing, recommendation, BMI derivation, or subgroup-restriction checks. R1/R2 remain valid routes but do not force a band.

## External validation

Official 2011–2012 NHANES files were downloaded and hashed. Adult and tier eligibility were frozen before target construction. Locked models, calibrators, thresholds, and restrictions were then evaluated exactly once. No result was used to tune the product.

| Tier | n | Prev | AUC | PR-AUC | Brier | ECE | High sens | High spec | High PPV | Low NPV | Inconclusive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 behavior only | 4123 | 0.305 | 0.650 | 0.435 | 0.202 | 0.035 | — | — | — | — | 100.0% |
| R2 behavior + age/sex | 4123 | 0.305 | 0.714 | 0.482 | 0.188 | 0.025 | — | — | — | — | 100.0% |
| R3 body-supported | 4089 | 0.305 | 0.850 | 0.665 | 0.143 | 0.012 | 0.371 | 0.951 | 0.702 | 0.907 | 29.6% |
| R4-D1 waist | 2253 | 0.283 | 0.799 | 0.549 | 0.157 | 0.014 | 0.395 | 0.914 | 0.568 | 0.959 | 31.0% |
| R4-D2 waist + HbA1c | 2253 | 0.283 | 0.857 | 0.649 | 0.136 | 0.016 | 0.464 | 0.927 | 0.647 | 0.957 | 31.0% |
| R4-D3 waist + HbA1c + lipids | 2253 | 0.283 | 0.896 | 0.768 | 0.116 | 0.035 | 0.685 | 0.935 | 0.758 | 0.963 | 65.6% |

## Interpretation limits

The outcome is contemporaneous project-defined component status, not future disease incidence. A different NHANES cycle tests temporal transport but is not prospective, geographic, or clinical-site validation. High sensitivity/specification values apply only to conclusive rows under the locked abstention policy. Exact percentages are not user-facing (D8).
