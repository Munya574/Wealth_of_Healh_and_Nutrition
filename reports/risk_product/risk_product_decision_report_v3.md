# Risk Product Decision Report v3

## Answer first

The additive v3 implementation replaces the historical behavior-only RF → five features → LR product flow with a tier-specific Risk Engine (R1–R5) and a separate, guideline-controlled Recommendation Engine (D1–D3). The design works as an educational current-status screening prototype, not as diagnosis, treatment, future-disease prediction, or a clinical probability calculator.

The strongest fixed-policy external results occur when observed body or clinical measurements are available. R3 external AUC was 0.850; R4-D3 external AUC was 0.896. R1 and R2 remain Inconclusive because their user-facing threshold policies were unsupported. Exact percentages are stored internally and never shown (D4, D7–D9).

## What changed and why

- **Historical baseline, preserved:** 11 behavior inputs → RF → five modifiable features → LR → recommendations from those same fields. It remains research provenance, not the default product (D2).
- **Current Risk Engine:** routes to R1 behavior, R2 behavior+context, R3 body-supported, R4 partial measurements, or deterministic R5 complete-rule status (D1).
- **Current Recommendation Engine:** acts only on directly observed modifiable gaps, uses stable RF association to prioritize, and uses official guidance for direction, wording, and safety (D3, D10–D11).
- **Validation:** nested cycle cross-fitting for calibration/threshold development, followed by one frozen untouched 2011–2012 cycle evaluation with no post-result tuning (D5–D8, D13).

## Calibration-development result

| Tier | Calibrator | n | AUC | PR-AUC | Brier | Log loss | ECE | Slope | Intercept | Exact score supported |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 behavior only | uncalibrated | 9478 | 0.648 | 0.465 | 0.212 | 0.613 | 0.018 | 0.895 | -0.084 | no |
| R2 behavior + age/sex | sigmoid | 9478 | 0.720 | 0.539 | 0.196 | 0.575 | 0.022 | 1.023 | 0.026 | yes |
| R3 body-supported | isotonic | 9425 | 0.838 | 0.676 | 0.154 | 0.467 | 0.009 | 0.942 | -0.002 | yes |
| R4-D1 waist | isotonic | 5048 | 0.770 | 0.542 | 0.174 | 0.519 | 0.018 | 0.861 | -0.043 | yes |
| R4-D2 waist + HbA1c | isotonic | 5048 | 0.827 | 0.642 | 0.154 | 0.476 | 0.016 | 0.836 | -0.041 | yes |
| R4-D3 waist + HbA1c + lipids | sigmoid | 5048 | 0.888 | 0.766 | 0.126 | 0.403 | 0.033 | 0.969 | 0.003 | yes |

Source: `risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv` and `risk_product_v3/risk_engine/calibration/calibrator_selection.json`. Lower Brier/log loss/ECE is better; calibration slope near 1 and intercept near 0 are desirable. AUC measures ranking, not calibration.

## Fixed qualitative-band policy

| Tier | Low cutoff | High cutoff | Policy | Development bands | Operating result | Restriction |
|---|---|---|---|---|---|---|
| R3 body-supported | 0.2766 | 0.5598 | supported | Low 43.7%, Elevated 11.5%, High 12.1%, Inconclusive 32.7% | High sens 0.451, spec 0.917, PPV 0.658; Low NPV 0.901 | age_group=60+ → Inconclusive (High-band specificity 0.647 < 0.80) |
| R2 behavior + age/sex | — | — | unsupported | Inconclusive 100.0% | High band failed PPV or minimum-size gate after subgroup abstention | age_group=40-59 → Inconclusive (Low-band NPV 0.803 < 0.85); age_group=60+ → Inconclusive (Low-band NPV 0.783 < 0.85; High-band specificity 0.453 < 0.80) |
| R1 behavior only | — | — | unsupported | Inconclusive 100.0% | D4 requires R1 LIMITED SUPPORT/INCONCLUSIVE; development ROC-AUC 0.648 < 0.70; no fitted calibrator passed the calibration selection policy | none |
| R4-D1 waist | 0.2143 | 0.5192 | supported | Low 26.0%, Elevated 25.6%, High 14.1%, Inconclusive 34.4% | High sens 0.461, spec 0.869, PPV 0.545; Low NPV 0.946 | age_group=60+ → Inconclusive (Low-band NPV 0.815 < 0.85) |
| R4-D2 waist + HbA1c | 0.2500 | 0.5197 | supported | Low 36.6%, Elevated 14.8%, High 14.3%, Inconclusive 34.4% | High sens 0.523, spec 0.887, PPV 0.611; Low NPV 0.929 | age_group=60+ → Inconclusive (Low-band NPV 0.845 < 0.85) |
| R4-D3 waist + HbA1c + lipids | 0.2490 | 0.3648 | supported | Low 22.9%, Elevated 2.8%, High 8.7%, Inconclusive 65.6% | High sens 0.714, spec 0.918, PPV 0.763; Low NPV 0.933 | age_group=60+ → Inconclusive (Low-band NPV 0.842 < 0.85); sex=1.0 → Inconclusive (High-band specificity 0.789 < 0.80) |

Source: `risk_product_v3/risk_engine/thresholds/threshold_policies.json`, `risk_product_v3/risk_engine/thresholds/band_assignment_summary.csv`, and `risk_product_v3/risk_engine/thresholds/policy_confusion_summary.csv`. No 0.50 fallback or age-specific cutoff was used. Restrictions were chosen on development data; the external cycle did not change them (D5–D8).

## Untouched 2011–2012 external evaluation

The adult cohort (n=5,560) and tier eligibility were frozen before outcome construction. R5 had 638 positive statuses among 2,253 complete-five participants; no accuracy is reported because R5 defines the status itself.

| Tier | n | Prev | AUC | PR-AUC | Brier | ECE | High sens | High spec | High PPV | Low NPV | Inconclusive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 behavior only | 4123 | 0.305 | 0.650 | 0.435 | 0.202 | 0.035 | — | — | — | — | 100.0% |
| R2 behavior + age/sex | 4123 | 0.305 | 0.714 | 0.482 | 0.188 | 0.025 | — | — | — | — | 100.0% |
| R3 body-supported | 4089 | 0.305 | 0.850 | 0.665 | 0.143 | 0.012 | 0.371 | 0.951 | 0.702 | 0.907 | 29.6% |
| R4-D1 waist | 2253 | 0.283 | 0.799 | 0.549 | 0.157 | 0.014 | 0.395 | 0.914 | 0.568 | 0.959 | 31.0% |
| R4-D2 waist + HbA1c | 2253 | 0.283 | 0.857 | 0.649 | 0.136 | 0.016 | 0.464 | 0.927 | 0.647 | 0.957 | 31.0% |
| R4-D3 waist + HbA1c + lipids | 2253 | 0.283 | 0.896 | 0.768 | 0.116 | 0.035 | 0.685 | 0.935 | 0.758 | 0.963 | 65.6% |

Source: `risk_product_v3/external_validation_2011_2012/external_cohort_freeze_manifest.json`, `risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv`, `risk_product_v3/external_validation_2011_2012/results/external_band_summary.csv`, and `risk_product_v3/external_validation_2011_2012/results/external_policy_confusion.csv`.

## Recommendation Engine result

The development coverage audit returned a primary action for 9,463 of 9,478 participants. This is **coverage**, not evidence that advice changes an outcome.

| Primary domain | Participants | Share of 9,478 |
|---|---|---|
| sodium | 4248 | 44.82% |
| physical_activity | 3648 | 38.49% |
| alcohol_safety | 398 | 4.20% |
| fiber | 376 | 3.97% |
| sedentary_time | 314 | 3.31% |
| whole_grains | 127 | 1.34% |
| smoking | 109 | 1.15% |
| fruit | 105 | 1.11% |
| sleep_duration | 72 | 0.76% |
| vegetables | 57 | 0.60% |
| ABSTAIN | 15 | 0.16% |
| added_sugar | 9 | 0.09% |

Source: `risk_product_v3/recommendation_engine/recommendation_primary_domain_summary.csv` and `risk_product_v3/recommendation_engine/recommendation_run_manifest.json`.

## Diet–metabolic association result

The separate design-aware association cohort contained 16,327 adults. Of 108 final exposure–outcome rows, 18 were directionally stable; the remaining labels were {'unsupported': 58, 'uncertain': 26, 'inconsistent': 6}. These are associations after within-outcome FDR control, not causal effects or treatment evidence (D11–D12).

| Exposure (per SD) | Outcome | n | OR | 95% CI | FDR q | Cycles | Evidence |
|---|---|---|---|---|---|---|---|
| carb_pct_energy | hdl_component | 12765 | 1.277 | 1.206–1.351 | 4.6e-16 | 3 | directionally stable |
| sat_fat_pct_energy | waist_component | 12873 | 1.225 | 1.164–1.288 | 5.7e-14 | 3 | directionally stable |
| sodium_potassium_ratio | overall_metabolic_syndrome | 10705 | 1.262 | 1.181–1.348 | 9.4e-11 | 3 | directionally stable |
| sugar_g_per_1000kcal | hdl_component | 12765 | 1.211 | 1.145–1.281 | 1.5e-10 | 3 | directionally stable |
| fat_pct_energy | waist_component | 12873 | 1.204 | 1.135–1.278 | 7.4e-09 | 3 | directionally stable |
| sodium_potassium_ratio | waist_component | 12873 | 1.220 | 1.144–1.301 | 8.8e-09 | 3 | directionally stable |
| sodium_potassium_ratio | hba1c_component | 12892 | 1.225 | 1.147–1.309 | 3.2e-08 | 3 | directionally stable |
| fiber_g_per_1000kcal | waist_component | 12873 | 0.835 | 0.785–0.887 | 3.3e-08 | 3 | directionally stable |
| potassium_mg_per_1000kcal | waist_component | 12873 | 0.837 | 0.787–0.891 | 5.9e-08 | 3 | directionally stable |
| sodium_mg_per_1000kcal | overall_metabolic_syndrome | 10705 | 1.191 | 1.112–1.275 | 3.4e-06 | 3 | directionally stable |
| sodium_mg_per_1000kcal | hba1c_component | 12892 | 1.294 | 1.154–1.450 | 8.5e-05 | 3 | directionally stable |
| sodium_potassium_ratio | blood_pressure_component | 13056 | 1.139 | 1.074–1.208 | 0.00025 | 3 | directionally stable |

Source: `risk_product_v3/diet_association/association_final_evidence_table.csv` and `risk_product_v3/diet_association/association_run_manifest.json`.

## Final decision

Use v3 for the course demo with qualitative bands, visible Data Support, explicit Inconclusive states, and one or two safe actions. Do not use it for clinical diagnosis, individual disease probability, medication advice, or claims that a recommendation will improve metabolic status. The exact D1–D14 status and restrictions are in `reports/risk_product/approved_decisions_v3.md`.
