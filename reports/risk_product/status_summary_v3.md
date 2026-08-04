# Risk Product Status Summary v3

**Overall status:** locally implemented, tested, externally evaluated, and ready for team review; not committed, pushed, deployed, or copied to shared storage (D14).

| Workstream | Status | Evidence | Remaining limitation |
|---|---|---|---|
| D1–D14 registry/item 19 | Complete | `approved_decisions_v3.md`, `risk_product_v3/approved_decisions.json` | Team acceptance is outside local scope. |
| Nested calibration | Complete | `risk_product_v3/risk_engine/calibration/` | R1 exact score unsupported. |
| Threshold policies | Complete with restrictions | `risk_product_v3/risk_engine/thresholds/` | R1/R2 all Inconclusive; subgroup abstentions remain. |
| R1–R5 router | Complete | `src/risk_engine_v3.py` | Course screening only. |
| Untouched 2011–2012 validation | Complete | `risk_product_v3/external_validation_2011_2012/results/` | Temporal NHANES, not prospective clinical validation. |
| Recommendation Engine | Complete | `risk_product_v3/recommendation_engine/` | Coverage, not effectiveness. |
| Official guideline registry | Complete | `config/guideline_registry_v3.json` | General adult guidance; not individualized care. |
| Diet association | Complete with restriction | `risk_product_v3/diet_association/` | Design-aware approximation; food patterns one cycle. |
| v3 prototype | Complete and browser-QA'd | `prototype/risk-first-v3/` | Static educational demo. |
| Test suite | Complete | `risk_product_v3/test_results/pytest_full_v3_final.txt` | 77 passed; one non-failing physical-core warning. |

## Fixed results

| Tier | n | Prev | AUC | PR-AUC | Brier | ECE | High sens | High spec | High PPV | Low NPV | Inconclusive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 behavior only | 4123 | 0.305 | 0.650 | 0.435 | 0.202 | 0.035 | — | — | — | — | 100.0% |
| R2 behavior + age/sex | 4123 | 0.305 | 0.714 | 0.482 | 0.188 | 0.025 | — | — | — | — | 100.0% |
| R3 body-supported | 4089 | 0.305 | 0.850 | 0.665 | 0.143 | 0.012 | 0.371 | 0.951 | 0.702 | 0.907 | 29.6% |
| R4-D1 waist | 2253 | 0.283 | 0.799 | 0.549 | 0.157 | 0.014 | 0.395 | 0.914 | 0.568 | 0.959 | 31.0% |
| R4-D2 waist + HbA1c | 2253 | 0.283 | 0.857 | 0.649 | 0.136 | 0.016 | 0.464 | 0.927 | 0.647 | 0.957 | 31.0% |
| R4-D3 waist + HbA1c + lipids | 2253 | 0.283 | 0.896 | 0.768 | 0.116 | 0.035 | 0.685 | 0.935 | 0.758 | 0.963 | 65.6% |

## Remaining blockers

There is no implementation blocker. Release, PR, Drive replacement, deployment, team approval, prospective evaluation, and clinical review remain intentionally outside this local-only task.
