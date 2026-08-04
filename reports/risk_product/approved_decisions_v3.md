# Approved Decision Registry and Decision-Status Table v3

**Date recorded:** 2026-08-03  
**Approval state:** approved  
**Canonical source SHA-256:** `fb8e3fdf4c7324ea6e2602c04f003b5ba1511db3bcf1eb375373ae3f815febb3`  
**Decision rule:** Original approved text is preserved verbatim below. No decision was silently changed.

## Decision-status table

| decision_id | decision | implementation_status | evidence_artifact | code_artifact | test_artifact | remaining_limitation | final_status |
|---|---|---|---|---|---|---|---|
| D1 | Product architecture | complete | `risk_engine/calibration/calibrator_metric_summary.csv` | `src/calibration_v3.py; src/risk_engine_v3.py; src/external_cycle_v3.py` | `test_results/pytest_full_v3_final.txt` | R1/R2 route correctly but abstain; R5 is deterministic, not a learned prediction. | **implemented** |
| D2 | Historical pipeline status | complete | `reports/actionable_model_redesign_report.md` | `README.md; reports/risk_product/modeling_methodology_v3.md` | `test_results/pytest_full_v3_final.txt` | Historical files are preserved and not rewritten. | **implemented** |
| D3 | Separation of responsibilities | complete | `recommendation_engine/recommendation_outputs_development.csv` | `src/risk_engine_v3.py; src/recommendation_engine_v3.py` | `test_results/pytest_full_v3_final.txt` | Recommendation coverage is not recommendation-outcome effectiveness. | **implemented** |
| D4 | R1 abstention | complete | `risk_engine/thresholds/threshold_policies.json` | `src/thresholds_v3.py; src/risk_engine_v3.py` | `test_results/pytest_full_v3_final.txt` | No user-facing R1 Low/Elevated/High. | **implemented** |
| D5 | Screening harm priority | complete | `risk_engine/thresholds/policy_confusion_summary.csv` | `src/thresholds_v3.py` | `test_results/pytest_full_v3_final.txt` | Sensitivity is not maximized without bound; High specificity remains protected. | **implemented** |
| D6 | Global threshold policy first | complete | `risk_engine/thresholds/subgroup_threshold_metrics.csv` | `src/thresholds_v3.py; src/risk_engine_v3.py` | `test_results/pytest_full_v3_final.txt` | Restrictions remain conservative even where external subgroup AUC improved; no post-external policy change. | **implemented** |
| D7 | Risk bands | complete with evidence-driven fallback | `risk_engine/thresholds/threshold_policies.json` | `src/thresholds_v3.py` | `test_results/pytest_full_v3_final.txt` | R1 and R2 have no Low/High cutoffs; several supported-tier subgroups abstain. | **implemented with restriction** |
| D8 | Numeric probability display | complete | `risk_engine/models` | `src/risk_engine_v3.py; prototype/risk-first-v3/app.js` | `test_results/pytest_full_v3_final.txt` | External validation did not trigger reconsideration because no post-result scope change is allowed and the task explicitly retains the course display policy. | **implemented** |
| D9 | BMI handling | complete | `test_results/pytest_risk_engine_router.txt` | `src/risk_engine_v3.py; prototype/risk-first-v3/app.js` | `test_results/pytest_full_v3_final.txt` | R3 remains current-status screening, not future risk or causal explanation. | **implemented** |
| D10 | Recommendation architecture | complete | `recommendation_engine/recommendation_run_manifest.json` | `src/recommendation_engine_v3.py; config/guideline_registry_v3.json` | `test_results/pytest_full_v3_final.txt` | RF importance is unsigned; guideline-only domains rank below stable model-supported gaps. | **implemented** |
| D11 | Food-pattern role | complete with evidence limitation | `diet_association/association_final_evidence_table.csv` | `src/recommendation_engine_v3.py; src/diet_association_v3.py` | `test_results/pytest_full_v3_final.txt` | FPED food patterns exist only for 2017-2018 and are labeled uncertain for cycle consistency. | **implemented with restriction** |
| D12 | Prediction versus association methods | complete with technical restriction | `diet_association/association_run_manifest.json` | `src/diet_association_v3.py; scripts/run_diet_association_v3.py` | `test_results/pytest_full_v3_final.txt` | Weighted GLM with stratum fixed effects and PSU-clustered covariance is a design-aware approximation, not a full NHANES Taylor estimator. | **implemented with restriction** |
| D13 | External validation | complete | `external_validation_2011_2012/external_cohort_freeze_manifest.json` | `src/external_cycle_v3.py; scripts/freeze_external_cycle_v3.py; scripts/evaluate_external_cycle_v3.py` | `test_results/pytest_full_v3_final.txt` | Temporal NHANES validation is not prospective clinical or geographic external validation. | **implemented** |
| D14 | Local-only execution | complete | `git_status_start.txt` | `scripts/risk_product_v3_audit.py; reports/risk_product/local_execution_record_v3.md` | `test_results/pytest_full_v3_final.txt` | Final snapshots, patch, manifests, and hashes are local artifacts; no remote or shared write was performed. | **implemented** |

## Full registry

### D1 — Product architecture

**Exact approved decision text**

> Adopt the M1 tier-specific Risk Engine architecture for the course
> prototype.
>
> Use:
>
> - R1: behavior only;
> - R2: behavior + age + sex;
> - R3: behavior + age + sex + observed BMI or BMI derived from observed
>   height and weight;
> - R4: partial-information clinical screening;
> - R5: deterministic project-defined 3-of-5 measurement status.

**Status:** approved  
**Rationale:** Tier-specific models match the information actually available and avoid pretending behavior-only, body-supported, partial-measurement, and complete-rule outputs are the same task.  
**Motivating evidence:** v1 M1 feasibility was clearest; v3 cross-fitted development AUCs ranged from 0.648 (R1) to 0.888 (D3), and untouched 2011-2012 preserved the tier ordering.  
**Affected modules:** src/calibration_v3.py, src/risk_engine_v3.py, src/external_cycle_v3.py  
**Affected tiers:** R1, R2, R3, R4-D1, R4-D2, R4-D3, R5  
**Product behavior:** One router selects an explicit tier and returns the common risk contract.  
**Validation required/result:** Nested outer-cycle calibration development plus one untouched 2011-2012 evaluation.  
**Safety implications:** Prevents cross-tier overclaiming and preserves deterministic R5 wording.  
**Implementation status:** complete  
**Artifacts:** risk_engine/calibration/calibrator_metric_summary.csv, external_validation_2011_2012/results/external_calibration_metrics.csv  
**Remaining limitation:** R1/R2 route correctly but abstain; R5 is deterministic, not a learned prediction.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D2 — Historical pipeline status

**Exact approved decision text**

> The original pipeline:
>
> 11 behavior features
> → Random Forest
> → 5 selected modifiable features
> → Logistic Regression probability
> → recommendation from the same variables
>
> must remain documented as a historical baseline.
>
> It is no longer the default product architecture because behavior-only
> prediction remained too weak even after expanding the behavior feature set.

**Status:** approved  
**Rationale:** The historical pipeline is useful provenance but behavior-only prediction remained too weak to remain the default product.  
**Motivating evidence:** Historical RF/LR artifacts remain; R1 development AUC 0.648 and external AUC 0.650 did not support a user-facing band.  
**Affected modules:** README.md, reports/risk_product/modeling_methodology_v3.md  
**Affected tiers:** historical baseline, R1  
**Product behavior:** Documentation labels the old RF-to-five-features-to-LR flow historical, not default.  
**Validation required/result:** Trace historical metrics separately from v3 calibration and external validation.  
**Safety implications:** Avoids presenting a weak behavior-only probability as personal disease risk.  
**Implementation status:** complete  
**Artifacts:** reports/actionable_model_redesign_report.md, reports/risk_product/modeling_methodology_v3.md  
**Remaining limitation:** Historical files are preserved and not rewritten.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D3 — Separation of responsibilities

**Exact approved decision text**

> Separate:
>
> - the Risk Engine, which estimates the current screening signal;
> - the Recommendation Engine, which uses modifiable observed behaviors.
>
> The same five behavior variables must not be required to perform both
> risk estimation and recommendation generation.

**Status:** approved  
**Rationale:** Risk estimation and action selection answer different questions and require different evidence.  
**Motivating evidence:** Food patterns did not improve prediction; observed-gap guideline logic still achieved recommendation coverage without entering the risk models.  
**Affected modules:** src/risk_engine_v3.py, src/recommendation_engine_v3.py  
**Affected tiers:** R1-R5, Recommendation Engine  
**Product behavior:** Risk output and recommendation output are separate objects with separate versions and evidence.  
**Validation required/result:** Independent Risk Engine and Recommendation Engine contract tests.  
**Safety implications:** Recommendations cannot inherit nonmodifiable risk inputs or imputed values.  
**Implementation status:** complete  
**Artifacts:** recommendation_engine/recommendation_outputs_development.csv  
**Remaining limitation:** Recommendation coverage is not recommendation-outcome effectiveness.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D4 — R1 abstention

**Exact approved decision text**

> R1 behavior-only screening should return:
>
> - LIMITED SUPPORT; or
> - INCONCLUSIVE
>
> unless the new calibration and threshold analysis provides strong,
> predeclared evidence that a user-facing risk class is defensible.
>
> Do not force Low/Elevated/High for R1 merely to complete the interface.

**Status:** approved  
**Rationale:** Behavior-only discrimination and calibration were insufficient for a defensible qualitative risk class.  
**Motivating evidence:** R1 development AUC 0.648 and untouched external AUC 0.650; no fitted calibrator was promoted.  
**Affected modules:** src/thresholds_v3.py, src/risk_engine_v3.py  
**Affected tiers:** R1  
**Product behavior:** R1 always returns INCONCLUSIVE with LIMITED SUPPORT.  
**Validation required/result:** Development and untouched-cycle abstention tests.  
**Safety implications:** Prevents false reassurance or false alarm from weak behavior-only ranking.  
**Implementation status:** complete  
**Artifacts:** risk_engine/thresholds/threshold_policies.json, external_validation_2011_2012/results/external_band_summary.csv  
**Remaining limitation:** No user-facing R1 Low/Elevated/High.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D5 — Screening harm priority

**Exact approved decision text**

> Treat the product as an educational screening system.
>
> False negatives are considered more harmful than a moderate number of
> false-positive screening alerts.
>
> Threshold analysis should therefore prioritize sensitivity while
> preserving a predeclared minimum acceptable specificity.

**Status:** approved  
**Rationale:** For educational screening, missed current positive status is more harmful than a moderate alert burden.  
**Motivating evidence:** Low-band selection explicitly constrained false-negative capture and NPV; High retained a specificity floor.  
**Affected modules:** src/thresholds_v3.py  
**Affected tiers:** R1-R4  
**Product behavior:** Low requires NPV and false-negative gates; High requires specificity/PPV gates.  
**Validation required/result:** Fixed policy confusion metrics and 500-bootstrap intervals.  
**Safety implications:** Low is withheld when false-negative behavior is unacceptable.  
**Implementation status:** complete  
**Artifacts:** risk_engine/thresholds/policy_confusion_summary.csv, external_validation_2011_2012/results/external_policy_confusion.csv  
**Remaining limitation:** Sensitivity is not maximized without bound; High specificity remains protected.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D6 — Global threshold policy first

**Exact approved decision text**

> Evaluate one global calibration and threshold policy first.
>
> Do not silently assign different thresholds by age after observing the
> results.
>
> If a global policy performs inadequately for a subgroup, use subgroup
> abstention or restriction rather than forcing a classification.
>
> Age-specific thresholding may only appear as a clearly labeled sensitivity
> analysis with a predeclared fairness rationale.

**Status:** approved  
**Rationale:** Observed subgroup gaps must not trigger post-hoc age-specific threshold tuning.  
**Motivating evidence:** Development subgroup review identified inadequate bands in age 60+ and one D3 sex subgroup.  
**Affected modules:** src/thresholds_v3.py, src/risk_engine_v3.py  
**Affected tiers:** R3, R4-D1, R4-D2, R4-D3  
**Product behavior:** One global policy is applied, then specified subgroups return INCONCLUSIVE.  
**Validation required/result:** Age and sex subgroup calibration and band metrics in development and external cycle.  
**Safety implications:** Avoids silently giving protected groups a different risk definition.  
**Implementation status:** complete  
**Artifacts:** risk_engine/thresholds/subgroup_threshold_metrics.csv, external_validation_2011_2012/results/external_subgroup_metrics.csv  
**Remaining limitation:** Restrictions remain conservative even where external subgroup AUC improved; no post-external policy change.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D7 — Risk bands

**Exact approved decision text**

> The intended user-facing outputs are:
>
> - LOW;
> - ELEVATED;
> - HIGH;
> - INCONCLUSIVE.
>
> Low, Elevated, and High must come from validated calibrated-score
> thresholds, not arbitrary equal-width ranges and not an automatic 0.50
> cutoff.
>
> The provisional selection standards are:
>
> - Low should target NPV of at least 0.90 where feasible;
> - High should target specificity of at least 0.85 and PPV meaningfully
>   above the tier prevalence;
> - the middle region becomes Elevated;
> - unsupported tiers or subgroups return Inconclusive.
>
> If these standards are not achievable, preserve the negative result and
> do not invent a risk band.

**Status:** approved  
**Rationale:** Qualitative bands need predeclared operating meaning, not equal-width bins or 0.50.  
**Motivating evidence:** R3 and D1-D3 met the development gates after subgroup abstention; R1 and R2 did not.  
**Affected modules:** src/thresholds_v3.py  
**Affected tiers:** R1-R4  
**Product behavior:** R3/D1/D2/D3 can emit validated bands; R1/R2 emit INCONCLUSIVE.  
**Validation required/result:** Development band audit, post-abstention utility gate, and untouched fixed-policy evaluation.  
**Safety implications:** Unsupported bands are preserved as negative results.  
**Implementation status:** complete with evidence-driven fallback  
**Artifacts:** risk_engine/thresholds/threshold_policies.json, risk_engine/thresholds_attempt1_pre_post_abstention_gate/threshold_policies.json  
**Remaining limitation:** R1 and R2 have no Low/High cutoffs; several supported-tier subgroups abstain.  
**Final status:** implemented with restriction  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D8 — Numeric probability display

**Exact approved decision text**

> Complete and store tier-specific calibrated probabilities internally.
>
> For the course prototype, do not display an exact personal percentage.
>
> The user-facing product should display:
>
> - qualitative risk band;
> - Data Support or Assessment Strength;
> - limitations and tier information.
>
> Exact percentages may only be reconsidered after genuinely untouched
> external validation demonstrates adequate calibration.

**Status:** approved  
**Rationale:** An exact percentage implies precision and transportability beyond the current educational evidence.  
**Motivating evidence:** Tier calibrators were fit and externally assessed, but this remains cross-sectional current-status screening rather than prospective clinical risk.  
**Affected modules:** src/risk_engine_v3.py, prototype/risk-first-v3/app.js  
**Affected tiers:** R1-R4  
**Product behavior:** Internal scores are retained; public contract always sets numeric display allowed to false.  
**Validation required/result:** Router and prototype tests verify no percentage display.  
**Safety implications:** Reduces false precision and clinical misinterpretation.  
**Implementation status:** complete  
**Artifacts:** risk_engine/models, prototype/risk-first-v3  
**Remaining limitation:** External validation did not trigger reconsideration because no post-result scope change is allowed and the task explicitly retains the course display policy.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D9 — BMI handling

**Exact approved decision text**

> Retain BMI in R3 as a separately named Body-Supported Tier.
>
> BMI may improve risk estimation, but it must not:
>
> - be described as a causal explanation;
> - become a direct short-term action;
> - generate advice when height or weight was imputed rather than observed.

**Status:** approved  
**Rationale:** BMI improves current-status ranking but is outcome-adjacent and not a short-term behavior.  
**Motivating evidence:** R3 development/external AUC 0.838/0.850, with preserved tier labeling and noncausal wording.  
**Affected modules:** src/risk_engine_v3.py, prototype/risk-first-v3/app.js  
**Affected tiers:** R3  
**Product behavior:** BMI selects Body-supported R3 only when observed or derived from observed height/weight; never creates an action.  
**Validation required/result:** Observed-vs-imputed BMI routing tests and prototype content test.  
**Safety implications:** Avoids weight stigma, causal claims, and advice based on imputed body data.  
**Implementation status:** complete  
**Artifacts:** test_results/pytest_risk_engine_router.txt, external_validation_2011_2012/results/external_calibration_metrics.csv  
**Remaining limitation:** R3 remains current-status screening, not future risk or causal explanation.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D10 — Recommendation architecture

**Exact approved decision text**

> Use the following hybrid Recommendation Engine:
>
> observed behavior gap
> + stable project Random Forest association/prioritization evidence
> + official evidence-based guideline
> + user constraints
> + safety rules
> → one primary and at most one secondary actionable recommendation
>
> The project model remains relevant for prioritization.
>
> Official guidelines determine direction, range, wording, and safety.
>
> Do not replace the project model with generic advice, but do not allow RF
> importance alone to determine recommendation direction or causal claims.

**Status:** approved  
**Rationale:** Project evidence should prioritize actions while official guidance controls direction, wording, and safety.  
**Motivating evidence:** Stable RF support was found for activity, alcohol, sodium, and sedentary domains; guideline-linked rules cover additional observed gaps.  
**Affected modules:** src/recommendation_engine_v3.py, config/guideline_registry_v3.json  
**Affected tiers:** Recommendation Engine  
**Product behavior:** Returns one primary and at most one secondary action after observability, safety, gap, guideline, model-support, severity, and preference gates.  
**Validation required/result:** Seven unit tests plus 9,478-participant development coverage audit.  
**Safety implications:** No alcohol-start, medication, imputed-input, demographic, BMI, or unsupported action.  
**Implementation status:** complete  
**Artifacts:** recommendation_engine/recommendation_run_manifest.json, recommendation_engine/recommendation_primary_domain_summary.csv  
**Remaining limitation:** RF importance is unsigned; guideline-only domains rank below stable model-supported gaps.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D11 — Food-pattern role

**Exact approved decision text**

> Do not claim that food-pattern variables improved risk prediction.
>
> Retain food-pattern variables for:
>
> - observed behavior-gap identification;
> - recommendation interpretability;
> - recommendation coverage;
> - separate diet–metabolic association analysis.
>
> Keep these evidence categories separate:
>
> - predictive value;
> - association evidence;
> - guideline support;
> - recommendation coverage;
> - recommendation-outcome evidence.

**Status:** approved  
**Rationale:** Food patterns can improve recommendation relevance even when they do not improve predictive AUC.  
**Motivating evidence:** Paired food-pattern prediction delta was approximately -0.001; separate association analysis found one-cycle food signals but no cross-cycle FPED replication.  
**Affected modules:** src/recommendation_engine_v3.py, src/diet_association_v3.py  
**Affected tiers:** Recommendation Engine, association analysis  
**Product behavior:** Food gaps can trigger approved rules; no food variable is claimed to improve Risk Engine prediction.  
**Validation required/result:** Food rule eligibility tests, missingness audit, FDR, unweighted/BMI sensitivities.  
**Safety implications:** Separates predictive, association, guideline, coverage, and outcome evidence.  
**Implementation status:** complete with evidence limitation  
**Artifacts:** diet_association/association_final_evidence_table.csv, risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv  
**Remaining limitation:** FPED food patterns exist only for 2017-2018 and are labeled uncertain for cycle consistency.  
**Final status:** implemented with restriction  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D12 — Prediction versus association methods

**Exact approved decision text**

> Keep prediction and association analysis methodologically separate.
>
> Prediction models should continue using the existing project validation
> contract.
>
> Diet–metabolic association analysis should use NHANES survey weights,
> strata, and PSU design where technically supported.
>
> If survey-design variables are unavailable, run and clearly label an
> unweighted sensitivity analysis rather than silently treating it as
> population-representative.

**Status:** approved  
**Rationale:** Prediction validation and population association inference have different contracts.  
**Motivating evidence:** Diet analysis linked 16,327 adults to WTDRD1, SDMVSTRA, and SDMVPSU; a full Taylor-series survey package was unavailable locally.  
**Affected modules:** src/diet_association_v3.py, scripts/run_diet_association_v3.py  
**Affected tiers:** association analysis only  
**Product behavior:** Risk models remain unweighted participant prediction; diet associations use design-aware weighted inference plus unweighted sensitivity.  
**Validation required/result:** FDR, cycle consistency, unweighted sensitivity, and BMI sensitivity.  
**Safety implications:** Prevents unweighted results from being described as population representative.  
**Implementation status:** complete with technical restriction  
**Artifacts:** diet_association/association_run_manifest.json, diet_association/association_all_models.csv  
**Remaining limitation:** Weighted GLM with stratum fixed effects and PSU-clustered covariance is a design-aware approximation, not a full NHANES Taylor estimator.  
**Final status:** implemented with restriction  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D13 — External validation

**Exact approved decision text**

> Attempt to construct a genuinely untouched compatible NHANES validation
> cycle.
>
> Do not tune after examining it.
>
> If this is impossible, finish all other development work and document the
> exact blocker. Do not reuse the legacy holdout as a substitute.

**Status:** approved  
**Rationale:** A genuinely untouched cycle is needed to test transport across time without recycling the legacy holdout.  
**Motivating evidence:** Official 2011-2012 component schemas were compatible; 5,560 adults were frozen before outcome construction and 2,253 had all five measurements.  
**Affected modules:** src/external_cycle_v3.py, scripts/freeze_external_cycle_v3.py, scripts/evaluate_external_cycle_v3.py  
**Affected tiers:** R1-R5  
**Product behavior:** One final 2011-2012 evaluation used locked models, calibrators, thresholds, and subgroup restrictions.  
**Validation required/result:** 500-bootstrap calibration/policy intervals; age/sex subgroup metrics; no post-result tuning.  
**Safety implications:** Prevents adaptive overfitting to the external cycle.  
**Implementation status:** complete  
**Artifacts:** external_validation_2011_2012/external_cohort_freeze_manifest.json, external_validation_2011_2012/results/external_validation_manifest.json  
**Remaining limitation:** Temporal NHANES validation is not prospective clinical or geographic external validation.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

### D14 — Local-only execution

**Exact approved decision text**

> All work remains local.
>
> Do not commit, push, create or modify a PR, deploy, update Drive, edit
> shared team documents, or perform any remote write.
>
> Preserve all existing local changes and old artifacts.

**Status:** approved  
**Rationale:** The user explicitly limited this task to reversible local work.  
**Motivating evidence:** Start/final Git snapshots and the append-only command ledger record local execution; no remote-write tool or Git mutation was used.  
**Affected modules:** scripts/risk_product_v3_audit.py, reports/risk_product/local_execution_record_v3.md  
**Affected tiers:** all  
**Product behavior:** All v3 additions remain in the working tree and local artifact root.  
**Validation required/result:** Final Git status, patch, hashes, command ledger, and explicit local-only confirmation.  
**Safety implications:** Preserves user/team ownership of merge, Drive, deployment, and communication decisions.  
**Implementation status:** complete  
**Artifacts:** git_status_start.txt, commands.jsonl, git_status_final.txt, local_changes.patch  
**Remaining limitation:** Final snapshots, patch, manifests, and hashes are local artifacts; no remote or shared write was performed.  
**Final status:** implemented  
**Reason for revision:** No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.

## Revisions and unsuccessful alternatives

No approved decision was silently revised or superseded. Evidence-driven fallbacks explicitly authorized by the decisions were used:

- D7 fallback: R1/R2 bands were rejected and preserved as INCONCLUSIVE.
- D7 debugging history: the first R2 threshold appeared supported before subgroup abstention, but only three High cases remained and none were positive; the attempt is preserved and a post-abstention utility gate was added.
- D12 restriction: a full Taylor-series survey estimator was unavailable; the result is a design-aware approximation plus unweighted sensitivity, not a population claim.
- D13 fallback was not needed: 2011-2012 was compatible and was evaluated exactly once after cohort freeze.

## Decision traceability contract

Generated code, metrics, thresholds, calibrators, recommendation rules, prototype states, tests, and report claims reference their governing D IDs in source docstrings, manifests, or artifact metadata.
