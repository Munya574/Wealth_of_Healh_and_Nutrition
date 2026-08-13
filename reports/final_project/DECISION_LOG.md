# Decision Log — D1–D14

This table preserves every approved decision and records the implementation result, evidence, restriction, and final status. The course release does not reopen or silently revise any decision.

| ID | Approved decision | Implementation result | Evidence | Restriction / limitation | Final status |
|---|---|---|---|---|---|
| D1 | Product architecture | One router selects an explicit tier and returns the common risk contract. | risk_engine/calibration/calibrator_metric_summary.csv; external_validation_2011_2012/results/external_calibration_metrics.csv | R1/R2 route correctly but abstain; R5 is deterministic, not a learned prediction. | implemented |
| D2 | Historical pipeline status | Documentation labels the old RF-to-five-features-to-LR flow historical, not default. | reports/actionable_model_redesign_report.md; reports/risk_product/modeling_methodology_v3.md | Historical files are preserved and not rewritten. | implemented |
| D3 | Separation of responsibilities | Risk output and recommendation output are separate objects with separate versions and evidence. | recommendation_engine/recommendation_outputs_development.csv | Recommendation coverage is not recommendation-outcome effectiveness. | implemented |
| D4 | R1 abstention | R1 always returns INCONCLUSIVE with LIMITED SUPPORT. | risk_engine/thresholds/threshold_policies.json; external_validation_2011_2012/results/external_band_summary.csv | No user-facing R1 Low/Elevated/High. | implemented |
| D5 | Screening harm priority | Low requires NPV and false-negative gates; High requires specificity/PPV gates. | risk_engine/thresholds/policy_confusion_summary.csv; external_validation_2011_2012/results/external_policy_confusion.csv | Sensitivity is not maximized without bound; High specificity remains protected. | implemented |
| D6 | Global threshold policy first | One global policy is applied, then specified subgroups return INCONCLUSIVE. | risk_engine/thresholds/subgroup_threshold_metrics.csv; external_validation_2011_2012/results/external_subgroup_metrics.csv | Restrictions remain conservative even where external subgroup AUC improved; no post-external policy change. | implemented |
| D7 | Risk bands | R3/D1/D2/D3 can emit validated bands; R1/R2 emit INCONCLUSIVE. | risk_engine/thresholds/threshold_policies.json; risk_engine/thresholds_attempt1_pre_post_abstention_gate/threshold_policies.json | R1 and R2 have no Low/High cutoffs; several supported-tier subgroups abstain. | implemented with restriction |
| D8 | Numeric probability display | Internal scores are retained; public contract always sets numeric display allowed to false. | risk_engine/models; prototype/risk-first-v3 | External validation did not trigger reconsideration because no post-result scope change is allowed and the task explicitly retains the course display policy. | implemented |
| D9 | BMI handling | BMI selects Body-supported R3 only when observed or derived from observed height/weight; never creates an action. | test_results/pytest_risk_engine_router.txt; external_validation_2011_2012/results/external_calibration_metrics.csv | R3 remains current-status screening, not future risk or causal explanation. | implemented |
| D10 | Recommendation architecture | Returns one primary and at most one secondary action after observability, safety, gap, guideline, model-support, severity, and preference gates. | recommendation_engine/recommendation_run_manifest.json; recommendation_engine/recommendation_primary_domain_summary.csv | RF importance is unsigned; guideline-only domains rank below stable model-supported gaps. | implemented |
| D11 | Food-pattern role | Food gaps can trigger approved rules; no food variable is claimed to improve Risk Engine prediction. | diet_association/association_final_evidence_table.csv; risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv | FPED food patterns exist only for 2017-2018 and are labeled uncertain for cycle consistency. | implemented with restriction |
| D12 | Prediction versus association methods | Risk models remain unweighted participant prediction; diet associations use design-aware weighted inference plus unweighted sensitivity. | diet_association/association_run_manifest.json; diet_association/association_all_models.csv | Weighted GLM with stratum fixed effects and PSU-clustered covariance is a design-aware approximation, not a full NHANES Taylor estimator. | implemented with restriction |
| D13 | External validation | One final 2011-2012 evaluation used locked models, calibrators, thresholds, and subgroup restrictions. | external_validation_2011_2012/external_cohort_freeze_manifest.json; external_validation_2011_2012/results/external_validation_manifest.json | Temporal NHANES validation is not prospective clinical or geographic external validation. | implemented |
| D14 | Local-only execution | All v3 additions remain in the working tree and local artifact root. | git_status_start.txt; commands.jsonl; git_status_final.txt; local_changes.patch | Final snapshots, patch, manifests, and hashes are local artifacts; no remote or shared write was performed. | implemented |

## Decision details

### D1 — Product architecture

**Approved direction.** Adopt the M1 tier-specific Risk Engine architecture for the course
prototype.

Use:

- R1: behavior only;
- R2: behavior + age + sex;
- R3: behavior + age + sex + observed BMI or BMI derived from observed
  height and weight;
- R4: partial-information clinical screening;
- R5: deterministic project-defined 3-of-5 measurement status.

**Implementation result.** One router selects an explicit tier and returns the common risk contract.

**Validation evidence.** Nested outer-cycle calibration development plus one untouched 2011-2012 evaluation. Evidence: risk_engine/calibration/calibrator_metric_summary.csv, external_validation_2011_2012/results/external_calibration_metrics.csv.

**Safety/restriction.** Prevents cross-tier overclaiming and preserves deterministic R5 wording. Remaining limitation: R1/R2 route correctly but abstain; R5 is deterministic, not a learned prediction.

**Final status.** implemented; outcome `retained`.

### D2 — Historical pipeline status

**Approved direction.** The original pipeline:

11 behavior features
→ Random Forest
→ 5 selected modifiable features
→ Logistic Regression probability
→ recommendation from the same variables

must remain documented as a historical baseline.

It is no longer the default product architecture because behavior-only
prediction remained too weak even after expanding the behavior feature set.

**Implementation result.** Documentation labels the old RF-to-five-features-to-LR flow historical, not default.

**Validation evidence.** Trace historical metrics separately from v3 calibration and external validation. Evidence: reports/actionable_model_redesign_report.md, reports/risk_product/modeling_methodology_v3.md.

**Safety/restriction.** Avoids presenting a weak behavior-only probability as personal disease risk. Remaining limitation: Historical files are preserved and not rewritten.

**Final status.** implemented; outcome `retained`.

### D3 — Separation of responsibilities

**Approved direction.** Separate:

- the Risk Engine, which estimates the current screening signal;
- the Recommendation Engine, which uses modifiable observed behaviors.

The same five behavior variables must not be required to perform both
risk estimation and recommendation generation.

**Implementation result.** Risk output and recommendation output are separate objects with separate versions and evidence.

**Validation evidence.** Independent Risk Engine and Recommendation Engine contract tests. Evidence: recommendation_engine/recommendation_outputs_development.csv.

**Safety/restriction.** Recommendations cannot inherit nonmodifiable risk inputs or imputed values. Remaining limitation: Recommendation coverage is not recommendation-outcome effectiveness.

**Final status.** implemented; outcome `retained`.

### D4 — R1 abstention

**Approved direction.** R1 behavior-only screening should return:

- LIMITED SUPPORT; or
- INCONCLUSIVE

unless the new calibration and threshold analysis provides strong,
predeclared evidence that a user-facing risk class is defensible.

Do not force Low/Elevated/High for R1 merely to complete the interface.

**Implementation result.** R1 always returns INCONCLUSIVE with LIMITED SUPPORT.

**Validation evidence.** Development and untouched-cycle abstention tests. Evidence: risk_engine/thresholds/threshold_policies.json, external_validation_2011_2012/results/external_band_summary.csv.

**Safety/restriction.** Prevents false reassurance or false alarm from weak behavior-only ranking. Remaining limitation: No user-facing R1 Low/Elevated/High.

**Final status.** implemented; outcome `retained`.

### D5 — Screening harm priority

**Approved direction.** Treat the product as an educational screening system.

False negatives are considered more harmful than a moderate number of
false-positive screening alerts.

Threshold analysis should therefore prioritize sensitivity while
preserving a predeclared minimum acceptable specificity.

**Implementation result.** Low requires NPV and false-negative gates; High requires specificity/PPV gates.

**Validation evidence.** Fixed policy confusion metrics and 500-bootstrap intervals. Evidence: risk_engine/thresholds/policy_confusion_summary.csv, external_validation_2011_2012/results/external_policy_confusion.csv.

**Safety/restriction.** Low is withheld when false-negative behavior is unacceptable. Remaining limitation: Sensitivity is not maximized without bound; High specificity remains protected.

**Final status.** implemented; outcome `retained`.

### D6 — Global threshold policy first

**Approved direction.** Evaluate one global calibration and threshold policy first.

Do not silently assign different thresholds by age after observing the
results.

If a global policy performs inadequately for a subgroup, use subgroup
abstention or restriction rather than forcing a classification.

Age-specific thresholding may only appear as a clearly labeled sensitivity
analysis with a predeclared fairness rationale.

**Implementation result.** One global policy is applied, then specified subgroups return INCONCLUSIVE.

**Validation evidence.** Age and sex subgroup calibration and band metrics in development and external cycle. Evidence: risk_engine/thresholds/subgroup_threshold_metrics.csv, external_validation_2011_2012/results/external_subgroup_metrics.csv.

**Safety/restriction.** Avoids silently giving protected groups a different risk definition. Remaining limitation: Restrictions remain conservative even where external subgroup AUC improved; no post-external policy change.

**Final status.** implemented; outcome `retained`.

### D7 — Risk bands

**Approved direction.** The intended user-facing outputs are:

- LOW;
- ELEVATED;
- HIGH;
- INCONCLUSIVE.

Low, Elevated, and High must come from validated calibrated-score
thresholds, not arbitrary equal-width ranges and not an automatic 0.50
cutoff.

The provisional selection standards are:

- Low should target NPV of at least 0.90 where feasible;
- High should target specificity of at least 0.85 and PPV meaningfully
  above the tier prevalence;
- the middle region becomes Elevated;
- unsupported tiers or subgroups return Inconclusive.

If these standards are not achievable, preserve the negative result and
do not invent a risk band.

**Implementation result.** R3/D1/D2/D3 can emit validated bands; R1/R2 emit INCONCLUSIVE.

**Validation evidence.** Development band audit, post-abstention utility gate, and untouched fixed-policy evaluation. Evidence: risk_engine/thresholds/threshold_policies.json, risk_engine/thresholds_attempt1_pre_post_abstention_gate/threshold_policies.json.

**Safety/restriction.** Unsupported bands are preserved as negative results. Remaining limitation: R1 and R2 have no Low/High cutoffs; several supported-tier subgroups abstain.

**Final status.** implemented with restriction; outcome `retained`.

### D8 — Numeric probability display

**Approved direction.** Complete and store tier-specific calibrated probabilities internally.

For the course prototype, do not display an exact personal percentage.

The user-facing product should display:

- qualitative risk band;
- Data Support or Assessment Strength;
- limitations and tier information.

Exact percentages may only be reconsidered after genuinely untouched
external validation demonstrates adequate calibration.

**Implementation result.** Internal scores are retained; public contract always sets numeric display allowed to false.

**Validation evidence.** Router and prototype tests verify no percentage display. Evidence: risk_engine/models, prototype/risk-first-v3.

**Safety/restriction.** Reduces false precision and clinical misinterpretation. Remaining limitation: External validation did not trigger reconsideration because no post-result scope change is allowed and the task explicitly retains the course display policy.

**Final status.** implemented; outcome `retained`.

### D9 — BMI handling

**Approved direction.** Retain BMI in R3 as a separately named Body-Supported Tier.

BMI may improve risk estimation, but it must not:

- be described as a causal explanation;
- become a direct short-term action;
- generate advice when height or weight was imputed rather than observed.

**Implementation result.** BMI selects Body-supported R3 only when observed or derived from observed height/weight; never creates an action.

**Validation evidence.** Observed-vs-imputed BMI routing tests and prototype content test. Evidence: test_results/pytest_risk_engine_router.txt, external_validation_2011_2012/results/external_calibration_metrics.csv.

**Safety/restriction.** Avoids weight stigma, causal claims, and advice based on imputed body data. Remaining limitation: R3 remains current-status screening, not future risk or causal explanation.

**Final status.** implemented; outcome `retained`.

### D10 — Recommendation architecture

**Approved direction.** Use the following hybrid Recommendation Engine:

observed behavior gap
+ stable project Random Forest association/prioritization evidence
+ official evidence-based guideline
+ user constraints
+ safety rules
→ one primary and at most one secondary actionable recommendation

The project model remains relevant for prioritization.

Official guidelines determine direction, range, wording, and safety.

Do not replace the project model with generic advice, but do not allow RF
importance alone to determine recommendation direction or causal claims.

**Implementation result.** Returns one primary and at most one secondary action after observability, safety, gap, guideline, model-support, severity, and preference gates.

**Validation evidence.** Seven unit tests plus 9,478-participant development coverage audit. Evidence: recommendation_engine/recommendation_run_manifest.json, recommendation_engine/recommendation_primary_domain_summary.csv.

**Safety/restriction.** No alcohol-start, medication, imputed-input, demographic, BMI, or unsupported action. Remaining limitation: RF importance is unsigned; guideline-only domains rank below stable model-supported gaps.

**Final status.** implemented; outcome `retained`.

### D11 — Food-pattern role

**Approved direction.** Do not claim that food-pattern variables improved risk prediction.

Retain food-pattern variables for:

- observed behavior-gap identification;
- recommendation interpretability;
- recommendation coverage;
- separate diet–metabolic association analysis.

Keep these evidence categories separate:

- predictive value;
- association evidence;
- guideline support;
- recommendation coverage;
- recommendation-outcome evidence.

**Implementation result.** Food gaps can trigger approved rules; no food variable is claimed to improve Risk Engine prediction.

**Validation evidence.** Food rule eligibility tests, missingness audit, FDR, unweighted/BMI sensitivities. Evidence: diet_association/association_final_evidence_table.csv, risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv.

**Safety/restriction.** Separates predictive, association, guideline, coverage, and outcome evidence. Remaining limitation: FPED food patterns exist only for 2017-2018 and are labeled uncertain for cycle consistency.

**Final status.** implemented with restriction; outcome `retained`.

### D12 — Prediction versus association methods

**Approved direction.** Keep prediction and association analysis methodologically separate.

Prediction models should continue using the existing project validation
contract.

Diet–metabolic association analysis should use NHANES survey weights,
strata, and PSU design where technically supported.

If survey-design variables are unavailable, run and clearly label an
unweighted sensitivity analysis rather than silently treating it as
population-representative.

**Implementation result.** Risk models remain unweighted participant prediction; diet associations use design-aware weighted inference plus unweighted sensitivity.

**Validation evidence.** FDR, cycle consistency, unweighted sensitivity, and BMI sensitivity. Evidence: diet_association/association_run_manifest.json, diet_association/association_all_models.csv.

**Safety/restriction.** Prevents unweighted results from being described as population representative. Remaining limitation: Weighted GLM with stratum fixed effects and PSU-clustered covariance is a design-aware approximation, not a full NHANES Taylor estimator.

**Final status.** implemented with restriction; outcome `retained`.

### D13 — External validation

**Approved direction.** Attempt to construct a genuinely untouched compatible NHANES validation
cycle.

Do not tune after examining it.

If this is impossible, finish all other development work and document the
exact blocker. Do not reuse the legacy holdout as a substitute.

**Implementation result.** One final 2011-2012 evaluation used locked models, calibrators, thresholds, and subgroup restrictions.

**Validation evidence.** 500-bootstrap calibration/policy intervals; age/sex subgroup metrics; no post-result tuning. Evidence: external_validation_2011_2012/external_cohort_freeze_manifest.json, external_validation_2011_2012/results/external_validation_manifest.json.

**Safety/restriction.** Prevents adaptive overfitting to the external cycle. Remaining limitation: Temporal NHANES validation is not prospective clinical or geographic external validation.

**Final status.** implemented; outcome `retained`.

### D14 — Local-only execution

**Approved direction.** All work remains local.

Do not commit, push, create or modify a PR, deploy, update Drive, edit
shared team documents, or perform any remote write.

Preserve all existing local changes and old artifacts.

**Implementation result.** All v3 additions remain in the working tree and local artifact root.

**Validation evidence.** Final Git status, patch, hashes, command ledger, and explicit local-only confirmation. Evidence: git_status_start.txt, commands.jsonl, git_status_final.txt, local_changes.patch.

**Safety/restriction.** Preserves user/team ownership of merge, Drive, deployment, and communication decisions. Remaining limitation: Final snapshots, patch, manifests, and hashes are local artifacts; no remote or shared write was performed.

**Final status.** implemented; outcome `retained`.
