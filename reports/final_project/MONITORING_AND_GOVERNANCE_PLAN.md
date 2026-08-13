
# Monitoring and Governance Plan

## Current status

No live deployment, data collection, monitoring service, automated retraining, or ground-truth follow-up currently exists. This is a local educational prototype. The items below are a predeployment plan and the app monitoring page uses explicitly synthetic data.

## Monitoring matrix

| Domain | Measure | Suggested trigger | Action | Owner/review | Limitation |
|---|---|---|---|---|---|
| Input distribution | PSI/standardized mean shifts for each trained feature, by tier and cycle | PSI >0.20 or >0.5 SD sustained | Investigate units, source, survey mode, and cohort before scoring | Data/model owner monthly in any future pilot | No baseline for real app users yet |
| Missingness | observed and missing rate by field, mode, tier, subgroup | +10 percentage points or route collapse | Check questionnaire, units, and source; do not impute into observability | Product/data owner weekly | Consent/nonresponse may be informative |
| Calibration | Brier, log loss, ECE, slope/intercept when outcomes become available | ECE >0.05, slope outside 0.8–1.2, or material CI shift | Suspend exact internal score interpretation; audit before recalibration | Model reviewer quarterly/after labels | Current app has no outcome follow-up |
| Threshold performance | sensitivity, specificity, PPV, Low-band NPV, FP/FN | Low NPV <0.90 pooled or subgroup floor <0.85; High specificity <0.85 pooled or <0.80 subgroup | Increase abstention or pause affected tier; do not tune on the test event | Clinical-method reviewer | Requires unbiased ground truth |
| Subgroups | AUC/PR-AUC/calibration/policy metrics by age, sex and other governed groups | CI-supported material gap or floor failure | Investigate data/process; restrict rather than silently alter definitions | Fairness review | NHANES categories are limited and sample sizes vary |
| Abstention | Inconclusive rate and reason mix | +10 points, >70% in a supported tier, or new dominant reason | Check missingness, subgroup shift, artifact/version mismatch | Product/model owner | High abstention can be safer than forced labels |
| Recommendation distribution | primary domain share and abstain rate | >20-point domain shift or sudden zero domain | Verify units, guideline version, support file and rules | Recommendation owner | Distribution does not measure benefit |
| Safety events | alcohol-start, medication, imputed-input, demographic/BMI actions | any event | Disable affected rule, preserve incident, review code/data | Safety owner immediately | User-reported harms need a reporting channel |
| Versioning | model, calibration, threshold, guideline, data-source versions | any unapproved mismatch | Fail closed and display missing-artifact/version error | Release owner every run | Current control is local files/hashes |
| Privacy | persistence/logging of entered health data | any user-level disk/network persistence without explicit design and consent | Stop collection, delete under approved retention process, incident review | Privacy owner | Current app uses session state only |

## Retraining and review criteria

Retraining is not automatic. It requires a new preregistered question, a versioned cohort and target, fold-safe development, a new untouched validation source, updated model cards, subgroup review, threshold reapproval, and full audit. External results may trigger a new future study but cannot be fed back into this locked v3 release. Guideline changes follow a separate versioned review: official source, population, wording, units, contraindications, tests, and owner sign-off.

## Incident handling

Fail closed to Inconclusive when artifacts, units, restrictions, or eligibility cannot be verified. Preserve the affected version, input schema (without identifiable health data), timestamp, error, and corrective action. Do not provide diagnosis or medication advice. Escalate suspected harm or privacy events to the named course/project owner before any new release.

## User feedback and retention

A future pilot should collect opt-in usability/safety feedback separately from health values. Default retention for prototype entries is none beyond the browser session. Any future storage requires consent, access control, encryption, a retention schedule, deletion rights, and an institutional review of research/privacy obligations.
