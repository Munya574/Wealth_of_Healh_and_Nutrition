# Training-Only Random Forest Feature Ablation

## Technical summary

The training-only ablation supports advancing a new **behavior-extended Random
Forest candidate**, but it does not support overwriting the already-tested model.
Using the same 9,478 training participants, the same 15 repeated stratified folds,
the same median-imputation pipeline, and the same fixed RF parameters, adding the
four already-declared optional behavior features increased participant-level OOF
ROC-AUC from 0.593 to 0.646.

The paired ROC-AUC increase was 0.053, with a participant-bootstrap 95% interval of
0.045–0.062. PR-AUC increased by 0.043, and every one of the 15 paired folds showed
an ROC-AUC gain. The improvement therefore looks stable enough to justify a new
candidate version.

It is not a new unbiased final-test result. The previous frozen test set had already
been opened before this feature experiment. The current tested RF must remain the
official validated model until the candidate is evaluated on a genuinely untouched
survey cycle or other new cohort.

## Scope and comparison design

The experiment did not load `test_uids.csv`, test labels, or prior test predictions.
It used:

- 9,478 frozen training participants;
- 3,250 positive labels, or 34.3%;
- 5-fold stratified cross-validation repeated three times;
- identical folds for every feature set;
- the previously selected RF parameters;
- fold-fitted median imputation;
- ROC-AUC as the primary comparison metric;
- PR-AUC, Brier score, balanced accuracy, recall, specificity, and F1 as secondary
  diagnostics.

Holding the model and folds fixed makes the comparison a feature ablation. A higher
score cannot be attributed to giving one feature set a larger tuning search.

## Feature sets

| Feature set | Added information | Intended interpretation |
|---|---|---|
| `behavior_core` | None; existing 11 diet/activity variables | Current lifestyle-only baseline |
| `behavior_extended` | Sleep, vigorous activity, smoking history, alcohol | Candidate lifestyle-only extension |
| `behavior_core_age_sex` | Age and sex | Context model |
| `behavior_extended_age_sex` | Extended behaviors plus age and sex | Context-enhanced model |
| `behavior_extended_age_sex_bmi_proxy` | Context model plus BMI | Proxy/ceiling sensitivity only |

Race/ethnicity, education, income, and food security were deliberately not added to
the supervised-risk model. They remain relevant for describing resource context,
but including them as risk predictors would require a separate fairness and product
justification.

## Main repeated-CV results

| Feature set | Mean ROC-AUC | Mean PR-AUC | Mean Brier | Mean balanced accuracy | Mean F1 |
|---|---:|---:|---:|---:|---:|
| Behavior core | 0.592 | 0.411 | 0.239 | 0.572 | 0.476 |
| Behavior extended | 0.646 | 0.453 | 0.229 | 0.608 | 0.527 |
| Core + age/sex | 0.717 | 0.536 | 0.211 | 0.662 | 0.577 |
| Extended + age/sex | 0.724 | 0.541 | 0.209 | 0.667 | 0.584 |
| Extended + age/sex + BMI proxy | 0.843 | 0.688 | 0.162 | 0.771 | 0.697 |

Lower Brier scores are better. These Brier comparisons are training-only OOF
diagnostics, not proof that the resulting scores are calibrated on new data.

## What drives the behavior-only improvement

The one-feature increments show that vigorous recreational activity contributes most
of the behavior-extension gain.

| Feature set | Mean ROC-AUC | Change from core | Paired folds improved |
|---|---:|---:|---:|
| Core | 0.592 | — | — |
| Core + vigorous activity | 0.637 | +0.045 | 15/15 |
| Core + alcohol | 0.602 | +0.010 | 13/15 |
| Core + sleep | 0.595 | +0.002 | 14/15 |
| Core + smoking history | 0.594 | +0.002 | 12/15 |
| All four optional behaviors | 0.646 | +0.053 | 15/15 |

The lean vigorous-plus-alcohol version reached ROC-AUC 0.645, versus 0.646 for the
full extension. The full extension retained slightly higher PR-AUC, 0.452 versus
0.447. Because sleep and smoking history have very low missingness and were already
declared as optional behavior variables, the full extension is the recommended
candidate. The contribution table must not be interpreted causally.

Alcohol has 34.4% missingness in the training cohort. Median imputation is fitted
inside each training fold, but a future production version should either improve the
input definition, distinguish valid non-drinking from missing response, or show that
the result is robust without alcohol.

## Age-group checks

The behavior extension improved within-age ROC-AUC in every pre-specified age group:

| Age group | Core ROC-AUC | Extended ROC-AUC | Change |
|---|---:|---:|---:|
| 20–39 | 0.560 | 0.624 | +0.064 |
| 40–59 | 0.581 | 0.600 | +0.019 |
| 60+ | 0.576 | 0.588 | +0.012 |

This is encouraging for the original young-adult failure mode, but it is still
training-only evidence. At the behavior-extended OOF threshold selected for maximum
overall balanced accuracy, recall was approximately 0.625, 0.715, and 0.849 across
the three age groups. The recall gap remained 0.224, so the candidate still does not
perform uniformly across ages.

Adding age and sex raised overall ROC-AUC to 0.724, but it changed the meaning and
operating behavior of the model. At one globally selected threshold, young-adult
recall was about 0.020 while 60+ recall was about 0.942, a gap of 0.922. The model
was using age-related prevalence differences heavily. It may be useful as a
separately named context model, but it should not silently replace the lifestyle-only
model or drive one common screening action.

## BMI proxy sensitivity

Adding BMI increased training-only OOF ROC-AUC to 0.843 and improved within-age
ranking. This is not evidence that the lifestyle model has been fixed. BMI is closely
related to waist circumference, one of the five components used to define metabolic
syndrome. The result is best interpreted as a proxy-enabled performance ceiling.

The project-wide leakage guard continues to prohibit BMI. The ablation code permits
it only inside the explicitly named `bmi_proxy` sensitivity arm.

## Strict-label sensitivity

Among the 5,048 training participants with all five target components observed:

| Feature set | ROC-AUC | PR-AUC |
|---|---:|---:|
| Behavior core | 0.571 | 0.360 |
| Behavior extended | 0.610 | 0.389 |
| Extended + age/sex | 0.677 | 0.455 |
| BMI proxy | 0.794 | 0.582 |

The behavior extension therefore retains a positive gain in the complete-marker
cohort. This reduces the concern that the overall gain comes only from recovered
labels, although it does not make the strict and recovered populations
interchangeable.

## Decision

### What should stay unchanged

The current RF and its previously reported frozen-test metrics remain the official
validated version. Its notebook, model artifact, threshold, and test predictions
must not be overwritten based on this post-test experiment.

### What should be created next

Create a separately versioned behavior-extended candidate using:

- the existing 11 behavior-core features;
- `sleep_hours`;
- `vigorous_rec_min_week`;
- `smoked_100_cigs`;
- `avg_drinks_per_day`.

The candidate passes the predeclared training-only gate:

- ROC-AUC gain at least 0.01: passed;
- paired-bootstrap lower bound above zero: passed;
- PR-AUC not worse: passed;
- no age-group ROC-AUC decline greater than 0.02: passed.

### What evidence is still required

Formal replacement requires:

1. an untouched NHANES cycle or other new evaluation cohort;
2. a pre-frozen candidate specification and threshold;
3. probability-calibration assessment;
4. subgroup ROC-AUC, recall, specificity, and false-positive-rate checks;
5. comparison against the current behavior-core model on exactly the same new
   participants.

Until then, the behavior-extended RF can be presented as a promising exploratory
candidate, not as a newly validated final model.

## Demo implication

The candidate makes the research signal more credible, especially for younger
adults, but it still does not authorize a clinical probability claim. The demo
should keep recommendations rules-first, explain which modifiable behaviors
triggered each suggestion, and describe the RF output as an experimental lifestyle
risk signal.
