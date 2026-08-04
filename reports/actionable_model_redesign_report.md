# Actionable Model Redesign: Training-Only Evidence and Decision Record

**Version:** July 29, 2026  
**Audience:** project team, instructors, technical reviewers, and future contributors  
**Decision supported:** how to improve the supervised models before building the recommendation system  
**Evidence boundary:** 9,478 frozen training participants only; no new frozen-test evaluation in this redesign

## Technical summary

The original behavior-core Random Forest was a useful baseline but had weak
discrimination: training-CV ROC-AUC was 0.592 and held-out test ROC-AUC was
0.572. Its held-out performance among participants aged 20–39 was approximately
chance. The redesign therefore tested a specific training-only hypothesis:
important lifestyle signal was omitted when sleep, vigorous activity, alcohol,
and smoking history were left outside the core feature set.

On identical participants, folds, RF parameters, and preprocessing, expanding
from 11 core fields to 14 presently actionable behavior fields increased
participant-level out-of-fold (OOF) ROC-AUC from 0.5931 to 0.6455. The paired
increase was 0.0524 with a participant-bootstrap 95% interval of 0.0436–0.0614.
PR-AUC increased from 0.4089 to 0.4488 and Brier score decreased from 0.2383 to
0.2289. All three movements favor the actionable extension.

Adding lifetime smoking history on top of the 14 actionable fields increased
ROC-AUC by only 0.0009. Its 95% interval, -0.0006 to 0.0023, crossed zero.
Because past smoking is not an action a participant can undo, the 14-field model
is the recommended behavior candidate and the 15-field model remains a
sensitivity analysis.

After retuning the 14-field RF, the five stable behavior fields passed to
Logistic Regression (LR) were vigorous recreational activity, moderate
recreational activity, alcohol, energy intake, and potassium. Behavior LR
reached training OOF ROC-AUC 0.6306. Adding age and sex created a separately
named context LR with OOF ROC-AUC 0.7128, but its global threshold produced
recall of 0.002 among ages 20–39 and 0.980 among ages 60+. The context LR may be
used to describe background risk and adjusted associations; it must not be the
single switch deciding who receives a recommendation.

These findings justify a new versioned candidate. They do not overwrite the
already-tested RF, prove a causal effect of changing a behavior, or establish
clinical diagnostic performance.

## The 14-field behavior set retains the extension benefit

The main comparison asks whether the RF needs more behavior information, not
whether a different algorithm or parameter search can improve the score. The
comparison therefore holds the following constant:

- 9,478 generalized-recovery training participants;
- 3,250 positive labels, or 34.3%;
- 5-fold stratified CV repeated three times;
- the same folds for every feature set;
- median imputation fitted separately inside every training fold;
- 500 trees, maximum depth 10, minimum split size 40, minimum leaf size 25,
  square-root feature sampling, and balanced class weights;
- ROC-AUC as the primary metric;
- PR-AUC, Brier score, balanced accuracy, recall, specificity, and F1 as
  secondary diagnostics.

![Random Forest ROC-AUC by behavior feature set](figures/actionable_rf_feature_set_auc.svg)

The figure starts at zero and compares the same OOF metric on the same training
participants. It shows a material difference between the 11- and 14-field sets
and almost no visible difference between the 14- and 15-field sets.

| Training-only feature set | Fields | OOF ROC-AUC | OOF PR-AUC | OOF Brier |
|---|---:|---:|---:|---:|
| Behavior core | 11 | 0.5931 | 0.4089 | 0.2383 |
| Behavior actionable | 14 | 0.6455 | 0.4488 | 0.2289 |
| Actionable plus smoking history | 15 | 0.6464 | 0.4522 | 0.2288 |

Lower Brier score is better. The 14-field changes are:

- add `sleep_hours`;
- add `vigorous_rec_min_week`;
- add `avg_drinks_per_day`;
- continue excluding `smoked_100_cigs` from the primary action model.

Lifetime smoking history remains in the 15-field sensitivity arm. It is a real
exposure and may be useful for risk analysis, but the available field says only
whether a participant ever smoked at least 100 cigarettes. It does not measure
current smoking and cannot support a direct cessation recommendation.

### Missingness changes the interpretation of alcohol

The training cohort has 3,257 missing alcohol values, or 34.4%. The pipeline
fits the alcohol median inside each training fold and applies it to that fold's
validation participants. This prevents preprocessing leakage but does not make
the missing alcohol information equivalent to an observed intake.

The recommendation demo should therefore:

- distinguish “value not observed” from “observed low intake” in its interface;
- avoid generating an alcohol recommendation when the participant's value is
  missing;
- retain a no-alcohol sensitivity comparison if time permits.

## Retuning changes complexity but confirms the feature signal

Three model stages must not be conflated:

| Stage | Feature set | Missing-data rule | Trees | Depth | Min split | Min leaf | Threshold |
|---|---|---|---:|---:|---:|---:|---:|
| Teammate exploratory notebook | 11 core + sleep + vigorous | drop complete-case failures | 500 | 10 | 50 | 20 | default 0.50 |
| Rebuilt behavior-core model | 11 core | fold-fitted median pipeline | 500 | 10 | 40 | 25 | training OOF 0.48 |
| New actionable candidate | 14 actionable | fold-fitted median pipeline | 500 | 6 | 40 | 5 | training OOF 0.48 |

The feature ablation used the rebuilt core model's fixed parameters so the
0.0524 AUC gain could be attributed to the feature set. Only after that result
was established did the project retune the 14-field candidate.

The new training-only search tested 16 combinations drawn from the documented
candidate space. It selected:

```text
n_estimators       500
max_depth             6
min_samples_split    40
min_samples_leaf      5
max_features       sqrt
class_weight      balanced
random_state          42
```

Mean five-fold CV ROC-AUC was 0.6459 with fold standard deviation 0.0059. A
shallower depth reduces the complexity of each tree, while the smaller leaf
minimum allows more local patterns than the prior core RF. This parameter
choice is development evidence; it is not a test result.

At the training-selected threshold of 0.48, OOF recall was 0.794, specificity
0.424, precision 0.418, F1 0.548, and balanced accuracy 0.609. The model finds
more observed positives than the old core model, but it also flags many
observed negatives. This trade-off must be visible in the demo and validation
report.

## Activity becomes the stable RF-to-LR handoff

Permutation importance was calculated separately on each held-out training
fold. A feature passes the existing handoff rule when it appears in the
fold-specific top five in at least 60% of folds and has positive importance in
at least 60% of folds. At most five passing fields are handed to LR.

![Actionable RF permutation importance](figures/actionable_rf_permutation_importance.svg)

The chart measures the validation ROC-AUC decrease after one field is shuffled.
Vigorous activity is the dominant stable field. The chart does not say that
increasing a field by one unit causally changes metabolic-syndrome risk.

| Handoff rank | Behavior field | Mean AUC decrease when shuffled | Top-five fold frequency |
|---:|---|---:|---:|
| 1 | `vigorous_rec_min_week` | 0.0802 | 100% |
| 2 | `moderate_rec_min_week` | 0.0163 | 100% |
| 3 | `avg_drinks_per_day` | 0.0141 | 100% |
| 4 | `energy_kcal` | 0.0070 | 100% |
| 5 | `potassium_mg` | 0.0038 | 80% |

The previous core-model handoff was moderate activity, energy, potassium,
sedentary time, and fiber. It remains part of the historical model record.
The new list is saved separately; it does not silently overwrite the old list
in `src/features.py`.

RF does not send its participant probabilities to LR. It sends only this
training-selected list of raw behavior fields. LR then fits its own model from
the original values.

## Behavior LR and context LR answer different questions

Behavior LR uses the five new RF-stable fields. Context LR uses the same fields
and adds numeric age plus categorical sex. Both models:

- use exactly the same 9,478 training participants;
- fit imputation and scaling inside each training fold;
- tune regularization `C` and class weight with five-fold training CV;
- choose thresholds from training OOF probabilities;
- never load the frozen test during this redesign.

![Logistic Regression ROC-AUC by model role](figures/logistic_regression_context_auc.svg)

The context LR improves OOF ranking, PR-AUC, and Brier score. The paired
context-minus-behavior ROC-AUC increase is 0.0822 with a 95% bootstrap interval
of 0.0713–0.0921.

| Training-only model | Input role | OOF ROC-AUC | PR-AUC | Brier | Selected threshold | Recall | Specificity |
|---|---|---:|---:|---:|---:|---:|---:|
| Behavior LR | five RF-stable behaviors | 0.6306 | 0.4327 | 0.2150 | 0.36 | 0.734 | 0.466 |
| Context LR | same five + age + sex | 0.7128 | 0.5196 | 0.1985 | 0.34 | 0.692 | 0.630 |

The selected behavior LR used `C=100` with no class weighting. The candidate
grid gives nearly identical AUC for `C=1`, `10`, and `100`, so the exact large-C
choice should not be overinterpreted. The context LR selected `C=0.1`, implying
stronger coefficient shrinkage after age and sex enter the model.

## A single context threshold fails across ages

![Training OOF recall by age group and model](figures/model_recall_by_age_group.svg)

Recall is the share of participants with an observed positive project label
who are predicted positive. The chart uses each model's one globally selected
training threshold.

| Model | Age 20–39 recall | Age 40–59 recall | Age 60+ recall | Recall gap |
|---|---:|---:|---:|---:|
| Actionable RF | 0.653 | 0.746 | 0.873 | 0.220 |
| Behavior LR | 0.560 | 0.667 | 0.837 | 0.277 |
| Context LR | 0.002 | 0.592 | 0.980 | 0.978 |

The context LR ranks participants better overall because age and sex carry
background-risk information. Its one common cutoff, however, behaves almost
like “young equals negative; older equals positive.” Among 493 observed
positives aged 20–39 it identifies one. Among 1,587 observed positives aged 60+
it identifies 1,555, while specificity in that older group falls to 0.062.

This is not proof that age is an invalid predictor. It is evidence that the
current global operating rule is unsuitable for deciding who receives a
recommendation. The context score can be reported continuously and used for
adjusted analysis, but threshold policy would require calibration, explicit
utility assumptions, subgroup review, and new-cohort validation.

## Coefficients reveal confounding, not causal instructions

![Logistic Regression coefficients by model role](figures/logistic_regression_coefficients.svg)

In behavior LR, all five standardized coefficients are negative. After age and
sex are added, age has the largest coefficient and the signs of energy and
alcohol become positive. This sign change means the estimated conditional
association changes when demographic context and correlated behaviors enter
the equation.

It does not establish that increasing energy or alcohol protects or harms a
participant. The project uses one Day 1 dietary recall, alcohol has high
missingness, and the design is observational. Odds ratios and coefficients
must be described as project-sample associations.

## Revised model data flow

The redesign creates two supervised roles while leaving K-means unchanged:

```text
14 actionable behavior fields
        |
        v
Actionable Random Forest
  - nonlinear behavior risk signal
  - training-fold permutation stability
        |
        | five stable raw behavior fields
        v
Behavior Logistic Regression
  - simpler behavior-only probability
  - standardized coefficients and odds ratios
        |
        + age + categorical sex
        v
Context Logistic Regression
  - age/sex-adjusted associations
  - background-risk research score

K-means context fields remain separate:
age, sex, race/ethnicity, education, income ratio, food security
```

The recommendation layer should combine:

1. the participant's observed modifiable behavior gaps;
2. evidence-backed rules or guidelines defining a safe suggestion;
3. the actionable RF signal as prioritization support;
4. behavior LR as an interpretable association check;
5. K-means as a descriptive peer context;
6. age/sex context only for risk framing, never as an action to change.

A participant can receive a behavior recommendation even when the model's
binary risk prediction is zero. Conversely, a high context score does not
prove that every behavior is currently poor.

## What the redesign establishes and does not establish

### Supported by current evidence

- The 14-field behavior set gives a stable training-only improvement over the
  11-field core set.
- Vigorous recreational activity is the strongest new predictive driver in
  the training cohort.
- Lifetime smoking history adds no reliable incremental AUC beyond the
  actionable set.
- The new behavior LR is stronger than the old core-feature LR in training CV.
- Age and sex materially improve overall context ranking.
- One global context threshold creates an unacceptable age operating gap.

### Not yet established

- That the actionable candidate improves the already-opened frozen test.
- That it generalizes to an untouched NHANES cycle.
- That its probabilities are calibrated for individuals.
- That changing a high-importance behavior will causally change an
  individual's metabolic-syndrome outcome.
- That the threshold is appropriate for a clinical or consumer-health use.
- That alcohol is safe to use when the participant's value is missing.

## Recommended next steps

1. Freeze the 14-field RF specification, tuned parameters, five-field LR
   handoff, and training-selected thresholds as a versioned candidate.
2. Keep the official 11-field RF artifacts and previously reported test
   metrics unchanged.
3. Run the candidate on the existing frozen test once and label the comparison
   transparently as post-hoc because the original test informed the redesign
   question.
4. If feasible, download and clean one untouched NHANES cycle, then apply the
   already-frozen pipelines and thresholds without further tuning.
5. Compare ROC-AUC, PR-AUC, Brier score, calibration, recall, specificity, F1,
   and subgroup performance on exactly the same new participants.
6. Build the recommendation engine as a separate rules-first component.
7. Add a missing-value guard so no recommendation is generated from imputed
   alcohol or another unobserved user input.
8. Present every output as an experimental project-sample signal, not a
   diagnosis or personal disease probability.

## Reproducibility map

| Purpose | Repository artifact |
|---|---|
| Feature roles and exclusions | `src/features.py` |
| Leakage-safe pipelines and searches | `src/modeling.py` |
| Core/actionable/history RF comparison | `scripts/run_actionable_rf_ablation.py` |
| Actionable RF tuning and stability | `scripts/train_actionable_random_forest.py` |
| Behavior and context LR | `scripts/train_logistic_regression_candidates.py` |
| Executed audit notebook | `notebooks/Actionable_Model_Redesign_Training_Only.ipynb` |
| Notebook generator | `scripts/build_actionable_model_redesign_notebook.py` |

Large run outputs and model artifacts stay outside GitHub in the local/Drive
modeling-run folder. Code, the executed notebook, SVG figures, and this report
are suitable for review before any later PR.
