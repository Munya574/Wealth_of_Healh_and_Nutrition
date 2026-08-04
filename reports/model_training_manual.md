# Wealth of Health and Nutrition — Training-Only Modeling Manual

**Version:** July 29, 2026  
**Audience:** project team, instructors, reviewers, and first-time contributors  
**Current scope:** frozen-cohort alignment, RF/LR/K-means development, and one-time validation  
**Deliberately deferred:** recommendation-system design and presentation demo

> **Post-validation redesign note (July 29, 2026):** The original model record
> below remains intact. A separately versioned training-only redesign now tests
> a 14-field actionable RF, recalculates the RF-to-LR handoff, and adds a
> separately named age/sex-adjusted context LR. See
> `reports/actionable_model_redesign_report.md` and
> `notebooks/Actionable_Model_Redesign_Training_Only.ipynb`. No candidate result
> in that redesign overwrites the official held-out metrics documented here.

## Technical summary

This stage turns the team's exploratory notebooks into a reproducible model-development
and validation workflow without replacing the original model-owner notebooks. The
workflow now does six things consistently:

1. It uses the generalized-recovery frozen participant files, so every model starts
   from the same 9,478 training participants and reserves the same 2,370 participants
   for the final test.
2. It keeps missing-value preprocessing inside the model pipeline, so each
   cross-validation fold learns its median or category fill from that fold's training
   rows only.
3. It tunes and interprets Random Forest entirely within the training set.
4. It compares K-means solutions for `k=2` through `k=6` using separation, elbow,
   cluster size, and multi-seed stability instead of selecting `k` from one run.
5. It uses the five RF-stable predictors for a separately tuned Logistic Regression,
   and chooses both supervised thresholds from training-only out-of-fold predictions.
6. It freezes RF as the primary model before opening the final test, then evaluates
   RF and LR once on the same 2,370 participants with identical metrics, calibration,
   bootstrap intervals, and subgroup checks.

The original `RandomForest.ipynb` remains intact as the model owner's work. The new
code is reusable infrastructure that the notebook can import or that any teammate can
run from the terminal. Training-CV results and one-time final-test results are clearly
labelled and must not be mixed.

## 1. What is frozen and what is still allowed to change

The cleaned adult dataset contains 17,057 unique participants. The supervised-model
eligibility rules identify 11,848 participants with a known primary metabolic-syndrome
label and a reliable Day 1 dietary recall. The existing frozen split assigns:

| Cohort | Participants | May be used now? | Purpose |
|---|---:|---|---|
| Frozen training set | 9,478 | Yes | preprocessing, CV, tuning, feature selection, K-means fitting |
| Frozen test set | 2,370 | Features only for K-means assignment | one final supervised evaluation after model choices are frozen |
| Adult master dataset outside the frozen cohort | 5,209 | No for the current core supervised comparison | retained for audit or future analyses |

This is a new local target/split version. It replaces the older
triglyceride-only recovery with a generalized deterministic rule. A participant
is labeled 1 when at least three observed components are already positive, and
labeled 0 when the observed positives plus all missing components still cannot
reach three. Every other missing-component pattern stays unresolved. This adds
626 known labels overall and 417 reliable-diet supervised participants without
imputing a target marker. The old 9,144/2,287 UID files must not be combined with
this new target version.

As a reconciliation check, none of the 12,125 labels known under the old rule
changed class. The generalized rule only filled 626 previously unresolved rows:
420 as label 0 and 206 as label 1. Among the 417 added supervised participants
with reliable diet recall, 266 are label 0 and 151 are label 1.

The split is not re-randomized for each model. A fixed split is necessary because a
model can look better merely by receiving an easier test sample. Keeping the same
people makes later Random Forest versus Logistic Regression comparisons meaningful.

During this stage the team may change:

- Random Forest hyperparameters, using training-only cross-validation;
- the stable Random Forest feature list passed to Logistic Regression;
- K-means `k`, using training-only diagnostics and profile review;
- code organization, tests, and documentation.

During this stage the team must not change a choice because it improves the final test
score. The final test set is a one-time audit, not a second tuning dataset.

## 2. Data alignment and automated safeguards

The reusable functions in `src/modeling.py` enforce the following rules before a
model runs:

- the cleaned dataset has one non-missing, unique `uid` per participant;
- the train and test UID files contain no duplicate IDs;
- every frozen UID exists in the cleaned dataset;
- train and test IDs do not overlap;
- selected rows preserve the exact order of the UID file;
- supervised features pass the leakage checks in `src/features.py`;
- Random Forest training labels are non-missing.

These checks prevent quiet alignment errors. For example, if predictions are saved in
one row order but attached to UIDs in another order, the resulting evaluation can be
completely wrong even though both files have the same number of rows.

The current checked inputs are:

```text
clean adult rows                 17,057
frozen train UIDs                 9,478
frozen test UIDs                  2,370
train/test overlap                    0
frozen UIDs missing from data         0
```

The split is stratified on the target: the positive rate is 34.290% in train
and 34.304% in test. The demographic balance check found a maximum absolute
standardized mean difference of 0.013 for the numeric context variables and a
maximum train/test category-share gap of 1.49 percentage points. These are small
descriptive imbalances, so no split regeneration is justified. Regenerating until
the groups look unusually identical would itself become a form of split selection.

## 3. Random Forest: what each technical change means

### 3.1 Core features stay fixed during the comparison

The Random Forest begins with the 11 core modifiable-behavior variables in
`RF_FEATURES`:

```text
energy_kcal, protein_g, carb_g, sugar_g, fat_total_g, fat_sat_g,
fiber_g, sodium_mg, potassium_mg, moderate_rec_min_week, sedentary_min
```

Sleep, vigorous activity, smoking, and alcohol are optional sensitivity variables.
They are not silently added to the core run. This keeps the main question stable:
which planned diet and activity measures are useful within this project sample?

### 3.2 Median imputation is learned inside each fold

Some participants have one missing predictor even though their target and dietary
recall are eligible. Dropping every row with any missing predictor changes the frozen
cohort and makes RF and LR evaluate different people. The repair is a pipeline:

```python
Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(...)),
])
```

Consider one CV fold with about 7,582 fitting rows and 1,896 validation rows. If
`moderate_rec_min_week` is missing, the imputer calculates the median from the
approximately 7,582
fitting rows. It stores that number and applies it to missing values in both the
fitting and validation rows. It is not allowed to calculate a median from all 9,478
people first, because that would let the held-out fold influence its own
preprocessing.

This is what “learned in the training fold” means. The pipeline makes the rule
automatic: every call to `.fit()` learns preprocessing from the rows passed to that
fit only.

### 3.3 `random_state=42` makes the experiment repeatable

Random Forest samples rows/features when it grows trees, and shuffled CV also creates
folds randomly. `random_state=42` fixes the pseudo-random sequence. It does not make
the model more accurate and the number 42 is not medically meaningful. It lets two
teammates rerun the same code and obtain the same split assignments and model result.

The fixed seed is for reproducibility. Stability is checked separately by asking
whether conclusions survive different CV folds, and K-means additionally uses several
different seeds.

### 3.4 Small training-only cross-validation search

Five-fold CV divides only the 9,478 training participants into five approximately
equal, label-stratified parts. In each round:

1. four folds fit the imputer and Random Forest;
2. the fifth fold acts as an internal validation fold;
3. metrics are recorded;
4. the validation role rotates until every fold has served once.

This is not the final 80/20 test. It is an internal training procedure used to choose
settings without consulting the sealed test result.

The search samples 16 combinations from this documented candidate space:

| Parameter | Candidate values | Plain-language effect |
|---|---|---|
| `n_estimators` | 300, 500 | number of trees; more trees are steadier but slower |
| `max_depth` | 6, 10, unlimited | how complex each tree may become |
| `min_samples_split` | 20, 40, 80 | minimum rows required before a node can split |
| `min_samples_leaf` | 5, 10, 25 | minimum rows allowed in a final leaf |
| `max_features` | square root, 70% | how many predictors each split may consider |
| `class_weight` | none, balanced | whether the minority positive class receives extra weight |

The main selection score is mean CV ROC-AUC. PR-AUC, balanced accuracy, and F1 are
recorded as supporting evidence. Threshold selection happens later from training-only
out-of-fold probabilities; no final-test result contributes to that choice.

### 3.5 What the recorded metrics mean in this project

For this project, class `1` means the participant meets the primary
metabolic-syndrome definition and class `0` means the participant does not.

| Metric | Project meaning | Important caution |
|---|---|---|
| ROC-AUC | probability that a randomly selected positive participant receives higher predicted risk than a randomly selected negative participant | measures ranking over all thresholds, not calibration |
| PR-AUC | summarizes precision-recall trade-offs for finding positive participants | compare with the positive prevalence, not with 0 |
| Recall | among participants who truly have label 1, the proportion the model identifies as 1 | low recall means many false negatives |
| Precision | among participants predicted as 1, the proportion truly labeled 1 | low precision means many false positives |
| F1 | harmonic mean of precision and recall | useful when both matter, but hides which kind of error occurred |
| Balanced accuracy | average of positive-class recall and negative-class recall | more informative than raw accuracy when class sizes differ |

A **false positive** is a participant whose observed project label is 0 but whose
model prediction is 1. A **false negative** is labeled 1 but predicted 0. These are
research-model errors, not clinical diagnoses: the target itself has measurement and
definition limitations.

### 3.6 Permutation importance and stability

Permutation importance asks: after a model is fitted, how much does validation ROC-AUC
fall if one feature is randomly shuffled while the other columns remain unchanged?
If shuffling `fiber_g` hurts performance, the fitted model was using information in
`fiber_g`. If performance does not change, that feature supplied little unique
predictive information in that fold.

The workflow repeats this on each held-out CV fold, never on the final test set during
development. For every feature it reports:

- mean permutation importance across folds;
- between-fold standard deviation;
- mean rank;
- frequency of appearing in the top five;
- frequency of having positive importance.

A provisional “stable top feature” must appear in the top five in at least 60% of
folds and have positive importance in at least 60% of folds. This is a transparent
rule for discussion, not a claim that every selected feature is causal. After team
review, the fixed list becomes the only feature input to Logistic Regression.

### 3.7 Current training-only Random Forest results

The selected training pipeline used:

```text
n_estimators       500
max_depth            10
min_samples_split    40
min_samples_leaf     25
max_features       sqrt
class_weight       balanced
random_state          42
```

Only two core predictors had missing values in the frozen training cohort:
`sedentary_min` was missing for 67 participants (0.71%) and
`moderate_rec_min_week` for 14 (0.15%). The median pipeline therefore preserves
the frozen cohort without fabricating an entire missing dietary recall.

The following metrics come from the five rotating training-CV validation folds.
Precision, recall, and F1 in this first table use the classifier's default probability
cutoff of 0.50. The final operating threshold is selected separately below.

| Training-CV metric | Mean | Fold SD | Fold range |
|---|---:|---:|---:|
| ROC-AUC | 0.592 | 0.008 | 0.579–0.600 |
| PR-AUC | 0.417 | 0.013 | 0.398–0.430 |
| Balanced accuracy | 0.572 | 0.010 | 0.560–0.582 |
| Precision | 0.412 | 0.009 | 0.402–0.421 |
| Recall | 0.565 | 0.019 | 0.535–0.585 |
| F1 | 0.477 | 0.012 | 0.459–0.489 |

The training positive prevalence is 34.3%, so PR-AUC 0.417 is above the no-skill
reference of approximately 0.343 but still modest. ROC-AUC 0.592 also indicates
weak-to-moderate ranking signal, not a high-performing clinical predictor. The
small fold SD suggests the weak result is reproducible across these training
folds; stability does not turn a weak signal into a strong one.

The current cross-fold permutation results are:

| Feature | Mean ROC-AUC decrease when shuffled | Top-five fold frequency | Positive-importance fold frequency | Stable under rule? |
|---|---:|---:|---:|---|
| `moderate_rec_min_week` | 0.0574 | 100% | 100% | yes |
| `energy_kcal` | 0.0246 | 100% | 100% | yes |
| `potassium_mg` | 0.0049 | 60% | 100% | yes |
| `sedentary_min` | 0.0034 | 60% | 100% | yes |
| `fiber_g` | 0.0026 | 60% | 100% | yes |

These five fields are the current candidate handoff to Logistic Regression. The
first two have much larger permutation effects than the remaining three.
Correlated nutrient variables can share or substitute for one another, so this
ranking is predictive evidence within the project sample, not proof that changing
one nutrient causes metabolic-syndrome status to change.

### 3.8 Separately versioned actionable redesign

After the original frozen test revealed weak overall discrimination and
approximately chance young-adult ranking, the team returned to training-only
development. The follow-up comparison does not load the final test. It holds the
cohort, repeated folds, RF parameters, and preprocessing fixed while comparing:

```text
behavior_core        11 original diet/activity fields
behavior_actionable  core + sleep + vigorous activity + alcohol
behavior_extended    actionable + lifetime smoking history
```

Participant-level training OOF ROC-AUC was 0.5931, 0.6455, and 0.6464,
respectively. The actionable-versus-core increase was 0.0524 with a 95%
bootstrap interval of 0.0436–0.0614. The history-inclusive increment over the
actionable model was only 0.0009 with an interval of -0.0006–0.0023.

The primary candidate therefore uses 14 actionable fields. Lifetime smoking
history remains a sensitivity field because it is not an action a participant
can undo and supplied no reliable incremental AUC. A fresh training-only search
selected 500 trees, depth 6, minimum split 40, minimum leaf 5, square-root
feature sampling, and balanced class weights. Its five stable LR handoff fields
are vigorous activity, moderate activity, alcohol, energy, and potassium.

The redesign keeps two LR roles:

- **Behavior LR:** the five new stable behavior fields; training OOF ROC-AUC
  0.6306.
- **Context LR:** the same fields plus age and categorical sex; training OOF
  ROC-AUC 0.7128.

Context LR is not the recommendation gate. At its one globally selected
training threshold, recall was 0.002 for ages 20–39 and 0.980 for ages 60+.
Age and sex may describe background risk, but recommendation actions must map to
observed, modifiable behaviors and evidence-backed rules.

## 4. K-means: how `k=2` through `k=6` are compared

K-means is unsupervised. It never sees `metabolic_syndrome` while forming peer groups.
It uses only:

```text
age, sex, race_eth, education, income_poverty_ratio, food_security_adult
```

### 4.1 Mixed-type preprocessing

K-means uses geometric distance, so raw numeric and category codes cannot be mixed
carelessly. The new pipeline:

1. fills missing `age` and `income_poverty_ratio` using training medians;
2. standardizes those numeric variables so a large numeric scale does not dominate;
3. fills a missing category using the training mode;
4. one-hot encodes categories, so education code 5 is not treated as “five times”
   category 1;
5. fits K-means on the transformed training matrix.

The fitted preprocessing and K-means model are saved together. The same transformations
can then assign the 2,370 test participants to a cluster using features only.

### 4.2 The four pieces of evidence for choosing `k`

No single number proves the correct number of clusters:

- **Inertia/elbow:** within-cluster squared distance. It always decreases as `k`
  increases, so the useful question is where the improvement begins to flatten.
- **Silhouette:** compares how close a participant is to their own cluster versus the
  nearest other cluster. Higher is better; near zero means substantial overlap.
- **Cluster size:** tiny clusters can be unstable and not useful for a peer system.
- **Multi-seed stability:** Adjusted Rand Index (ARI) compares assignments from
  different random starts while ignoring arbitrary cluster-number swaps. ARI near 1
  means the same structure reappears.

The automated rule first requires a smallest-cluster share of at least 5% and mean
pairwise ARI of at least 0.80, then selects the eligible `k` with the highest mean
silhouette. That selection remains provisional until the team reviews whether the
cluster profiles are interpretable and useful.

### 4.3 Current training-only K-means diagnostics

Each `k` was fitted with seeds 42, 7, 21, 84, and 126.

| k | Mean silhouette | Mean inertia | Reduction from prior k | Smallest cluster | Mean pairwise ARI |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.1785 | 34,863 | — | 34.8% | 0.9996 |
| 3 | 0.1810 | 29,501 | 15.4% | 29.4% | 0.9991 |
| 4 | 0.1605 | 27,630 | 6.3% | 20.1% | 0.9993 |
| 5 | 0.1352 | 25,989 | 5.9% | 16.2% | 0.9951 |
| 6 | 0.1358 | 24,525 | 5.6% | 14.9% | 0.9961 |

The provisional automated choice is `k=3`. It has the best silhouette, very high
seed stability, and no tiny cluster. However, the silhouette of about 0.18 also says
that the context groups overlap substantially; this is not evidence of three sharply
separated natural populations. In original units, the current clusters are roughly
an older/lower-income group (median age 65, median income-poverty ratio 1.52), a
middle-aged/higher-income group (49, 5.00), and a younger/lower-income group
(33, 1.34). Cluster names must remain descriptive rather than “healthy” and
“unhealthy.”

NHANES code-label review supports three neutral working descriptions:

- **Cluster 0: older, lower-resource mixed-security context** — median age 65,
  median income-poverty ratio 1.52, 57.4% full adult food security, and 12.3%
  college graduates.
- **Cluster 1: middle-aged, higher-resource food-secure context** — median age 49,
  income-poverty ratio top-coded at 5.00, 92.7% full adult food security, and
  54.2% college graduates.
- **Cluster 2: younger, lower-resource higher-insecurity context** — median age 33,
  median income-poverty ratio 1.34, 45.4% full adult food security, and 32.3%
  low/very-low food security.

These descriptions use the CDC/NHANES codebooks for `RIAGENDR`, `RIDRETH3`,
`DMDEDUC2`, and `FSDAD`. They describe context and resource access; they do not imply
that one race, education group, age group, or cluster is inherently healthy.

## 5. Logistic Regression: an interpretable secondary model

Logistic Regression uses the five RF-stable predictors:

```text
moderate_rec_min_week, energy_kcal, potassium_mg, sedentary_min, fiber_g
```

Its pipeline learns a median fill and `StandardScaler` inside each CV fold, then fits
an L2-regularized logistic model. Ten combinations compare `C` values
`0.01, 0.1, 1, 10, 100` with and without balanced class weights. `C` controls how
strongly coefficients are shrunk: smaller `C` means stronger shrinkage.

The selected training-CV configuration used `C=100` and no class weights:

| Training-CV result | Value |
|---|---:|
| ROC-AUC | 0.573 |
| PR-AUC | 0.406 |
| Selected operating threshold | 0.35 |
| OOF balanced accuracy at threshold | 0.551 |
| OOF recall at threshold | 0.575 |
| OOF precision at threshold | 0.388 |
| OOF F1 at threshold | 0.464 |

The ROC-AUC difference across `C` values was extremely small, so `C=100` should not
be interpreted as substantively superior. The fitted standardized coefficients were
negative for moderate activity, total energy, and potassium; positive for sedentary
minutes; and slightly positive for fiber. These are conditional predictive
associations in a correlated, observational feature set. They do not show that
changing one behavior causes the outcome to change.

## 6. Thresholds and the pretest model decision were frozen before validation

Each final classifier outputs a probability-like score. The binary cutoff was chosen
using one held-out prediction for every training participant, generated by five-fold
cross-validation. The final 2,370 test rows were not loaded.

An initial check showed that unconstrained F1 optimization was degenerate: it selected
0.38 for RF and 0.28 for LR and labelled 83.9% and 88.8% of training participants
positive. That raises recall by generating excessive false positives. Before test
inspection, the operating rule was therefore fixed as maximum **balanced accuracy**,
with F1, recall, and proximity to 0.50 used only as tie-breakers. This selected:

| Model | Threshold | OOF sensitivity | OOF specificity | OOF predicted-positive share |
|---|---:|---:|---:|---:|
| Random Forest | 0.48 | 0.631 | 0.515 | 53.5% |
| Logistic Regression | 0.35 | 0.575 | 0.528 | 50.7% |

Before opening the test, RF was frozen as the primary supervised model because its
training-CV ROC-AUC was 0.592 versus 0.573 for LR. The absolute difference of 0.0197
exceeded the predeclared 0.01 materiality line. Final-test results may evaluate that
choice but cannot trigger threshold, parameter, feature, or model reselection.

## 7. One-time final-test validation

All predictions matched the same 2,370 frozen test UIDs in the exact saved order.
The test cohort contained 813 positive participants (34.3%).

| Model | ROC-AUC | PR-AUC | Balanced accuracy | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.500 | 0.343 | 0.500 | 0.000 | 0.000 | 0.000 | 0.225 |
| Random Forest | 0.572 | 0.387 | 0.554 | 0.388 | 0.614 | 0.475 | 0.241 |
| Logistic Regression | 0.538 | 0.371 | 0.526 | 0.367 | 0.526 | 0.432 | 0.225 |

The majority baseline has the highest raw accuracy because it predicts every person
negative; it finds none of the 813 positive cases. Balanced accuracy, recall, PR-AUC,
and the confusion matrix therefore provide the meaningful comparison.

The RF 95% participant-bootstrap intervals were:

| Metric | Estimate | 95% interval |
|---|---:|---:|
| ROC-AUC | 0.572 | 0.548–0.596 |
| PR-AUC | 0.387 | 0.360–0.418 |
| Balanced accuracy | 0.554 | 0.533–0.574 |
| Recall | 0.614 | 0.581–0.647 |
| F1 | 0.475 | 0.450–0.502 |

RF correctly identified 499 positive participants, missed 314, and produced 788
false positives. It generalizes above chance but remains a weak research classifier.
Its Brier score is worse than the constant-prevalence baseline, so the uncalibrated
RF score must not be presented as a reliable individual disease probability.

As a label-definition sensitivity check, the same frozen predictions were evaluated
on the 1,254 test participants with all five target components observed. RF ROC-AUC
fell to 0.543 and LR to 0.522; RF still ranked above LR, but discrimination was
weaker. This suggests that some of the full-cohort signal depends on the composition
introduced by deterministic recovery. Recovery did not change any already-known
label, but complete-marker and recovered cohorts are not interchangeable.

## 8. Subgroup and fairness audit

Subgroup metrics are descriptive because NHANES survey weights are not used in this
model comparison and some groups differ in target prevalence. RF recall differed by
0.111 across sex codes, 0.172 across age groups, 0.153 across race/ethnicity codes,
and 0.157 across income groups. False-positive-rate gaps ranged from 0.090 to 0.133.

The most material result is the 20–39 age group: RF ROC-AUC was 0.497, approximately
chance, while the 40–59 and 60+ values were about 0.562 and 0.556. Precision also
varied strongly with prevalence, from 0.164 in ages 20–39 to 0.541 in ages 60+.
These findings do not prove unfair treatment or causal bias, but they do prevent a
claim that the model performs uniformly across populations. Any recommendation
system must treat the RF output as a weak contextual signal, not a diagnosis, and
must not make stronger claims for younger adults.

## 9. Files produced and how to reproduce the run

Run from the repository root after placing the clean CSV at a local or Drive-mounted
path. The commands below use the team's existing file name; the data file itself
remains outside GitHub.

```bash
PYTHONPATH=. python scripts/train_random_forest.py \
  --data /path/to/nhanes_clean.csv \
  --train-uids splits/train_uids.csv \
  --output-dir /path/to/modeling_run/random_forest
```

```bash
PYTHONPATH=. python scripts/train_kmeans.py \
  --data /path/to/nhanes_clean.csv \
  --train-uids splits/train_uids.csv \
  --test-uids splits/test_uids.csv \
  --output-dir /path/to/modeling_run/kmeans
```

```bash
PYTHONPATH=. python scripts/train_logistic_regression.py \
  --data /path/to/nhanes_clean.csv \
  --train-uids splits/train_uids.csv \
  --output-dir /path/to/modeling_run/logistic_regression
```

`scripts/finalize_random_forest.py` freezes the RF threshold, and
`scripts/select_pretest_model.py` writes the model decision before
`scripts/evaluate_frozen_test.py` is allowed to load the test cohort.

The Random Forest run writes:

| Artifact | Purpose |
|---|---|
| `random_forest_training_selected.joblib` | preprocessing and training-selected RF saved together |
| `rf_cv_search_results.csv` | all sampled parameter combinations and CV metrics |
| `rf_cv_fold_metrics.csv` | per-fold internal validation metrics |
| `rf_cv_permutation_importance_by_fold.csv` | fold-level importance evidence |
| `rf_feature_stability.csv` | cross-fold feature ranking and stability |
| `rf_selected_features.csv` | explicit candidate handoff list for LR review |
| `rf_training_missingness.csv` | predictor missingness in the frozen training cohort |
| `rf_training_summary.json` | cohort, features, selected settings, and run status |

The K-means run writes:

| Artifact | Purpose |
|---|---|
| `kmeans_training_selected.joblib` | preprocessing and provisional K-means saved together |
| `kmeans_candidate_runs.csv` | every k/seed fit |
| `kmeans_k_comparison.csv` | summary used for k review |
| `kmeans_cluster_assignments.csv` | train and test feature-only cluster assignments |
| `kmeans_numeric_profiles.csv` | age and income profiles in original units |
| `kmeans_categorical_profiles.csv` | category proportions by cluster |
| `kmeans_training_summary.json` | provisional choice and explicit caveat |

The Logistic Regression and validation runs additionally write:

| Artifact | Purpose |
|---|---|
| `logistic_regression_final.joblib` | full impute/scale/LR pipeline |
| `lr_cv_search_results.csv` | all training-CV parameter results |
| `lr_coefficients.csv` | standardized coefficients and odds ratios |
| `*_oof_threshold_curve.csv` | training-only operating-point audit |
| `pretest_model_selection.json` | primary-model choice made before test |
| `*_test_predictions.csv` | aligned held-out predictions |
| `metrics_summary.csv` | identical held-out metrics for baseline, RF, and LR |
| `metric_bootstrap_intervals.csv` | participant-bootstrap uncertainty |
| `calibration_curves.csv` | predicted versus observed risk bins |
| `subgroup_metrics.csv` | sex, age, race/ethnicity, and income audit |
| `prediction_integrity.csv` | exact UID and label-alignment checks |

Run automated checks with:

```bash
PYTHONPATH=. python -m pytest -q
```

## 10. Problems found and how they were repaired

### Rows were being dropped differently by model

The exploratory RF notebook used `dropna(subset=FEATURES)`, reducing the held-out RF
cohort and preventing an exact RF/LR comparison. The new pipeline retains the frozen
participants and imputes individual missing predictors from training data only.

### Feature importance was touching the final test set

The exploratory notebook calculated permutation importance on `x_test` and used the
result to choose Logistic Regression features. That would let test information guide
model design. The new implementation calculates permutation importance on rotating
training-CV validation folds. The final test set remains available for one later audit.

### Model randomness was not fixed

The exploratory RF classifier did not specify `random_state`. The new pipeline fixes
the seed and records the selected parameters, making reruns reproducible.

### K-means preprocessing did not match the data types

The earlier K-means work was not yet a complete mixed-type, frozen-cohort workflow.
The new implementation uses median-and-scale preprocessing for numeric fields,
mode-and-one-hot preprocessing for categorical fields, and compares multiple `k`
values across multiple seeds.

### Local parallel workers were blocked

The first RF execution attempted joblib multiprocessing and the local sandbox denied
the required semaphore call. The run was restarted with `--n-jobs 1`. This changes
runtime only; it does not change folds, candidate parameters, or scoring.

### Unconstrained F1 selected an unusably broad positive screen

For both weak classifiers, maximizing F1 alone moved the threshold low enough to
classify more than four-fifths of training participants positive. The threshold rule
was corrected before test inspection to maximize balanced accuracy. The degenerate
F1 alternatives remain saved as a sensitivity analysis rather than being hidden.

## 11. What this stage does and does not establish

This stage now establishes reproducible supervised and unsupervised development,
pretest model selection, and one-time held-out performance for the project sample.
It shows that RF is better than LR on the frozen comparison, but neither model is
strong enough for diagnosis or individualized clinical risk prediction.

It does **not** establish causal effects, nationally representative performance,
clinical usefulness, uniform subgroup validity, or a calibrated individual disease
probability. Test-informed retuning is prohibited unless the current test is formally
reclassified as development data and a new untouched test cohort is created.

## 12. Handoff to the recommendation-system stage

The recommendation system may use:

- the fixed three-cluster K-means model for neutral peer context;
- RF feature directions and population-level descriptive evidence;
- the RF classification only as a weak, explicitly labelled research signal;
- modifiable behaviors with evidence-based, non-diagnostic guidance.

It must not display the RF probability as a clinical risk percentage, claim that a
feature causes metabolic health, rank protected demographic categories as better or
worse, or promise that changing a feature will prevent disease. The next artifact
should define a transparent recommendation rule, safe user messaging, evidence
citations, and an abstention path when inputs are missing or the model is unreliable.
