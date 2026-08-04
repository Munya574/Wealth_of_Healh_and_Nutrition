# Final Project Walkthrough

**Wealth of Health and Nutrition — course_release_v1**

This is the first-time-reader narrative for a research-first project. It explains what the team asked, what failed, what improved, what the locked evidence supports, and how those findings became a responsible local prototype. The outcome is contemporaneous project-defined status, not diagnosis or future disease risk.

## Glossary

| Term | Plain-language meaning in this project |
|---|---|
| Metabolic syndrome | A cluster of metabolic measurements. This project uses a defined 3-of-5 current-status label and an HbA1c proxy; it is not making a clinical diagnosis. |
| Target component | One of waist, blood pressure, HDL, triglycerides, or HbA1c-proxy flags used to form the label. |
| Behavior feature | A measured or engineered diet, activity, sedentary, sleep, smoking, or alcohol variable used as a model input. |
| ROC-AUC | How often a randomly chosen positive case receives a higher score than a randomly chosen negative case. 0.50 is random ranking; 1.00 is perfect ranking. |
| Calibration | Agreement between score levels and observed group frequencies. It is about score reliability, not ranking. |
| Threshold | A locked product-policy boundary used to convert a calibrated score into Low/Elevated/High, when evidence supports doing so. |
| External validation | Evaluation on a different untouched NHANES cycle. Here it tests temporal transport within one survey program, not clinical validation. |
| Association versus causation | Association means variables move together after an adjustment model; it does not prove changing one causes the other to change. |
| Risk tier | A route determined by which behavior, context, body, or measurement data are directly available. |
| Abstention / Inconclusive | The system deliberately withholds a band when data, model, threshold, or subgroup support is insufficient. |

![Project evolution](../../figures/story/project_evolution_timeline.png)


## Chapter 1 — Problem and motivation

### Question

How much can everyday behavior data tell us about a person's **current** project-defined metabolic status, and how can the result become useful without becoming a diagnosis?

### Why this mattered

Behavior data are attractive because people can often report or track them, while waist, laboratory, and blood-pressure measurements may be unavailable. The same accessibility creates a scientific risk: behavior is several steps removed from the current components and may not discriminate strongly enough.

### Method

The project began with behavior-only models, expanded behavior engineering, tested food patterns, decomposed the composite outcome, then separated assessment from recommendations and evaluated a locked tiered system on an untouched earlier cycle.

### Model/input/output

Input blocks range from modifiable behaviors to non-actionable context, body measurements, and direct target components. Outputs are model scores/bands for assessment and separate observed-gap actions for recommendations.

### Validation

Each stage used an evidence boundary appropriate to its decision: frozen historical holdout, training-only repeated OOF ablation, nested cycle cross-fitting, then one-shot external-cycle evaluation.

### Result

The core answer is asymmetric: behavior is useful for action prioritization but weak-to-moderate for assessment; richer body/measurement information supports substantially stronger discrimination.

![Problem and motivation](../../figures/story/research_conclusion.png)

### Interpretation

The product should ask for optional stronger information while still giving behavior-based, guideline-controlled actions when risk bands are unsupported.

### Limitation

All observations are cross-sectional. The project does not learn future disease incidence or prove an action changes health.

### Decision

Frame the final project as roughly 70% research/method/validation and 30% responsible product translation.

### Next step

Define the data, target, and evidence boundaries before discussing model performance.


## Chapter 2 — Data and target

### Question

Who is in the analysis, what is measured, and exactly what does the label mean?

### Why this mattered

A model metric is uninterpretable until the participant grain, cycles, missingness, label construction, and recall windows are explicit.

### Method

NHANES 2013–2014, 2015–2016, and 2017–2018 form development evidence. The locked 2011–2012 cycle is external. The clean adult table has 17,057 unique participants; 11,848 meet the original supervised eligibility, 9,478 are frozen development UIDs, 9,425 have observed BMI, and 5,048 have all five components. The external adult freeze has 5,560 adults, with 4,123 R1/R2-eligible, 4,089 R3-eligible, and 2,253 complete-five participants.

### Model/input/output

Five components are waist, blood pressure, HDL, triglycerides, and HbA1c proxy. A current status is positive when at least three are positive. Generalized deterministic recovery labels some missing-component cases only when the final label is logically certain; strict analyses require all five observed.

### Validation

UID uniqueness, frozen split membership, cycle counts, complete-component eligibility, observed/imputed routing, and external cohort freezing are saved and tested.

### Result

Among 9,478 development participants, 3,250 (34.3%) have the generalized label. Among 5,048 complete-five participants, 1,582 (31.3%) are positive. Day-2 dietary recall is reliable for 8,240/9,478 (86.9%); one/two-day recalls remain short-term snapshots.

![Data and target](../../figures/story/cohort_missingness.png)

### Interpretation

Different models use different eligible denominators. The 17,057-row adult table is not the sample size for every model.

### Limitation

HbA1c is a project proxy for the glucose component; dietary recall and self-report contain error; missingness may be informative.

### Decision

Keep generalized and strict targets distinct and show cohort denominators on every result.

### Next step

Reconstruct the original model flow and why it appeared reasonable.


## Chapter 3 — Original pipeline

### Question

Could a behavior Random Forest find stable modifiable signals, then pass the most interpretable signals to Logistic Regression?

### Why this mattered

Random Forest can model nonlinear interactions; Logistic Regression can provide a smaller, more explainable score. The combination offered a plausible balance between flexibility and clarity.

### Method

Eleven behavior fields entered a median-imputed Random Forest. Training-only permutation stability selected five fields: `moderate_rec_min_week`, `energy_kcal`, `potassium_mg`, `sedentary_min`, and `fiber_g`. Those five entered a median-imputed, standardized Logistic Regression.

### Model/input/output

11 behaviors → RF current-status score and feature stability → five fields → LR score/threshold → early recommendation concept.

### Validation

The frozen development/test split contained 9,478/2,370 eligible participants. Hyperparameters and feature selection were training-only before the frozen test metrics were read.

### Result

The design was reproducible and interpretable, but test discrimination was weak: RF AUC 0.572 and five-feature LR AUC 0.538.

![Original pipeline](../../figures/story/original_pipeline.png)

### Interpretation

Feature stability answers which variables a fitted model repeatedly used; it does not guarantee the reduced model retains enough predictive information.

### Limitation

The 11 inputs were coarse, largely single-recall diet variables, and were distant from the contemporaneous measurement target.

### Decision

Preserve the pipeline as historical provenance, not the default product architecture.

### Next step

Quantify the first performance problem and separate ranking from threshold metrics.


## Chapter 4 — First performance problem

### Question

How well did the original RF and LR distinguish current positives from negatives?

### Why this mattered

A small, explainable model is not useful if it ranks people only slightly better than chance or creates excessive false alarms and misses.

### Method

On the same frozen 2,370-person test set, the team reported ROC-AUC, PR-AUC, balanced accuracy, precision, recall, specificity, F1, Brier score, and confusion counts.

### Model/input/output

RF: 11 behaviors → score and locked threshold. LR: five RF-selected behaviors → score and training-derived threshold.

### Validation

Historical locked test: RF AUC 0.572 (95% CI 0.548–0.596); LR AUC 0.538 (0.514–0.562).

### Result

RF recall was 0.614 but specificity only 0.494, producing 788 false positives and 314 false negatives. LR recall was 0.526, specificity 0.525, with 739 false positives and 385 false negatives.

![First performance problem](../../figures/story/model_evolution_slope.png)

### Interpretation

Recall answers: of truly positive current-status participants, how many were flagged? Specificity answers: of negatives, how many were correctly left negative? F1 balances precision and recall but does not evaluate score ranking or calibration.

### Limitation

These metrics reflect one historical random holdout and one target/cohort; they are not estimates of clinical diagnostic performance.

### Decision

Improve the behavior representation before interpreting feature rankings as a product.

### Next step

Engineer richer behavior features while keeping all tuning inside development data.


## Chapter 5 — Expanded behavior modeling

### Question

Does a richer 23-feature behavior representation materially improve the behavior-only model?

### Why this mattered

The original diet totals and activity summary discarded two-day consistency, energy density, activity domains, sleep, smoking, and alcohol context.

### Method

The fixed behavior RF expanded to two-day energy/nutrient density, sodium:potassium ratio, six activity fields, total moderate-equivalent activity, sedentary ratio, sleep level/distance, alcohol, abstinence, and smoking. Median imputation remained fold-fitted.

### Model/input/output

23 modifiable behavior features → Random Forest current-status score; no age, sex, BMI, or target components.

### Validation

Five-fold CV repeated three times on 9,478 development participants, paired against smaller feature sets, followed by a no-post-test-tuning read of the same historical frozen split.

### Result

Participant-mean development OOF AUC increased from 0.646 to 0.676 (delta 0.030; bootstrap 95% 0.022–0.039). Locked-split AUC was 0.654 (0.632–0.676), recall 0.669, F1 0.532.

![Expanded behavior modeling](../../figures/story/model_evolution_slope.png)

### Interpretation

Better behavior engineering recovered real signal, but 0.65–0.68 AUC is still moderate and the young adult subgroup remained weaker.

### Limitation

The historical holdout was not organizationally pristine because earlier team models had already been evaluated on it. Self-report and short recalls remain.

### Decision

Use expanded behavior evidence for prioritization and research, not as a strong stand-alone personal band.

### Next step

Test whether food-pattern domains add incremental prediction beyond the 23 behaviors.


## Chapter 6 — Food-pattern experiment

### Question

Do participant-level USDA FPED food-pattern domains improve prediction beyond engineered behavior features?

### Why this mattered

Nutrient totals may miss whether intake came from fruits, vegetables, whole grains, refined grains, dairy, protein foods, added sugar, or solid fats.

### Method

2017–2018 Day-1 Individual Foods were joined to USDA FPED. For each food code, reported grams/100 were multiplied by FPED component per 100 g and summed to participant domains. Mapping covered 110,739 reliable records and 7,483 participants with no unmapped code; the paired prediction cohort was 2,995 frozen training participants.

### Model/input/output

Fixed RF on 23 behavior features versus the identical RF/folds/participants plus eight FPED domains.

### Validation

Identical five-fold OOF predictions and a 500-replicate paired bootstrap. No legacy holdout was opened for the experiment.

### Result

Behavior AUC was 0.6581; behavior+food AUC was 0.6568. Delta was −0.00131 (95% CI −0.00661 to 0.00382).

![Food-pattern experiment](../../figures/story/food_pattern_negative_result.png)

### Interpretation

The broad one-day food domains added no measurable incremental ranking in this exact experiment. They can still make observed gaps and recommendation language more concrete.

### Limitation

One recall day, one cycle, broad aggregation, and measurement error limit the test. Predictive null is not biological or causal null.

### Decision

Exclude FPED domains from the Risk Engine; retain them for gap identification, recommendation coverage, and separate association research.

### Next step

Decompose the composite outcome to examine heterogeneous components.


## Chapter 7 — Outcome decomposition

### Question

Does the overall 3-of-5 label hide different combinations of metabolic components?

### Why this mattered

Two people can share the positive label while meeting entirely different components. A single overall association can therefore blur outcome-specific relationships.

### Method

The project returned to waist, HbA1c-proxy, HDL, triglycerides, and blood-pressure flags and analyzed each binary component alongside the overall target.

### Model/input/output

Eighteen diet exposures → six separate binary outcomes. This is an association analysis, not the Risk Engine and not a recommendation-effect model.

### Validation

Pooled adjusted models, within-outcome FDR, cycle-direction checks, unweighted sensitivity, and BMI sensitivity were preserved separately.

### Result

Component-specific patterns were more heterogeneous than the single composite label, motivating an outcome-by-exposure evidence table.

![Outcome decomposition](../../figures/story/target_components.png)

### Interpretation

A diet exposure can have a different observational relationship with waist, HDL, HbA1c, triglycerides, or blood pressure.

### Limitation

Running many exposure/outcome models increases false-discovery risk and does not solve confounding.

### Decision

Keep component association evidence separate from prediction and from guideline direction.

### Next step

Document the exact implemented association model and its validity limits.


## Chapter 8 — Diet association methodology

### Question

Which exposure–component relationships were sufficiently consistent to retain as exploratory evidence?

### Why this mattered

The project needed a transparent method that acknowledged NHANES survey design, confounding, multiple testing, cycle consistency, and short recalls.

### Method

Each binary outcome used a binomial GLM with exposure standardized per analytic-sample SD. Model A adjusted for age, sex, and cycle. Model B added total energy (except when energy was exposure), current smoking, total moderate-equivalent activity, sleep, income-poverty ratio, and education. BMI was a sensitivity only. Day-1 diet weight WTDRD1 was divided by three pooled cycles; cycle-nested strata were fixed effects; covariance was clustered by cycle-nested PSU. Missingness used complete cases per model. Benjamini–Hochberg FDR was applied within each outcome across all exposures. Cycle consistency used minimally adjusted design-aware models; evidence labels used q-value, CI exclusion of 1, and at least 2/3 direction concordance.

### Model/input/output

Weighted binomial GLM approximation → odds ratio per 1 SD with 95% CI, q-value, cycle directions, unweighted sensitivity, BMI sensitivity, and evidence label.

### Validation

108 final exposure–outcome rows: 18 pipeline-labeled directionally stable, 58 unsupported, 26 uncertain, 6 inconsistent; one BMI-sensitivity overflow was preserved.

### Result

The saved table reports {'unsupported': 58, 'uncertain': 26, 'directionally stable': 18, 'inconsistent': 6}. However, all 18 primary Model-B weighted rows labeled directionally stable have `converged=False` in `association_all_models.csv`.

![Diet association methodology](../../figures/story/diet_component_heatmap.png)

### Interpretation

The OR table is traceable and useful for exploratory teaching, but the convergence flag materially lowers confidence. The honest wording is 'pipeline-labeled, directionally consistent exploratory associations,' not established stable nutritional effects.

### Limitation

Statsmodels used an approximation, not full Taylor-series NHANES survey estimation, and warns clustered covariance is not fully supported with frequency weights. Nonconvergence must be resolved in future work.

### Decision

Retain the locked result and downgrade public claims; do not silently replace or refit it in this consolidation.

### Next step

Separate stronger assessment inputs from actionable recommendation inputs.


## Chapter 9 — Risk and recommendation separation

### Question

Should the same variables both estimate current status and generate actions?

### Why this mattered

Age, sex, BMI, waist, and lab measurements can improve assessment but are not direct behaviors. Conversely, behavior fields are actionable but did not support strong stand-alone bands.

### Method

The architecture split into a Risk Engine for current-status assessment and a Recommendation Engine for directly observed modifiable gaps.

### Model/input/output

Risk: behavior/context/body/measurements → score/band or Inconclusive. Recommendation: observed gap + stable RF support + official guideline + user constraint + safety → ≤2 actions.

### Validation

Risk calibration/thresholds and recommendation safety/coverage are tested and reported independently.

### Result

Richer risk tiers substantially improved AUC while recommendation rules remained grounded in directly observed behaviors.

![Risk and recommendation separation](../../figures/story/data_block_architecture.png)

### Interpretation

A variable can be useful context without being an action, and an action can be appropriate even when the risk band is Inconclusive.

### Limitation

Neither engine estimates that following an action will change an outcome.

### Decision

Keep the engines separate in code, UI, evidence, and claims.

### Next step

Describe each R1–R5 route and its locked evidence.


## Chapter 10 — Tiered Risk Engine

### Question

What is the strongest honest assessment possible from the data a user actually supplies?

### Why this mattered

Forcing every user through one model either discards useful measurements or pretends missing data are observed.

### Method

The router checks R5 complete flags first; then R4-D3 (waist+HbA1c+HDL+triglycerides), D2 (waist+HbA1c), D1 (waist); R3 (23 behaviors+age+sex+observed/derived BMI); R2 (behaviors+age+sex); R1 (behaviors). Imputed values can support model arithmetic but cannot establish routing observability.

### Model/input/output

R1–R4 are fixed L2 Logistic Regression pipelines with fold-fitted median numeric imputation, standardization, categorical most-frequent imputation/one-hot encoding, C=0.1, liblinear, max_iter=4000. R5 is deterministic 3-of-5.

| Tier | External n | AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|
| A_behavior | 4123 | 0.650 | 0.435 | 0.202 | 0.035 |
| AB_behavior_context | 4123 | 0.714 | 0.482 | 0.188 | 0.025 |
| ABC_behavior_context_body | 4089 | 0.850 | 0.665 | 0.143 | 0.012 |
| D1_waist | 2253 | 0.799 | 0.549 | 0.157 | 0.014 |
| D2_waist_hba1c | 2253 | 0.857 | 0.649 | 0.136 | 0.016 |
| D3_waist_hba1c_lipids | 2253 | 0.896 | 0.768 | 0.116 | 0.035 |

### Validation

Nested leave-one-cycle-out development calibration/thresholding, then fixed one-shot 2011–2012 evaluation. R5 has no accuracy against itself because it defines the label.

### Result

R1/R2 remain Inconclusive. R3 and D1–D3 support qualitative bands with subgroup abstention. External AUC ranged from 0.799 for D1 to 0.896 for D3; R3 was 0.850.

![Tiered Risk Engine](../../figures/story/information_tier_staircase.png)

### Interpretation

Data Support labels indicate the information basis, not certainty. Measurement-supported tiers discriminate better partly because inputs are closer to the target.

### Limitation

R3/D1/D2 abstain for age 60+; D3 also abstains for sex code 1 under the locked development guard. This is conservative and not a statement that those groups cannot ever be assessed.

### Decision

Use the strongest eligible route, never show an exact personal percentage, and fail closed when restrictions cannot be checked.

### Next step

Explain how raw LR scores were calibrated before policy thresholds.


## Chapter 11 — Calibration

### Question

If a model assigns similar scores to a group, do observed positive frequencies align with those score levels?

### Why this mattered

AUC only orders people. Product bands require scores whose group-level meaning is reasonably stable.

### Method

For every held-out development cycle, inner cycle OOF scores fit three candidates: unchanged raw score, sigmoid/Platt calibration (a smooth logistic correction), and isotonic calibration (a monotone stepwise correction). Selection prioritized Brier, log loss, ECE, slope/intercept, cycle/subgroup stability, AUC-damage ≤0.005, and sigmoid unless isotonic had a stable Brier advantage ≥0.002.

### Model/input/output

Raw model score → calibration transform learned without the held-out cycle → calibrated internal score. Brier is mean squared probability error; log loss penalizes confident errors; ECE summarizes bin-level mismatch; slope≈1/intercept≈0 are desirable.

### Validation

R1 selected uncalibrated but exact score display was unsupported; R2 sigmoid; R3/D1/D2 isotonic; D3 sigmoid. Calibration did not use the legacy holdout or external cycle.

### Result

Development ECE was 0.009 for R3 and 0.018/0.016/0.033 for D1/D2/D3. External ECE was 0.012, 0.014, 0.016, and 0.035 respectively.

![Calibration](../../figures/story/calibration_concept.png)

### Interpretation

Calibration can improve group-level score agreement without improving ranking; isotonic can slightly reduce AUC because it creates tied scores.

### Limitation

Good aggregate calibration does not guarantee every subgroup is calibrated, and these are contemporaneous scores rather than future probabilities.

### Decision

Store calibrated scores internally but show qualitative bands/Data Support only.

### Next step

Choose bands through explicit operating goals rather than 0.50.


## Chapter 12 — Thresholds and abstention

### Question

When is it safe enough to call a score Low, Elevated, or High?

### Why this mattered

A universal 0.50 cutoff ignores prevalence, false reassurance, false alarms, cycle stability, band size, and subgroup behavior.

### Method

Low targeted pooled NPV≥0.90, limited false-negative capture, and cycle NPV≥0.85. High targeted specificity≥0.85, PPV≥prevalence+0.05, sufficient size, and cycle specificity≥0.80. A single global policy came first; failing subgroups abstained instead of receiving post-hoc thresholds. A post-abstention utility gate rechecked remaining support.

### Model/input/output

Calibrated score + locked cutoffs + subgroup guard → Low/Elevated/High/Inconclusive. Overall gates select cutoffs; subgroup floors restrict the global policy. They are different roles, not conflicting standards.

### Validation

R2's first policy left only three High cases after restrictions and zero positives, so the final policy correctly became unsupported. The failed attempt remains archived.

### Result

R3 cutoffs are 0.2766/0.5598. D1 0.2143/0.5192; D2 0.2500/0.5197; D3 0.2490/0.3648. R1/R2 have no cutoffs and no 0.50 fallback.

![Thresholds and abstention](../../figures/story/threshold_abstention.png)

### Interpretation

Inconclusive is an active safety outcome. It prevents weak evidence from being disguised as certainty.

### Limitation

The policy trades coverage for support; D3 external Inconclusive rate is 65.6%.

### Decision

Treat thresholds as product-policy versions, never clinical standards.

### Next step

Apply the untouched 2011–2012 cycle without changing the policy.


## Chapter 13 — External validation

### Question

Does the locked v3 specification transport to an earlier untouched NHANES cycle?

### Why this mattered

Random splits can put highly similar cycle conditions in train and test. Holding out an entire cycle is a stronger temporal transport test.

### Method

Development used outer held-out cycles with inner OOF calibration. The 2011–2012 adult/tier eligibility was frozen before outcome construction, then locked bundles, calibrators, thresholds, and restrictions were evaluated once. No post-result tuning occurred.

### Model/input/output

Locked R1–R5 specification + official 2011–2012 NHANES modules → external discrimination, calibration, bands, confusion counts, subgroups, and R5 status count.

### Validation

500-bootstrap intervals were saved for core metrics and operating results. Cohort and source hashes are in the v3 audit.

### Result

R3 external AUC 0.850 (95% CI 0.838–0.862), Brier 0.143, ECE 0.012. D3 AUC 0.896 (0.882–0.909), Brier 0.116, ECE 0.035. Fixed High sensitivity/specificity were 0.371/0.951 for R3 and 0.685/0.935 for D3. R1/R2 remained 100% Inconclusive.

![External validation](../../figures/technical/validation/development_vs_external_auc.png)

### Interpretation

The result supports temporal external-cycle transport within NHANES for the locked current-status task.

### Limitation

This is not prospective follow-up, another country, a clinical site, or real-user validation. Stronger AUC on the external cycle must not trigger redesign after opening it.

### Decision

Freeze the scientific scope and report the external result with its exact validation level.

### Next step

Translate observed behavior gaps into safe actions without treating risk-model features as causes.


## Chapter 14 — Recommendation Engine

### Question

How can the project prioritize actionable next steps without claiming the model proves a treatment effect?

### Why this mattered

RF importance is unsigned and noncausal; official guidance contains direction, ranges, populations, and safety constraints.

### Method

Observed gap + stable project RF support + versioned official guideline + user constraint + safety gate → one primary and at most one secondary action. Missing/imputed values, alcohol-start, medication, demographic, and BMI actions are prohibited.

### Model/input/output

The model contributes prioritization for activity, alcohol safety, sodium, and sedentary time. The official rule contributes direction/range/wording. Safety gates determine eligibility. Other official domains rank below stable model-supported gaps.

### Validation

Unit tests cover observability and safety. A 9,478-person development coverage audit records eligible outputs and domain mix.

### Result

A primary action was available for 9,463/9,478 (99.84%). Sodium (44.8%) and physical activity (38.5%) dominated. This is coverage, not effectiveness.

![Recommendation Engine](../../figures/story/recommendation_logic.png)

### Interpretation

The engine can explain what was observed, why a domain was prioritized, which guideline controls the action, and what safety limits apply.

### Limitation

No randomized or longitudinal outcome evidence shows these recommendations improve health for an individual.

### Decision

Keep risk, model support, guideline evidence, and recommendation coverage as separate evidence categories.

### Next step

Place these contracts into an understandable user journey.


## Chapter 15 — User journey

### Question

What should a first-time user see and what happens when information is incomplete?

### Why this mattered

A safe interface must communicate evidence and uncertainty before inviting technical inputs.

### Method

Welcome/disclaimer → choose Guided, Simple, or Advanced → enter behavior and optional context/body/measurements → validate units/observability → route assessment → display qualitative result/Data Support/≤2 reasons → generate guideline-controlled actions → optionally explore future tracking concept.

### Model/input/output

Guided profiles are synthetic. Simple answers support profile/gaps/recommendations only. Advanced exact inputs can activate the locked Risk Engine. Session reset clears state.

### Validation

App tests assert page routes, profile routes, no exact personal percentage, safe missing fields, no fabricated simple-mode features, recommendation safety, and session-only persistence.

### Result

The local MVP exposes current assessment, Data Support, Why, What You Can Do, optional data, technical details, future tracking, and monitoring concept.

![User journey](../../figures/story/user_journey.png)

### Interpretation

A user can receive an action even when assessment is Inconclusive, because action eligibility and risk evidence are separate.

### Limitation

User-entered data can be inaccurate; the app is not deployed, authenticated, or connected to health systems.

### Decision

Default to privacy-preserving local session state and visible evidence labels.

### Next step

Show how the research appears in the existing v3 prototype and Streamlit MVP.


## Chapter 16 — Product translation

### Question

How were the locked research contracts translated into a demo without changing the science?

### Why this mattered

A demo should reveal the research result, including negative/inconclusive cases, rather than hide them behind a polished risk calculator.

### Method

The existing static v3 prototype remains historical product evidence. The new local Streamlit MVP adds guided R1/R2/R3/R4/R5 routes, a recommendation-first simple questionnaire, exact-input advanced mode, future tracking concept, and synthetic monitoring concept.

### Model/input/output

Results show Risk, Data Support, up to two Why statements, and one primary/one secondary action. Expanders show tier, data used/missing, calibration, threshold version, restrictions, evidence, and limitations. Exact internal scores are never rendered.

### Validation

Local import, Streamlit AppTest/browser smoke, desktop and mobile screenshots, unit/label checks, and artifact-loader failure messages are preserved.

### Result

A course-ready local MVP demonstrates both supported qualitative bands and deliberate Inconclusive outputs without collecting or persisting real health data.

![Product translation](../../figures/product/results_page.png)

### Interpretation

The product is the translation of the evidence hierarchy: behavior can support action; stronger assessment asks for richer observed information.

### Limitation

Progress charts and monitoring are concepts; they are not connected to the model or to real outcomes.

### Decision

Do not deploy in this task and do not claim real-world or longitudinal validation.

### Next step

Close with bias, ethics, limitations, governance, and prospective research needs.


## Chapter 17 — Bias, ethics, limitations, and next steps

### Question

What could harm users or mislead reviewers, and what evidence is still missing?

### Why this mattered

False reassurance, false alarm, subgroup gaps, short recall, missing clinical data, and causal overstatement can make an apparently helpful screen unsafe.

### Method

Claims registry, subgroup audits, abstention, no percentage display, observed-only recommendations, versioned guidelines, session-only data, discrepancy disclosure, and a future monitoring plan define the safety boundary.

### Model/input/output

Risk and recommendation outputs remain bounded by explicit validation level, missingness, proxy target, cross-sectional design, and subgroup restrictions.

### Validation

The final QA reconciles source metrics, confusion matrices, manifests, links, figures, notebooks, tests, app behavior, and local-only audit hashes.

### Result

The strongest supported conclusion is that richer observed information strengthens current-status assessment, while behavior data are more defensible for guideline-controlled action prioritization than for strong personal risk bands.

![Bias, ethics, limitations, and next steps](../../figures/story/research_conclusion.png)

### Interpretation

Positive impact: clearer data support, honest abstention, and actionable education. Negative impact risk: stigma, alarm, reassurance, privacy loss, and unequal abstention if the prototype is treated as clinical truth.

### Limitation

No prospective outcomes, recommendation-effect trial, clinical workflow validation, real-user monitoring, complete fairness coverage, or publication-grade diet survey analysis exists.

### Decision

Share the project with caveats, keep diet associations exploratory, and never label the prototype clinical.

### Next step

Future studies should preregister a new cohort/target, repair survey-model convergence, validate real-user inputs, gather longitudinal outcomes, test recommendation safety/effectiveness, and perform governance review before deployment.


## Canonical evidence navigation

- Exact result rows: `CANONICAL_RESULTS_TABLE.csv`
- Conflicts/evidence caveats: `METRIC_DISCREPANCIES.csv`
- Claim wording: `CLAIMS_REGISTRY.csv`
- Full methods: `TECHNICAL_REPORT.md`
- Validation: `VALIDATION_REPORT.md` and `../../notebooks/Model_Validation_Walkthrough.ipynb`
- Reproduction: `../../RUN_ME.md`
- App: `../../app/README.md`
