# Final Showcase Q&A cheatsheet

## What exactly is the target?

A current project-defined metabolic-syndrome label based on five components: waist, blood pressure, HDL, triglycerides, and an HbA1c proxy. A participant is positive when at least three components are supported. It is not a clinical diagnosis.

## Why did behavior-only prediction remain limited?

Behavior is related to health, but the current label also reflects age, body composition, biology, medication, access, measurement error, and long-term history. A short self-report window cannot capture all of that information.

## Why use Random Forest?

RF can capture nonlinear patterns and interactions without assuming a straight-line relationship. We used it for behavior modeling and stable feature prioritization, while treating importance as predictive association rather than causation.

## Why use Logistic Regression?

The locked tier models use regularized Logistic Regression because it is stable, comparatively interpretable, and works cleanly with fold-safe preprocessing and calibration. It outputs a score that is later translated through a locked qualitative policy.

## What is ROC-AUC?

It is the probability that the model ranks a randomly selected positive participant above a randomly selected negative participant. 0.5 is random ranking; 1.0 is perfect ranking. It does not prove calibration, diagnosis, or benefit.

## What is calibration?

Calibration checks whether groups receiving similar scores have similar observed outcome rates. It changes the meaning of scores, not their ranking, and it does not make an individual percentage a personal truth.

## Why not show an exact probability?

The target is a cross-sectional proxy, validation is limited to NHANES cycles, and subgroup/missingness limitations remain. A qualitative band plus Data Support is less likely to imply clinical certainty.

## What is external validation?

Testing a locked specification on data not used for model fitting, calibration, or threshold selection. Here it is an untouched NHANES cycle, so we call it external-cycle or temporal validation, not clinical validation.

## Why is 2011–2012 considered untouched?

The model, calibration choices, thresholds, and restrictions were frozen using later development cycles before the 2011–2012 result was opened. No post-result tuning was performed.

## Why did food patterns not improve AUC?

In the identical-fold experiment, mapped food-pattern variables added essentially no ranking gain beyond the existing behavior/nutrient features. They may be redundant, noisy, or better suited to explanation and recommendations than prediction.

## Does the negative food result mean diet does not matter?

No. It means these mapped variables did not improve this model's AUC in this cohort and design. Prediction, observational association, and causal health effect are different questions.

## What model was used for diet–component associations?

Weighted binary GLMs with standardized exposures. Model A adjusted for age, sex, and cycle; Model B added energy, smoking, activity, sleep, income ratio, and education, with BMI sensitivity checks, FDR correction, and cycle-direction screening.

## What does an odds ratio mean?

It compares outcome odds for a one-standard-deviation difference in an exposure while holding modeled covariates constant. It is an observational association, not a causal effect or an individual recommendation.

## Why are the diet findings exploratory?

All 18 stable-labeled primary Model B rows were saved with `converged=False`, and the survey inference is approximate. They are hypothesis-generating until refit with a validated complex-survey method.

## How does the Recommendation Engine work?

Observed user gap + stable project RF prioritization + official guideline + user constraint + safety rule → one primary and at most one secondary action. It never creates an action from an imputed or unobserved gap.

## Where do the guidelines come from?

Official HHS, CDC, FDA, USDA/MyPlate, and NIAAA sources documented in `reports/final_project/GUIDELINE_REGISTRY.md`.

## Why can the system return Inconclusive?

Some tiers or subgroups do not meet the locked evidence/restriction policy, and missing information can prevent safe interpretation. Abstention is an intentional safety output rather than a hidden failure.

## Is this a diagnosis?

No. It is an educational current-status screening prototype based on a project-defined target. Concerning symptoms or measurements require a qualified health professional.

## Has the recommendation system improved anyone's health?

No such outcome has been tested. We evaluated coverage, observed-input safety, source linkage, and output rules—not behavior change or health improvement.

## What are the main sources of bias?

Missing clinical access, short dietary recall, self-report error, proxy target definitions, unequal subgroup sample sizes/performance, and abstention patterns. The app may help people with more complete data more than people with limited access.

## How can AI mitigate or amplify bias here?

It can mitigate bias by exposing Data Support, auditing subgroups, refusing unsupported outputs, and separating observed actions from risk inputs. It can amplify bias if proxy labels, missing measurements, or majority-group patterns are treated as universal truth.

## What would be required for real deployment?

Prospective and clinical validation, broader sites/populations, validated questionnaire mappings, recommendation safety/effectiveness studies, privacy/security review, accessibility/usability testing, monitoring with ground-truth follow-up, and formal clinical/governance ownership.

## Where are deeper answers?

- Project narrative: `reports/final_project/PROJECT_WALKTHROUGH.md`
- Model evaluation: `reports/final_project/VALIDATION_REPORT.md`
- Full methods: `reports/final_project/TECHNICAL_REPORT.md`
- Risk model cards: `reports/risk_product/model_cards_v3.md`
- Threshold policy: `reports/final_project/THRESHOLD_POLICY_EXPLAINER.md`
