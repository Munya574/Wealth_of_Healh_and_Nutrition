#!/usr/bin/env python3
"""Generate the long-form course-release walkthrough and technical reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def md_table(frame: pd.DataFrame, columns: list[str] | None = None, max_rows: int | None = None) -> str:
    data = frame.copy()
    if columns:
        data = data[columns]
    if max_rows:
        data = data.head(max_rows)
    data = data.fillna("")
    header = "| " + " | ".join(map(str, data.columns)) + " |"
    divider = "|" + "|".join(["---"] * len(data.columns)) + "|"
    rows = []
    for values in data.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |")
    return "\n".join([header, divider, *rows])


def chapter(
    number: int, title: str, *, question: str, why: str, method: str,
    model_io: str, validation: str, result: str, interpretation: str,
    limitation: str, decision: str, next_step: str, figure: str | None = None,
) -> str:
    visual = f"\n\n![{title}]({figure})" if figure else ""
    return f"""
## Chapter {number} — {title}

### Question

{question}

### Why this mattered

{why}

### Method

{method}

### Model/input/output

{model_io}

### Validation

{validation}

### Result

{result}{visual}

### Interpretation

{interpretation}

### Limitation

{limitation}

### Decision

{decision}

### Next step

{next_step}
"""


def build_walkthrough(repo: Path, model_run: Path, out: Path) -> None:
    metrics = pd.read_csv(out / "CANONICAL_RESULTS_TABLE.csv")
    ext = pd.read_csv(model_run / "risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv")
    policies = json.loads((model_run / "risk_product_v3/risk_engine/thresholds/threshold_policies.json").read_text())
    associations = pd.read_csv(model_run / "risk_product_v3/diet_association/association_final_evidence_table.csv")
    evidence_counts = associations["evidence_label"].value_counts().to_dict()
    c = []
    c.append("""# Final Project Walkthrough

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
""")
    c.append(chapter(1, "Problem and motivation",
        question="How much can everyday behavior data tell us about a person's **current** project-defined metabolic status, and how can the result become useful without becoming a diagnosis?",
        why="Behavior data are attractive because people can often report or track them, while waist, laboratory, and blood-pressure measurements may be unavailable. The same accessibility creates a scientific risk: behavior is several steps removed from the current components and may not discriminate strongly enough.",
        method="The project began with behavior-only models, expanded behavior engineering, tested food patterns, decomposed the composite outcome, then separated assessment from recommendations and evaluated a locked tiered system on an untouched earlier cycle.",
        model_io="Input blocks range from modifiable behaviors to non-actionable context, body measurements, and direct target components. Outputs are model scores/bands for assessment and separate observed-gap actions for recommendations.",
        validation="Each stage used an evidence boundary appropriate to its decision: frozen historical holdout, training-only repeated OOF ablation, nested cycle cross-fitting, then one-shot external-cycle evaluation.",
        result="The core answer is asymmetric: behavior is useful for action prioritization but weak-to-moderate for assessment; richer body/measurement information supports substantially stronger discrimination.",
        interpretation="The product should ask for optional stronger information while still giving behavior-based, guideline-controlled actions when risk bands are unsupported.",
        limitation="All observations are cross-sectional. The project does not learn future disease incidence or prove an action changes health.",
        decision="Frame the final project as roughly 70% research/method/validation and 30% responsible product translation.",
        next_step="Define the data, target, and evidence boundaries before discussing model performance.",
        figure="../../figures/story/research_conclusion.png"))
    c.append(chapter(2, "Data and target",
        question="Who is in the analysis, what is measured, and exactly what does the label mean?",
        why="A model metric is uninterpretable until the participant grain, cycles, missingness, label construction, and recall windows are explicit.",
        method="NHANES 2013–2014, 2015–2016, and 2017–2018 form development evidence. The locked 2011–2012 cycle is external. The clean adult table has 17,057 unique participants; 11,848 meet the original supervised eligibility, 9,478 are frozen development UIDs, 9,425 have observed BMI, and 5,048 have all five components. The external adult freeze has 5,560 adults, with 4,123 R1/R2-eligible, 4,089 R3-eligible, and 2,253 complete-five participants.",
        model_io="Five components are waist, blood pressure, HDL, triglycerides, and HbA1c proxy. A current status is positive when at least three are positive. Generalized deterministic recovery labels some missing-component cases only when the final label is logically certain; strict analyses require all five observed.",
        validation="UID uniqueness, frozen split membership, cycle counts, complete-component eligibility, observed/imputed routing, and external cohort freezing are saved and tested.",
        result="Among 9,478 development participants, 3,250 (34.3%) have the generalized label. Among 5,048 complete-five participants, 1,582 (31.3%) are positive. Day-2 dietary recall is reliable for 8,240/9,478 (86.9%); one/two-day recalls remain short-term snapshots.",
        interpretation="Different models use different eligible denominators. The 17,057-row adult table is not the sample size for every model.",
        limitation="HbA1c is a project proxy for the glucose component; dietary recall and self-report contain error; missingness may be informative.",
        decision="Keep generalized and strict targets distinct and show cohort denominators on every result.",
        next_step="Reconstruct the original model flow and why it appeared reasonable.",
        figure="../../figures/story/cohort_missingness.png"))
    c.append(chapter(3, "Original pipeline",
        question="Could a behavior Random Forest find stable modifiable signals, then pass the most interpretable signals to Logistic Regression?",
        why="Random Forest can model nonlinear interactions; Logistic Regression can provide a smaller, more explainable score. The combination offered a plausible balance between flexibility and clarity.",
        method="Eleven behavior fields entered a median-imputed Random Forest. Training-only permutation stability selected five fields: `moderate_rec_min_week`, `energy_kcal`, `potassium_mg`, `sedentary_min`, and `fiber_g`. Those five entered a median-imputed, standardized Logistic Regression.",
        model_io="11 behaviors → RF current-status score and feature stability → five fields → LR score/threshold → early recommendation concept.",
        validation="The frozen development/test split contained 9,478/2,370 eligible participants. Hyperparameters and feature selection were training-only before the frozen test metrics were read.",
        result="The design was reproducible and interpretable, but test discrimination was weak: RF AUC 0.572 and five-feature LR AUC 0.538.",
        interpretation="Feature stability answers which variables a fitted model repeatedly used; it does not guarantee the reduced model retains enough predictive information.",
        limitation="The 11 inputs were coarse, largely single-recall diet variables, and were distant from the contemporaneous measurement target.",
        decision="Preserve the pipeline as historical provenance, not the default product architecture.",
        next_step="Quantify the first performance problem and separate ranking from threshold metrics.",
        figure="../../figures/story/original_pipeline.png"))
    c.append(chapter(4, "First performance problem",
        question="How well did the original RF and LR distinguish current positives from negatives?",
        why="A small, explainable model is not useful if it ranks people only slightly better than chance or creates excessive false alarms and misses.",
        method="On the same frozen 2,370-person test set, the team reported ROC-AUC, PR-AUC, balanced accuracy, precision, recall, specificity, F1, Brier score, and confusion counts.",
        model_io="RF: 11 behaviors → score and locked threshold. LR: five RF-selected behaviors → score and training-derived threshold.",
        validation="Historical locked test: RF AUC 0.572 (95% CI 0.548–0.596); LR AUC 0.538 (0.514–0.562).",
        result="RF recall was 0.614 but specificity only 0.494, producing 788 false positives and 314 false negatives. LR recall was 0.526, specificity 0.525, with 739 false positives and 385 false negatives.",
        interpretation="Recall answers: of truly positive current-status participants, how many were flagged? Specificity answers: of negatives, how many were correctly left negative? F1 balances precision and recall but does not evaluate score ranking or calibration.",
        limitation="These metrics reflect one historical random holdout and one target/cohort; they are not estimates of clinical diagnostic performance.",
        decision="Improve the behavior representation before interpreting feature rankings as a product.",
        next_step="Engineer richer behavior features while keeping all tuning inside development data.",
        figure="../../figures/story/model_evolution_slope.png"))
    c.append(chapter(5, "Expanded behavior modeling",
        question="Does a richer 23-feature behavior representation materially improve the behavior-only model?",
        why="The original diet totals and activity summary discarded two-day consistency, energy density, activity domains, sleep, smoking, and alcohol context.",
        method="The fixed behavior RF expanded to two-day energy/nutrient density, sodium:potassium ratio, six activity fields, total moderate-equivalent activity, sedentary ratio, sleep level/distance, alcohol, abstinence, and smoking. Median imputation remained fold-fitted.",
        model_io="23 modifiable behavior features → Random Forest current-status score; no age, sex, BMI, or target components.",
        validation="Five-fold CV repeated three times on 9,478 development participants, paired against smaller feature sets, followed by a no-post-test-tuning read of the same historical frozen split.",
        result="Participant-mean development OOF AUC increased from 0.646 to 0.676 (delta 0.030; bootstrap 95% 0.022–0.039). Locked-split AUC was 0.654 (0.632–0.676), recall 0.669, F1 0.532.",
        interpretation="Better behavior engineering recovered real signal, but 0.65–0.68 AUC is still moderate and the young adult subgroup remained weaker.",
        limitation="The historical holdout was not organizationally pristine because earlier team models had already been evaluated on it. Self-report and short recalls remain.",
        decision="Use expanded behavior evidence for prioritization and research, not as a strong stand-alone personal band.",
        next_step="Test whether food-pattern domains add incremental prediction beyond the 23 behaviors.",
        figure="../../figures/story/model_evolution_slope.png"))
    c.append(chapter(6, "Food-pattern experiment",
        question="Do participant-level USDA FPED food-pattern domains improve prediction beyond engineered behavior features?",
        why="Nutrient totals may miss whether intake came from fruits, vegetables, whole grains, refined grains, dairy, protein foods, added sugar, or solid fats.",
        method="2017–2018 Day-1 Individual Foods were joined to USDA FPED. For each food code, reported grams/100 were multiplied by FPED component per 100 g and summed to participant domains. Mapping covered 110,739 reliable records and 7,483 participants with no unmapped code; the paired prediction cohort was 2,995 frozen training participants.",
        model_io="Fixed RF on 23 behavior features versus the identical RF/folds/participants plus eight FPED domains.",
        validation="Identical five-fold OOF predictions and a 500-replicate paired bootstrap. No legacy holdout was opened for the experiment.",
        result="Behavior AUC was 0.6581; behavior+food AUC was 0.6568. Delta was −0.00131 (95% CI −0.00661 to 0.00382).",
        interpretation="The broad one-day food domains added no measurable incremental ranking in this exact experiment. They can still make observed gaps and recommendation language more concrete.",
        limitation="One recall day, one cycle, broad aggregation, and measurement error limit the test. Predictive null is not biological or causal null.",
        decision="Exclude FPED domains from the Risk Engine; retain them for gap identification, recommendation coverage, and separate association research.",
        next_step="Decompose the composite outcome to examine heterogeneous components.",
        figure="../../figures/story/food_pattern_negative_result.png"))
    c.append(chapter(7, "Outcome decomposition",
        question="Does the overall 3-of-5 label hide different combinations of metabolic components?",
        why="Two people can share the positive label while meeting entirely different components. A single overall association can therefore blur outcome-specific relationships.",
        method="The project returned to waist, HbA1c-proxy, HDL, triglycerides, and blood-pressure flags and analyzed each binary component alongside the overall target.",
        model_io="Eighteen diet exposures → six separate binary outcomes. This is an association analysis, not the Risk Engine and not a recommendation-effect model.",
        validation="Pooled adjusted models, within-outcome FDR, cycle-direction checks, unweighted sensitivity, and BMI sensitivity were preserved separately.",
        result="Component-specific patterns were more heterogeneous than the single composite label, motivating an outcome-by-exposure evidence table.",
        interpretation="A diet exposure can have a different observational relationship with waist, HDL, HbA1c, triglycerides, or blood pressure.",
        limitation="Running many exposure/outcome models increases false-discovery risk and does not solve confounding.",
        decision="Keep component association evidence separate from prediction and from guideline direction.",
        next_step="Document the exact implemented association model and its validity limits.",
        figure="../../figures/story/target_components.png"))
    c.append(chapter(8, "Diet association methodology",
        question="Which exposure–component relationships were sufficiently consistent to retain as exploratory evidence?",
        why="The project needed a transparent method that acknowledged NHANES survey design, confounding, multiple testing, cycle consistency, and short recalls.",
        method="Each binary outcome used a binomial GLM with exposure standardized per analytic-sample SD. Model A adjusted for age, sex, and cycle. Model B added total energy (except when energy was exposure), current smoking, total moderate-equivalent activity, sleep, income-poverty ratio, and education. BMI was a sensitivity only. Day-1 diet weight WTDRD1 was divided by three pooled cycles; cycle-nested strata were fixed effects; covariance was clustered by cycle-nested PSU. Missingness used complete cases per model. Benjamini–Hochberg FDR was applied within each outcome across all exposures. Cycle consistency used minimally adjusted design-aware models; evidence labels used q-value, CI exclusion of 1, and at least 2/3 direction concordance.",
        model_io="Weighted binomial GLM approximation → odds ratio per 1 SD with 95% CI, q-value, cycle directions, unweighted sensitivity, BMI sensitivity, and evidence label.",
        validation="108 final exposure–outcome rows: 18 pipeline-labeled directionally stable, 58 unsupported, 26 uncertain, 6 inconsistent; one BMI-sensitivity overflow was preserved.",
        result=f"The saved table reports {evidence_counts}. However, all 18 primary Model-B weighted rows labeled directionally stable have `converged=False` in `association_all_models.csv`.",
        interpretation="The OR table is traceable and useful for exploratory teaching, but the convergence flag materially lowers confidence. The honest wording is 'pipeline-labeled, directionally consistent exploratory associations,' not established stable nutritional effects.",
        limitation="Statsmodels used an approximation, not full Taylor-series NHANES survey estimation, and warns clustered covariance is not fully supported with frequency weights. Nonconvergence must be resolved in future work.",
        decision="Retain the locked result and downgrade public claims; do not silently replace or refit it in this consolidation.",
        next_step="Separate stronger assessment inputs from actionable recommendation inputs.",
        figure="../../figures/story/diet_component_heatmap.png"))
    c.append(chapter(9, "Risk and recommendation separation",
        question="Should the same variables both estimate current status and generate actions?",
        why="Age, sex, BMI, waist, and lab measurements can improve assessment but are not direct behaviors. Conversely, behavior fields are actionable but did not support strong stand-alone bands.",
        method="The architecture split into a Risk Engine for current-status assessment and a Recommendation Engine for directly observed modifiable gaps.",
        model_io="Risk: behavior/context/body/measurements → score/band or Inconclusive. Recommendation: observed gap + stable RF support + official guideline + user constraint + safety → ≤2 actions.",
        validation="Risk calibration/thresholds and recommendation safety/coverage are tested and reported independently.",
        result="Richer risk tiers substantially improved AUC while recommendation rules remained grounded in directly observed behaviors.",
        interpretation="A variable can be useful context without being an action, and an action can be appropriate even when the risk band is Inconclusive.",
        limitation="Neither engine estimates that following an action will change an outcome.",
        decision="Keep the engines separate in code, UI, evidence, and claims.",
        next_step="Describe each R1–R5 route and its locked evidence.",
        figure="../../figures/story/data_block_architecture.png"))
    tier_rows = []
    for row in ext.to_dict(orient="records"):
        tier_rows.append({"Tier": row["tier"], "External n": int(row["n"]), "AUC": f"{row['roc_auc']:.3f}", "PR-AUC": f"{row['pr_auc']:.3f}", "Brier": f"{row['brier']:.3f}", "ECE": f"{row['ece_10bin']:.3f}"})
    tier_table = md_table(pd.DataFrame(tier_rows))
    c.append(chapter(10, "Tiered Risk Engine",
        question="What is the strongest honest assessment possible from the data a user actually supplies?",
        why="Forcing every user through one model either discards useful measurements or pretends missing data are observed.",
        method="The router checks R5 complete flags first; then R4-D3 (waist+HbA1c+HDL+triglycerides), D2 (waist+HbA1c), D1 (waist); R3 (23 behaviors+age+sex+observed/derived BMI); R2 (behaviors+age+sex); R1 (behaviors). Imputed values can support model arithmetic but cannot establish routing observability.",
        model_io="R1–R4 are fixed L2 Logistic Regression pipelines with fold-fitted median numeric imputation, standardization, categorical most-frequent imputation/one-hot encoding, C=0.1, liblinear, max_iter=4000. R5 is deterministic 3-of-5.\n\n" + tier_table,
        validation="Nested leave-one-cycle-out development calibration/thresholding, then fixed one-shot 2011–2012 evaluation. R5 has no accuracy against itself because it defines the label.",
        result="R1/R2 remain Inconclusive. R3 and D1–D3 support qualitative bands with subgroup abstention. External AUC ranged from 0.799 for D1 to 0.896 for D3; R3 was 0.850.",
        interpretation="Data Support labels indicate the information basis, not certainty. Measurement-supported tiers discriminate better partly because inputs are closer to the target.",
        limitation="R3/D1/D2 abstain for age 60+; D3 also abstains for sex code 1 under the locked development guard. This is conservative and not a statement that those groups cannot ever be assessed.",
        decision="Use the strongest eligible route, never show an exact personal percentage, and fail closed when restrictions cannot be checked.",
        next_step="Explain how raw LR scores were calibrated before policy thresholds.",
        figure="../../figures/story/information_tier_staircase.png"))
    c.append(chapter(11, "Calibration",
        question="If a model assigns similar scores to a group, do observed positive frequencies align with those score levels?",
        why="AUC only orders people. Product bands require scores whose group-level meaning is reasonably stable.",
        method="For every held-out development cycle, inner cycle OOF scores fit three candidates: unchanged raw score, sigmoid/Platt calibration (a smooth logistic correction), and isotonic calibration (a monotone stepwise correction). Selection prioritized Brier, log loss, ECE, slope/intercept, cycle/subgroup stability, AUC-damage ≤0.005, and sigmoid unless isotonic had a stable Brier advantage ≥0.002.",
        model_io="Raw model score → calibration transform learned without the held-out cycle → calibrated internal score. Brier is mean squared probability error; log loss penalizes confident errors; ECE summarizes bin-level mismatch; slope≈1/intercept≈0 are desirable.",
        validation="R1 selected uncalibrated but exact score display was unsupported; R2 sigmoid; R3/D1/D2 isotonic; D3 sigmoid. Calibration did not use the legacy holdout or external cycle.",
        result="Development ECE was 0.009 for R3 and 0.018/0.016/0.033 for D1/D2/D3. External ECE was 0.012, 0.014, 0.016, and 0.035 respectively.",
        interpretation="Calibration can improve group-level score agreement without improving ranking; isotonic can slightly reduce AUC because it creates tied scores.",
        limitation="Good aggregate calibration does not guarantee every subgroup is calibrated, and these are contemporaneous scores rather than future probabilities.",
        decision="Store calibrated scores internally but show qualitative bands/Data Support only.",
        next_step="Choose bands through explicit operating goals rather than 0.50.",
        figure="../../figures/story/calibration_concept.png"))
    c.append(chapter(12, "Thresholds and abstention",
        question="When is it safe enough to call a score Low, Elevated, or High?",
        why="A universal 0.50 cutoff ignores prevalence, false reassurance, false alarms, cycle stability, band size, and subgroup behavior.",
        method="Low targeted pooled NPV≥0.90, limited false-negative capture, and cycle NPV≥0.85. High targeted specificity≥0.85, PPV≥prevalence+0.05, sufficient size, and cycle specificity≥0.80. A single global policy came first; failing subgroups abstained instead of receiving post-hoc thresholds. A post-abstention utility gate rechecked remaining support.",
        model_io="Calibrated score + locked cutoffs + subgroup guard → Low/Elevated/High/Inconclusive. Overall gates select cutoffs; subgroup floors restrict the global policy. They are different roles, not conflicting standards.",
        validation="R2's first policy left only three High cases after restrictions and zero positives, so the final policy correctly became unsupported. The failed attempt remains archived.",
        result="R3 cutoffs are 0.2766/0.5598. D1 0.2143/0.5192; D2 0.2500/0.5197; D3 0.2490/0.3648. R1/R2 have no cutoffs and no 0.50 fallback.",
        interpretation="Inconclusive is an active safety outcome. It prevents weak evidence from being disguised as certainty.",
        limitation="The policy trades coverage for support; D3 external Inconclusive rate is 65.6%.",
        decision="Treat thresholds as product-policy versions, never clinical standards.",
        next_step="Apply the untouched 2011–2012 cycle without changing the policy.",
        figure="../../figures/story/threshold_abstention.png"))
    c.append(chapter(13, "External validation",
        question="Does the locked v3 specification transport to an earlier untouched NHANES cycle?",
        why="Random splits can put highly similar cycle conditions in train and test. Holding out an entire cycle is a stronger temporal transport test.",
        method="Development used outer held-out cycles with inner OOF calibration. The 2011–2012 adult/tier eligibility was frozen before outcome construction, then locked bundles, calibrators, thresholds, and restrictions were evaluated once. No post-result tuning occurred.",
        model_io="Locked R1–R5 specification + official 2011–2012 NHANES modules → external discrimination, calibration, bands, confusion counts, subgroups, and R5 status count.",
        validation="500-bootstrap intervals were saved for core metrics and operating results. Cohort and source hashes are in the v3 audit.",
        result="R3 external AUC 0.850 (95% CI 0.838–0.862), Brier 0.143, ECE 0.012. D3 AUC 0.896 (0.882–0.909), Brier 0.116, ECE 0.035. Fixed High sensitivity/specificity were 0.371/0.951 for R3 and 0.685/0.935 for D3. R1/R2 remained 100% Inconclusive.",
        interpretation="The result supports temporal external-cycle transport within NHANES for the locked current-status task.",
        limitation="This is not prospective follow-up, another country, a clinical site, or real-user validation. Stronger AUC on the external cycle must not trigger redesign after opening it.",
        decision="Freeze the scientific scope and report the external result with its exact validation level.",
        next_step="Translate observed behavior gaps into safe actions without treating risk-model features as causes.",
        figure="../../figures/technical/validation/development_vs_external_auc.png"))
    c.append(chapter(14, "Recommendation Engine",
        question="How can the project prioritize actionable next steps without claiming the model proves a treatment effect?",
        why="RF importance is unsigned and noncausal; official guidance contains direction, ranges, populations, and safety constraints.",
        method="Observed gap + stable project RF support + versioned official guideline + user constraint + safety gate → one primary and at most one secondary action. Missing/imputed values, alcohol-start, medication, demographic, and BMI actions are prohibited.",
        model_io="The model contributes prioritization for activity, alcohol safety, sodium, and sedentary time. The official rule contributes direction/range/wording. Safety gates determine eligibility. Other official domains rank below stable model-supported gaps.",
        validation="Unit tests cover observability and safety. A 9,478-person development coverage audit records eligible outputs and domain mix.",
        result="A primary action was available for 9,463/9,478 (99.84%). Sodium (44.8%) and physical activity (38.5%) dominated. This is coverage, not effectiveness.",
        interpretation="The engine can explain what was observed, why a domain was prioritized, which guideline controls the action, and what safety limits apply.",
        limitation="No randomized or longitudinal outcome evidence shows these recommendations improve health for an individual.",
        decision="Keep risk, model support, guideline evidence, and recommendation coverage as separate evidence categories.",
        next_step="Place these contracts into an understandable user journey.",
        figure="../../figures/story/recommendation_logic.png"))
    c.append(chapter(15, "User journey",
        question="What should a first-time user see and what happens when information is incomplete?",
        why="A safe interface must communicate evidence and uncertainty before inviting technical inputs.",
        method="Welcome/disclaimer → choose Guided, Simple, or Advanced → enter behavior and optional context/body/measurements → validate units/observability → route assessment → display qualitative result/Data Support/≤2 reasons → generate guideline-controlled actions → optionally explore future tracking concept.",
        model_io="Guided profiles are synthetic. Simple answers support profile/gaps/recommendations only. Advanced exact inputs can activate the locked Risk Engine. Session reset clears state.",
        validation="App tests assert page routes, profile routes, no exact personal percentage, safe missing fields, no fabricated simple-mode features, recommendation safety, and session-only persistence.",
        result="The local MVP exposes current assessment, Data Support, Why, What You Can Do, optional data, technical details, future tracking, and monitoring concept.",
        interpretation="A user can receive an action even when assessment is Inconclusive, because action eligibility and risk evidence are separate.",
        limitation="User-entered data can be inaccurate; the app is not deployed, authenticated, or connected to health systems.",
        decision="Default to privacy-preserving local session state and visible evidence labels.",
        next_step="Show how the research appears in the existing v3 prototype and Streamlit MVP.",
        figure="../../figures/story/user_journey.png"))
    c.append(chapter(16, "Product translation",
        question="How were the locked research contracts translated into a demo without changing the science?",
        why="A demo should reveal the research result, including negative/inconclusive cases, rather than hide them behind a polished risk calculator.",
        method="The existing static v3 prototype remains historical product evidence. The new local Streamlit MVP adds guided R1/R2/R3/R4/R5 routes, a recommendation-first simple questionnaire, exact-input advanced mode, future tracking concept, and synthetic monitoring concept.",
        model_io="Results show Risk, Data Support, up to two Why statements, and one primary/one secondary action. Expanders show tier, data used/missing, calibration, threshold version, restrictions, evidence, and limitations. Exact internal scores are never rendered.",
        validation="Local import, Streamlit AppTest/browser smoke, desktop and mobile screenshots, unit/label checks, and artifact-loader failure messages are preserved.",
        result="A course-ready local MVP demonstrates both supported qualitative bands and deliberate Inconclusive outputs without collecting or persisting real health data.",
        interpretation="The product is the translation of the evidence hierarchy: behavior can support action; stronger assessment asks for richer observed information.",
        limitation="Progress charts and monitoring are concepts; they are not connected to the model or to real outcomes.",
        decision="Do not deploy in this task and do not claim real-world or longitudinal validation.",
        next_step="Close with bias, ethics, limitations, governance, and prospective research needs.",
        figure="../../figures/product/results_page.png"))
    c.append(chapter(17, "Bias, ethics, limitations, and next steps",
        question="What could harm users or mislead reviewers, and what evidence is still missing?",
        why="False reassurance, false alarm, subgroup gaps, short recall, missing clinical data, and causal overstatement can make an apparently helpful screen unsafe.",
        method="Claims registry, subgroup audits, abstention, no percentage display, observed-only recommendations, versioned guidelines, session-only data, discrepancy disclosure, and a future monitoring plan define the safety boundary.",
        model_io="Risk and recommendation outputs remain bounded by explicit validation level, missingness, proxy target, cross-sectional design, and subgroup restrictions.",
        validation="The final QA reconciles source metrics, confusion matrices, manifests, links, figures, notebooks, tests, app behavior, and local-only audit hashes.",
        result="The strongest supported conclusion is that richer observed information strengthens current-status assessment, while behavior data are more defensible for guideline-controlled action prioritization than for strong personal risk bands.",
        interpretation="Positive impact: clearer data support, honest abstention, and actionable education. Negative impact risk: stigma, alarm, reassurance, privacy loss, and unequal abstention if the prototype is treated as clinical truth.",
        limitation="No prospective outcomes, recommendation-effect trial, clinical workflow validation, real-user monitoring, complete fairness coverage, or publication-grade diet survey analysis exists.",
        decision="Share the project with caveats, keep diet associations exploratory, and never label the prototype clinical.",
        next_step="Future studies should preregister a new cohort/target, repair survey-model convergence, validate real-user inputs, gather longitudinal outcomes, test recommendation safety/effectiveness, and perform governance review before deployment.",
        figure="../../figures/story/research_conclusion.png"))
    c.append("""
## Canonical evidence navigation

- Exact result rows: `CANONICAL_RESULTS_TABLE.csv`
- Conflicts/evidence caveats: `METRIC_DISCREPANCIES.csv`
- Claim wording: `CLAIMS_REGISTRY.csv`
- Full methods: `TECHNICAL_REPORT.md`
- Validation: `VALIDATION_REPORT.md` and `../../notebooks/Model_Validation_Walkthrough.ipynb`
- Reproduction: `../../RUN_ME.md`
- App: `../../app/README.md`
""")
    write_text(out / "PROJECT_WALKTHROUGH.md", "\n".join(c))


def build_technical(repo: Path, model_run: Path, out: Path) -> None:
    ext = pd.read_csv(model_run / "risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv")
    dev = pd.read_csv(model_run / "risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv")
    selections = json.loads((model_run / "risk_product_v3/risk_engine/calibration/calibrator_selection.json").read_text())
    selected = pd.concat([dev[(dev.tier == tier) & (dev.calibrator_type == spec["selected_calibrator"])] for tier, spec in selections.items()])
    selected_table = selected[["tier", "calibrator_type", "n", "prevalence", "roc_auc", "pr_auc", "brier", "log_loss", "ece_10bin", "calibration_slope", "calibration_intercept"]]
    ext_table = ext[["tier", "n", "prevalence", "roc_auc", "pr_auc", "brier", "log_loss", "ece_10bin", "calibration_slope", "calibration_intercept"]]
    model_inventory = pd.DataFrame([
        ["Historical RF", "Random Forest classifier", "supervised", "11 behaviors", "binary current-status score", "fold-fitted median imputation", "500 trees; depth 10; min leaf 25; min split 40; sqrt; balanced", "9,478 train/2,370 frozen test", "5-fold training search + locked test", "AUC 0.572 test", "nonlinear; stable importance audit", "weak discrimination; importance noncausal", "historical"],
        ["Historical LR", "L2 Logistic Regression", "supervised", "five RF-selected behaviors", "binary current-status score", "median + StandardScaler", "C=100; liblinear; max_iter=3000", "same frozen split", "5-fold training selection + locked test", "AUC 0.538 test", "compact coefficients", "information loss; weak discrimination", "historical"],
        ["Expanded behavior RF", "Random Forest classifier", "supervised", "23 engineered behaviors", "binary current-status score", "fold-fitted median", "500 trees; min leaf 25; min split 40; sqrt; balanced; seed 20260731", "9,478 development + same historical holdout", "5-fold×3 OOF + locked split", "OOF AUC 0.676; test 0.654", "richer behavior representation", "moderate only; subgroup variation", "supporting/current behavior evidence"],
        ["Food ablation RF", "Random Forest classifier", "supervised ablation", "23 behaviors vs +8 FPED domains", "binary score and delta", "identical fold-fitted median", "300 trees; depth10; min leaf25; min split40; sqrt; balanced", "2,995 2017-2018 development", "identical 5-fold + 500 bootstrap", "AUC delta -0.0013", "paired incremental test", "one day/one cycle", "negative research result"],
        ["R1–R4", "L2 Logistic Regression", "supervised", "tier-specific 23 behavior/context/body/measurement sets", "raw and calibrated current-status score", "numeric median+scale; categorical mode+one-hot; all fold-fitted", "C=0.1; liblinear; max_iter=4000; seed 20269803", "cycle-defined cohorts", "nested cycle calibration; one-shot external", "External AUC 0.650–0.896", "clear tiers/calibration", "outcome-adjacent inputs; abstention", "current locked"],
        ["R5", "3-of-5 deterministic rule", "deterministic", "five observed component flags", "Low/High current measurement status", "none", "≥3 positive components→High", "complete-five only", "rule/unit tests; no self-accuracy", "638/2,253 external High", "transparent", "tautological against target", "current locked"],
        ["Diet association", "Weighted binomial GLM approximation", "inferential/associational", "one standardized exposure + covariates", "OR per SD for six binary outcomes", "per-model complete cases and standardization", "Model A/B; WTDRD1; strata fixed effects; PSU clustered covariance; BH FDR", "up to 16,327 design-merged adults", "FDR, cycle direction, unweighted/BMI sensitivities", "18 labeled stable", "transparent effect sizes", "all 18 main stable rows nonconverged; approximate survey method", "current exploratory"],
        ["Recommendation Engine", "deterministic rule/ranking", "rule system", "observed gaps + RF support + guideline + constraints", "≤2 actions", "no imputation for action eligibility", "model support first, then severity/preferences; safety gates", "9,478 coverage audit", "unit/safety + coverage", "99.84% coverage", "traceable and safe-by-contract", "no outcome effectiveness", "current locked"],
        ["K-means", "K-means clustering", "unsupervised historical", "age, sex, race/ethnicity, education, PIR, food security", "3 exploratory clusters", "median/mode + scaling/encoding in training workflow", "k=2–6; five seeds; provisional k=3", "9,478 development; assignments on 2,370 test features", "silhouette + size/stability + profile review", "provisional k=3", "descriptive segmentation", "not part of final risk/recommendation engine", "historical exploratory"],
    ], columns=["Model", "Algorithm", "Type", "Inputs", "Output", "Preprocessing", "Hyperparameters", "Split", "Validation", "Metrics/result", "Strengths", "Weaknesses", "Final status"])

    sections = []
    sections.append("""# Full-Project Technical Report

## 1. Executive technical summary

This project tested whether modifiable behavior data can identify **current project-defined metabolic-syndrome status**, then separated risk assessment from actionable recommendation generation. The historical 11-feature RF and five-feature LR were weak on the frozen test (AUC 0.572 and 0.538). A 23-feature behavior RF improved to development OOF AUC 0.676 and historical holdout AUC 0.654, still moderate. Broad Day-1 FPED food patterns added no incremental AUC (delta −0.00131, 95% CI −0.00661 to 0.00382).

The final locked v3 Risk Engine uses tier-specific L2 Logistic Regression pipelines. Development nested cycle cross-fitting produced AUC 0.648/0.720/0.838 for R1/R2/R3 and 0.770/0.827/0.888 for D1/D2/D3. One-shot untouched 2011–2012 evaluation produced 0.650/0.714/0.850 and 0.799/0.857/0.896. R1/R2 do not support public bands; R3/D1–D3 use locked global thresholds and subgroup abstention. The separate Recommendation Engine provides guideline-controlled actions from observed gaps; its 99.84% development coverage is not effectiveness.

The diet association package is **exploratory with a major unresolved issue**: 18 rows were labeled directionally stable by q-value/CI/cycle rules, but all 18 corresponding primary weighted Model-B fits have `converged=False`; the design-aware estimator is also an approximation. These results must not be described as causal or publication-ready. Overall readiness: course research/demo is shareable with explicit caveats; clinical use is unsupported.
""")
    sections.append("""## 2. Research questions

1. How well can modifiable behavior data identify current project-defined metabolic-syndrome status?
2. How does performance change when context, body, and clinical information are added?
3. Which behavioral and dietary signals are stable enough to support interpretable recommendation prioritization?
4. How can findings be presented without overstating certainty, causality, or clinical validity?
""")
    sections.append("""## 3. Data sources

NHANES 2013–2014, 2015–2016, and 2017–2018 supply development data; official 2011–2012 modules supply the locked external cycle. Data blocks include demographics, dietary totals/individual foods, physical activity, sleep, smoking, alcohol, examination/body measures, HbA1c, HDL, triglycerides, and blood pressure. USDA FPED 2017–2018 maps food codes to participant food-pattern domains. Official HHS/CDC/FDA/USDA/NIAAA sources supply recommendation rules. Source URLs and access dates are versioned in `config/guideline_registry_v3.json`; raw/external download hashes are preserved in the v3 audit.
""")
    sections.append("""## 4. Cohort construction

The clean adult master has 17,057 unique UIDs. The original supervised cohort has 11,848 eligible participants, frozen 80/20 into 9,478 development and 2,370 legacy test UIDs. Final v3 development uses only those 9,478 UIDs: R1/R2 n=9,478, R3 n=9,425 with observed BMI, and R4 n=5,048 complete-five. The external freeze starts with 5,560 adults; R1/R2 n=4,123, R3 n=4,089, and R4/R5 n=2,253. Eligibility was frozen before external target construction.
""")
    sections.append("""## 5. Target definition

Five project components are waist, blood pressure, low HDL, high triglycerides, and elevated HbA1c proxy. Positive current status is ≥3 positive components. The generalized recovery target retains missing-component rows only when observed positives/negatives logically determine the final label; R4 uses strict all-five-observed status. Medication sensitivity remains separate. HbA1c is a pragmatic proxy, not the standard fasting-glucose component, and the label is not a clinical diagnosis.
""")
    sections.append("""## 6. Data-block inventory

Behavior (actionable/partly self-reported), context (age/sex and non-actionable social descriptors), body (BMI/height/weight; outcome-adjacent), partial clinical measurements, and direct component flags are explicitly separated. IDs, cycle, survey design, weights, labels, and component flags are excluded from behavior predictors. See `reports/risk_product/data_block_inventory_v3.md` and `figures/story/data_block_architecture.png`.
""")
    sections.append("""## 7. Missingness

Missingness affects model eligibility, recall reliability, and generalizability. Day-2 recall is reliable for 8,240/9,478 development participants; the design-merged association cohort has 16,327 adults and nutrient observations for 14,806. Pipeline imputation is fold-fitted and prediction-only. It cannot make an input observed for routing, BMI derivation, subgroup restriction checks, or recommendations. Association models use per-model complete cases; no multiple imputation was used.
""")
    sections.append("""## 8. Feature engineering

The expanded behavior set contains two-day mean energy; macro percent energy; sugar/fiber/sodium/potassium densities; sodium:potassium ratio; work, transport, and recreation activity; total moderate-equivalent minutes; sedentary time and active:sedentary ratio; sleep and distance from 7–9 hours; estimated drinks/week; past-year abstinence; and current smoking. Day-1/Day-2 quality codes are respected. Food patterns use grams/100 × FPED component per 100 g, summed by participant.
""")
    sections.append("## 9. Historical 11-feature model\n\nMedian-imputed RF with the exact locked parameters shown in the model inventory. Test AUC 0.572, PR-AUC 0.387, recall 0.614, specificity 0.494, F1 0.475. It remains provenance only.\n")
    sections.append("## 10. Five-feature Logistic Regression\n\nThe five stable RF fields were moderate recreation, energy, potassium, sedentary time, and fiber. Median imputation + standardization + L2 LR (C=100) produced test AUC 0.538, recall 0.526, F1 0.432. Compact coefficients did not compensate for information loss.\n")
    sections.append("## 11. Expanded 23-feature behavior model\n\nA fixed RF using 23 engineered behavior features achieved participant-mean OOF AUC 0.676 and frozen-test AUC 0.654 (0.632–0.676), PR-AUC 0.475, recall 0.669, F1 0.532. This is moderate and not sufficient for a strong public behavior-only band.\n")
    sections.append("""## 12. Feature stability and ablations

All behavior feature-set comparisons used identical 9,478 participants and 5-fold ×3 repeated folds. The 23-feature set improved AUC by 0.0302 versus the 14-feature baseline (bootstrap 95% 0.0222–0.0385). Permutation importance is global predictive association, can be correlated/unstable, has no causal sign, and is not a treatment effect. Stable RF support is therefore used only as a recommendation-priority axis after a real observed guideline-linked gap exists.
""")
    sections.append("""## 13. Food-pattern mapping and prediction ablation

The FPED mapping achieved 100% code coverage for 110,739 reliable Day-1 food records. On 2,995 2017–2018 frozen training participants, fixed identical-fold RF AUC was 0.6581 behavior-only and 0.6568 with eight food domains. Paired delta −0.00131 (95% CI −0.00661–0.00382) supports a predictive negative result only. Food domains remain useful for observed-gap semantics and separate exploratory associations.
""")
    sections.append("## 14. Outcome decomposition\n\nThe 3-of-5 label groups heterogeneous component combinations. Separate binary outcomes for overall status, waist, HbA1c, HDL, triglycerides, and blood pressure allow component-specific descriptive association patterns without changing the prediction target.\n")
    sections.append("""## 15. Diet association methodology

Model family: binomial GLM. Exposure: one analytic-sample SD. Model A: age + sex + cycle. Model B: Model A + energy (except energy exposure) + current smoking + total moderate-equivalent activity + sleep + income-poverty ratio + education. BMI is sensitivity only. WTDRD1 is divided by three cycles; strata are cycle-nested fixed effects; covariance clusters on cycle/stratum-nested PSU. This is an explicit approximation, not full NHANES Taylor-series survey estimation. Missing data use complete cases. Benjamini–Hochberg FDR is within outcome across 18 exposures. Direction consistency is assessed with minimally adjusted cycle models. Evidence labeling uses FDR/CI and at least 2/3 cycle direction; one-cycle FPED rows cannot establish cross-cycle stability.
""")
    sections.append("""## 16. Diet association results

The locked final table has 108 rows: 18 directionally stable, 58 unsupported, 26 uncertain, and 6 inconsistent by the implemented rule. Top pipeline rows include carbohydrate percent energy with HDL-component OR 1.277, saturated-fat percent energy with waist OR 1.225, sodium:potassium ratio with overall status OR 1.262, and fiber density with waist OR 0.835. **Critical QA:** every one of the 18 primary weighted Model-B rows has `converged=False`; one potassium-density × HbA1c BMI sensitivity overflowed. These are exploratory outputs requiring method repair, not stable causal or publication claims.
""")
    sections.append("## 17. Risk/Recommendation architecture separation\n\nAssessment can benefit from non-actionable/outcome-adjacent variables; recommendations must arise only from observed modifiable gaps. The Risk Engine and Recommendation Engine therefore have distinct inputs, outputs, evidence, safety rules, and validation.\n")
    sections.append("## 18. R1–R5 architecture\n\n" + md_table(model_inventory) + "\n")
    sections.append("""## 19. Validation strategy

Historical frozen random test results remain labeled historical. Final v3 development holds out entire NHANES cycles. For each outer cycle, the other two cycles produce inner leave-one-cycle-out raw scores, fit candidate calibrators, refit the fixed LR pipeline, and score the untouched outer cycle. Concatenated outer predictions select calibration and threshold policies. This is more appropriate than ordinary random k-fold because it tests changes across survey cycles and prevents the held-out cycle from teaching preprocessing/calibration. The 2011–2012 cycle is then evaluated exactly once with no tuning.
""")
    sections.append("## 20. Calibration\n\n" + md_table(selected_table) + "\n\nBrier/log loss/ECE are lower-is-better. Slope≈1/intercept≈0 are desirable. AUC is ranking and may change slightly through tied calibrated scores. Exact scores remain internal.\n")
    sections.append("""## 21. Threshold policy

Low targets NPV≥0.90, false-negative control, and cycle NPV≥0.85. High targets specificity≥0.85, PPV≥prevalence+0.05, adequate size, and cycle specificity≥0.80. Elevated is the supported middle. Unsupported tiers return Inconclusive. The post-abstention utility gate removed R2's apparent policy after only three High rows remained with zero positives. No 0.50 fallback exists.
""")
    sections.append("""## 22. Subgroup restrictions and abstention

One global policy is applied first. Age/sex subgroups that fail minimum floors abstain rather than receive post-hoc thresholds. R3/D1/D2/D3 restrict age 60+; D3 also restricts sex code 1. R1/R2 are globally unsupported. Restrictions are conservative, not claims of biological impossibility, and remain locked after external results.
""")
    sections.append("## 23. External validation\n\n" + md_table(ext_table) + "\n\nThis is external-cycle validation inside NHANES. It is not prospective, geographic, clinical-site, or deployment validation.\n")
    sections.append("""## 24. Recommendation Engine

The deterministic sequence is: observed-only inputs → safety/contraindications → genuine gap → matching official rule → stable RF support, severity, and preference ranking → one primary/≤one secondary action. It prohibits imputed-input action, alcohol-start advice, medication advice, and age/sex/race/income/BMI actions. Development coverage was 9,463/9,478, dominated by sodium and activity. Coverage is not effectiveness.
""")
    sections.append("## 25. Guideline registry\n\nThe 11-rule registry is version `official_adult_guidelines_v3_2026-08-03`, with issuer, title, date, official URL, population, direction/range, contraindications, limitations, wording, and evidence version. Full export: `GUIDELINE_REGISTRY.md` and `guideline_registry.csv`.\n")
    sections.append("## 26. User-input mapping\n\nSimple mode is recommendation/data-quality only and never fabricates 23 risk features. Advanced mode requires exact variables/units. Measured body/clinical inputs activate stronger tiers only when directly observed and subgroup checks are possible. Full contract: `config/user_input_mapping_v1.json`.\n")
    sections.append("## 27. Product prototype\n\nThe preserved static v3 prototype and the local Streamlit MVP display qualitative risk, Data Support, ≤2 reasons, ≤2 actions, optional stronger inputs, technical details, future tracking concept, and monitoring concept. Guided profiles are synthetic; no IDs are displayed. Exact personal percentages are prohibited.\n")
    sections.append("## 28. Monitoring and governance\n\nThe future plan covers input/missingness/calibration/threshold/subgroup/abstention/recommendation drift, safety events, versions, retraining criteria, ownership, incidents, privacy, and feedback. No live monitoring currently exists. See `MONITORING_AND_GOVERNANCE_PLAN.md`.\n")
    sections.append("## 29. Bias and ethics\n\nRisks include missing-not-at-random data, self-report and short recall, proxy outcome, unequal clinical-data access, subgroup restrictions, false reassurance/alarm, weight stigma, privacy, and causal overstatement. Fail-closed abstention and no demographic/BMI actions reduce but do not eliminate harm.\n")
    sections.append("## 30. Limitations\n\nCross-sectional data; proxy target; no future incidence; historical holdout exposure; one/two-day diet; one-cycle FPED ablation; imperfect subgroup representation; high abstention; no recommendation-effect evidence; approximate and nonconverged diet models; no real-user/prospective/site validation; no deployment.\n")
    sections.append("## 31. Reproducibility\n\nFast mode reads immutable artifacts and executes both notebooks. Full development reproduction is documented but should write to a fresh output root. The external one-shot result is locked and must not be used as a tuning loop. Run commands are in `RUN_ME.md`; environments/hashes/commands are in `course_release_v1/` and the v3 audit.\n")
    sections.append("## 32. Artifact provenance\n\n`CANONICAL_RESULTS_TABLE.csv` identifies result stage, model/tier, cohort, target, feature/model version, split, validation type, metric, CI, source artifact, allowed/prohibited interpretation, and status. `METRIC_DISCREPANCIES.csv` preserves raw-vs-calibrated metric differences, the recommendation reproduction filename drift, and diet convergence conflict.\n")
    sections.append("""## 33. Final supported claims

- Behavior-only prediction was limited.
- Richer context/body/measurement information improved discrimination for current project-defined status.
- The locked v3 specification was evaluated once on untouched 2011–2012 NHANES without post-result tuning.
- R3 and D1–D3 support locked qualitative bands for eligible/nonrestricted participants; R1/R2 remain Inconclusive.
- Broad Day-1 food patterns did not add predictive AUC in the paired ablation.
- The Recommendation Engine generates guideline-controlled actions from observed eligible gaps; coverage is not effectiveness.
- Diet association rows are exploratory pipeline outputs with a major convergence caveat.
""")
    sections.append("""## 34. Unsupported claims

Clinical diagnosis/validation; future disease probability; causal diet effects; recommendation effectiveness; food has no health relationship; exact personal truth; validated longitudinal tracking; deployment; universal subgroup fairness; publication-grade survey association inference.
""")
    sections.append("""## 35. Future research

Repair diet GLM convergence and use a validated complex-survey estimator; preregister exposure/outcome hypotheses; validate input mappings with real users; acquire prospective outcomes; test recommendation safety, adherence, and effects; broaden subgroup/site/geographic validation; study calibration drift; seek clinical/privacy/IRB review before deployment. Any new model release needs a new untouched validation source and complete versioned audit.
""")
    write_text(out / "TECHNICAL_REPORT.md", "\n".join(sections))


def build_repo_docs(repo: Path, out: Path) -> None:
    write_text(repo / "CURRENT_VERSION.md", """
# Current Version

**Canonical course release:** `course_release_v1` (local working tree, 2026-08-04)

Scientific model scope remains the locked v3 Risk Engine/Recommendation Engine and untouched 2011–2012 evaluation. This release consolidates documentation, validation walkthroughs, visualizations, and a local Streamlit MVP; it does not retrain/tune models or change v3 thresholds.

Start here:

1. `README.md`
2. `reports/final_project/PROJECT_WALKTHROUGH.md`
3. `notebooks/Final_Project_Walkthrough.ipynb`
4. `reports/final_project/TECHNICAL_REPORT.md`
5. `reports/final_project/VALIDATION_REPORT.md`
6. `RUN_ME.md`
7. `app/README.md`

Historical work remains in place and is indexed by `archive/legacy_manifest.csv`. Exact release provenance is in `course_release_v1/`.
""")
    write_text(repo / "RUN_ME.md", """
# Run Me — course_release_v1

Run from the repository root. No command below performs a remote write.

## 1. Verify the complete local release

```bash
PYTHONPATH=. python -m pytest -q
python -m compileall -q src app scripts tests
git diff --check
```

## 2. Execute the final notebooks in fast artifact-reading mode

```bash
PYTHONPATH=. COURSE_RELEASE_FAST_MODE=1 python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 notebooks/Final_Project_Walkthrough.ipynb
PYTHONPATH=. COURSE_RELEASE_FAST_MODE=1 python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 notebooks/Model_Validation_Walkthrough.ipynb
```

Fast mode reads locked tables/predictions and recomputes displayed checks. Optional full-reproduction cells only print documented commands; they do not rerun the already-opened external cycle or overwrite v1/v2/v3.

## 3. Run the local Streamlit MVP

```bash
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open the local URL shown by Streamlit. The app makes no normal-use remote calls and keeps entries only in session state.

## 4. Rebuild consolidation artifacts

```bash
PYTHONPATH=. python scripts/build_course_release_v1.py --repo . --model-run /path/to/modeling_run
PYTHONPATH=. python scripts/build_course_release_reports.py --repo . --model-run /path/to/modeling_run
WOHN_MODELING_RUN=/path/to/modeling_run PYTHONPATH=. python scripts/build_course_release_figures.py
PYTHONPATH=. python scripts/build_final_notebooks_and_validation.py
```

Use a path to the local modeling-run artifact root. Never use the untouched 2011–2012 result as a tuning loop.
""")
    write_text(out / "REPOSITORY_MAP.md", """
# Repository Map

| Entry | Role | Current status |
|---|---|---|
| `README.md` | public course overview | canonical |
| `CURRENT_VERSION.md` | exact current release pointer | canonical |
| `RUN_ME.md` | local execution commands | canonical |
| `notebooks/Final_Project_Walkthrough.ipynb` | first-time-reader executable narrative | canonical |
| `notebooks/Model_Validation_Walkthrough.ipynb` | reproducible validation checks | canonical |
| `reports/final_project/` | walkthrough, technical/validation reports, registries, manifests | canonical |
| `figures/story/` | narrative figures | canonical |
| `figures/technical/` | evaluation figures | canonical |
| `figures/product/` | local app screenshots/concepts | canonical |
| `app/` | local session-only Streamlit MVP | canonical product demo |
| `src/` | model/feature/calibration/threshold/recommendation implementations | active source |
| `tests/` | historical, v3, and course-release QA | active QA |
| `course_release_v1/` | additive local audit + portable locked model copies | canonical audit |
| `reports/risk_product/` | v1/v3 scientific reports and decisions | supporting source-of-truth documentation |
| `prototype/risk-first-v3/` | preserved static v3 prototype | historical/current supporting prototype |
| `archive/legacy_manifest.csv` | inventory of retained history | canonical archive index |

No historical research file was physically moved or deleted. Use the archive manifest before treating an unversioned notebook/report as current.
""")


def build_root_readme(repo: Path) -> None:
    write_text(repo / "README.md", """
# Wealth of Health and Nutrition

## 1. Project title and team

**Wealth of Health and Nutrition** — a team course project translating NHANES research into a responsible educational screening prototype. Team contributions and authorship remain as recorded in the project history and Git metadata.

## 2. Overview

We investigated whether modifiable behavior data can identify current project-defined metabolic-syndrome status, how performance changes when richer context/body/measurement data are available, and how stable evidence can support safe recommendation prioritization. The final system is a local research/demo prototype, not diagnosis, future-risk prediction, treatment, or clinical validation.

## 3. Research questions

1. How well can modifiable behavior data identify current project-defined status?
2. How does performance change with context, body, and clinical information?
3. Which behavioral/dietary signals support interpretable recommendation prioritization?
4. How can results be shown without overstating certainty or causality?

## 4. Key findings

- Historical behavior RF/LR were weak (test AUC 0.572/0.538).
- Expanded 23-feature behavior RF improved to OOF AUC 0.676 and historical holdout AUC 0.654, still moderate.
- Broad Day-1 food patterns added no predictive AUC (delta −0.0013; CI included zero); this does not mean food is unrelated to health.
- Locked v3 external-cycle AUC was 0.850 for R3 and 0.896 for R4-D3.
- R1/R2 have no supported public bands and return Inconclusive.
- Diet associations remain exploratory because the primary weighted fits have a convergence issue and approximate survey inference.
- Recommendation coverage was 99.84% in development, which is coverage—not effectiveness.

## 5. Project evolution

11 behavior RF → five-feature LR → 23-feature behavior RF → negative food-pattern ablation → component decomposition → tiered R1–R5 Risk Engine → untouched 2011–2012 evaluation → separate guideline-controlled Recommendation Engine → local MVP.

The original RF-to-five-feature-LR workflow is retained as a **historical baseline**, not the current product architecture.

See [Project Walkthrough](reports/final_project/PROJECT_WALKTHROUGH.md).

## 6. Data and target

Development uses NHANES 2013–2018 and external validation uses untouched 2011–2012. The project target is a contemporaneous 3-of-5 component rule using waist, blood pressure, HDL, triglycerides, and an HbA1c proxy. It is not a clinical diagnosis.

## 7. Methods

**Current local product architecture (v3):**

The final Risk Engine uses fixed tier-specific L2 Logistic Regression pipelines with fold-safe preprocessing, nested cycle calibration, locked product-policy thresholds, and subgroup abstention. R5 is deterministic. The Recommendation Engine uses observed gaps + stable RF prioritization + official guidelines + safety/user constraints.

## 8. Validation

Evidence includes historical train/test evaluation, repeated OOF behavior ablations, leave-one-cycle-out development, inner OOF calibration, fixed threshold policies, subgroup auditing, and one-shot external-cycle evaluation with no post-result tuning. See [Validation Report](reports/final_project/VALIDATION_REPORT.md).

## 9. Diet research

USDA FPED food mapping and separate exposure–component GLMs are preserved. The locked association table is exploratory and carries a visible nonconvergence/full-survey-method caveat. No causal diet claim is made.

## 10. Product translation

The local Streamlit MVP has Guided, Simple, and Advanced modes, qualitative bands, Data Support, explicit Inconclusive behavior, observed-gap actions, technical details, session-only future tracking, and a synthetic monitoring concept. Exact personal percentages are never displayed.

## 11. Demo instructions

```bash
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

See [RUN_ME.md](RUN_ME.md) and [app/README.md](app/README.md).

## 12. Repository structure

Canonical entry points are documented in [CURRENT_VERSION.md](CURRENT_VERSION.md) and [Repository Map](reports/final_project/REPOSITORY_MAP.md). Historical work is retained and indexed by [legacy_manifest.csv](archive/legacy_manifest.csv).

## 13. Reproduction

Both final notebooks are structured for fast local artifact-reading mode and include deterministic reconciliation checks. The exact local execution status and any environment blocker are preserved in the QA record. Full development commands are documented; the already-opened external cycle must not become a tuning loop. All release commands/hashes are preserved under `course_release_v1/`.

## 14. Bias and limitations

Cross-sectional/proxy target, short dietary recall, self-report error, missing clinical data, unequal subgroup performance/abstention, false reassurance/alarm, privacy, no recommendation-effect evidence, and no clinical/prospective validation. See the technical and monitoring reports.

## 15. Next steps

Resolve diet-model convergence with a validated complex-survey method; validate questionnaire mappings and usability; gather prospective outcomes; evaluate recommendation safety/effectiveness; expand subgroup/site validation; establish privacy/governance before any deployment.

## 16. Team contributions

The consolidation does not rewrite authorship. Consult Git history, task board, prior notebooks/reports, and team records for individual contributions.

## 17. Citations

NHANES/CDC data sources and official HHS/CDC/FDA/USDA/NIAAA guidance are documented in the [Technical Report](reports/final_project/TECHNICAL_REPORT.md) and [Guideline Registry](reports/final_project/GUIDELINE_REGISTRY.md).
""")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    model_run = args.model_run.resolve()
    out = repo / "reports/final_project"
    build_walkthrough(repo, model_run, out)
    build_technical(repo, model_run, out)
    build_repo_docs(repo, out)
    build_root_readme(repo)
    print(json.dumps({
        "walkthrough": str(out / 'PROJECT_WALKTHROUGH.md'),
        "technical_report": str(out / 'TECHNICAL_REPORT.md'),
        "root_readme": str(repo / 'README.md'),
    }, indent=2))


if __name__ == "__main__":
    main()
