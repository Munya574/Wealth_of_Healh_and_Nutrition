# Full-Project Technical Report

## 1. Executive technical summary

This project tested whether modifiable behavior data can identify **current project-defined metabolic-syndrome status**, then separated risk assessment from actionable recommendation generation. The historical 11-feature RF and five-feature LR were weak on the frozen test (AUC 0.572 and 0.538). A 23-feature behavior RF improved to development OOF AUC 0.676 and historical holdout AUC 0.654, still moderate. Broad Day-1 FPED food patterns added no incremental AUC (delta −0.00131, 95% CI −0.00661 to 0.00382).

The final locked v3 Risk Engine uses tier-specific L2 Logistic Regression pipelines. Development nested cycle cross-fitting produced AUC 0.648/0.720/0.838 for R1/R2/R3 and 0.770/0.827/0.888 for D1/D2/D3. One-shot untouched 2011–2012 evaluation produced 0.650/0.714/0.850 and 0.799/0.857/0.896. R1/R2 do not support public bands; R3/D1–D3 use locked global thresholds and subgroup abstention. The separate Recommendation Engine provides guideline-controlled actions from observed gaps; its 99.84% development coverage is not effectiveness.

The diet association package is **exploratory with a major unresolved issue**: 18 rows were labeled directionally stable by q-value/CI/cycle rules, but all 18 corresponding primary weighted Model-B fits have `converged=False`; the design-aware estimator is also an approximation. These results must not be described as causal or publication-ready. Overall readiness: course research/demo is shareable with explicit caveats; clinical use is unsupported.

## 2. Research questions

1. How well can modifiable behavior data identify current project-defined metabolic-syndrome status?
2. How does performance change when context, body, and clinical information are added?
3. Which behavioral and dietary signals are stable enough to support interpretable recommendation prioritization?
4. How can findings be presented without overstating certainty, causality, or clinical validity?

## 3. Data sources

NHANES 2013–2014, 2015–2016, and 2017–2018 supply development data; official 2011–2012 modules supply the locked external cycle. Data blocks include demographics, dietary totals/individual foods, physical activity, sleep, smoking, alcohol, examination/body measures, HbA1c, HDL, triglycerides, and blood pressure. USDA FPED 2017–2018 maps food codes to participant food-pattern domains. Official HHS/CDC/FDA/USDA/NIAAA sources supply recommendation rules. Source URLs and access dates are versioned in `config/guideline_registry_v3.json`; raw/external download hashes are preserved in the v3 audit.

## 4. Cohort construction

The clean adult master has 17,057 unique UIDs. The original supervised cohort has 11,848 eligible participants, frozen 80/20 into 9,478 development and 2,370 legacy test UIDs. Final v3 development uses only those 9,478 UIDs: R1/R2 n=9,478, R3 n=9,425 with observed BMI, and R4 n=5,048 complete-five. The external freeze starts with 5,560 adults; R1/R2 n=4,123, R3 n=4,089, and R4/R5 n=2,253. Eligibility was frozen before external target construction.

## 5. Target definition

Five project components are waist, blood pressure, low HDL, high triglycerides, and elevated HbA1c proxy. Positive current status is ≥3 positive components. The generalized recovery target retains missing-component rows only when observed positives/negatives logically determine the final label; R4 uses strict all-five-observed status. Medication sensitivity remains separate. HbA1c is a pragmatic proxy, not the standard fasting-glucose component, and the label is not a clinical diagnosis.

## 6. Data-block inventory

Behavior (actionable/partly self-reported), context (age/sex and non-actionable social descriptors), body (BMI/height/weight; outcome-adjacent), partial clinical measurements, and direct component flags are explicitly separated. IDs, cycle, survey design, weights, labels, and component flags are excluded from behavior predictors. See `reports/risk_product/data_block_inventory_v3.md` and `figures/story/data_block_architecture.png`.

## 7. Missingness

Missingness affects model eligibility, recall reliability, and generalizability. Day-2 recall is reliable for 8,240/9,478 development participants; the design-merged association cohort has 16,327 adults and nutrient observations for 14,806. Pipeline imputation is fold-fitted and prediction-only. It cannot make an input observed for routing, BMI derivation, subgroup restriction checks, or recommendations. Association models use per-model complete cases; no multiple imputation was used.

## 8. Feature engineering

The expanded behavior set contains two-day mean energy; macro percent energy; sugar/fiber/sodium/potassium densities; sodium:potassium ratio; work, transport, and recreation activity; total moderate-equivalent minutes; sedentary time and active:sedentary ratio; sleep and distance from 7–9 hours; estimated drinks/week; past-year abstinence; and current smoking. Day-1/Day-2 quality codes are respected. Food patterns use grams/100 × FPED component per 100 g, summed by participant.

## 9. Historical 11-feature model

Median-imputed RF with the exact locked parameters shown in the model inventory. Test AUC 0.572, PR-AUC 0.387, recall 0.614, specificity 0.494, F1 0.475. It remains provenance only.

## 10. Five-feature Logistic Regression

The five stable RF fields were moderate recreation, energy, potassium, sedentary time, and fiber. Median imputation + standardization + L2 LR (C=100) produced test AUC 0.538, recall 0.526, F1 0.432. Compact coefficients did not compensate for information loss.

## 11. Expanded 23-feature behavior model

A fixed RF using 23 engineered behavior features achieved participant-mean OOF AUC 0.676 and frozen-test AUC 0.654 (0.632–0.676), PR-AUC 0.475, recall 0.669, F1 0.532. This is moderate and not sufficient for a strong public behavior-only band.

## 12. Feature stability and ablations

All behavior feature-set comparisons used identical 9,478 participants and 5-fold ×3 repeated folds. The 23-feature set improved AUC by 0.0302 versus the 14-feature baseline (bootstrap 95% 0.0222–0.0385). Permutation importance is global predictive association, can be correlated/unstable, has no causal sign, and is not a treatment effect. Stable RF support is therefore used only as a recommendation-priority axis after a real observed guideline-linked gap exists.

## 13. Food-pattern mapping and prediction ablation

The FPED mapping achieved 100% code coverage for 110,739 reliable Day-1 food records. On 2,995 2017–2018 frozen training participants, fixed identical-fold RF AUC was 0.6581 behavior-only and 0.6568 with eight food domains. Paired delta −0.00131 (95% CI −0.00661–0.00382) supports a predictive negative result only. Food domains remain useful for observed-gap semantics and separate exploratory associations.

## 14. Outcome decomposition

The 3-of-5 label groups heterogeneous component combinations. Separate binary outcomes for overall status, waist, HbA1c, HDL, triglycerides, and blood pressure allow component-specific descriptive association patterns without changing the prediction target.

## 15. Diet association methodology

Model family: binomial GLM. Exposure: one analytic-sample SD. Model A: age + sex + cycle. Model B: Model A + energy (except energy exposure) + current smoking + total moderate-equivalent activity + sleep + income-poverty ratio + education. BMI is sensitivity only. WTDRD1 is divided by three cycles; strata are cycle-nested fixed effects; covariance clusters on cycle/stratum-nested PSU. This is an explicit approximation, not full NHANES Taylor-series survey estimation. Missing data use complete cases. Benjamini–Hochberg FDR is within outcome across 18 exposures. Direction consistency is assessed with minimally adjusted cycle models. Evidence labeling uses FDR/CI and at least 2/3 cycle direction; one-cycle FPED rows cannot establish cross-cycle stability.

## 16. Diet association results

The locked final table has 108 rows: 18 directionally stable, 58 unsupported, 26 uncertain, and 6 inconsistent by the implemented rule. Top pipeline rows include carbohydrate percent energy with HDL-component OR 1.277, saturated-fat percent energy with waist OR 1.225, sodium:potassium ratio with overall status OR 1.262, and fiber density with waist OR 0.835. **Critical QA:** every one of the 18 primary weighted Model-B rows has `converged=False`; one potassium-density × HbA1c BMI sensitivity overflowed. These are exploratory outputs requiring method repair, not stable causal or publication claims.

## 17. Risk/Recommendation architecture separation

Assessment can benefit from non-actionable/outcome-adjacent variables; recommendations must arise only from observed modifiable gaps. The Risk Engine and Recommendation Engine therefore have distinct inputs, outputs, evidence, safety rules, and validation.

## 18. R1–R5 architecture

| Model | Algorithm | Type | Inputs | Output | Preprocessing | Hyperparameters | Split | Validation | Metrics/result | Strengths | Weaknesses | Final status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Historical RF | Random Forest classifier | supervised | 11 behaviors | binary current-status score | fold-fitted median imputation | 500 trees; depth 10; min leaf 25; min split 40; sqrt; balanced | 9,478 train/2,370 frozen test | 5-fold training search + locked test | AUC 0.572 test | nonlinear; stable importance audit | weak discrimination; importance noncausal | historical |
| Historical LR | L2 Logistic Regression | supervised | five RF-selected behaviors | binary current-status score | median + StandardScaler | C=100; liblinear; max_iter=3000 | same frozen split | 5-fold training selection + locked test | AUC 0.538 test | compact coefficients | information loss; weak discrimination | historical |
| Expanded behavior RF | Random Forest classifier | supervised | 23 engineered behaviors | binary current-status score | fold-fitted median | 500 trees; min leaf 25; min split 40; sqrt; balanced; seed 20260731 | 9,478 development + same historical holdout | 5-fold×3 OOF + locked split | OOF AUC 0.676; test 0.654 | richer behavior representation | moderate only; subgroup variation | supporting/current behavior evidence |
| Food ablation RF | Random Forest classifier | supervised ablation | 23 behaviors vs +8 FPED domains | binary score and delta | identical fold-fitted median | 300 trees; depth10; min leaf25; min split40; sqrt; balanced | 2,995 2017-2018 development | identical 5-fold + 500 bootstrap | AUC delta -0.0013 | paired incremental test | one day/one cycle | negative research result |
| R1–R4 | L2 Logistic Regression | supervised | tier-specific 23 behavior/context/body/measurement sets | raw and calibrated current-status score | numeric median+scale; categorical mode+one-hot; all fold-fitted | C=0.1; liblinear; max_iter=4000; seed 20269803 | cycle-defined cohorts | nested cycle calibration; one-shot external | External AUC 0.650–0.896 | clear tiers/calibration | outcome-adjacent inputs; abstention | current locked |
| R5 | 3-of-5 deterministic rule | deterministic | five observed component flags | Low/High current measurement status | none | ≥3 positive components→High | complete-five only | rule/unit tests; no self-accuracy | 638/2,253 external High | transparent | tautological against target | current locked |
| Diet association | Weighted binomial GLM approximation | inferential/associational | one standardized exposure + covariates | OR per SD for six binary outcomes | per-model complete cases and standardization | Model A/B; WTDRD1; strata fixed effects; PSU clustered covariance; BH FDR | up to 16,327 design-merged adults | FDR, cycle direction, unweighted/BMI sensitivities | 18 labeled stable | transparent effect sizes | all 18 main stable rows nonconverged; approximate survey method | current exploratory |
| Recommendation Engine | deterministic rule/ranking | rule system | observed gaps + RF support + guideline + constraints | ≤2 actions | no imputation for action eligibility | model support first, then severity/preferences; safety gates | 9,478 coverage audit | unit/safety + coverage | 99.84% coverage | traceable and safe-by-contract | no outcome effectiveness | current locked |
| K-means | K-means clustering | unsupervised historical | age, sex, race/ethnicity, education, PIR, food security | 3 exploratory clusters | median/mode + scaling/encoding in training workflow | k=2–6; five seeds; provisional k=3 | 9,478 development; assignments on 2,370 test features | silhouette + size/stability + profile review | provisional k=3 | descriptive segmentation | not part of final risk/recommendation engine | historical exploratory |

## 19. Validation strategy

Historical frozen random test results remain labeled historical. Final v3 development holds out entire NHANES cycles. For each outer cycle, the other two cycles produce inner leave-one-cycle-out raw scores, fit candidate calibrators, refit the fixed LR pipeline, and score the untouched outer cycle. Concatenated outer predictions select calibration and threshold policies. This is more appropriate than ordinary random k-fold because it tests changes across survey cycles and prevents the held-out cycle from teaching preprocessing/calibration. The 2011–2012 cycle is then evaluated exactly once with no tuning.

## 20. Calibration

| tier | calibrator_type | n | prevalence | roc_auc | pr_auc | brier | log_loss | ece_10bin | calibration_slope | calibration_intercept |
|---|---|---|---|---|---|---|---|---|---|---|
| ABC_behavior_context_body | isotonic | 9425 | 0.3427055702917772 | 0.8380418144064048 | 0.6764756640201317 | 0.1541418848384644 | 0.4665428151411346 | 0.008773908528102 | 0.9420314433594732 | -0.0022647308285604 |
| AB_behavior_context | sigmoid | 9478 | 0.3428993458535556 | 0.7203293809594388 | 0.5389268439362751 | 0.1962826976668072 | 0.5750449417242767 | 0.0218086948842171 | 1.0227264828247795 | 0.025935792668191 |
| A_behavior | uncalibrated | 9478 | 0.3428993458535556 | 0.647790030136851 | 0.4654558560696971 | 0.2116740059792467 | 0.6129330304167876 | 0.0176437233848831 | 0.8945865958528758 | -0.0839405154701938 |
| D1_waist | isotonic | 5048 | 0.313391442155309 | 0.7701285305036537 | 0.5423245854805171 | 0.173846035199256 | 0.5194058190837085 | 0.0178085822666954 | 0.8608174490693947 | -0.0430457966454434 |
| D2_waist_hba1c | isotonic | 5048 | 0.313391442155309 | 0.8271804920181821 | 0.6416077435656491 | 0.1543926239821665 | 0.4763386921508844 | 0.0163216073545698 | 0.8357313229186845 | -0.0411349656405494 |
| D3_waist_hba1c_lipids | sigmoid | 5048 | 0.313391442155309 | 0.8876838064988186 | 0.7664120840364701 | 0.1258763605243647 | 0.4032589844015701 | 0.0330302769230633 | 0.9694120848228248 | 0.0033571388802221 |

Brier/log loss/ECE are lower-is-better. Slope≈1/intercept≈0 are desirable. AUC is ranking and may change slightly through tied calibrated scores. Exact scores remain internal.

## 21. Threshold policy

Low targets NPV≥0.90, false-negative control, and cycle NPV≥0.85. High targets specificity≥0.85, PPV≥prevalence+0.05, adequate size, and cycle specificity≥0.80. Elevated is the supported middle. Unsupported tiers return Inconclusive. The post-abstention utility gate removed R2's apparent policy after only three High rows remained with zero positives. No 0.50 fallback exists.

## 22. Subgroup restrictions and abstention

One global policy is applied first. Age/sex subgroups that fail minimum floors abstain rather than receive post-hoc thresholds. R3/D1/D2/D3 restrict age 60+; D3 also restricts sex code 1. R1/R2 are globally unsupported. Restrictions are conservative, not claims of biological impossibility, and remain locked after external results.

## 23. External validation

| tier | n | prevalence | roc_auc | pr_auc | brier | log_loss | ece_10bin | calibration_slope | calibration_intercept |
|---|---|---|---|---|---|---|---|---|---|
| A_behavior | 4123 | 0.3053601746301237 | 0.6496110684634874 | 0.4350216290014667 | 0.2015162408348913 | 0.5927063526369221 | 0.0347244953560913 | 0.9774688152197571 | -0.0845478839984634 |
| AB_behavior_context | 4123 | 0.3053601746301237 | 0.7143395762798354 | 0.4822262415800523 | 0.1882579204105484 | 0.5577892201250108 | 0.0253072612786459 | 0.9622009862672232 | -0.1033480836898296 |
| ABC_behavior_context_body | 4089 | 0.3052090975788701 | 0.8503117131021038 | 0.6653712071231215 | 0.1432089879675761 | 0.4312736109720508 | 0.0115434221256756 | 0.999401098090107 | -0.0245988515175481 |
| D1_waist | 2253 | 0.2831779849090102 | 0.7991993167502937 | 0.5490560690478736 | 0.157036419496865 | 0.4683266895932284 | 0.013503363550456 | 1.061991574615259 | 0.0159963198103628 |
| D2_waist_hba1c | 2253 | 0.2831779849090102 | 0.8565787047371332 | 0.6490618391448939 | 0.1361228844099952 | 0.414192215039775 | 0.0156147052819487 | 1.067138897019854 | -0.0015876904012379 |
| D3_waist_hba1c_lipids | 2253 | 0.2831779849090102 | 0.895832565000922 | 0.7682269237835128 | 0.1160723824510872 | 0.3755996354987127 | 0.0351014382160314 | 1.0286121149442315 | -0.2258703258239112 |

This is external-cycle validation inside NHANES. It is not prospective, geographic, clinical-site, or deployment validation.

## 24. Recommendation Engine

The deterministic sequence is: observed-only inputs → safety/contraindications → genuine gap → matching official rule → stable RF support, severity, and preference ranking → one primary/≤one secondary action. It prohibits imputed-input action, alcohol-start advice, medication advice, and age/sex/race/income/BMI actions. Development coverage was 9,463/9,478, dominated by sodium and activity. Coverage is not effectiveness.

## 25. Guideline registry

The 11-rule registry is version `official_adult_guidelines_v3_2026-08-03`, with issuer, title, date, official URL, population, direction/range, contraindications, limitations, wording, and evidence version. Full export: `GUIDELINE_REGISTRY.md` and `guideline_registry.csv`.

## 26. User-input mapping

Simple mode is recommendation/data-quality only and never fabricates 23 risk features. Advanced mode requires exact variables/units. Measured body/clinical inputs activate stronger tiers only when directly observed and subgroup checks are possible. Full contract: `config/user_input_mapping_v1.json`.

## 27. Product prototype

The preserved static v3 prototype and the local Streamlit MVP display qualitative risk, Data Support, ≤2 reasons, ≤2 actions, optional stronger inputs, technical details, future tracking concept, and monitoring concept. Guided profiles are synthetic; no IDs are displayed. Exact personal percentages are prohibited.

## 28. Monitoring and governance

The future plan covers input/missingness/calibration/threshold/subgroup/abstention/recommendation drift, safety events, versions, retraining criteria, ownership, incidents, privacy, and feedback. No live monitoring currently exists. See `MONITORING_AND_GOVERNANCE_PLAN.md`.

## 29. Bias and ethics

Risks include missing-not-at-random data, self-report and short recall, proxy outcome, unequal clinical-data access, subgroup restrictions, false reassurance/alarm, weight stigma, privacy, and causal overstatement. Fail-closed abstention and no demographic/BMI actions reduce but do not eliminate harm.

## 30. Limitations

Cross-sectional data; proxy target; no future incidence; historical holdout exposure; one/two-day diet; one-cycle FPED ablation; imperfect subgroup representation; high abstention; no recommendation-effect evidence; approximate and nonconverged diet models; no real-user/prospective/site validation; no deployment.

## 31. Reproducibility

Fast mode reads immutable artifacts and executes both notebooks. Full development reproduction is documented but should write to a fresh output root. The external one-shot result is locked and must not be used as a tuning loop. Run commands are in `RUN_ME.md`; environments/hashes/commands are in `course_release_v1/` and the v3 audit.

## 32. Artifact provenance

`CANONICAL_RESULTS_TABLE.csv` identifies result stage, model/tier, cohort, target, feature/model version, split, validation type, metric, CI, source artifact, allowed/prohibited interpretation, and status. `METRIC_DISCREPANCIES.csv` preserves raw-vs-calibrated metric differences, the recommendation reproduction filename drift, and diet convergence conflict.

## 33. Final supported claims

- Behavior-only prediction was limited.
- Richer context/body/measurement information improved discrimination for current project-defined status.
- The locked v3 specification was evaluated once on untouched 2011–2012 NHANES without post-result tuning.
- R3 and D1–D3 support locked qualitative bands for eligible/nonrestricted participants; R1/R2 remain Inconclusive.
- Broad Day-1 food patterns did not add predictive AUC in the paired ablation.
- The Recommendation Engine generates guideline-controlled actions from observed eligible gaps; coverage is not effectiveness.
- Diet association rows are exploratory pipeline outputs with a major convergence caveat.

## 34. Unsupported claims

Clinical diagnosis/validation; future disease probability; causal diet effects; recommendation effectiveness; food has no health relationship; exact personal truth; validated longitudinal tracking; deployment; universal subgroup fairness; publication-grade survey association inference.

## 35. Future research

Repair diet GLM convergence and use a validated complex-survey estimator; preregister exposure/outcome hypotheses; validate input mappings with real users; acquire prospective outcomes; test recommendation safety, adherence, and effects; broaden subgroup/site/geographic validation; study calibration drift; seek clinical/privacy/IRB review before deployment. Any new model release needs a new untouched validation source and complete versioned audit.
