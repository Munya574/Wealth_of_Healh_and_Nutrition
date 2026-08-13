
# Wealth of Health and Nutrition

## 1. Project title and team

**Wealth of Health and Nutrition** — a team course project translating NHANES research into a responsible educational screening prototype. Team contributions and authorship remain as recorded in the project history and Git metadata.

**Final Showcase reviewers:** start with [presentation_package/README_FIRST.md](presentation_package/README_FIRST.md). It summarizes the 10-minute story, selected visuals, demo, and the decisions the team needs to review.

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
python -m pip install -r app/requirements.txt
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

See [RUN_ME.md](RUN_ME.md) and [app/README.md](app/README.md).

## 12. Repository structure

Canonical entry points are documented in [CURRENT_VERSION.md](CURRENT_VERSION.md) and [Repository Map](reports/final_project/REPOSITORY_MAP.md). The lightweight presentation handoff is under `presentation_package/`. Historical work is retained and indexed by [legacy_manifest.csv](archive/legacy_manifest.csv).

## 13. Reproduction

Both final notebooks are structured for fast local artifact-reading mode and include deterministic reconciliation checks. Full development commands are documented; the already-opened external cycle must not become a tuning loop. The public `course_release_v1/` directory contains only the locked artifacts needed for review and the local demo, not local Git dumps or command logs.

## 14. Bias and limitations

Cross-sectional/proxy target, short dietary recall, self-report error, missing clinical data, unequal subgroup performance/abstention, false reassurance/alarm, privacy, no recommendation-effect evidence, and no clinical/prospective validation. See the technical and monitoring reports.

## 15. Next steps

Resolve diet-model convergence with a validated complex-survey method; validate questionnaire mappings and usability; gather prospective outcomes; evaluate recommendation safety/effectiveness; expand subgroup/site validation; establish privacy/governance before any deployment.

## 16. Team contributions

The consolidation does not rewrite authorship. Consult Git history, task board, prior notebooks/reports, and team records for individual contributions.

## 17. Citations

NHANES/CDC data sources and official HHS/CDC/FDA/USDA/NIAAA guidance are documented in the [Technical Report](reports/final_project/TECHNICAL_REPORT.md) and [Guideline Registry](reports/final_project/GUIDELINE_REGISTRY.md).
