# Course Requirements Coverage

| Course area | Requirement | Status | Evidence | Remaining limitation | Presentation-ready |
|---|---|---|---|---|---|
| Week 8 | Performance metrics | complete | VALIDATION_REPORT.md; CANONICAL_RESULTS_TABLE.csv | Current-status/external-cycle, not clinical | yes |
| Week 8 | Confusion matrices | complete | figures/technical/validation/r3_high_confusion_matrix.png; r4_d3_high_confusion_matrix.png | High-vs-not-High on conclusive rows; abstention displayed | yes |
| Week 8 | k-fold/cycle validation | complete | notebooks/Model_Validation_Walkthrough.ipynb | Cycle-based rather than ordinary random k-fold for final tiers | yes |
| Week 8 | Model interpretation | complete | TECHNICAL_REPORT.md; feature_stability.png | Importance/coefficients are associations, not causes | yes |
| Week 8 | Auditing and fairness | complete | VALIDATION_REPORT.md; subgroup_metric_heatmap.png | Limited categories/sample sizes | yes |
| Week 8 | Model-improvement plan | complete | PROJECT_EVOLUTION_TABLE.csv | No new tuning after external validation | yes |
| Week 9 | Selected model | complete | reports/risk_product/model_cards_v3.md | Tier-specific LR plus deterministic R5 | yes |
| Week 9 | Local Streamlit app and interactive UI | complete | app/streamlit_app.py | Not deployed | yes |
| Week 9 | Application testing | complete | tests/test_course_release_v1.py; tests/test_presentation_release.py | Local/browser QA only | yes |
| Week 9 | Reproducible environment | complete | RUN_ME.md; app/requirements.txt | Live Colab not directly tested | yes |
| Week 9 | Deployment readiness | partial | app/README.md | No deployment, auth, database, PHI storage, or operational SLA | no |
| Week 9 | Monitoring and governance | plan complete | MONITORING_AND_GOVERNANCE_PLAN.md | Concept only; no ground-truth stream | yes |
| Week 10 | Technical result synthesis | complete | TECHNICAL_REPORT.md | Diet inference requires major caveat | yes |
| Week 10 | Professional documentation and findings | complete | PROJECT_WALKTHROUGH.md; README.md | Research-first course scope | yes |
| Week 10 | Lessons, limitations, stakeholder communication | complete | TECHNICAL_REPORT.md; CLAIMS_REGISTRY.csv | No clinical claims | yes |
| Week 10 | Reproducibility | complete | notebooks; RUN_ME.md; course_release_v1 | Full retraining intentionally optional and external one-shot not rerun | yes |
| Week 11 | Project story and beginner explanation | complete | Final_Project_Walkthrough.ipynb | Long-form; slides deferred | yes |
| Week 11 | Technical explanation and visualizations | complete | VISUALIZATION_GALLERY.md; figures | Static figures plus app screenshots | yes |
| Week 11 | Product translation | complete | app/; figures/product | Educational prototype only | yes |
| Final | Project description and evolution | complete | PROJECT_EVOLUTION_TABLE.csv | — | yes |
| Final | Challenge and solution | complete | PROJECT_WALKTHROUGH.md | — | yes |
| Final | Model demo | complete | app/streamlit_app.py | Local-only | yes |
| Final | Model evaluation | complete | VALIDATION_REPORT.md | No clinical validation | yes |
| Final | At least three effective visuals | complete | figures/story; figures/technical | Slides not yet assembled | yes |
| Final | Algorithm name/type/input/output | complete | TECHNICAL_REPORT.md | — | yes |
| Final | Positive/negative impact and bias essential question | complete | PROJECT_WALKTHROUGH.md Chapter 17 | Prospective impact not measured | yes |
| Final | GitHub-ready documentation | complete locally | README.md; REPOSITORY_MAP.md | Not committed/pushed | yes |
| Final | Citations | complete | GUIDELINE_REGISTRY.md; TECHNICAL_REPORT.md | Official registry frozen at 2026-08-03 access | yes |
| Final | Measurable next steps | complete | MONITORING_AND_GOVERNANCE_PLAN.md | Future work only | yes |


## Execution qualification

The notebook content, code-cell syntax, paths, sources, and equivalent metric checks were verified locally. Live Jupyter kernel execution remains pending because this environment could not allocate/approve temporary kernel ports. The Streamlit app itself passed logic and AppTest routing checks and was opened on localhost for two verified screenshots. Progress/monitoring screenshots remain concept renders, not live monitoring evidence.
