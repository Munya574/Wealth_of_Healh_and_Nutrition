# Final Presentation and GitHub rubric coverage

This map uses the AI4ALL Final Presentation and GitHub rubrics as the minimum standard while keeping the main story appropriate for a 10-minute audience.

| Rubric requirement | Planned evidence | Main deck / GitHub location | Status |
|---|---|---|---|
| Project description | Research question, population, current-status purpose | Slides 1–2; root README | Ready |
| Project evolution | Original RF/LR → expanded behavior → food ablation → tiered engines | Slide 3; project timeline | Ready |
| Challenge and attempted solution | Behavior-only ceiling and separation of risk/recommendation | Slides 3–6 | Ready |
| Research question | Modifiable behavior/diet and current project-defined status | Slide 1 | Ready |
| Data and target | NHANES cycles; five components; three-of-five target | Slide 2 | Ready |
| Algorithm name/type | RF supervised classifier; L2 Logistic Regression; deterministic R5; weighted association GLM | Slides 3–7; Q&A | Ready |
| Inputs and outputs | Behavior/context/body/measurements → qualitative band; observed gaps → actions | Slides 2, 6, 8 | Ready |
| Model-selection rationale | RF for nonlinear screening/feature ranking; LR for stable calibrated tier models | Slides 4, 6; Q&A | Ready |
| Model evaluation | ROC-AUC, external-cycle validation, abstention, appendix metrics | Slides 4 and 7; validation report | Ready |
| Model interaction/demo | Guided synthetic R3 profile | Slide 8; demo runbook | Ready |
| At least three effective visualizations | Timeline, target, model evolution, food result, tier staircase, app result | Slides 2–8 | Ready |
| Positive and negative impact | Transparent support/actions vs false reassurance, access and proxy bias | Slide 9 | Ready |
| Essential AI/bias question | Mitigate with abstention/audits/boundaries; amplify through missingness/proxies | Slide 9 | Ready |
| GitHub repository | Canonical README, run guide, reports, app, presentation package | Draft PR and slide 10 footer | Ready after PR opens |
| Citations and data sources | NHANES/CDC; official HHS/CDC/FDA/USDA/NIAAA sources | Technical report; guideline registry; final slide notes | Ready; final deck notes pending |
| Measurable next steps | Complex-survey refit; prospective usability/outcome evaluation; subgroup/site validation | Slide 10 | Ready |
| Grammar, clarity, structure | Progressive disclosure and concise public navigation | README_FIRST; root README | Ready |
| Technical depth and analysis | Full walkthrough, validation report, model cards, appendix figures | Optional technical references | Ready |

## Rubric-informed design decisions

- Keep the main deck to one message per slide and move calibration/threshold details to the appendix.
- Use at least six evidence-backed visuals, but do not crowd several charts onto one slide.
- Explain one challenge and how it changed the design, rather than presenting only the final model.
- Answer the bias question with both mitigation and amplification pathways.
- Include the data source and at least three official/research citations in the final deck notes or citation slide.
- End with specific next steps, not “do more research.”
