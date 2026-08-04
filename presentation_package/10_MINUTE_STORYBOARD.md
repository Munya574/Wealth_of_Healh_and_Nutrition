# Ten-minute Final Showcase storyboard

The final deck should remain research-first and product-second. The reference presentation is useful for its simple progression, but our deck should preserve the project's negative findings, validation design, and claim boundaries.

| Slide | Approx. time | Purpose and key message | What appears visually | What must be spoken | Rubric coverage | Likely question |
|---:|---:|---|---|---|---|---|
| 1 | 0:35 | **Open with the question.** Can modifiable behavior and diet identify current project-defined metabolic-syndrome status? | Minimal title; one-sentence question | Educational current-status research, not diagnosis or future risk | Project description; research question | What exactly is metabolic syndrome? |
| 2 | 0:55 | **Define the data and target.** Five components; positive when at least three are supported. | `02_target_components.png` | NHANES 2013–2018 development; untouched 2011–2012 cycle; HbA1c is a project proxy | Data; target; input/output | Is this the clinical definition? |
| 3 | 1:10 | **Show how the project changed.** Weak behavior models led to experiments, decomposition, and tiered assessment. | `01_project_evolution_timeline.png` | Name the original RF→five-feature LR design and the central challenge | Project evolution; challenge and attempted solution | Why did you change the original design? |
| 4 | 1:15 | **Behavior alone improved but remained limited.** | `03_model_evolution_slope.png` | Historical RF/LR AUC 0.572/0.538; expanded behavior improved but did not support a strong general assessment | Algorithm; model selection; evaluation | Why use RF and LR? |
| 5 | 0:55 | **A negative result changed the question.** Broad food patterns did not improve AUC. | `04_food_pattern_negative_result.png` | Delta AUC −0.0013 with CI crossing zero; this does not mean food lacks health relationships | Data visualization; negative finding; research reasoning | Does this mean diet does not matter? |
| 6 | 1:10 | **Separate risk assessment from actionable recommendation.** More information supports stronger assessment tiers. | `05_information_tier_staircase.png` | R1/R2 abstain; R3/R4 may produce qualitative bands; R5 is deterministic | Algorithm input/output; design solution | Why can the app say Inconclusive? |
| 7 | 1:10 | **Validate once on an untouched cycle.** R3 AUC 0.850; R4-D3 AUC 0.896. | One headline metric callout; use external ROC only if space allows | Explain external-cycle validation and no post-result tuning; not clinical validation | Model evaluation; validation | Why is 2011–2012 external? |
| 8 | 1:30 | **Translate research into a transparent prototype.** | Live demo, with `06_results_page.png` as fallback | Run R3 guided profile; show qualitative output, data support, recommendation, disclaimer | Model interaction/demo; product translation | How does the Recommendation Engine work? |
| 9 | 1:05 | **Address impact, bias, and the essential question.** | Two-column positive/negative impact; no new chart required | AI can mitigate bias through abstention, subgroup audits, observed-only actions, and clear boundaries; it can amplify bias through missing clinical access, proxy labels, self-report error, and false reassurance | Impact; bias; essential question | Who might the system work less well for? |
| 10 | 0:55 | **Close with what was learned and what must happen next.** | Three findings + three measurable next steps | Refit diet models with validated complex-survey methods; prospective/user validation; broader subgroup/site validation before deployment | Conclusions; measurable next steps; GitHub/citations | What would be needed for real use? |

Total planned time: approximately 10 minutes, including a 60–90 second demo.

## Appendix-only material

- ROC and PR curves;
- calibration/reliability plots;
- R3 and R4-D3 confusion matrices;
- threshold decision curves;
- subgroup heatmap;
- development-cycle comparison;
- feature stability;
- full exploratory diet heatmap/forest plot;
- monitoring and longitudinal-tracking concepts.

## Presenter-only understanding

- Thresholds are product-policy cutoffs selected in development, not clinical standards.
- Calibration describes group-level score behavior and does not improve ranking.
- R3/R4 external AUCs use different eligibility cohorts and should not be presented as a direct randomized comparison.
- The 18 stable-labeled diet rows came from primary fits recorded as nonconverged; do not feature them as confirmed findings.
- Recommendation coverage is not health-outcome effectiveness.

## Suggested handoff between speakers

Assign after team review:

- Speaker A: slides 1–3, problem/data/evolution.
- Speaker B: slides 4–7, models/negative result/validation.
- Speaker C: slide 8, demo and Recommendation Engine.
- Speaker D: slides 9–10, bias/impact/next steps.

If there are fewer presenters, preserve the narrative handoffs rather than redistributing individual metrics slide by slide.
