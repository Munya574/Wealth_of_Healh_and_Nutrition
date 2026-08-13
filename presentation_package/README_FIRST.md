# Final Showcase: read this first

This is the short handoff for tomorrow's 10-minute presentation. You do **not** need to read the full technical report before giving useful feedback.

## The story in one paragraph

We asked whether modifiable behavior and diet data could identify current project-defined metabolic-syndrome status. Our original behavior-only Random Forest and five-feature Logistic Regression were interpretable but weak. Expanding behavior features helped, while adding broad food-pattern variables produced no detectable AUC gain. That negative result helped us separate two jobs: richer context/body/measurement data support risk assessment, while observed behavior gaps support recommendations. The locked tiered Risk Engine was evaluated once on an untouched 2011–2012 NHANES cycle, and the separate Recommendation Engine combines observed gaps, model-based prioritization, official guidance, and safety rules. The result is a local educational screening and action-support prototype, not a diagnostic or clinical tool.

## Three findings to present

1. **Behavior-only prediction had a ceiling.** Historical RF/LR test AUCs were 0.572/0.538; the expanded behavior RF improved but remained moderate.
2. **More food variables did not automatically improve prediction.** Food-pattern ablation changed AUC by -0.0013 and its confidence interval included zero. This is a negative prediction result, not a claim that food is unrelated to health.
3. **Information support matters.** The locked external-cycle ROC-AUC was 0.850 for R3 body-supported and 0.896 for R4-D3 measurement-supported assessment. These are temporal external-cycle results, not clinical validation or individual probabilities.

## Main-deck visual candidates

Use the six files in `main_deck_figures/`:

1. project evolution timeline;
2. target-component diagram;
3. model-evolution slope;
4. food-pattern negative result;
5. information-tier staircase;
6. local MVP results page.

Detailed ROC, calibration, threshold, confusion-matrix, subgroup, and exploratory association figures belong in `appendix_figures/` or the technical report.

## Demo

```bash
python -m pip install -r app/requirements.txt
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Recommended route: **Guided demo → R3 body-supported example → Run guided profile**. Expected output: a qualitative band, `Body-supported` data support, no exact personal percentage, and a guideline-linked action. Full instructions and fallback steps are in [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md).

## What the team must review today

- Is the research evolution accurate and easy to say aloud?
- Are the three headline findings the right ones?
- Are the six selected visuals understandable?
- Does the guided R3 demo work on the presentation laptop?
- Are the limitations strong enough without overwhelming the story?
- Who speaks for each storyboard section?

Use [TEAM_REVIEW_CHECKLIST.md](TEAM_REVIEW_CHECKLIST.md) to record decisions.

## What the team does not need to review today

- every calibration or threshold candidate;
- all subgroup tables;
- every historical notebook or experiment;
- local audit manifests and command logs;
- the full diet-association table;
- implementation details that are already covered by tests.

## Intentionally unresolved

- The exploratory diet-component fits need a validated complex-survey refit because the saved primary fits recorded nonconvergence.
- No recommendation-effect, prospective, clinical, or live deployment validation has been completed.
- Presenter assignments and the final wording/order of slides remain team decisions.
- This package is a storyboard and asset set. No final slide deck has been created.

## Progressive disclosure

1. **Five-minute review:** this file, storyboard, checklist, and demo runbook.
2. **Method review:** `reports/final_project/PROJECT_WALKTHROUGH.md` and `VALIDATION_REPORT.md`.
3. **Deep technical review:** `TECHNICAL_REPORT.md`, v3 model cards, and technical figures.
