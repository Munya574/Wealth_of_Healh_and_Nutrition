#!/usr/bin/env python3
"""Build the two final notebooks and the dedicated validation package."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
ART = REPO / "course_release_v1" / "locked_artifacts"
REPORT = REPO / "reports" / "final_project"
NOTEBOOKS = REPO / "notebooks"
TIER = {
    "A_behavior": "R1", "AB_behavior_context": "R2",
    "ABC_behavior_context_body": "R3", "D1_waist": "R4-D1",
    "D2_waist_hba1c": "R4-D2", "D3_waist_hba1c_lipids": "R4-D3",
}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def project_root_code() -> str:
    return '''from pathlib import Path
import os

def find_project_root(start=None):
    candidate = Path(os.environ.get("WOHN_PROJECT_ROOT", start or Path.cwd())).expanduser().resolve()
    for path in (candidate, *candidate.parents):
        if (path / "course_release_v1").exists() and (path / "reports" / "final_project").exists():
            return path
    raise FileNotFoundError(
        "Project root not found. Set WOHN_PROJECT_ROOT to the cloned repo or Google Drive project folder."
    )

PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "course_release_v1" / "locked_artifacts"
FIGURE_ROOT = PROJECT_ROOT / "figures"
FAST_ARTIFACT_MODE = True
FULL_REPRODUCTION = False
ALLOW_REMOTE_WRITES = False
assert not ALLOW_REMOTE_WRITES, "This notebook is intentionally local/read-only."
print("Project root:", PROJECT_ROOT)
print("Mode:", "fast locked-artifact reading" if FAST_ARTIFACT_MODE else "configured reproduction")'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def metadata(title: str) -> dict:
    return {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": title, "provenance": []},
    }


def build_walkthrough_notebook() -> Path:
    nb = nbf.v4.new_notebook(metadata=metadata("Final Project Walkthrough"))
    nb.cells = [
        md("""# Final Project Walkthrough

## tl;dr

- Behavior-only prediction was limited; expanding 11 to 23 behavior features improved but did not solve discrimination.
- Adding broad food-pattern features did not add detectable ROC-AUC in the paired experiment (ΔAUC −0.0013; 95% CI −0.0066 to 0.0038).
- Context, body, and partial measurements supported stronger current-status ranking. The locked R3 external-cycle ROC-AUC was 0.850; R4-D3 was 0.896.
- Risk and Recommendation were therefore separated: risk uses the best available data tier; actions require directly observed gaps, stable project signal, an official guideline, and safety gates.
- This remains an educational, cross-sectional current-status prototype—not diagnosis, future-disease probability, treatment, or clinical validation.
"""),
        md("""## Goal and execution modes

This tutorial is the first-time-reader entry point. It defaults to a fast, read-only mode that reads frozen result artifacts. `FULL_REPRODUCTION` is documented but not run automatically because the scientific scope and untouched external result are frozen.

**Colab-ready by design:** clone/copy the repository, set `WOHN_PROJECT_ROOT`, and run all cells. If dependencies are missing, install the versions in `app/requirements.txt`. Google Drive mounting is optional file access—not a model operation and not a remote write by this notebook.
"""),
        code(project_root_code()),
        code('''import json
import pandas as pd
from IPython.display import Image, display, Markdown

canonical = pd.read_csv(PROJECT_ROOT / "reports" / "final_project" / "CANONICAL_RESULTS_TABLE.csv")
evolution = pd.read_csv(PROJECT_ROOT / "reports" / "final_project" / "PROJECT_EVOLUTION_TABLE.csv")
claims = pd.read_csv(PROJECT_ROOT / "reports" / "final_project" / "CLAIMS_REGISTRY.csv")
print(f"Canonical metrics: {len(canonical):,}; evolution stages: {len(evolution)}; governed claims: {len(claims)}")'''),
        md("""## Glossary

- **Metabolic syndrome:** here, a project-defined current-status label based on five components; it is not a diagnosis.
- **Target component:** waist, blood pressure, HDL, triglycerides, or an HbA1c glycemic proxy.
- **Behavior feature:** a derived diet, activity, sleep, smoking, or alcohol field used as a model input.
- **ROC-AUC:** how often a randomly chosen positive participant receives a higher score than a randomly chosen negative participant.
- **Calibration:** whether score groups align with observed group frequencies.
- **Threshold:** a predeclared product-policy cutoff converting a score into a qualitative band.
- **External validation:** evaluation on a held-back cycle; here this means external-cycle, not clinical validation.
- **Association versus causation:** association is a pattern in observed data; it does not prove changing the exposure causes the outcome to change.
- **Risk tier:** the model/rule chosen from the information actually available.
- **Abstention / Inconclusive:** the system refuses a stronger label when evidence or subgroup support is insufficient.
"""),
    ]

    chapters = [
        (1, "Problem and motivation", "Can modifiable behavior identify current project-defined metabolic status, and what happens when behavior is insufficient?", "Behavior is attractive because it can support action, but self-report and short recall may be too weak for assessment.", "figures/story/project_evolution_timeline.png"),
        (2, "Data and target", "What was measured and who was eligible?", "NHANES 2013–2018 supplied development data; 2011–2012 was frozen for external-cycle evaluation. Eligibility changes with data availability.", "figures/story/cohort_missingness.png"),
        (3, "Original pipeline", "Why begin with Random Forest followed by Logistic Regression?", "The original 11-feature RF selected five stable behavior features for an interpretable LR, a reasonable design that ultimately lost too much information.", "figures/story/original_pipeline.png"),
        (4, "First performance problem", "Did the original models rank current status well?", "No. Historical frozen-test ROC-AUC was 0.572 for RF and 0.538 for LR; interpretability did not repair weak discrimination.", "figures/story/model_evolution_slope.png"),
        (5, "Expanded behavior modeling", "Did richer behavior engineering help?", "The fixed 23-feature RF reached development OOF AUC 0.676 and locked legacy-test AUC 0.654—an improvement, still moderate.", "figures/technical/validation/behavior_rf_feature_stability.png"),
        (6, "Food-pattern experiment", "Did participant-level FPED food patterns add ranking value?", "No detectable incremental gain appeared on identical folds, but the negative predictive result does not erase diet's observational or recommendation relevance.", "figures/story/food_pattern_negative_result.png"),
        (7, "Outcome decomposition", "Was the three-of-five label hiding heterogeneous component combinations?", "The analysis returned to waist, HbA1c proxy, HDL, triglycerides, and blood pressure to avoid treating all positive combinations as biologically identical.", "figures/story/target_components.png"),
        (8, "Diet association methodology", "Which diet–component associations survived the planned filters?", "Weighted binomial GLMs used standardized exposures, outcome-specific complete cases, FDR within outcome, cycle direction, and sensitivity checks. A major convergence issue makes the final stable labels exploratory.", "figures/story/diet_component_heatmap.png"),
        (9, "Risk and recommendation separation", "Should every risk variable become an action?", "No. Context/body/measurement variables may strengthen assessment but cannot be prescribed. Recommendations use observed modifiable gaps only.", "figures/story/research_conclusion.png"),
        (10, "Tiered Risk Engine", "How does output change with available information?", "R1/R2 abstain; R3 uses behavior+age/sex+BMI; R4 uses eligible partial measurements; R5 applies the deterministic complete rule.", "figures/story/information_tier_staircase.png"),
        (11, "Calibration", "Can score groups be made more interpretable?", "Nested calibration selected isotonic for R3/D1/D2 and sigmoid for D3. Calibration changes group-level score alignment, not ranking or clinical validity.", "figures/technical/validation/development_reliability_curves.png"),
        (12, "Thresholds and abstention", "Why not use 0.50?", "Low and High serve different operating goals. Global development gates select bands; stricter subgroup floors can force Inconclusive.", "figures/technical/validation/r3_threshold_decision_plots.png"),
        (13, "External validation", "Did the locked design transport to an untouched earlier cycle?", "R3 external AUC was 0.850 and R4-D3 0.896. No post-result tuning occurred; this is temporal/cycle evidence only.", "figures/technical/validation/development_vs_external_auc.png"),
        (14, "Recommendation Engine", "How is a safe action selected?", "Observed gap + stable RF support + official guideline + constraint/safety gate yields one primary and at most one secondary action.", "figures/story/recommendation_logic.png"),
        (15, "User journey", "How does a user move from inputs to a result?", "The app checks data support first, then returns a qualitative band or Inconclusive and separately generates eligible actions.", "figures/story/user_journey.png"),
        (16, "Product translation", "How can the research be demonstrated without overstating it?", "A local Streamlit MVP offers guided, simple, and advanced modes; exact personal percentages are hidden and inputs are session-only.", "figures/product/results_page.png"),
        (17, "Bias, ethics, limitations, and next steps", "What prevents deployment or clinical use?", "Cross-sectional design, short recall, missingness, target proxy, subgroup restrictions, convergence concerns, and absent prospective outcomes remain material.", "figures/technical/validation/external_subgroup_auc_heatmap.png"),
    ]
    for number, heading, question, summary, figure in chapters:
        nb.cells.append(md(f"""## Chapter {number} — {heading}

### Question
{question}

### Why this mattered
The project decision at this stage depended on whether the available evidence could support the next claim or product behavior.

### Method
The frozen stage-specific method and cohort are documented in `PROJECT_EVOLUTION_TABLE.csv` and `TECHNICAL_REPORT.md`.

### Model / input / output
Inputs, outputs, preprocessing, and model/rule status are recorded in the canonical tables; no model is retrained by this notebook.

### Validation
Validation type is explicit in the source registry: legacy frozen test, development cross-fitting, or untouched external-cycle evaluation.

### Result
{summary}

### Interpretation
Read the result only within its stated cohort and validation level.

### Limitation
This stage does not establish diagnosis, future risk, clinical validity, or causality.

### Decision
The saved decision is preserved rather than rewritten after seeing later results.

### Next step
The following chapter shows how that decision changed the research design.
"""))
        nb.cells.append(code(f'''figure_path = PROJECT_ROOT / "{figure}"
assert figure_path.exists(), figure_path
display(Image(filename=str(figure_path), width=900))'''))

    nb.cells.extend([
        md("""## Checks

The cells below verify that every public claim has evidence and a limitation, all expected figures exist, and the diet convergence caveat is visible. These checks are intentionally cheap and deterministic.
"""),
        code('''assert claims["evidence_artifact"].fillna("").str.len().gt(0).all()
assert claims["limitation"].fillna("").str.len().gt(0).all()
manifest = pd.read_csv(PROJECT_ROOT / "reports" / "final_project" / "visualization_manifest.csv")
missing_figures = [p for p in manifest.output_path if not (PROJECT_ROOT / p).exists()]
assert not missing_figures, missing_figures
discrepancies = pd.read_csv(PROJECT_ROOT / "reports" / "final_project" / "METRIC_DISCREPANCIES.csv")
assert discrepancies.topic.str.contains("convergence", case=False).any()
print("Walkthrough integrity checks passed.")'''),
        md("""## Optional full-reproduction mode

The course release freezes model selection and external results. A full scientific rerun must use a **new output directory** and the exact versions in the v3 manifests. It must not overwrite `risk_product_v1`, `v2`, or `v3`, and it must never tune after viewing the 2011–2012 results. The notebook prints the canonical commands but does not launch heavy fitting automatically.
"""),
        code('''REPRODUCTION_COMMANDS = [
    "python scripts/run_nested_behavior_models.py --help",
    "python scripts/run_calibration_threshold_v3.py --help",
    "python scripts/evaluate_external_cycle_v3.py --help",
    "python scripts/run_recommendation_engine_v3.py --help",
]
if FULL_REPRODUCTION:
    print("Create a new versioned output root, confirm frozen specs, then run explicitly:")
    print("\\n".join(REPRODUCTION_COMMANDS))
else:
    print("Full reproduction disabled; fast locked-artifact mode completed.")'''),
        md("""## Takeaways

The strongest supported story is not “the app predicts disease.” It is that behavior-only information was limited, richer information supported stronger current-status ranking, and a responsible product should separate assessment from guideline-controlled actions while making uncertainty visible.

See `PROJECT_WALKTHROUGH.md`, `TECHNICAL_REPORT.md`, and `VALIDATION_REPORT.md` for the full evidence trail.
"""),
    ])
    path = NOTEBOOKS / "Final_Project_Walkthrough.ipynb"
    nbf.write(nb, path)
    return path


def build_validation_notebook() -> Path:
    nb = nbf.v4.new_notebook(metadata=metadata("Model Validation Walkthrough"))
    nb.cells = [
        md("""# Model Validation Walkthrough

## tl;dr

The final eligible tiers satisfy course validation requirements through nested cycle-based development evaluation, calibration, predeclared threshold policy, subgroup auditing, and a one-shot untouched 2011–2012 evaluation. This exceeds an ordinary random train/test check but remains external-cycle—not clinical—validation.
"""),
        md("""## Context & Methods

Historical models used a frozen 80/20-style participant split. Final R1–R4 development instead held out whole NHANES cycles in an outer loop, fitted preprocessing/calibration only inside training data, chose policy thresholds on development predictions, then opened the frozen 2011–2012 cycle once. R5 is the deterministic 3-of-5 status rule and is not evaluated against itself as a predictive model.

### Key assumptions

- Each participant belongs to only one cycle and one validation row per tier.
- External predictions are locked; this notebook does not tune or refit.
- “High vs not High” and “Low-band reassurance” are separate operating questions.
"""),
        code(project_root_code()),
        code('''import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from IPython.display import Image, display

pred = pd.read_csv(ARTIFACT_ROOT / "external_predictions.csv")
metrics = pd.read_csv(ARTIFACT_ROOT / "external_calibration_metrics.csv")
bands = pd.read_csv(ARTIFACT_ROOT / "external_band_summary.csv")
policy = pd.read_csv(ARTIFACT_ROOT / "external_policy_confusion.csv")
subgroups = pd.read_csv(ARTIFACT_ROOT / "external_subgroup_metrics.csv")
print(pred.shape, metrics.shape, bands.shape, policy.shape, subgroups.shape)'''),
        md("""## Data

The external prediction file contains tier, observed project label, locked raw/calibrated scores, qualitative risk band, and abstention reason. The same 2011–2012 cycle was never used for model selection or threshold tuning.
"""),
        code('''tier_counts = pred.groupby("tier").agg(n=("uid","size"), positives=("y_true","sum"), abstained=("risk_band",lambda s:(s=="INCONCLUSIVE").sum()))
tier_counts["prevalence"] = tier_counts.positives / tier_counts.n
display(tier_counts)'''),
        md("""## Results — independently recompute score metrics

This cell recalculates ROC-AUC, PR-AUC, Brier, and log loss from the locked row-level external predictions and reconciles them with the saved metric table.
"""),
        code('''rows=[]
for tier, d in pred.groupby("tier"):
    y=d.y_true.to_numpy(); p=d.calibrated_score.to_numpy()
    rows.append({"tier":tier,"roc_auc_recomputed":roc_auc_score(y,p),"pr_auc_recomputed":average_precision_score(y,p),"brier_recomputed":brier_score_loss(y,p),"log_loss_recomputed":log_loss(y,p)})
recomputed=pd.DataFrame(rows).merge(metrics[["tier","roc_auc","pr_auc","brier","log_loss"]],on="tier")
for name in ("roc_auc","pr_auc","brier","log_loss"):
    assert np.allclose(recomputed[name+"_recomputed"],recomputed[name],atol=1e-12)
display(recomputed.round(6))'''),
        md("""## Results — High versus not High confusion matrices

The source policy table's `false_negatives` field counts **positives placed in Low** for the reassurance analysis. A conventional High-vs-not-High FN includes positives in both Low and Elevated. We therefore reconstruct TP/FP/FN/TN from the band summary and disclose Inconclusive separately.
"""),
        code('''def high_confusion(tier):
    d=bands[bands.tier.eq(tier)].set_index("risk_band")
    high=d.loc["HIGH"]; non=d.loc[["LOW","ELEVATED"]].sum(numeric_only=True); abst=d.loc["INCONCLUSIVE"]
    return pd.Series({"tn":int(non.negatives),"fp":int(high.negatives),"fn":int(non.positives),"tp":int(high.positives),"inconclusive":int(abst.n)})

confusions=pd.DataFrame({t:high_confusion(t) for t in ["ABC_behavior_context_body","D3_waist_hba1c_lipids"]}).T
assert (confusions.loc["ABC_behavior_context_body"] == [2093,107,428,252,1209]).all()
assert (confusions.loc["D3_waist_hba1c_lipids"] == [557,39,56,122,1479]).all()
display(confusions)
for image in ["r3_high_confusion_matrix.png","r4_d3_high_confusion_matrix.png"]:
    display(Image(filename=str(FIGURE_ROOT / "technical" / "validation" / image), width=580))'''),
        md("""## Results — discrimination, calibration, thresholds, and abstention

ROC and PR curves measure ranking. Reliability/Brier/ECE measure group-level probability error. Threshold figures show how development-only product criteria produced Low/High cutoffs, while subgroup failures create Inconclusive rather than a forced class.
"""),
        code('''for image in ["external_roc_curves.png","external_pr_curves.png","development_reliability_curves.png","external_risk_band_distribution.png","r3_threshold_decision_plots.png"]:
    display(Image(filename=str(FIGURE_ROOT / "technical" / "validation" / image), width=850))'''),
        md("""## Results — subgroup and cycle auditing

Subgroup differences are treated as restrictions and monitoring signals, not as proof of biological difference. Cycle variation tests temporal stability more realistically than mixing all cycles in ordinary random k-fold CV.
"""),
        code('''display(subgroups.sort_values(["tier","dimension","value"]).round(4).head(20))
for image in ["external_subgroup_auc_heatmap.png","development_cycle_auc.png","development_vs_external_auc.png"]:
    display(Image(filename=str(FIGURE_ROOT / "technical" / "validation" / image), width=850))'''),
        md("""## Checks

- External metrics exactly reconcile from saved row-level predictions.
- Thresholds and subgroup restrictions are read from locked artifacts; no 0.50 fallback exists.
- R3 and R4-D3 confusion counts reconcile from band-level positives/negatives.
- All abstained participants remain visible.
- No cell fits, tunes, calibrates, or changes a model.
"""),
        code('''thresholds=json.loads((ARTIFACT_ROOT/"threshold_policies.json").read_text())
for tier in ["ABC_behavior_context_body","D1_waist","D2_waist_hba1c","D3_waist_hba1c_lipids"]:
    assert thresholds[tier]["global_policy_supported"] is True
    assert thresholds[tier]["low_threshold"] != .5 and thresholds[tier]["high_threshold"] != .5
assert thresholds["A_behavior"]["global_policy_supported"] is False
assert thresholds["AB_behavior_context"]["global_policy_supported"] is False
print("Locked threshold and abstention checks passed.")'''),
        md("""## Takeaways

The supported validation level is **locked external-cycle evaluation with nested, cycle-aware development cross-fitting, calibration, threshold policy, and subgroup audit**. It is stronger than a single random split for temporal transport, but it is not prospective, geographic, site-based, clinical, or outcome-impact validation.
"""),
    ]
    path = NOTEBOOKS / "Model_Validation_Walkthrough.ipynb"
    nbf.write(nb, path)
    return path


def fmt(x) -> str:
    return "—" if pd.isna(x) else f"{float(x):.3f}"


def build_validation_report() -> None:
    metrics = pd.read_csv(ART / "external_calibration_metrics.csv")
    intervals = pd.read_csv(ART / "external_metric_intervals.csv")
    policy = pd.read_csv(ART / "external_policy_confusion.csv")
    bands = pd.read_csv(ART / "external_band_summary.csv")
    subgroup = pd.read_csv(ART / "external_subgroup_metrics.csv")
    dev = pd.read_csv(ART / "development_calibrator_metric_summary.csv")
    lines = [
        "# Validation Report",
        "",
        "## Technical summary",
        "",
        "The final eligible tiers use nested whole-cycle development cross-fitting, fold-safe preprocessing and calibration, development-only threshold selection, explicit subgroup abstention, and a one-shot untouched 2011–2012 evaluation. R3 external ROC-AUC was 0.850; R4-D3 was 0.896. These results support temporal external-cycle transport of an educational current-status screen. They do **not** establish diagnosis, future disease risk, clinical validity, prospective utility, or health benefit.",
        "",
        "## Split and validation structure",
        "",
        "1. **Historical frozen legacy test:** an earlier participant split used for RF/LR course comparison; because the organization had examined it before the v2 redesign, it is not presented as pristine external evidence.",
        "2. **Development cycles (2013–2018):** outer leave-one-cycle-out folds estimate transport across cycles. Preprocessing is learned on each training fold only.",
        "3. **Inner OOF calibration:** calibration is learned without using the outer held-out cycle's outcomes for fitting that fold's map.",
        "4. **Threshold development:** Low/High cutoffs and subgroup restriction checks use cross-fitted development predictions only.",
        "5. **Untouched external cycle (2011–2012):** frozen eligibility, locked models/calibrators/thresholds, one-shot evaluation, and no post-result tuning.",
        "",
        "Cycle-based validation is preferable here because NHANES cycles can differ in sampling, measurement, and population mix. Ordinary random k-fold would mix each cycle into every fold and can overstate temporal transport.",
        "",
        "## Final external score metrics",
        "",
        "| Tier | n | ROC-AUC | PR-AUC | Brier | Log loss | ECE | Calibration slope/intercept | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    supported = {"ABC_behavior_context_body", "D1_waist", "D2_waist_hba1c", "D3_waist_hba1c_lipids"}
    for row in metrics.itertuples(index=False):
        status = "product bands supported" if row.tier in supported else "research result; all outputs Inconclusive"
        lines.append(f"| {TIER[row.tier]} | {int(row.n):,} | {row.roc_auc:.3f} | {row.pr_auc:.3f} | {row.brier:.3f} | {row.log_loss:.3f} | {row.ece_10bin:.3f} | {row.calibration_slope:.3f} / {row.calibration_intercept:.3f} | {status} |")
    lines.extend(["", "Bootstrap 95% intervals for every external score/policy metric are preserved in `course_release_v1/locked_artifacts/external_metric_intervals.csv` (500 replicates).", "", "![External ROC curves](../../figures/technical/validation/external_roc_curves.png)", "", "**Interpretation.** R3 and R4 tiers rank positive above negative participants materially better than behavior-only R1/R2. AUC does not determine whether a policy is safe or calibrated.", "", "![External PR curves](../../figures/technical/validation/external_pr_curves.png)", "", "**Interpretation.** PR-AUC is prevalence-sensitive and makes positive-case precision visible; it should be read with each tier's eligibility cohort."])
    lines.extend(["", "## Locked product-policy metrics", "", "| Tier | Sensitivity | Specificity | PPV | Low-band NPV | Conclusive n | Inconclusive n | Low-band positive harms | High-band negative harms |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in policy.itertuples(index=False):
        if row.tier not in supported:
            lines.append(f"| {TIER[row.tier]} | — | — | — | — | 0 | {int(metrics.loc[metrics.tier.eq(row.tier),'n'].iloc[0]):,} | 0 | 0 |")
        else:
            lines.append(f"| {TIER[row.tier]} | {fmt(row.sensitivity)} | {fmt(row.specificity)} | {fmt(row.ppv)} | {fmt(row.npv_low_band)} | {int(row.conclusive_n):,} | {int(row.inconclusive_n):,} | {int(row.false_negatives):,} | {int(row.false_positives):,} |")
    lines.extend(["", "The last two columns are policy-specific harm counts: the source `false_negatives` field means positives assigned **Low**, while `false_positives` means negatives assigned **High**. They are not a single conventional 2×2 matrix.", "", "## Reconciled High-versus-not-High confusion matrices", ""])
    for tier in ["ABC_behavior_context_body", "D3_waist_hba1c_lipids"]:
        d=bands[bands.tier.eq(tier)].set_index("risk_band"); high=d.loc["HIGH"]; non=d.loc[["LOW","ELEVATED"]].sum(numeric_only=True); abst=int(d.loc["INCONCLUSIVE","n"])
        lines.extend([f"### {TIER[tier]}", "", "| | Predicted not High | Predicted High |", "|---|---:|---:|", f"| Observed negative | {int(non.negatives):,} | {int(high.negatives):,} |", f"| Observed positive | {int(non.positives):,} | {int(high.positives):,} |", "", f"Inconclusive participants: **{abst:,}** (not hidden in the matrix).", ""])
    lines.extend(["![R3 confusion matrix](../../figures/technical/validation/r3_high_confusion_matrix.png)", "", "![R4-D3 confusion matrix](../../figures/technical/validation/r4_d3_high_confusion_matrix.png)", "", "## Calibration and reliability", "", "![Reliability curves](../../figures/technical/validation/development_reliability_curves.png)", "", "Calibration maps score groups to observed group frequencies. It does not improve rank ordering and does not convert an educational score into a verified individual probability. Brier, log loss, ECE, slope, and intercept are all reported because no one summary captures every failure mode.", "", "## Thresholds and abstention", "", "![Threshold audit](../../figures/technical/validation/r3_threshold_decision_plots.png)", "", "Low cutoffs emphasize NPV and minimum band size; High cutoffs emphasize specificity, PPV, and minimum size. Overall selection gates choose the global policy. Subgroup floors are a later safety layer: a globally supported model can still return Inconclusive for an age/recorded-sex group. These are product-policy thresholds, not clinical standards.", "", "![External bands](../../figures/technical/validation/external_risk_band_distribution.png)", "", "R1/R2 preserve their scientific score metrics but force every product output to Inconclusive. R3 and all R4 policies visibly include abstention; no automatic 0.50 fallback exists.", "", "## Cycle stability and external comparison", "", "![Cycle stability](../../figures/technical/validation/development_cycle_auc.png)", "", "![Development versus external](../../figures/technical/validation/development_vs_external_auc.png)", "", "Three development cycles provide limited but meaningful temporal heterogeneity. The external cycle was not used to revise the model, calibrator, cutoff, or restriction.", "", "## Subgroup/fairness audit", "", "![External subgroup audit](../../figures/technical/validation/external_subgroup_auc_heatmap.png)", "", "Age and recorded-sex performance is heterogeneous. The response is visible restriction and monitoring—not a separate causal or biological claim. Subgroup estimates can be noisy and should be interpreted with their n and prevalence.", "", "## Explainability and leakage audit", "", "- Expanded behavior RF uses held-out-fold permutation importance; correlated predictors can split importance and importance does not imply causation.", "- Tiered LR coefficients are model associations after preprocessing; they are not treatment effects.", "- User-facing reasons describe observed data or tier support and are capped at two.", "- Recommendation rationale separates model ranking from guideline direction and safety.", "- Target components and derivatives are excluded from R1–R3; R4 is explicitly outcome-adjacent partial-information estimation.", "- Preprocessing and calibration are fold-safe according to the locked pipelines and tests; external outcomes were opened only for final evaluation.", "- Diet-association outputs are exploratory: all 18 stable-labeled primary fits have `converged=False`, so they are not publication-ready evidence.", "", "## Course-validation coverage", "", "The package includes train/test evaluation, confusion matrices, nested whole-cycle validation, multiple discrimination/calibration/operating metrics, global feature stability, subgroup/fairness auditing, missingness/abstention auditing, and untouched external-cycle evaluation. It therefore exceeds the minimum course rubric while retaining honest limitations.", "", "## Confidence assessment", "", "**Share with caveats.** Predictive and policy results are traceable and reproducible from locked artifacts. The main blockers to stronger claims are the cross-sectional/proxy target, one external cycle, lack of prospective/site validation, no observed intervention outcomes, and exploratory diet-association convergence failures.", "", "## Model-improvement plan without reopening selection", "", "Future research should add prospective follow-up, additional temporal/geographic cohorts, repeated behavior measurements, pre-specified subgroup utility targets, and outcome-impact testing. Any retraining must create a new version and keep the 2011–2012 result locked; it must not tune v3 after the fact."])
    write_text(REPORT / "VALIDATION_REPORT.md", "\n".join(lines))

    rows = [
        ["VA01", "External row-level predictions", "course_release_v1/locked_artifacts/external_predictions.csv", "R1–R4", "2011–2012", "one-shot external-cycle", "recompute ROC/PR/Brier/log loss", "locked"],
        ["VA02", "External score metrics", "course_release_v1/locked_artifacts/external_calibration_metrics.csv", "R1–R4", "2011–2012", "external-cycle", "headline metrics", "locked"],
        ["VA03", "External metric intervals", "course_release_v1/locked_artifacts/external_metric_intervals.csv", "R1–R4", "2011–2012", "bootstrap", "95% intervals", "locked"],
        ["VA04", "Band counts", "course_release_v1/locked_artifacts/external_band_summary.csv", "R1–R4", "2011–2012", "locked policy", "bands and confusion reconstruction", "locked"],
        ["VA05", "Policy summary", "course_release_v1/locked_artifacts/external_policy_confusion.csv", "R1–R4", "2011–2012", "locked policy", "operating metrics and harm counts", "locked; semantic caveat"],
        ["VA06", "Subgroup metrics", "course_release_v1/locked_artifacts/external_subgroup_metrics.csv", "R1–R4", "2011–2012", "external subgroup audit", "age/sex metrics", "locked"],
        ["VA07", "Development calibration", "course_release_v1/locked_artifacts/development_calibrator_metric_summary.csv", "R1–R4", "2013–2018", "nested cycle OOF", "calibrator selection evidence", "locked"],
        ["VA08", "Threshold policy", "course_release_v1/locked_artifacts/threshold_policies.json", "R1–R4", "2013–2018", "development-only selection", "cutoffs and subgroup restrictions", "locked"],
        ["VA09", "Feature stability", "course_release_v1/locked_artifacts/selected_model_permutation_stability.csv", "expanded RF", "2013–2018", "held-out-fold permutation", "global importance stability", "historical supporting"],
        ["VA10", "Validation notebook", "notebooks/Model_Validation_Walkthrough.ipynb", "all", "all", "executed fast mode", "reader-facing reproduction", "current"],
    ]
    pd.DataFrame(rows, columns=["artifact_id","artifact","path","model_tier","cohort","validation_type","purpose","status"]).to_csv(REPORT / "validation_artifact_map.csv", index=False)


def main() -> None:
    build_walkthrough_notebook()
    build_validation_notebook()
    build_validation_report()
    print("built=2 notebooks + validation report + artifact map")


if __name__ == "__main__":
    main()
