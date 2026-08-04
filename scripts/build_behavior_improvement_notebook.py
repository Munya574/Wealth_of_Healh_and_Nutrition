#!/usr/bin/env python3
"""Build the lightweight review notebook for behavior-model improvement v2."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


def build(output_path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    }
    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Behavior Model Improvement v2: Review Notebook

This notebook is the short, executable companion to `reports/behavior_model_improvement_report.md`. It reads finalized local outputs; it does not retune a model, rewrite the clean dataset, or push anything to GitHub.

The expensive reproduction steps are listed at the end so reviewers can rerun them deliberately."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import os
import pandas as pd
from IPython.display import Image, Markdown, display

REPO = Path.cwd()
if not (REPO / "src").exists():
    REPO = REPO.parent
WORK = Path(os.environ.get(
    "WEALTH_HEALTH_BEHAVIOR_V2",
    "local_artifacts/behavior_improvement_v2",
))
VALIDATION = WORK / "locked_validation"
print("Repository:", REPO)
print("Local output directory:", WORK)"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 1. Data and target audit"))
    cells.append(
        nbf.v4.new_code_cell(
            """audit = json.loads((WORK / "audit_summary.json").read_text())
pd.Series(audit, name="value").to_frame()"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            "The audit must preserve 9,478 frozen training UIDs, show zero activity rederivation conflicts, and distinguish alcohol skip-pattern recovery from true missingness. Medication sensitivity is reported separately and does not overwrite the frozen target."
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 2. Feature-set ablation"))
    cells.append(
        nbf.v4.new_code_cell(
            """feature_metrics = pd.read_csv(WORK / "rf_feature_set_participant_metrics.csv")
feature_metrics.loc[
    feature_metrics["subgroup"].eq("overall"),
    ["feature_set", "n", "roc_auc", "pr_auc", "brier", "recall", "specificity", "f1"],
].sort_values("roc_auc", ascending=False)"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "display(Image(filename=str(REPO / 'reports/figures/behavior_feature_ablation_auc.png')))"
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 3. Nested algorithm comparison"))
    cells.append(
        nbf.v4.new_code_cell(
            """algorithm = pd.read_csv(WORK / "nested_algorithm_summary.csv")
intervals = pd.read_csv(WORK / "nested_algorithm_metric_intervals.csv")
auc_intervals = intervals.loc[intervals["metric"].eq("roc_auc"), ["model", "lower", "upper"]]
algorithm.merge(auc_intervals, on="model").loc[:, [
    "model", "roc_auc", "lower", "upper", "pr_auc", "brier",
    "selected_threshold", "balanced_accuracy", "recall", "specificity", "f1"
]].sort_values("roc_auc", ascending=False)"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "display(Image(filename=str(REPO / 'reports/figures/behavior_algorithm_auc.png')))"
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 4. Component models and stable importance"))
    cells.append(
        nbf.v4.new_code_cell(
            """components = pd.read_csv(WORK / "component_oof_metrics.csv")
components.loc[:, ["variant", "n", "prevalence", "roc_auc", "pr_auc", "balanced_accuracy"]].sort_values(
    "roc_auc", ascending=False
)"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """importance = pd.read_csv(WORK / "selected_model_permutation_stability.csv")
importance.loc[:, [
    "feature", "importance_mean", "importance_between_fold_std", "top_n_frequency",
    "positive_fold_frequency", "stable_top_feature"
]].head(15)"""
        )
    )
    cells.append(nbf.v4.new_markdown_cell("## 5. Locked test validation"))
    cells.append(
        nbf.v4.new_code_cell(
            """locked = json.loads((VALIDATION / "locked_test_summary.json").read_text())
pd.Series(locked, name="value").to_frame()"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """subgroups = pd.read_csv(VALIDATION / "behavior_model_test_subgroups.csv")
subgroups.loc[subgroups["group"].eq("age_group"), [
    "value", "n", "prevalence", "roc_auc", "balanced_accuracy", "recall", "specificity", "f1"
]]"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(REPO / 'reports/figures/behavior_test_age_performance.png')))
display(Image(filename=str(REPO / 'reports/figures/behavior_test_calibration.png')))"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Interpretation guardrails

- ROC-AUC measures ranking, not calibration or causality.
- Random Forest importance does not reveal whether increasing a feature is helpful or harmful.
- Alcohol variables may improve prediction but must never generate advice to begin drinking.
- Ages 20–39 have near-random locked-test discrimination; suppress model-derived scores for that group.
- The locked score is not a clinical diagnosis or a calibrated individual probability.
- No post-test tuning is allowed. New model work requires a new untouched evaluation source."""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Full reproduction

Run these scripts in order from the repository root:

1. `scripts/run_behavior_data_quality_audit.py`
2. `scripts/run_behavior_extension_rf_ablation.py`
3. `scripts/run_nested_behavior_models.py`
4. `scripts/run_model_interpretation_and_sensitivity.py`
5. `scripts/evaluate_locked_behavior_model.py`
6. `scripts/compare_locked_to_prior_rf.py`
7. `scripts/build_behavior_improvement_figures.py`

Exact command lines, assumptions, results, and the file index are in `reports/behavior_model_improvement_report.md`."""
        )
    )
    notebook["cells"] = cells
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args.output)


if __name__ == "__main__":
    main()
