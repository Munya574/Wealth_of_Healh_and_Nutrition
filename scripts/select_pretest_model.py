"""Freeze the primary supervised model choice before final-test inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rf-summary", required=True)
    parser.add_argument("--lr-summary", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rf = json.loads(Path(args.rf_summary).read_text(encoding="utf-8"))
    lr = json.loads(Path(args.lr_summary).read_text(encoding="utf-8"))

    rf_auc = float(rf["best_cv_roc_auc"])
    lr_auc = float(lr["best_cv_roc_auc"])
    difference = abs(rf_auc - lr_auc)
    material_auc_difference = 0.01

    if difference > material_auc_difference:
        primary = "random_forest" if rf_auc > lr_auc else "logistic_regression"
        rationale = (
            f"{primary} had the higher training-only five-fold CV ROC-AUC, and "
            f"the absolute difference ({difference:.4f}) exceeded the predeclared "
            f"{material_auc_difference:.2f} materiality line."
        )
    else:
        primary = "logistic_regression"
        rationale = (
            "Training-only CV ROC-AUC differed by no more than 0.01, so the "
            "simpler Logistic Regression was preferred for interpretability. "
            "Final test evaluation may describe both models but must not change "
            "this pretest primary designation."
        )

    selection = {
        "decision_stage": "before loading final test labels or predictions",
        "primary_model": primary,
        "secondary_model": (
            "logistic_regression" if primary == "random_forest" else "random_forest"
        ),
        "selection_metric": "training-only five-fold CV ROC-AUC",
        "rf_cv_roc_auc": rf_auc,
        "lr_cv_roc_auc": lr_auc,
        "absolute_auc_difference": difference,
        "material_auc_difference": material_auc_difference,
        "rationale": rationale,
        "post_test_rule": (
            "Report both models and evaluate whether the primary generalizes. "
            "Do not tune, switch, or reselect based on final-test results."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
