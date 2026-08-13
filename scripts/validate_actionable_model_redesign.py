"""Independently reconcile saved actionable-model outputs before reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def close(left: float, right: float, tolerance: float = 1e-10) -> None:
    if not np.isclose(left, right, atol=tolerance, rtol=0):
        raise AssertionError(f"Metric mismatch: recomputed={left}, reported={right}")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    ablation_dir = run_dir / "rf_ablation"
    rf_dir = run_dir / "random_forest"
    lr_dir = run_dir / "logistic_regression"

    ablation_predictions = pd.read_csv(
        ablation_dir / "participant_mean_oof_predictions.csv"
    )
    reported_ablation = pd.read_csv(ablation_dir / "participant_metrics.csv")
    overall_reported = reported_ablation.loc[
        reported_ablation["subgroup"].eq("overall")
    ].set_index("feature_set")

    required_feature_sets = {
        "behavior_core",
        "behavior_actionable",
        "behavior_extended",
    }
    if set(ablation_predictions["feature_set"]) != required_feature_sets:
        raise AssertionError("Unexpected RF ablation feature sets")
    if ablation_predictions.groupby("feature_set")["uid"].nunique().nunique() != 1:
        raise AssertionError("RF feature sets do not contain the same UID count")
    if ablation_predictions.groupby("uid")["y_true"].nunique().max() != 1:
        raise AssertionError("RF feature sets disagree on participant labels")

    recalculated_rows = []
    for feature_set, rows in ablation_predictions.groupby("feature_set"):
        recalculated = {
            "feature_set": feature_set,
            "n": int(len(rows)),
            "roc_auc": float(roc_auc_score(rows["y_true"], rows["y_prob"])),
            "pr_auc": float(average_precision_score(rows["y_true"], rows["y_prob"])),
            "brier": float(brier_score_loss(rows["y_true"], rows["y_prob"])),
        }
        reported = overall_reported.loc[feature_set]
        close(recalculated["roc_auc"], float(reported["roc_auc"]))
        close(recalculated["pr_auc"], float(reported["pr_auc"]))
        close(recalculated["brier"], float(reported["brier"]))
        recalculated_rows.append(recalculated)

    rf_predictions = pd.read_csv(
        rf_dir / "rf_actionable_training_oof_predictions.csv"
    )
    lr_predictions = pd.read_csv(
        lr_dir / "lr_candidate_training_oof_predictions.csv"
    )
    if rf_predictions["uid"].duplicated().any():
        raise AssertionError("Actionable RF OOF predictions contain duplicate UIDs")
    if lr_predictions.duplicated(["model", "uid"]).any():
        raise AssertionError("LR OOF predictions contain duplicate model/UID rows")
    rf_uids = set(rf_predictions["uid"])
    for model, rows in lr_predictions.groupby("model"):
        if set(rows["uid"]) != rf_uids:
            raise AssertionError(f"{model} does not use the same training UIDs as RF")
        if rows["y_true"].to_numpy().sum() != 3250:
            raise AssertionError(f"{model} positive-label count changed")

    rf_summary = json.loads(
        (rf_dir / "rf_actionable_training_summary.json").read_text()
    )
    lr_summary = json.loads(
        (lr_dir / "lr_candidate_summary.json").read_text()
    )
    if rf_summary["test_set_status"] != "not loaded; this is a versioned candidate":
        raise AssertionError("RF summary does not preserve the test boundary")
    if lr_summary["test_set_status"] != "not loaded or evaluated":
        raise AssertionError("LR summary does not preserve the test boundary")
    if len(rf_summary["features"]) != 14:
        raise AssertionError("Actionable RF does not contain 14 fields")
    if "smoked_100_cigs" in rf_summary["features"]:
        raise AssertionError("Lifetime smoking history entered the actionable RF")
    if lr_summary["context_additions"] != ["age", "sex"]:
        raise AssertionError("Context LR additions changed")

    age_gaps = pd.concat(
        [
            pd.read_csv(rf_dir / "rf_actionable_age_gaps.csv"),
            pd.read_csv(lr_dir / "lr_candidate_age_gaps.csv"),
        ],
        ignore_index=True,
    )
    context_gap = float(
        age_gaps.loc[age_gaps["model"].eq("context_lr"), "age_recall_gap"].iloc[0]
    )
    if context_gap < 0.90:
        raise AssertionError("Context LR recall gap no longer matches the reported risk")

    validation = {
        "assessment": "share with caveats",
        "checks": {
            "training_participant_n": int(len(rf_uids)),
            "positive_n_per_model": 3250,
            "same_uid_set_across_rf_and_lr": True,
            "rf_ablation_metrics_recomputed": True,
            "rf_ablation_labels_consistent": True,
            "actionable_rf_feature_n": len(rf_summary["features"]),
            "lifetime_smoking_excluded_from_actionable_rf": True,
            "context_lr_additions": lr_summary["context_additions"],
            "context_lr_age_recall_gap": context_gap,
            "frozen_test_loaded_by_redesign_scripts": False,
        },
        "recalculated_ablation_metrics": recalculated_rows,
        "required_caveats": [
            "Training-only candidate; no new unbiased final-test claim.",
            "Feature importance and LR coefficients are associations, not causation.",
            "Context LR global threshold is unsuitable as a recommendation gate.",
            "Alcohol is missing for 34.4% of training participants.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
