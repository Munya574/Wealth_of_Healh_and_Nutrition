"""Run a separate training-only Random Forest feature-ablation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_ablation import (
    ABLATION_RANDOM_STATE,
    CURRENT_RF_PARAMS,
    FEATURE_SETS,
    paired_bootstrap_deltas,
    paired_fold_deltas,
    participant_level_metrics,
    participant_mean_predictions,
    run_repeated_rf_ablation,
)
from src.modeling import (
    TARGET_COLUMN,
    read_uid_file,
    select_rows_by_uid,
    validate_frozen_splits,
)


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to nhanes_clean.csv")
    parser.add_argument("--train-uids", required=True, help="Frozen train_uids.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=3)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(args.data)
    train_uids = read_uid_file(args.train_uids)
    split_counts = validate_frozen_splits(dataset, train_uids)
    train_rows = select_rows_by_uid(dataset, train_uids)
    if train_rows[TARGET_COLUMN].isna().any():
        raise ValueError("Frozen training cohort contains missing labels")

    predictions, fold_metrics, missingness = run_repeated_rf_ablation(
        train_rows,
        n_splits=args.cv_folds,
        n_repeats=args.cv_repeats,
        threshold=args.threshold,
    )
    participant_predictions = participant_mean_predictions(predictions)
    participant_metrics = participant_level_metrics(
        participant_predictions,
        threshold=args.threshold,
    )
    bootstrap_deltas = paired_bootstrap_deltas(
        participant_predictions,
        n_bootstrap=args.bootstrap_repeats,
    )
    fold_deltas = paired_fold_deltas(fold_metrics)

    predictions.to_csv(output_dir / "repeated_oof_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    missingness.to_csv(output_dir / "feature_missingness.csv", index=False)
    participant_predictions.to_csv(
        output_dir / "participant_mean_oof_predictions.csv",
        index=False,
    )
    participant_metrics.to_csv(
        output_dir / "participant_metrics.csv",
        index=False,
    )
    bootstrap_deltas.to_csv(
        output_dir / "paired_bootstrap_deltas.csv",
        index=False,
    )
    fold_deltas.to_csv(output_dir / "paired_fold_deltas.csv", index=False)

    overall_fold_summary = (
        fold_metrics.loc[fold_metrics["subgroup"].eq("overall")]
        .groupby("feature_set", as_index=False)
        .agg(
            fold_n=("roc_auc", "size"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            recall_mean=("recall", "mean"),
            specificity_mean=("specificity", "mean"),
            f1_mean=("f1", "mean"),
        )
        .sort_values("roc_auc_mean", ascending=False)
    )
    overall_fold_summary.to_csv(
        output_dir / "feature_ablation_summary.csv",
        index=False,
    )

    summary = {
        **split_counts,
        "positive_n": int(train_rows[TARGET_COLUMN].sum()),
        "positive_rate": float(train_rows[TARGET_COLUMN].mean()),
        "cv_folds": args.cv_folds,
        "cv_repeats": args.cv_repeats,
        "bootstrap_repeats": args.bootstrap_repeats,
        "threshold_for_secondary_metrics": args.threshold,
        "random_state": ABLATION_RANDOM_STATE,
        "fixed_model_params": CURRENT_RF_PARAMS,
        "feature_sets": FEATURE_SETS,
        "primary_comparison_metric": "paired training-only repeated-CV ROC-AUC",
        "baseline_feature_set": "behavior_core",
        "replacement_policy": {
            "behavior_extended": (
                "Eligible only if ROC-AUC delta >= 0.01, paired-bootstrap "
                "lower bound > 0, PR-AUC does not worsen, and no age-group "
                "ROC-AUC worsens by more than 0.02."
            ),
            "age_sex_sets": (
                "May become a separately named context-enhanced model if "
                "incremental ROC-AUC is material and subgroup behavior is "
                "acceptable; they do not remain behavior-only models."
            ),
            "bmi_proxy_set": (
                "Sensitivity/ceiling analysis only. BMI is closely related "
                "to the waist component and cannot silently replace the "
                "behavior-only primary model."
            ),
        },
        "frozen_test_status": "not loaded or evaluated",
    }
    (output_dir / "experiment_specification.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(overall_fold_summary.to_string(index=False))
    print(json.dumps({"frozen_test_status": "not loaded or evaluated"}, indent=2))


if __name__ == "__main__":
    main()

