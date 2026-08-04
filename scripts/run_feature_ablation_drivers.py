"""Resolve which added behavior/context variables drive ablation gains."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.feature_ablation import (
    DRIVER_FEATURE_SETS,
    paired_bootstrap_deltas,
    paired_fold_deltas,
    participant_level_metrics,
    participant_mean_predictions,
    run_repeated_rf_ablation,
)
from src.modeling import read_uid_file, select_rows_by_uid, validate_frozen_splits


REUSED_SETS = [
    "behavior_core",
    "behavior_extended",
    "behavior_extended_age_sex",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-uids", required=True)
    parser.add_argument("--base-ablation-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=3)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_ablation_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(args.data)
    train_uids = read_uid_file(args.train_uids)
    validate_frozen_splits(dataset, train_uids)
    train_rows = select_rows_by_uid(dataset, train_uids)

    new_predictions, new_fold_metrics, new_missingness = run_repeated_rf_ablation(
        train_rows,
        feature_sets=DRIVER_FEATURE_SETS,
        n_splits=args.cv_folds,
        n_repeats=args.cv_repeats,
    )
    base_predictions = pd.read_csv(base_dir / "repeated_oof_predictions.csv")
    base_fold_metrics = pd.read_csv(base_dir / "fold_metrics.csv")
    base_missingness = pd.read_csv(base_dir / "feature_missingness.csv")

    base_predictions = base_predictions.loc[
        base_predictions["feature_set"].isin(REUSED_SETS)
    ]
    base_fold_metrics = base_fold_metrics.loc[
        base_fold_metrics["feature_set"].isin(REUSED_SETS)
    ]
    base_missingness = base_missingness.loc[
        base_missingness["feature_set"].isin(REUSED_SETS)
    ]

    predictions = pd.concat([base_predictions, new_predictions], ignore_index=True)
    fold_metrics = pd.concat([base_fold_metrics, new_fold_metrics], ignore_index=True)
    missingness = pd.concat([base_missingness, new_missingness], ignore_index=True)
    participant_predictions = participant_mean_predictions(predictions)
    participant_metrics = participant_level_metrics(participant_predictions)
    bootstrap_deltas = paired_bootstrap_deltas(
        participant_predictions,
        n_bootstrap=args.bootstrap_repeats,
    )
    fold_deltas = paired_fold_deltas(fold_metrics)

    summary = (
        fold_metrics.loc[fold_metrics["subgroup"].eq("overall")]
        .groupby("feature_set", as_index=False)
        .agg(
            fold_n=("roc_auc", "size"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            brier_mean=("brier", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            recall_mean=("recall", "mean"),
            specificity_mean=("specificity", "mean"),
            f1_mean=("f1", "mean"),
        )
        .sort_values("roc_auc_mean", ascending=False)
    )

    predictions.to_csv(output_dir / "driver_repeated_oof_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "driver_fold_metrics.csv", index=False)
    missingness.to_csv(output_dir / "driver_feature_missingness.csv", index=False)
    participant_predictions.to_csv(
        output_dir / "driver_participant_mean_oof_predictions.csv",
        index=False,
    )
    participant_metrics.to_csv(
        output_dir / "driver_participant_metrics.csv",
        index=False,
    )
    bootstrap_deltas.to_csv(
        output_dir / "driver_paired_bootstrap_deltas.csv",
        index=False,
    )
    fold_deltas.to_csv(
        output_dir / "driver_paired_fold_deltas.csv",
        index=False,
    )
    summary.to_csv(output_dir / "driver_summary.csv", index=False)

    print(summary.to_string(index=False))
    print("Frozen test set was not loaded or evaluated.")


if __name__ == "__main__":
    main()
