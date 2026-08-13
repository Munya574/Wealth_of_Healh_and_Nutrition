#!/usr/bin/env python3
"""Run nested training-only comparisons on the engineered behavior fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.evaluate import bootstrap_metric_intervals
from src.feature_ablation import paired_bootstrap_deltas
from src.model_improvements import (
    fit_full_training_search,
    run_nested_algorithm_comparison,
)


def run(training_path: Path, output_dir: Path) -> dict:
    training = pd.read_csv(training_path)
    predictions, fold_metrics, selections, summary, subgroups = (
        run_nested_algorithm_comparison(
            training,
            ENGINEERED_BEHAVIOR_FEATURES,
            outer_splits=5,
            inner_splits=3,
        )
    )
    best_model = str(summary.iloc[0]["model"])
    interval_frames = []
    for model_name, model_rows in predictions.groupby("model", observed=True):
        threshold = float(
            summary.loc[summary["model"].eq(model_name), "selected_threshold"].iloc[0]
        )
        standard_predictions = model_rows[["uid", "y_true", "y_prob"]].copy()
        standard_predictions["y_pred"] = standard_predictions["y_prob"].ge(
            threshold
        ).astype(int)
        intervals = bootstrap_metric_intervals(
            standard_predictions,
            n_bootstrap=1000,
            random_state=20260731,
        )
        intervals.insert(0, "model", model_name)
        interval_frames.append(intervals)
    metric_intervals = pd.concat(interval_frames, ignore_index=True)
    pairwise_deltas = paired_bootstrap_deltas(
        predictions.rename(columns={"model": "feature_set"}),
        baseline="random_forest",
        n_bootstrap=1000,
        random_state=20260731,
    )
    final_search = fit_full_training_search(
        training,
        ENGINEERED_BEHAVIOR_FEATURES,
        best_model,
        inner_splits=5,
    )
    search_results = pd.DataFrame(final_search.cv_results_).sort_values(
        "rank_test_roc_auc"
    )
    selected = summary.iloc[0]
    summary_payload = {
        "scope": "frozen training participants only; test outcomes not loaded",
        "method": "5-fold outer CV with 3-fold inner hyperparameter selection",
        "training_n": int(len(training)),
        "feature_set": "engineered_behavior_23",
        "feature_n": int(len(ENGINEERED_BEHAVIOR_FEATURES)),
        "best_nested_model": best_model,
        "best_nested_oof_roc_auc": float(selected["roc_auc"]),
        "best_nested_oof_pr_auc": float(selected["pr_auc"]),
        "best_nested_oof_brier": float(selected["brier"]),
        "training_selected_threshold": float(selected["selected_threshold"]),
        "training_threshold_balanced_accuracy": float(selected["balanced_accuracy"]),
        "training_threshold_recall": float(selected["recall"]),
        "training_threshold_specificity": float(selected["specificity"]),
        "training_threshold_f1": float(selected["f1"]),
        "full_training_best_cv_roc_auc": float(final_search.best_score_),
        "full_training_best_params": final_search.best_params_,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "nested_algorithm_oof_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "nested_algorithm_fold_metrics.csv", index=False)
    selections.to_csv(output_dir / "nested_algorithm_inner_selections.csv", index=False)
    summary.to_csv(output_dir / "nested_algorithm_summary.csv", index=False)
    subgroups.to_csv(output_dir / "nested_algorithm_age_subgroups.csv", index=False)
    metric_intervals.to_csv(
        output_dir / "nested_algorithm_metric_intervals.csv", index=False
    )
    pairwise_deltas.to_csv(
        output_dir / "nested_algorithm_vs_rf_bootstrap.csv", index=False
    )
    search_results.to_csv(output_dir / "final_training_search_results.csv", index=False)
    joblib.dump(final_search.best_estimator_, output_dir / "behavior_model_training_only.joblib")
    with (output_dir / "engineered_behavior_features.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(ENGINEERED_BEHAVIOR_FEATURES, handle, indent=2)
    with (output_dir / "nested_algorithm_run_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary_payload, handle, indent=2, sort_keys=True)
    return summary_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(run(args.training_data, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
