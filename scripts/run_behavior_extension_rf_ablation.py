#!/usr/bin/env python3
"""Compare behavior feature extensions using frozen-training CV only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.behavior_extensions import (
    CURRENT_ACTIONABLE_FEATURES,
    ENGINEERED_BEHAVIOR_FEATURES,
    FULL_ACTIVITY_FEATURES,
    TWO_DAY_ACTIONABLE_FEATURES,
)
from src.feature_ablation import (
    paired_bootstrap_deltas,
    paired_fold_deltas,
    participant_level_metrics,
    participant_mean_predictions,
    run_repeated_rf_ablation,
)


FEATURE_SETS = {
    "current_actionable_14": CURRENT_ACTIONABLE_FEATURES,
    "two_day_actionable_14": TWO_DAY_ACTIONABLE_FEATURES,
    "full_activity_17": FULL_ACTIVITY_FEATURES,
    "engineered_behavior_23": ENGINEERED_BEHAVIOR_FEATURES,
}


def run(input_path: Path, output_dir: Path) -> dict:
    training = pd.read_csv(input_path)
    predictions, fold_metrics, missingness = run_repeated_rf_ablation(
        training,
        feature_sets=FEATURE_SETS,
        n_splits=5,
        n_repeats=3,
        threshold=0.50,
    )
    participant_predictions = participant_mean_predictions(predictions)
    participant_metrics = participant_level_metrics(participant_predictions)
    bootstrap = paired_bootstrap_deltas(
        participant_predictions,
        baseline="current_actionable_14",
        n_bootstrap=1000,
    )
    fold_deltas = paired_fold_deltas(
        fold_metrics,
        baseline="current_actionable_14",
    )

    overall = participant_metrics.loc[
        participant_metrics["subgroup"].eq("overall")
    ].sort_values("roc_auc", ascending=False)
    best = overall.iloc[0]
    baseline_auc = float(
        overall.loc[
            overall["feature_set"].eq("current_actionable_14"),
            "roc_auc",
        ].iloc[0]
    )
    best_bootstrap = bootstrap.loc[
        bootstrap["candidate"].eq(best["feature_set"])
        & bootstrap["metric"].eq("roc_auc")
    ]
    summary = {
        "scope": "frozen training participants only; 5-fold CV repeated 3 times",
        "training_n": int(training.shape[0]),
        "feature_set_n": int(len(FEATURE_SETS)),
        "best_feature_set": str(best["feature_set"]),
        "best_participant_mean_oof_roc_auc": float(best["roc_auc"]),
        "baseline_participant_mean_oof_roc_auc": baseline_auc,
        "best_minus_baseline_roc_auc": float(best["roc_auc"] - baseline_auc),
        "best_bootstrap_delta_lower_95": (
            float(best_bootstrap["lower_95"].iloc[0])
            if not best_bootstrap.empty
            else 0.0
        ),
        "best_bootstrap_delta_upper_95": (
            float(best_bootstrap["upper_95"].iloc[0])
            if not best_bootstrap.empty
            else 0.0
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "rf_feature_set_repeated_oof_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "rf_feature_set_fold_metrics.csv", index=False)
    missingness.to_csv(output_dir / "rf_feature_set_missingness.csv", index=False)
    participant_predictions.to_csv(
        output_dir / "rf_feature_set_participant_mean_oof.csv",
        index=False,
    )
    participant_metrics.to_csv(
        output_dir / "rf_feature_set_participant_metrics.csv",
        index=False,
    )
    bootstrap.to_csv(output_dir / "rf_feature_set_bootstrap_deltas.csv", index=False)
    fold_deltas.to_csv(output_dir / "rf_feature_set_paired_fold_deltas.csv", index=False)
    with (output_dir / "rf_feature_set_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary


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
