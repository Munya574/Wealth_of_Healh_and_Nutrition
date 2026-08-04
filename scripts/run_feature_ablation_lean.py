"""Compare a lean two-feature extension with the existing behavior models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.feature_ablation import (
    paired_bootstrap_deltas,
    paired_fold_deltas,
    participant_level_metrics,
    participant_mean_predictions,
    run_repeated_rf_ablation,
)
from src.features import RF_FEATURES
from src.modeling import read_uid_file, select_rows_by_uid, validate_frozen_splits


LEAN_FEATURE_SET = {
    "behavior_plus_vigorous_alcohol": (
        list(RF_FEATURES) + ["vigorous_rec_min_week", "avg_drinks_per_day"]
    )
}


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

    lean_predictions, lean_fold_metrics, lean_missingness = run_repeated_rf_ablation(
        train_rows,
        feature_sets=LEAN_FEATURE_SET,
        n_splits=args.cv_folds,
        n_repeats=args.cv_repeats,
    )
    base_predictions = pd.read_csv(base_dir / "repeated_oof_predictions.csv")
    base_fold_metrics = pd.read_csv(base_dir / "fold_metrics.csv")
    base_missingness = pd.read_csv(base_dir / "feature_missingness.csv")
    retained = ["behavior_core", "behavior_extended"]

    predictions = pd.concat(
        [
            base_predictions.loc[base_predictions["feature_set"].isin(retained)],
            lean_predictions,
        ],
        ignore_index=True,
    )
    fold_metrics = pd.concat(
        [
            base_fold_metrics.loc[base_fold_metrics["feature_set"].isin(retained)],
            lean_fold_metrics,
        ],
        ignore_index=True,
    )
    missingness = pd.concat(
        [
            base_missingness.loc[base_missingness["feature_set"].isin(retained)],
            lean_missingness,
        ],
        ignore_index=True,
    )
    participant_predictions = participant_mean_predictions(predictions)
    metrics = participant_level_metrics(participant_predictions)
    bootstrap = paired_bootstrap_deltas(
        participant_predictions,
        n_bootstrap=args.bootstrap_repeats,
    )
    fold_deltas = paired_fold_deltas(fold_metrics)

    predictions.to_csv(output_dir / "lean_repeated_oof_predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "lean_fold_metrics.csv", index=False)
    missingness.to_csv(output_dir / "lean_feature_missingness.csv", index=False)
    participant_predictions.to_csv(
        output_dir / "lean_participant_mean_oof_predictions.csv",
        index=False,
    )
    metrics.to_csv(output_dir / "lean_participant_metrics.csv", index=False)
    bootstrap.to_csv(output_dir / "lean_paired_bootstrap_deltas.csv", index=False)
    fold_deltas.to_csv(output_dir / "lean_paired_fold_deltas.csv", index=False)

    print(
        metrics.loc[metrics["subgroup"].eq("overall")].sort_values(
            "roc_auc",
            ascending=False,
        ).to_string(index=False)
    )
    print("Frozen test set was not loaded or evaluated.")


if __name__ == "__main__":
    main()
