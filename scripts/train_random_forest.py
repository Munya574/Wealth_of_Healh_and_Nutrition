"""Train and select the Random Forest using frozen training participants only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import RF_FEATURES, build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    random_forest_search_results,
    read_uid_file,
    search_random_forest,
    select_rows_by_uid,
    training_permutation_stability,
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
    parser.add_argument("--search-iterations", type=int, default=16)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--importance-repeats", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=-1)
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
        raise ValueError("Frozen training cohort contains missing target labels")

    x_train = build_feature_matrix(train_rows, RF_FEATURES, name="RF training matrix")
    y_train = train_rows[TARGET_COLUMN].astype(int)

    missingness = pd.DataFrame(
        {
            "feature": RF_FEATURES,
            "missing_n": x_train.isna().sum().values,
            "missing_rate": x_train.isna().mean().values,
        }
    ).sort_values("missing_rate", ascending=False)
    missingness.to_csv(output_dir / "rf_training_missingness.csv", index=False)

    search = search_random_forest(
        x_train,
        y_train,
        n_iter=args.search_iterations,
        cv_splits=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    search_table = random_forest_search_results(search)
    search_table.to_csv(output_dir / "rf_cv_search_results.csv", index=False)

    fold_importance, stability, fold_metrics = training_permutation_stability(
        search.best_estimator_,
        x_train,
        y_train,
        RF_FEATURES,
        cv_splits=args.cv_folds,
        n_repeats=args.importance_repeats,
        n_jobs=args.n_jobs,
    )
    fold_importance.to_csv(output_dir / "rf_cv_permutation_importance_by_fold.csv", index=False)
    stability.to_csv(output_dir / "rf_feature_stability.csv", index=False)
    fold_metrics.to_csv(output_dir / "rf_cv_fold_metrics.csv", index=False)
    selected_features = stability.loc[
        stability["stable_top_feature"],
        ["feature", "importance_mean", "top_n_frequency", "positive_fold_frequency"],
    ]
    selected_features.to_csv(output_dir / "rf_selected_features.csv", index=False)
    joblib.dump(search.best_estimator_, output_dir / "random_forest_training_selected.joblib")

    summary = {
        **split_counts,
        "feature_n": len(RF_FEATURES),
        "features": RF_FEATURES,
        "positive_n": int(y_train.sum()),
        "positive_rate": float(y_train.mean()),
        "cv_folds": args.cv_folds,
        "search_iterations": args.search_iterations,
        "selection_metric": "training-only mean CV ROC-AUC",
        "best_cv_roc_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "stable_top_features": selected_features["feature"].tolist(),
        "test_set_status": "not loaded; final test metrics remain sealed",
    }
    (output_dir / "rf_training_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
