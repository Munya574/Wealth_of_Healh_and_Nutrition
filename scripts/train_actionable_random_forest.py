"""Tune and freeze an actionable-feature RF candidate using training data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_ablation import age_group, classification_metrics
from src.features import RF_ACTIONABLE_FEATURES, build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    out_of_fold_probabilities,
    random_forest_search_results,
    read_uid_file,
    search_random_forest,
    select_balanced_threshold,
    select_f1_threshold,
    select_rows_by_uid,
    threshold_metrics,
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
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-uids", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--search-iterations", type=int, default=16)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--importance-repeats", type=int, default=8)
    parser.add_argument("--max-lr-features", type=int, default=5)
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
        raise ValueError("Frozen training cohort contains missing labels")

    x_train = build_feature_matrix(
        train_rows,
        RF_ACTIONABLE_FEATURES,
        name="Actionable RF training matrix",
    )
    y_train = train_rows[TARGET_COLUMN].astype(int)
    pd.DataFrame(
        {
            "feature": RF_ACTIONABLE_FEATURES,
            "missing_n": x_train.isna().sum().values,
            "missing_rate": x_train.isna().mean().values,
        }
    ).sort_values("missing_rate", ascending=False).to_csv(
        output_dir / "rf_actionable_training_missingness.csv",
        index=False,
    )

    search = search_random_forest(
        x_train,
        y_train,
        n_iter=args.search_iterations,
        cv_splits=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    search_results = random_forest_search_results(search)
    search_results.to_csv(
        output_dir / "rf_actionable_cv_search_results.csv",
        index=False,
    )

    fold_importance, stability, fold_metrics = training_permutation_stability(
        search.best_estimator_,
        x_train,
        y_train,
        RF_ACTIONABLE_FEATURES,
        cv_splits=args.cv_folds,
        n_repeats=args.importance_repeats,
        n_jobs=args.n_jobs,
    )
    fold_importance.to_csv(
        output_dir / "rf_actionable_permutation_importance_by_fold.csv",
        index=False,
    )
    stability.to_csv(
        output_dir / "rf_actionable_feature_stability.csv",
        index=False,
    )
    fold_metrics.to_csv(
        output_dir / "rf_actionable_cv_fold_metrics.csv",
        index=False,
    )

    stable = stability.loc[stability["stable_top_feature"]].copy()
    stable = stable.sort_values(
        [
            "top_n_frequency",
            "positive_fold_frequency",
            "importance_mean",
            "mean_rank",
        ],
        ascending=[False, False, False, True],
    )
    selected = stable.head(args.max_lr_features).copy()
    if selected.empty:
        raise RuntimeError("No stable RF behavior feature was available for LR handoff")
    selected.to_csv(
        output_dir / "rf_actionable_selected_features.csv",
        index=False,
    )

    oof_prob = out_of_fold_probabilities(
        search.best_estimator_,
        x_train,
        y_train,
        cv_splits=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    curve = threshold_metrics(y_train, oof_prob)
    threshold, selected_threshold_metrics = select_balanced_threshold(curve)
    f1_threshold, f1_sensitivity_metrics = select_f1_threshold(curve)
    curve.to_csv(output_dir / "rf_actionable_oof_threshold_curve.csv", index=False)
    oof_predictions = pd.DataFrame(
        {
            "uid": train_rows["uid"],
            "age_group": age_group(train_rows["age"]),
            "y_true": y_train,
            "y_prob": oof_prob,
            "y_pred": (oof_prob >= threshold).astype(int),
        }
    )
    oof_predictions.to_csv(
        output_dir / "rf_actionable_training_oof_predictions.csv",
        index=False,
    )
    age_metric_rows = []
    for group_name, group_rows in oof_predictions.groupby(
        "age_group",
        observed=True,
    ):
        age_metric_rows.append(
            {
                "model": "random_forest_behavior_actionable",
                "subgroup": "age_group",
                "subgroup_value": str(group_name),
                "threshold": threshold,
                **classification_metrics(
                    group_rows["y_true"],
                    group_rows["y_prob"],
                    threshold=threshold,
                ),
            }
        )
    age_metrics = pd.DataFrame(age_metric_rows)
    age_metrics.to_csv(
        output_dir / "rf_actionable_age_metrics.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "model": "random_forest_behavior_actionable",
                "age_recall_gap": (
                    age_metrics["recall"].max() - age_metrics["recall"].min()
                ),
                "age_specificity_gap": (
                    age_metrics["specificity"].max()
                    - age_metrics["specificity"].min()
                ),
                "age_balanced_accuracy_gap": (
                    age_metrics["balanced_accuracy"].max()
                    - age_metrics["balanced_accuracy"].min()
                ),
                "age_roc_auc_gap": (
                    age_metrics["roc_auc"].max() - age_metrics["roc_auc"].min()
                ),
            }
        ]
    ).to_csv(output_dir / "rf_actionable_age_gaps.csv", index=False)

    joblib.dump(
        search.best_estimator_,
        output_dir / "random_forest_actionable_training_selected.joblib",
    )
    summary = {
        **split_counts,
        "candidate_name": "random_forest_behavior_actionable",
        "feature_n": len(RF_ACTIONABLE_FEATURES),
        "features": RF_ACTIONABLE_FEATURES,
        "positive_n": int(y_train.sum()),
        "positive_rate": float(y_train.mean()),
        "cv_folds": args.cv_folds,
        "search_iterations": args.search_iterations,
        "selection_metric": "training-only mean CV ROC-AUC",
        "best_cv_roc_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "lr_handoff_rule": (
            "At most five fields satisfying the pre-existing top-five frequency "
            "and positive-importance stability rule, ordered by frequency and "
            "mean validation permutation importance."
        ),
        "stable_lr_handoff_features": selected["feature"].tolist(),
        "selected_threshold": threshold,
        "selected_threshold_oof_metrics": selected_threshold_metrics,
        "f1_optimal_sensitivity_threshold": f1_threshold,
        "f1_optimal_sensitivity_metrics": f1_sensitivity_metrics,
        "test_set_status": "not loaded; this is a versioned candidate",
    }
    (output_dir / "rf_actionable_training_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
