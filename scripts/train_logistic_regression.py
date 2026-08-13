"""Train Logistic Regression and choose its threshold without loading test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import LR_FEATURES, build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    logistic_regression_search_results,
    out_of_fold_probabilities,
    read_uid_file,
    search_logistic_regression,
    select_balanced_threshold,
    select_f1_threshold,
    select_rows_by_uid,
    threshold_metrics,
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
    parser.add_argument("--cv-folds", type=int, default=5)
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

    x_train = build_feature_matrix(train_rows, LR_FEATURES, name="LR training matrix")
    y_train = train_rows[TARGET_COLUMN].astype(int)

    search = search_logistic_regression(
        x_train,
        y_train,
        cv_splits=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    search_results = logistic_regression_search_results(search)
    search_results.to_csv(output_dir / "lr_cv_search_results.csv", index=False)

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
    oof_pred = (oof_prob >= threshold).astype(int)
    curve.to_csv(output_dir / "lr_oof_threshold_curve.csv", index=False)
    pd.DataFrame(
        {
            "uid": train_rows["uid"],
            "y_true": y_train,
            "y_prob": oof_prob,
            "y_pred": oof_pred,
        }
    ).to_csv(output_dir / "lr_training_oof_predictions.csv", index=False)

    fitted_model = search.best_estimator_
    coefficients = pd.DataFrame(
        {
            "feature": LR_FEATURES,
            "standardized_coefficient": fitted_model.named_steps["model"].coef_[0],
        }
    )
    coefficients["odds_ratio_per_standard_deviation"] = np.exp(
        coefficients["standardized_coefficient"]
    )
    coefficients["absolute_coefficient"] = coefficients["standardized_coefficient"].abs()
    coefficients = coefficients.sort_values("absolute_coefficient", ascending=False)
    coefficients.to_csv(output_dir / "lr_coefficients.csv", index=False)

    joblib.dump(fitted_model, output_dir / "logistic_regression_final.joblib")
    summary = {
        **split_counts,
        "feature_n": len(LR_FEATURES),
        "features": LR_FEATURES,
        "positive_n": int(y_train.sum()),
        "positive_rate": float(y_train.mean()),
        "cv_folds": args.cv_folds,
        "selection_metric": "training-only mean CV ROC-AUC",
        "best_cv_roc_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "threshold_selection": (
            "maximum balanced accuracy on fixed-model training OOF probabilities; "
            "unconstrained F1 optimum retained as a sensitivity analysis"
        ),
        "selected_threshold": threshold,
        "selected_threshold_oof_metrics": selected_threshold_metrics,
        "f1_optimal_sensitivity_threshold": f1_threshold,
        "f1_optimal_sensitivity_metrics": f1_sensitivity_metrics,
        "test_set_status": "not loaded; final test metrics remain sealed",
    }
    (output_dir / "lr_training_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
