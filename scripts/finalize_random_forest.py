"""Choose the RF decision threshold using training-only OOF probabilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.features import RF_FEATURES, build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    out_of_fold_probabilities,
    read_uid_file,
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
    parser.add_argument("--selected-model", required=True)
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
    x_train = build_feature_matrix(train_rows, RF_FEATURES, name="RF training matrix")
    y_train = train_rows[TARGET_COLUMN].astype(int)

    selected_model = joblib.load(args.selected_model)
    oof_prob = out_of_fold_probabilities(
        selected_model,
        x_train,
        y_train,
        cv_splits=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    curve = threshold_metrics(y_train, oof_prob)
    threshold, selected_threshold_metrics = select_balanced_threshold(curve)
    f1_threshold, f1_sensitivity_metrics = select_f1_threshold(curve)
    oof_pred = (oof_prob >= threshold).astype(int)
    curve.to_csv(output_dir / "rf_oof_threshold_curve.csv", index=False)
    pd.DataFrame(
        {
            "uid": train_rows["uid"],
            "y_true": y_train,
            "y_prob": oof_prob,
            "y_pred": oof_pred,
        }
    ).to_csv(output_dir / "rf_training_oof_predictions.csv", index=False)

    final_model = clone(selected_model).fit(x_train, y_train)
    joblib.dump(final_model, output_dir / "random_forest_final.joblib")
    summary = {
        **split_counts,
        "features": RF_FEATURES,
        "cv_folds": args.cv_folds,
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
    (output_dir / "rf_threshold_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
