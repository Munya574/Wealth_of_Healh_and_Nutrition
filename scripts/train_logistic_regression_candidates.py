"""Train behavior-only and age/sex-adjusted LR candidates on training data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.feature_ablation import age_group, paired_bootstrap_deltas
from src.features import build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    logistic_regression_search_results,
    out_of_fold_probabilities,
    read_uid_file,
    search_context_logistic_regression,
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
    parser.add_argument("--rf-selected-features", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def metrics(y_true, y_prob, threshold: float) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "positive_n": int(y_true.sum()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def coefficient_table(estimator) -> pd.DataFrame:
    if "preprocessor" in estimator.named_steps:
        features = estimator.named_steps["preprocessor"].get_feature_names_out()
    else:
        features = estimator.feature_names_in_
    coefficients = estimator.named_steps["model"].coef_[0]
    table = pd.DataFrame(
        {
            "feature": features,
            "standardized_coefficient": coefficients,
            "odds_ratio_per_standard_deviation_or_category": np.exp(coefficients),
        }
    )
    table["absolute_coefficient"] = table["standardized_coefficient"].abs()
    return table.sort_values("absolute_coefficient", ascending=False)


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

    selected_table = pd.read_csv(args.rf_selected_features)
    if "feature" not in selected_table.columns or selected_table.empty:
        raise ValueError("RF selected-feature file must contain a non-empty feature column")
    behavior_features = selected_table["feature"].astype(str).tolist()
    context_features = behavior_features + ["age", "sex"]
    x_behavior = build_feature_matrix(
        train_rows,
        behavior_features,
        name="Behavior LR training matrix",
    )
    x_context = build_feature_matrix(
        train_rows,
        context_features,
        name="Context LR training matrix",
    )
    y_train = train_rows[TARGET_COLUMN].astype(int)

    searches = {
        "behavior_lr": search_logistic_regression(
            x_behavior,
            y_train,
            cv_splits=args.cv_folds,
            n_jobs=args.n_jobs,
        ),
        "context_lr": search_context_logistic_regression(
            x_context,
            y_train,
            behavior_features,
            cv_splits=args.cv_folds,
            n_jobs=args.n_jobs,
        ),
    }
    matrices = {
        "behavior_lr": x_behavior,
        "context_lr": x_context,
    }

    comparison_rows: list[dict] = []
    subgroup_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    summaries: dict[str, dict] = {}
    age_groups = age_group(train_rows["age"])

    for name, search in searches.items():
        search_results = logistic_regression_search_results(search)
        search_results.to_csv(output_dir / f"{name}_cv_search_results.csv", index=False)
        oof_prob = out_of_fold_probabilities(
            search.best_estimator_,
            matrices[name],
            y_train,
            cv_splits=args.cv_folds,
            n_jobs=args.n_jobs,
        )
        curve = threshold_metrics(y_train, oof_prob)
        threshold, selected_threshold_metrics = select_balanced_threshold(curve)
        f1_threshold, f1_metrics = select_f1_threshold(curve)
        curve.to_csv(output_dir / f"{name}_oof_threshold_curve.csv", index=False)
        predictions = pd.DataFrame(
            {
                "model": name,
                "uid": train_rows["uid"].to_numpy(),
                "age_group": age_groups.to_numpy(),
                "y_true": y_train.to_numpy(),
                "y_prob": oof_prob,
                "y_pred": (oof_prob >= threshold).astype(int),
            }
        )
        prediction_frames.append(predictions)
        overall_metrics = metrics(y_train, oof_prob, threshold)
        comparison_rows.append(
            {
                "model": name,
                "feature_n": matrices[name].shape[1],
                "best_cv_roc_auc": float(search.best_score_),
                "selected_threshold": threshold,
                **overall_metrics,
            }
        )
        for group_name, group_rows in predictions.groupby(
            "age_group",
            observed=True,
        ):
            subgroup_rows.append(
                {
                    "model": name,
                    "subgroup": "age_group",
                    "subgroup_value": str(group_name),
                    "threshold": threshold,
                    **metrics(
                        group_rows["y_true"],
                        group_rows["y_prob"],
                        threshold,
                    ),
                }
            )
        coefficient_table(search.best_estimator_).to_csv(
            output_dir / f"{name}_coefficients.csv",
            index=False,
        )
        joblib.dump(
            search.best_estimator_,
            output_dir / f"{name}_training_selected.joblib",
        )
        summaries[name] = {
            "features": (
                behavior_features if name == "behavior_lr" else context_features
            ),
            "best_params": search.best_params_,
            "best_cv_roc_auc": float(search.best_score_),
            "selected_threshold": threshold,
            "selected_threshold_oof_metrics": selected_threshold_metrics,
            "f1_optimal_sensitivity_threshold": f1_threshold,
            "f1_optimal_sensitivity_metrics": f1_metrics,
        }

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    all_predictions.to_csv(
        output_dir / "lr_candidate_training_oof_predictions.csv",
        index=False,
    )
    lr_increment = paired_bootstrap_deltas(
        all_predictions.rename(columns={"model": "feature_set"}),
        baseline="behavior_lr",
        n_bootstrap=2000,
    )
    lr_increment.to_csv(
        output_dir / "lr_context_increment_bootstrap.csv",
        index=False,
    )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(output_dir / "lr_candidate_comparison.csv", index=False)
    subgroup_metrics = pd.DataFrame(subgroup_rows)
    subgroup_metrics.to_csv(
        output_dir / "lr_candidate_age_metrics.csv",
        index=False,
    )
    subgroup_gaps = (
        subgroup_metrics.groupby("model", as_index=False)
        .agg(
            age_recall_gap=("recall", lambda values: values.max() - values.min()),
            age_specificity_gap=(
                "specificity",
                lambda values: values.max() - values.min(),
            ),
            age_balanced_accuracy_gap=(
                "balanced_accuracy",
                lambda values: values.max() - values.min(),
            ),
            age_roc_auc_gap=("roc_auc", lambda values: values.max() - values.min()),
        )
    )
    subgroup_gaps.to_csv(output_dir / "lr_candidate_age_gaps.csv", index=False)

    summary = {
        **split_counts,
        "behavior_features_from_actionable_rf": behavior_features,
        "context_additions": ["age", "sex"],
        "models": summaries,
        "interpretation": {
            "behavior_lr": (
                "Interpretable behavior-only association and probability model."
            ),
            "context_lr": (
                "Age/sex-adjusted association and context-risk model. Age and sex "
                "are not recommendation actions."
            ),
        },
        "test_set_status": "not loaded or evaluated",
    }
    (output_dir / "lr_candidate_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(json.dumps({"test_set_status": "not loaded or evaluated"}, indent=2))


if __name__ == "__main__":
    main()
