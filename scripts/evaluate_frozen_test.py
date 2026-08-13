"""Run the one-time held-out evaluation for frozen RF and LR pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import evaluate as ev
from src.features import build_feature_matrix
from src.modeling import (
    TARGET_COLUMN,
    read_uid_file,
    select_rows_by_uid,
    validate_frozen_splits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-uids", required=True)
    parser.add_argument("--test-uids", required=True)
    parser.add_argument("--rf-model", required=True)
    parser.add_argument("--rf-threshold-summary", required=True)
    parser.add_argument("--lr-model", required=True)
    parser.add_argument("--lr-threshold-summary", required=True)
    parser.add_argument("--pretest-selection", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def _threshold(path: str) -> float:
    return float(json.loads(Path(path).read_text(encoding="utf-8"))["selected_threshold"])


def _feature_names(model) -> list[str]:
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Saved pipeline does not retain fitted feature names")
    return list(model.feature_names_in_)


def _predict(
    name: str,
    model,
    threshold: float,
    test_rows: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    features = _feature_names(model)
    x_test = build_feature_matrix(test_rows, features, name=f"{name} test matrix")
    y_prob = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return ev.save_predictions(
        test_rows["uid"],
        test_rows[TARGET_COLUMN].astype(int),
        y_prob,
        y_pred,
        output_dir / f"{name}_test_predictions.csv",
    )


def _fairness_gaps(subgroups: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    eligible = subgroups.loc[~subgroups["small"]].copy()
    for group_name, group in eligible.groupby("group", observed=True):
        for metric in ["recall", "false_positive_rate", "precision", "roc_auc"]:
            values = group[metric].dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "model": model_name,
                    "group": group_name,
                    "metric": metric,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "max_minus_min": float(values.max() - values.min()),
                    "eligible_subgroups": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(args.data)
    train_uids = read_uid_file(args.train_uids)
    test_uids = read_uid_file(args.test_uids)
    split_counts = validate_frozen_splits(dataset, train_uids, test_uids)
    train_rows = select_rows_by_uid(dataset, train_uids)
    test_rows = select_rows_by_uid(dataset, test_uids)
    if train_rows[TARGET_COLUMN].isna().any() or test_rows[TARGET_COLUMN].isna().any():
        raise ValueError("Frozen supervised cohort contains missing target labels")

    rf_model = joblib.load(args.rf_model)
    lr_model = joblib.load(args.lr_model)
    rf_predictions = _predict(
        "random_forest",
        rf_model,
        _threshold(args.rf_threshold_summary),
        test_rows,
        output_dir,
    )
    lr_predictions = _predict(
        "logistic_regression",
        lr_model,
        _threshold(args.lr_threshold_summary),
        test_rows,
        output_dir,
    )

    y_train = train_rows[TARGET_COLUMN].astype(int)
    y_test = test_rows[TARGET_COLUMN].astype(int)
    baseline_predictions = ev.save_predictions(
        test_rows["uid"],
        y_test,
        np.full(len(test_rows), float(y_train.mean())),
        np.zeros(len(test_rows), dtype=int),
        output_dir / "baseline_majority_test_predictions.csv",
    )

    named_predictions = {
        "baseline_majority": baseline_predictions,
        "random_forest": rf_predictions,
        "logistic_regression": lr_predictions,
    }
    integrity_rows = []
    for name, predictions in named_predictions.items():
        integrity = ev.validate_predictions(
            predictions,
            expected_uids=test_rows["uid"],
            expected_y_true=y_test,
        )
        integrity_rows.append({"model": name, **integrity})
    pd.DataFrame(integrity_rows).to_csv(
        output_dir / "prediction_integrity.csv",
        index=False,
    )

    summary = ev.compare_models(named_predictions).reset_index()
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    strict_mask = test_rows["metabolic_syndrome_strict"].notna().to_numpy()
    strict_rows = []
    for name, predictions in {
        "random_forest": rf_predictions,
        "logistic_regression": lr_predictions,
    }.items():
        strict_predictions = predictions.loc[strict_mask].copy()
        strict_predictions["y_true"] = (
            test_rows.loc[strict_mask, "metabolic_syndrome_strict"].astype(int).to_numpy()
        )
        strict_rows.append(
            {
                "model": name,
                "sensitivity_cohort": "all five target components observed",
                **ev.classification_metrics(
                    strict_predictions["y_true"],
                    strict_predictions["y_pred"],
                    strict_predictions["y_prob"],
                ),
            }
        )
    pd.DataFrame(strict_rows).to_csv(
        output_dir / "strict_label_sensitivity.csv",
        index=False,
    )

    interval_rows = []
    for index, (name, predictions) in enumerate(named_predictions.items()):
        intervals = ev.bootstrap_metric_intervals(
            predictions,
            n_bootstrap=args.bootstrap,
            random_state=42 + index,
        )
        intervals.insert(0, "model", name)
        interval_rows.append(intervals)
    pd.concat(interval_rows, ignore_index=True).to_csv(
        output_dir / "metric_bootstrap_intervals.csv",
        index=False,
    )

    calibration_rows = []
    for name, predictions in named_predictions.items():
        curve, brier = ev.calibration_report(
            predictions["y_true"],
            predictions["y_prob"],
            n_bins=10,
        )
        curve.insert(0, "model", name)
        curve["brier"] = brier
        calibration_rows.append(curve)
    pd.concat(calibration_rows, ignore_index=True).to_csv(
        output_dir / "calibration_curves.csv",
        index=False,
    )

    context = test_rows[["uid", "sex", "age", "race_eth", "income_poverty_ratio"]].copy()
    context["age_group"] = pd.cut(
        context["age"],
        [19, 39, 59, 200],
        labels=["20-39", "40-59", "60+"],
    )
    context["income_group"] = pd.cut(
        context["income_poverty_ratio"],
        [-np.inf, 1.3, 3.5, np.inf],
        labels=["low", "mid", "high"],
    )
    group_columns = ["sex", "age_group", "race_eth", "income_group"]
    subgroup_outputs = []
    gap_outputs = []
    for name, predictions in {
        "random_forest": rf_predictions,
        "logistic_regression": lr_predictions,
    }.items():
        merged = ev.attach_columns(predictions, context, group_columns)
        subgroups = ev.subgroup_metrics(merged, group_columns, min_n=30)
        subgroups.insert(0, "model", name)
        subgroup_outputs.append(subgroups)
        gap_outputs.append(_fairness_gaps(subgroups, name))
    pd.concat(subgroup_outputs, ignore_index=True).to_csv(
        output_dir / "subgroup_metrics.csv",
        index=False,
    )
    pd.concat(gap_outputs, ignore_index=True).to_csv(
        output_dir / "subgroup_metric_gaps.csv",
        index=False,
    )

    pretest_selection = json.loads(
        Path(args.pretest_selection).read_text(encoding="utf-8")
    )
    primary = pretest_selection["primary_model"]
    primary_metrics = summary.set_index("model").loc[primary].to_dict()
    validation_summary = {
        **split_counts,
        "test_positive_n": int(y_test.sum()),
        "test_positive_rate": float(y_test.mean()),
        "pretest_primary_model": primary,
        "primary_test_metrics": {
            key: float(value) if isinstance(value, (float, np.floating)) else int(value)
            for key, value in primary_metrics.items()
        },
        "interpretation_rule": (
            "Final test results evaluate the frozen candidates. They do not "
            "authorize further tuning or changing the pretest primary model."
        ),
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(json.dumps(validation_summary, indent=2))


if __name__ == "__main__":
    main()
