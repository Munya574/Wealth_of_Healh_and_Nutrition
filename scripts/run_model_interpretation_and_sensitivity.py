#!/usr/bin/env python3
"""Interpret the selected behavior model and run label/component sensitivities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.behavior_extensions import COMPONENT_FLAGS, ENGINEERED_BEHAVIOR_FEATURES
from src.feature_ablation import age_group, classification_metrics
from src.modeling import (
    select_balanced_threshold,
    threshold_metrics,
    training_permutation_stability,
)


RANDOM_STATE = 20260731


def _oof_target(
    frame: pd.DataFrame,
    target_column: str,
    estimator,
    *,
    variant: str,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    observed = frame[target_column].notna()
    subset = frame.loc[observed].reset_index(drop=True)
    y = subset[target_column].astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    probability = cross_val_predict(
        clone(estimator),
        subset[ENGINEERED_BEHAVIOR_FEATURES],
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    curve = threshold_metrics(y, probability)
    threshold, selected = select_balanced_threshold(curve)
    metrics = {
        "variant": variant,
        "target_column": target_column,
        "selected_threshold": threshold,
        **classification_metrics(y, probability, threshold=threshold),
    }
    predictions = pd.DataFrame(
        {
            "variant": variant,
            "uid": subset["uid"],
            "age_group": age_group(subset["age"]),
            "y_true": y,
            "y_prob": probability,
        }
    )
    predictions["y_pred"] = predictions["y_prob"].ge(threshold).astype(int)
    subgroup_rows = []
    for group_name, group in predictions.groupby("age_group", observed=True):
        if group["y_true"].nunique() < 2:
            continue
        subgroup_rows.append(
            {
                "variant": variant,
                "age_group": str(group_name),
                "selected_threshold": threshold,
                **classification_metrics(
                    group["y_true"],
                    group["y_prob"],
                    threshold=threshold,
                ),
            }
        )
    return predictions, metrics, pd.DataFrame(subgroup_rows)


def run(
    training_path: Path,
    target_audit_path: Path,
    model_path: Path,
    run_summary_path: Path,
    output_dir: Path,
) -> dict:
    training = pd.read_csv(training_path)
    target_audit = pd.read_csv(target_audit_path)
    estimator = joblib.load(model_path)
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))

    audit_targets = target_audit[
        [
            "uid",
            "original_primary",
            "medication_augmented_primary",
            "original_strict",
            "medication_augmented_strict",
        ]
    ]
    analysis = training.merge(audit_targets, on="uid", how="left", validate="one_to_one")
    analysis["frozen_primary"] = analysis["metabolic_syndrome"]

    variant_columns = {
        "frozen_generalized_primary": "frozen_primary",
        "strict_five_observed": "original_strict",
        "medication_augmented_generalized": "medication_augmented_primary",
        "medication_augmented_strict": "medication_augmented_strict",
    }
    prediction_frames = []
    metric_rows = []
    subgroup_frames = []
    for variant, column in variant_columns.items():
        predictions, metrics, subgroups = _oof_target(
            analysis,
            column,
            estimator,
            variant=variant,
        )
        prediction_frames.append(predictions)
        metric_rows.append(metrics)
        subgroup_frames.append(subgroups)

    component_prediction_frames = []
    component_metric_rows = []
    component_subgroup_frames = []
    for component in COMPONENT_FLAGS:
        predictions, metrics, subgroups = _oof_target(
            analysis,
            component,
            estimator,
            variant=f"component_{component}",
        )
        component_prediction_frames.append(predictions)
        component_metric_rows.append(metrics)
        component_subgroup_frames.append(subgroups)

    x = training[ENGINEERED_BEHAVIOR_FEATURES]
    y = training["metabolic_syndrome"].astype(int)
    fold_importance, importance_summary, fold_metrics = training_permutation_stability(
        estimator,
        x,
        y,
        ENGINEERED_BEHAVIOR_FEATURES,
        cv_splits=5,
        n_repeats=5,
        top_n=8,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )

    target_metrics = pd.DataFrame(metric_rows).sort_values("roc_auc", ascending=False)
    component_metrics = pd.DataFrame(component_metric_rows).sort_values(
        "roc_auc", ascending=False
    )
    stable_features = importance_summary.loc[
        importance_summary["stable_top_feature"], "feature"
    ].tolist()
    payload = {
        "scope": "frozen training participants only; test outcomes not loaded",
        "selected_model": run_summary["best_nested_model"],
        "stable_feature_n": int(len(stable_features)),
        "stable_features": stable_features,
        "best_component": str(component_metrics.iloc[0]["variant"]),
        "best_component_oof_roc_auc": float(component_metrics.iloc[0]["roc_auc"]),
        "frozen_primary_sensitivity_oof_roc_auc": float(
            target_metrics.loc[
                target_metrics["variant"].eq("frozen_generalized_primary"),
                "roc_auc",
            ].iloc[0]
        ),
        "medication_augmented_primary_oof_roc_auc": float(
            target_metrics.loc[
                target_metrics["variant"].eq("medication_augmented_generalized"),
                "roc_auc",
            ].iloc[0]
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "target_sensitivity_oof_predictions.csv", index=False
    )
    target_metrics.to_csv(output_dir / "target_sensitivity_metrics.csv", index=False)
    pd.concat(subgroup_frames, ignore_index=True).to_csv(
        output_dir / "target_sensitivity_age_subgroups.csv", index=False
    )
    pd.concat(component_prediction_frames, ignore_index=True).to_csv(
        output_dir / "component_oof_predictions.csv", index=False
    )
    component_metrics.to_csv(output_dir / "component_oof_metrics.csv", index=False)
    pd.concat(component_subgroup_frames, ignore_index=True).to_csv(
        output_dir / "component_age_subgroups.csv", index=False
    )
    fold_importance.to_csv(output_dir / "selected_model_permutation_by_fold.csv", index=False)
    importance_summary.to_csv(
        output_dir / "selected_model_permutation_stability.csv", index=False
    )
    fold_metrics.to_csv(
        output_dir / "selected_model_interpretation_fold_metrics.csv", index=False
    )
    with (output_dir / "interpretation_sensitivity_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--target-audit", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run(
        args.training_data,
        args.target_audit,
        args.model,
        args.run_summary,
        args.output_dir,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
