#!/usr/bin/env python3
"""Evaluate one locked behavior model on the frozen test participants once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.behavior_extensions import (
    ENGINEERED_BEHAVIOR_FEATURES,
    build_behavior_extension_dataset,
    medication_augmented_target_audit,
)
from src.evaluate import (
    bootstrap_metric_intervals,
    calibration_report,
    classification_metrics,
    no_skill_baseline,
    save_predictions,
    subgroup_metrics,
)
from src.feature_ablation import age_group
from src.modeling import read_uid_file, select_rows_by_uid


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(
    clean_data_path: Path,
    training_data_path: Path,
    raw_dir: Path,
    test_uid_path: Path,
    model_path: Path,
    run_summary_path: Path,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    threshold = float(run_summary["training_selected_threshold"])
    model = joblib.load(model_path)

    lock = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Feature set, model, parameters, and threshold were fixed before this "
            "script loaded frozen test outcomes. No post-test retuning is permitted."
        ),
        "feature_set": "engineered_behavior_23_harmonized_alcohol_v2",
        "features": ENGINEERED_BEHAVIOR_FEATURES,
        "model": run_summary["best_nested_model"],
        "parameters": run_summary["full_training_best_params"],
        "threshold": threshold,
        "training_data_sha256": _sha256(training_data_path),
        "model_sha256": _sha256(model_path),
        "test_uid_file_sha256": _sha256(test_uid_path),
    }
    lock_path = output_dir / "locked_model_specification.json"
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True), encoding="utf-8")

    # Test outcomes are first selected only after the locked specification has
    # been persisted above.
    clean = pd.read_csv(clean_data_path)
    test_uids = read_uid_file(str(test_uid_path))
    test_rows = select_rows_by_uid(clean, test_uids)
    extended_test = build_behavior_extension_dataset(test_rows, raw_dir)
    if extended_test["metabolic_syndrome"].isna().any():
        raise ValueError("Frozen test target contains missing values")
    if extended_test["uid"].tolist() != test_uids["uid"].tolist():
        raise AssertionError("Extended test rows do not preserve frozen UID order")

    y_true = extended_test["metabolic_syndrome"].astype(int)
    y_prob = model.predict_proba(extended_test[ENGINEERED_BEHAVIOR_FEATURES])[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    predictions = save_predictions(
        extended_test["uid"],
        y_true,
        y_prob,
        y_pred,
        output_dir / "behavior_model_test_predictions.csv",
    )
    metrics = classification_metrics(y_true, y_pred, y_prob)
    intervals = bootstrap_metric_intervals(
        predictions,
        n_bootstrap=2000,
        random_state=20260731,
    )
    intervals.to_csv(output_dir / "behavior_model_test_metric_intervals.csv", index=False)
    calibration, calibration_brier = calibration_report(y_true, y_prob, n_bins=10)
    calibration.to_csv(output_dir / "behavior_model_test_calibration.csv", index=False)

    enriched_predictions = predictions.merge(
        extended_test[
            ["uid", "age", "sex", "race_eth", "cycle"]
        ],
        on="uid",
        how="left",
        validate="one_to_one",
    )
    enriched_predictions["age_group"] = age_group(enriched_predictions["age"])
    subgroup_table = subgroup_metrics(
        enriched_predictions,
        ["age_group", "sex", "race_eth", "cycle"],
        min_n=100,
    )
    subgroup_table.to_csv(output_dir / "behavior_model_test_subgroups.csv", index=False)
    subgroup_interval_frames = []
    for group_column in ["age_group", "sex", "race_eth", "cycle"]:
        for group_value, group in enriched_predictions.groupby(
            group_column,
            dropna=False,
            observed=True,
        ):
            if group["y_true"].nunique() < 2:
                continue
            group_intervals = bootstrap_metric_intervals(
                group[["uid", "y_true", "y_prob", "y_pred"]],
                n_bootstrap=1000,
                random_state=20260731,
            )
            group_intervals.insert(0, "value", group_value)
            group_intervals.insert(0, "group", group_column)
            subgroup_interval_frames.append(group_intervals)
    pd.concat(subgroup_interval_frames, ignore_index=True).to_csv(
        output_dir / "behavior_model_test_subgroup_intervals.csv",
        index=False,
    )

    medication_audit = medication_augmented_target_audit(extended_test)
    sensitivity_targets = {
        "strict_five_observed": extended_test["metabolic_syndrome_strict"],
        "medication_augmented_generalized": medication_audit[
            "medication_augmented_primary"
        ],
        "medication_augmented_strict": medication_audit[
            "medication_augmented_strict"
        ],
    }
    sensitivity_rows = []
    for name, target in sensitivity_targets.items():
        observed = target.notna()
        sensitivity_rows.append(
            {
                "target_variant": name,
                **classification_metrics(
                    target.loc[observed].astype(int),
                    y_pred[observed.to_numpy()],
                    y_prob[observed.to_numpy()],
                ),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(output_dir / "behavior_model_test_target_sensitivity.csv", index=False)

    training = pd.read_csv(training_data_path, usecols=["metabolic_syndrome"])
    baseline = no_skill_baseline(
        training["metabolic_syndrome"].astype(int),
        y_true,
    )
    auc_interval = intervals.loc[intervals["metric"].eq("roc_auc")].iloc[0]
    summary = {
        "scope": "locked frozen-test evaluation; no post-test retuning",
        "historical_caveat": (
            "The team had evaluated earlier models on this split before the v2 "
            "redesign, so this is a locked-split holdout check, not a pristine "
            "never-seen organizational test set."
        ),
        "test_n": int(len(predictions)),
        "threshold_locked_from_training": threshold,
        **metrics,
        "roc_auc_lower_95": float(auc_interval["lower"]),
        "roc_auc_upper_95": float(auc_interval["upper"]),
        "calibration_brier_reconciled": float(calibration_brier),
        "majority_baseline_accuracy": float(baseline["accuracy"]),
        "majority_baseline_balanced_accuracy": float(baseline["balanced_accuracy"]),
    }
    (output_dir / "locked_test_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-data", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--test-uids", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(
        args.clean_data,
        args.training_data,
        args.raw_dir,
        args.test_uids,
        args.model,
        args.run_summary,
        args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
