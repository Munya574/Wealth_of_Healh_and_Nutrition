#!/usr/bin/env python3
"""One-shot evaluation on frozen untouched NHANES 2011–2012 (D13)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.calibration_v3 import calibration_metrics
from src.external_cycle_v3 import build_external_features
from src.thresholds_v3 import (
    apply_band_policy, bootstrap_policy_metrics, policy_confusion_summary,
    summarize_band_assignments,
)


TIER_FREEZE = {
    "A_behavior": "R1_feature_eligible",
    "AB_behavior_context": "R2_feature_eligible",
    "ABC_behavior_context_body": "R3_feature_eligible",
    "D1_waist": "D1_feature_eligible",
    "D2_waist_hba1c": "D2_feature_eligible",
    "D3_waist_hba1c_lipids": "D3_feature_eligible",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_calibration(frame: pd.DataFrame, replicates: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(20260803)
    point = calibration_metrics(frame["y_true"], frame["calibrated_score"])
    metrics = ["roc_auc", "pr_auc", "brier", "log_loss", "ece_10bin"]
    values = {metric: [] for metric in metrics}
    for _ in range(replicates):
        sample = frame.iloc[rng.integers(0, len(frame), len(frame))]
        if sample["y_true"].nunique() < 2:
            continue
        row = calibration_metrics(sample["y_true"], sample["calibrated_score"])
        for metric in metrics:
            values[metric].append(row[metric])
    return pd.DataFrame([
        {
            "metric": metric, "estimate": point[metric],
            "lower_95": float(np.quantile(values[metric], .025)),
            "upper_95": float(np.quantile(values[metric], .975)),
            "bootstrap_replicates": len(values[metric]),
        }
        for metric in metrics
    ])


def subgroup_rows(frame: pd.DataFrame, tier: str) -> list[dict]:
    work = frame.copy()
    work["age_group"] = pd.cut(
        work["age"], [19, 39, 59, np.inf], labels=["20-39", "40-59", "60+"]
    ).astype("string")
    rows = []
    for dimension in ["age_group", "sex"]:
        for value, group in work.groupby(dimension, dropna=False):
            metrics = calibration_metrics(group["y_true"], group["calibrated_score"])
            rows.append({"tier": tier, "dimension": dimension, "value": str(value), **metrics})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)

    freeze_path = args.freeze_dir / "frozen_external_cohort_eligibility.csv"
    freeze_manifest = args.freeze_dir / "external_cohort_freeze_manifest.json"
    frozen = pd.read_csv(freeze_path)
    features = build_external_features(args.source_dir, add_outcomes=True)
    if set(features["uid"]) != set(frozen["uid"]):
        raise AssertionError("Post-outcome harmonization changed the frozen adult UID set")
    data = features.merge(frozen, on=["uid", "cycle"], how="inner", validate="one_to_one")

    prediction_parts = []
    calibration_rows = []
    band_parts = []
    confusion_rows = []
    interval_parts = []
    subgroup = []
    model_hashes = {}
    for tier, freeze_column in TIER_FREEZE.items():
        model_path = args.model_dir / f"{tier}_risk_bundle.joblib"
        bundle = joblib.load(model_path)
        model_hashes[model_path.name] = sha256(model_path)
        target = str(bundle["target_column"])
        eligible = data[freeze_column].eq(True) & data[target].notna()
        rows = data.loc[eligible].copy()
        if rows.empty:
            raise ValueError(f"No frozen outcome-eligible rows for {tier}")
        raw = bundle["base_model"].predict_proba(rows[bundle["features"]])[:, 1]
        calibrated = bundle["calibrator"].predict(raw)
        prediction = pd.DataFrame({
            "uid": rows["uid"].to_numpy(), "cycle": rows["cycle"].to_numpy(),
            "age": rows["age"].to_numpy(), "sex": rows["sex"].to_numpy(),
            "tier": tier, "y_true": rows[target].astype(int).to_numpy(),
            "raw_score": raw, "calibrated_score": calibrated,
            "model_version": bundle["model_version"],
            "calibration_version": bundle["calibration_version"],
            "calibrator_type": bundle["calibrator_type"],
            "threshold_policy_version": bundle["threshold_policy"]["threshold_policy_version"],
        })
        assigned = apply_band_policy(prediction, bundle["threshold_policy"])
        prediction_parts.append(assigned)
        calibration_rows.append({"tier": tier, **calibration_metrics(assigned["y_true"], assigned["calibrated_score"])})
        band_parts.append(summarize_band_assignments(assigned).assign(tier=tier))
        confusion_rows.append({"tier": tier, **policy_confusion_summary(assigned, bundle["threshold_policy"])})
        interval_parts.append(bootstrap_calibration(assigned, args.bootstrap).assign(tier=tier, interval_type="calibration"))
        interval_parts.append(bootstrap_policy_metrics(assigned, bundle["threshold_policy"], replicates=args.bootstrap).assign(tier=tier, interval_type="fixed_threshold_policy"))
        subgroup.extend(subgroup_rows(assigned, tier))

    predictions = pd.concat(prediction_parts, ignore_index=True)
    calibration_summary = pd.DataFrame(calibration_rows)
    bands = pd.concat(band_parts, ignore_index=True)
    confusion = pd.DataFrame(confusion_rows)
    intervals = pd.concat(interval_parts, ignore_index=True)
    subgroups = pd.DataFrame(subgroup)

    complete = data[data["R5_complete_measurement_eligible"].eq(True)].copy()
    complete = complete[complete["metabolic_syndrome_strict"].notna()].copy()
    r5 = {
        "tier": "R5_complete_rule",
        "eligible_n": int(len(complete)),
        "positive_n": int(complete["metabolic_syndrome_strict"].sum()),
        "prevalence": float(complete["metabolic_syndrome_strict"].mean()),
        "status": "deterministic project-defined current measurement status",
        "performance_metric_not_reported": "The 3-of-5 rule defines this same label, so accuracy against itself would be tautological.",
    }

    predictions.to_csv(args.output_dir / "external_predictions.csv", index=False)
    calibration_summary.to_csv(args.output_dir / "external_calibration_metrics.csv", index=False)
    bands.to_csv(args.output_dir / "external_band_summary.csv", index=False)
    confusion.to_csv(args.output_dir / "external_policy_confusion.csv", index=False)
    intervals.to_csv(args.output_dir / "external_metric_intervals.csv", index=False)
    subgroups.to_csv(args.output_dir / "external_subgroup_metrics.csv", index=False)
    (args.output_dir / "external_r5_status.json").write_text(json.dumps(r5, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "version": "untouched_external_validation_v3",
        "decision_ids": ["D1", "D4", "D5", "D6", "D7", "D8", "D9", "D13", "D14"],
        "cycle": "2011-2012",
        "cohort_frozen_before_outcome_inspection": True,
        "freeze_artifact_sha256": sha256(freeze_path),
        "freeze_manifest_sha256": sha256(freeze_manifest),
        "models_calibrators_thresholds_locked_before_outcome": True,
        "post_external_tuning_performed": False,
        "evaluation_type": "one final genuinely untouched external-cycle evaluation",
        "target": "unchanged generalized deterministic recovery for R1-R3; strict complete-five label for R4",
        "model_hashes": model_hashes,
        "bootstrap_replicates": args.bootstrap,
        "limitations": [
            "A different NHANES cycle is temporal/external validation, not a new clinical population or prospective study.",
            "The outcome is cross-sectional current component status, not future disease incidence.",
            "R5 is deterministic status and cannot be evaluated against the label it defines without tautology.",
        ],
    }
    (args.output_dir / "external_validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(calibration_summary.to_string(index=False))
    print(bands.to_string(index=False))
    print(json.dumps(r5, indent=2))


if __name__ == "__main__":
    main()
