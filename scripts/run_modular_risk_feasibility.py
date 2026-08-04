#!/usr/bin/env python3
"""Run the first cycle-aware R1-R4 and M1-M3 feasibility comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.modeling import read_uid_file, select_rows_by_uid
from src.modular_risk import (
    FEASIBILITY_RANDOM_STATE,
    FIXED_THRESHOLD,
    bootstrap_metric_intervals,
    calibration_bins,
    paired_tier_auc_deltas,
    partial_clinical_definitions,
    provisional_promotion_table,
    risk_tier_definitions,
    run_partial_clinical_feasibility,
    run_risk_architecture_feasibility,
    summarize_fold_metrics,
    summarize_predictions,
    summarize_subgroups,
)
from src.risk_product import score_complete_measurement_status


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _architecture_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "architecture": "M1_tier_specific",
                "feasibility_test": "Separate fixed LR for each tier",
                "scientific_clarity": "high",
                "maintenance_complexity": "medium",
                "calibration_complexity": "one policy per tier",
                "key_risk": "predictions may jump when a user changes tiers",
            },
            {
                "architecture": "M2_missingness_aware",
                "feasibility_test": "One LR with controlled block masking and availability indicators",
                "scientific_clarity": "medium",
                "maintenance_complexity": "low",
                "calibration_complexity": "must still validate every input tier",
                "key_risk": "may learn missingness or questionnaire artifacts",
            },
            {
                "architecture": "M3_fixed_late_fusion",
                "feasibility_test": "Independent modules with predeclared equal-weight averaging",
                "scientific_clarity": "medium",
                "maintenance_complexity": "high",
                "calibration_complexity": "module and combined calibration",
                "key_risk": "uncalibrated module probabilities and unnecessary complexity",
            },
        ]
    )


def _r5_rule_audit(training: pd.DataFrame) -> dict:
    strict = training.loc[training["metabolic_syndrome_strict"].notna()].copy()
    fields = [
        "waist_flag",
        "bp_flag",
        "triglycerides_flag",
        "hdl_flag",
        "hba1c_flag",
    ]
    result = strict[fields].apply(
        lambda row: score_complete_measurement_status(row.to_dict()), axis=1
    )
    expected = strict["metabolic_syndrome_strict"].astype(int)
    return {
        "task": "R5_full_measurement_status",
        "method": "transparent rule: at least 3 of 5 observed component flags",
        "complete_measurement_n": int(len(strict)),
        "agreement_n": int(result.eq(expected).sum()),
        "agreement_rate": float(result.eq(expected).mean()),
        "official_target_changed": False,
    }


def _architecture_recommendation(summary: pd.DataFrame) -> dict:
    risk = summary[summary["task"].str.startswith(("R1", "R2", "R3"))]
    pivot = risk.pivot_table(
        index="tier", columns="architecture", values="roc_auc", aggfunc="first"
    )
    comparisons = []
    m1_within_one_point = True
    for tier, row in pivot.iterrows():
        best_architecture = str(row.idxmax())
        best_auc = float(row.max())
        m1_auc = float(row["M1_tier_specific"])
        margin = best_auc - m1_auc
        comparisons.append(
            {
                "tier": tier,
                "best_architecture": best_architecture,
                "best_auc": best_auc,
                "m1_auc": m1_auc,
                "best_minus_m1_auc": margin,
            }
        )
        m1_within_one_point &= margin <= 0.01
    return {
        "recommendation": (
            "M1_tier_specific"
            if m1_within_one_point
            else "retain feasibility status; review tier-level evidence before selecting"
        ),
        "decision_rule": (
            "Prefer M1 for course/demo clarity when its AUC is within 0.01 of the best "
            "tested architecture at every ordinary risk tier."
        ),
        "comparisons": comparisons,
        "m3_status": "feasibility only; no learned fusion layer was tuned",
    }


def run(
    data_path: Path,
    train_uid_path: Path,
    engineered_path: Path,
    output_dir: Path,
    *,
    bootstrap_replicates: int,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(data_path)
    train_uids = read_uid_file(str(train_uid_path))
    training = select_rows_by_uid(clean, train_uids)
    extension_only_features = [
        feature for feature in ENGINEERED_BEHAVIOR_FEATURES if feature not in training.columns
    ]
    engineered = pd.read_csv(
        engineered_path,
        usecols=["uid", *extension_only_features],
    )
    training = training.merge(
        engineered,
        on="uid",
        how="left",
        validate="one_to_one",
    )
    if len(training) != len(train_uids):
        raise AssertionError("Engineered behavior merge changed the frozen training cohort")

    risk_predictions = run_risk_architecture_feasibility(
        training,
        ENGINEERED_BEHAVIOR_FEATURES,
    )
    partial_predictions = run_partial_clinical_feasibility(training)
    predictions = pd.concat([risk_predictions, partial_predictions], ignore_index=True)

    summary = summarize_predictions(predictions)
    fold_metrics = summarize_fold_metrics(predictions)
    subgroups = summarize_subgroups(predictions)
    intervals = bootstrap_metric_intervals(
        predictions,
        replicates=bootstrap_replicates,
        random_state=FEASIBILITY_RANDOM_STATE,
    )
    calibration = calibration_bins(predictions)
    deltas = paired_tier_auc_deltas(
        risk_predictions,
        replicates=bootstrap_replicates,
        random_state=FEASIBILITY_RANDOM_STATE,
    )
    promotion = provisional_promotion_table(summary, intervals, subgroups)

    predictions.to_csv(output_dir / "tier_oof_predictions.csv", index=False)
    summary.to_csv(output_dir / "tier_metric_summary.csv", index=False)
    fold_metrics.to_csv(output_dir / "tier_cycle_fold_metrics.csv", index=False)
    subgroups.to_csv(output_dir / "tier_subgroup_metrics.csv", index=False)
    intervals.to_csv(output_dir / "tier_metric_intervals.csv", index=False)
    calibration.to_csv(output_dir / "tier_calibration_bins.csv", index=False)
    deltas.to_csv(output_dir / "tier_incremental_auc_deltas.csv", index=False)
    promotion.to_csv(output_dir / "tier_provisional_promotion.csv", index=False)
    _architecture_table().to_csv(
        output_dir / "architecture_feasibility_matrix.csv", index=False
    )

    tier_contract = {
        "risk_tiers": {
            key: asdict(value)
            for key, value in risk_tier_definitions(
                ENGINEERED_BEHAVIOR_FEATURES
            ).items()
        },
        "partial_clinical_tiers": {
            key: asdict(value)
            for key, value in partial_clinical_definitions().items()
        },
        "partial_clinical_development_cohort": (
            "Frozen training participants whose five target components were all truly observed"
        ),
        "blood_pressure_input_status": "blocked and excluded from R4 inputs pending team approval",
        "target_status": "unchanged",
    }
    (output_dir / "tier_contract.json").write_text(
        json.dumps(tier_contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    r5 = _r5_rule_audit(training)
    (output_dir / "r5_rule_audit.json").write_text(
        json.dumps(r5, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    architecture = _architecture_recommendation(summary)
    (output_dir / "architecture_recommendation.json").write_text(
        json.dumps(architecture, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "hypotheses": [
            "Age and sex context add screening discrimination beyond behavior.",
            "Eligible BMI adds information beyond behavior and age/sex, but must remain a separately audited body tier.",
            "Partial clinical inputs can support measurement completion when evaluated as a separate task.",
            "A missingness-aware or late-fusion architecture must show material value before displacing clearer tier-specific models.",
        ],
        "cohort": {
            "frozen_training_n": int(len(training)),
            "complete_five_component_n": int(
                training["metabolic_syndrome_strict"].notna().sum()
            ),
            "cycles": sorted(training["cycle"].astype(str).unique()),
        },
        "target": {
            "R1_R3": "metabolic_syndrome (existing generalized deterministic recovery)",
            "R4": "metabolic_syndrome_strict among five-component complete cases",
            "changed": False,
        },
        "validation": {
            "design": "leave-one-NHANES-cycle-out inside frozen training cohort",
            "legacy_holdout_loaded": False,
            "threshold": FIXED_THRESHOLD,
            "threshold_selection": "predeclared fixed threshold; no product threshold selected",
            "bootstrap_replicates": bootstrap_replicates,
            "random_seed": FEASIBILITY_RANDOM_STATE,
        },
        "model": {
            "algorithm": "logistic regression feasibility model",
            "C": 0.1,
            "class_weight": None,
            "numeric_preprocessing": "fold-fitted median imputation and standard scaling",
            "categorical_preprocessing": "fold-fitted most-frequent imputation and one-hot encoding",
        },
        "inputs": {
            str(data_path): sha256(data_path),
            str(train_uid_path): sha256(train_uid_path),
            str(engineered_path): sha256(engineered_path),
        },
        "exact_command": (
            "PYTHONPATH=. python scripts/run_modular_risk_feasibility.py "
            f"--data '{data_path}' --train-uids '{train_uid_path}' "
            f"--engineered '{engineered_path}' --output-dir '{output_dir}' "
            f"--bootstrap-replicates {bootstrap_replicates}"
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "limitations": [
            "This is contemporaneous screening, not future-disease prediction.",
            "No calibration model or product threshold was selected.",
            "M3 uses a fixed equal-weight average only; no learned fusion layer was tuned.",
            "BMI is outcome-adjacent and is evaluated only as a separately named R3 tier.",
            "Blood pressure is excluded from R4 inputs while its input policy is unresolved.",
        ],
        "failed_attempts": [
            {
                "attempt": "initial modular feasibility run",
                "failure": "four engineered features duplicated clean-data columns and pandas suffixed their names",
                "resolution": "merge only engineered fields absent from the clean training table",
                "data_or_test_exposure": "none; failure occurred before model fitting and the legacy test file was not loaded"
            },
            {
                "attempt": "second modular feasibility run",
                "failure": "M3 behavior module incorrectly required every behavior field to be complete instead of allowing fold-safe imputation",
                "resolution": "separate model-imputation eligibility from product-tier field eligibility; retain observed-BMI requirement for the body tier",
                "data_or_test_exposure": "training-cycle folds only; no legacy test file loaded"
            }
        ],
        "outputs": sorted(path.name for path in output_dir.iterdir()),
    }
    (output_dir / "modular_risk_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "metric_rows": int(len(summary)),
        "prediction_rows": int(len(predictions)),
        "architecture_recommendation": architecture["recommendation"],
        "r5_rule_agreement": r5["agreement_rate"],
        "prototype_supported_tier_n": int(
            promotion["provisional_status"].eq("SUPPORTED_FOR_PROTOTYPE").sum()
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-uids", type=Path, required=True)
    parser.add_argument("--engineered", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run(
        args.data,
        args.train_uids,
        args.engineered,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
