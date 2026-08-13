#!/usr/bin/env python3
"""Create the versioned data-block, leakage, and cohort inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd
import sklearn

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.modeling import read_uid_file, select_rows_by_uid
from src.risk_product import (
    CONNECTOR_SCHEMA_VERSION,
    DATA_BLOCK_VERSION,
    PROTOTYPE_VERSION,
    RISK_MODEL_VERSION,
    SPLIT_VERSION,
    TIER_VERSION,
    VALIDATION_VERSION,
    build_feature_inventory,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    data_path: Path,
    train_uid_path: Path,
    engineered_path: Path,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(data_path)
    train_uids = read_uid_file(str(train_uid_path))
    training = select_rows_by_uid(clean, train_uids)
    engineered = pd.read_csv(
        engineered_path,
        usecols=["uid", *ENGINEERED_BEHAVIOR_FEATURES],
    )
    if engineered["uid"].duplicated().any():
        raise ValueError("Engineered behavior file contains duplicate UIDs")
    engineered = train_uids.merge(
        engineered,
        on="uid",
        how="left",
        validate="one_to_one",
    )
    if engineered["uid"].tolist() != train_uids["uid"].tolist():
        raise AssertionError("Engineered behavior rows do not match frozen training order")

    inventory = build_feature_inventory([training, engineered.drop(columns="uid")])
    inventory.to_csv(output_dir / "feature_to_block_leakage_inventory.csv", index=False)

    summary = (
        inventory.groupby(
            ["data_block", "candidate_product_tier", "leakage_classification"],
            dropna=False,
        )
        .agg(
            feature_n=("feature_name", "size"),
            mean_missing_rate=("missing_rate", "mean"),
            max_missing_rate=("missing_rate", "max"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "data_block_summary.csv", index=False)

    strict = training["metabolic_syndrome_strict"].notna()
    cohort = {
        "grain": "one adult NHANES participant per uid",
        "training_n": int(len(training)),
        "training_positive_n": int(training["metabolic_syndrome"].sum()),
        "training_positive_prevalence": float(training["metabolic_syndrome"].mean()),
        "complete_five_component_n": int(strict.sum()),
        "complete_five_component_positive_n": int(
            training.loc[strict, "metabolic_syndrome_strict"].sum()
        ),
        "complete_five_component_prevalence": float(
            training.loc[strict, "metabolic_syndrome_strict"].mean()
        ),
        "bmi_observed_n": int(training["bmi"].notna().sum()),
        "bmi_missing_rate": float(training["bmi"].isna().mean()),
        "cycle_counts": {
            str(key): int(value)
            for key, value in training["cycle"].value_counts().sort_index().items()
        },
        "label_basis_counts": {
            str(key): int(value)
            for key, value in training["label_basis"].value_counts().items()
        },
        "test_uid_file_loaded": False,
    }
    (output_dir / "cohort_summary.json").write_text(
        json.dumps(cohort, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "hypothesis": "Optional data blocks can be evaluated without mixing target reconstruction and behavior-risk tasks.",
        "versions": {
            "data_blocks": DATA_BLOCK_VERSION,
            "tiers": TIER_VERSION,
            "risk_models": RISK_MODEL_VERSION,
            "splits": SPLIT_VERSION,
            "validation": VALIDATION_VERSION,
            "prototype": PROTOTYPE_VERSION,
            "connector_schema": CONNECTOR_SCHEMA_VERSION,
        },
        "inputs": {
            str(data_path): sha256(data_path),
            str(train_uid_path): sha256(train_uid_path),
            str(engineered_path): sha256(engineered_path),
        },
        "exact_command": (
            "PYTHONPATH=. python scripts/audit_risk_data_blocks.py "
            f"--data '{data_path}' --train-uids '{train_uid_path}' "
            f"--engineered '{engineered_path}' --output-dir '{output_dir}'"
        ),
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "outputs": [
            "feature_to_block_leakage_inventory.csv",
            "data_block_summary.csv",
            "cohort_summary.json",
        ],
    }
    (output_dir / "inventory_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return cohort


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-uids", type=Path, required=True)
    parser.add_argument("--engineered", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run(args.data, args.train_uids, args.engineered, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
