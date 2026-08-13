"""Apply generalized deterministic target recovery and freeze a new split.

This script starts from the existing cleaned adult CSV because all five target
markers and the averaged blood-pressure fields are already present. It writes a
new file and never overwrites the input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.split import _reliable_diet_mask, create_shared_split
from src.target import FLAG_COLUMNS, build_metabolic_targets


TARGET_OUTPUT_COLUMNS = [
    *FLAG_COLUMNS,
    "metabolic_component_count_known",
    "metabolic_component_known_n",
    "metabolic_syndrome_strict",
    "metabolic_syndrome",
    "label_basis",
]
BALANCE_NUMERIC_COLUMNS = ["age", "income_poverty_ratio"]
BALANCE_CATEGORICAL_COLUMNS = [
    "sex",
    "race_eth",
    "education",
    "food_security_adult",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_split_balance(
    dataset: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    audit_dir: Path,
) -> tuple[float, float]:
    split_rows = {}
    for split_name, uid_frame in {"train": train, "test": test}.items():
        rows = dataset.set_index("uid").loc[uid_frame["uid"]].reset_index()
        split_rows[split_name] = rows

    overview_rows = []
    for split_name, rows in split_rows.items():
        overview_rows.append(
            {
                "split": split_name,
                "n": int(len(rows)),
                "positive_n": int(rows["metabolic_syndrome"].sum()),
                "positive_rate": float(rows["metabolic_syndrome"].mean()),
                "age_mean": float(rows["age"].mean()),
                "age_median": float(rows["age"].median()),
                "income_poverty_ratio_mean": float(rows["income_poverty_ratio"].mean()),
                "income_poverty_ratio_missing_rate": float(
                    rows["income_poverty_ratio"].isna().mean()
                ),
            }
        )
    pd.DataFrame(overview_rows).to_csv(
        audit_dir / "split_overview.csv",
        index=False,
    )

    numeric_rows = []
    for column in BALANCE_NUMERIC_COLUMNS:
        train_values = pd.to_numeric(split_rows["train"][column], errors="coerce")
        test_values = pd.to_numeric(split_rows["test"][column], errors="coerce")
        pooled_sd = np.sqrt((train_values.var() + test_values.var()) / 2)
        smd = (
            float((train_values.mean() - test_values.mean()) / pooled_sd)
            if pooled_sd and not pd.isna(pooled_sd)
            else 0.0
        )
        numeric_rows.append(
            {
                "feature": column,
                "train_mean": float(train_values.mean()),
                "test_mean": float(test_values.mean()),
                "standardized_mean_difference": smd,
                "train_missing_rate": float(train_values.isna().mean()),
                "test_missing_rate": float(test_values.isna().mean()),
            }
        )
    numeric_balance = pd.DataFrame(numeric_rows)
    numeric_balance.to_csv(audit_dir / "split_numeric_balance.csv", index=False)

    category_rows = []
    for column in BALANCE_CATEGORICAL_COLUMNS:
        train_share = (
            split_rows["train"][column]
            .astype("string")
            .fillna("<missing>")
            .value_counts(normalize=True)
        )
        test_share = (
            split_rows["test"][column]
            .astype("string")
            .fillna("<missing>")
            .value_counts(normalize=True)
        )
        for value in sorted(set(train_share.index).union(test_share.index)):
            train_proportion = float(train_share.get(value, 0.0))
            test_proportion = float(test_share.get(value, 0.0))
            category_rows.append(
                {
                    "feature": column,
                    "value": value,
                    "train_proportion": train_proportion,
                    "test_proportion": test_proportion,
                    "absolute_gap": abs(train_proportion - test_proportion),
                }
            )
    categorical_balance = pd.DataFrame(category_rows)
    categorical_balance.to_csv(
        audit_dir / "split_categorical_balance.csv",
        index=False,
    )
    return (
        float(numeric_balance["standardized_mean_difference"].abs().max()),
        float(categorical_balance["absolute_gap"].max()),
    )


def main() -> None:
    args = parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Output must differ from input; the source file is preserved")

    dataset = pd.read_csv(args.input, low_memory=False)
    rebuilt = build_metabolic_targets(dataset)
    for column in TARGET_OUTPUT_COLUMNS:
        dataset[column] = rebuilt[column]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output, index=False)
    train, test = create_shared_split(dataset, args.split_dir)

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    max_numeric_smd, max_categorical_gap = write_split_balance(
        dataset,
        train,
        test,
        args.audit_dir,
    )

    reliable = _reliable_diet_mask(dataset["diet_recall_reliable"])
    primary_known = dataset["metabolic_syndrome"].notna()
    strict_known = dataset["metabolic_syndrome_strict"].notna()
    supervised = primary_known & reliable
    audit = {
        "adult_rows": int(len(dataset)),
        "strict_label_n": int(strict_known.sum()),
        "generalized_primary_label_n": int(primary_known.sum()),
        "generalized_primary_positive_n": int(dataset["metabolic_syndrome"].eq(1).sum()),
        "generalized_primary_negative_n": int(dataset["metabolic_syndrome"].eq(0).sum()),
        "recovered_beyond_strict_n": int((primary_known & ~strict_known).sum()),
        "reliable_day1_n": int(reliable.sum()),
        "supervised_eligible_n": int(supervised.sum()),
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "train_positive_n": int(train["metabolic_syndrome"].sum()),
        "test_positive_n": int(test["metabolic_syndrome"].sum()),
        "random_state": 42,
        "test_size": 0.20,
        "max_absolute_numeric_smd": max_numeric_smd,
        "max_categorical_proportion_gap": max_categorical_gap,
        "dataset_file": args.output.name,
        "dataset_sha256": sha256_file(args.output),
        "train_uids_sha256": sha256_file(args.split_dir / "train_uids.csv"),
        "test_uids_sha256": sha256_file(args.split_dir / "test_uids.csv"),
    }
    basis = (
        dataset["label_basis"]
        .value_counts(dropna=False)
        .rename_axis("label_basis")
        .reset_index(name="n")
    )
    basis.to_csv(args.audit_dir / "generalized_label_basis_counts.csv", index=False)
    (args.audit_dir / "generalized_target_summary.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
