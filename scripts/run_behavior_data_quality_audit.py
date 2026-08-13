#!/usr/bin/env python3
"""Audit supplemental behavior fields and medication-sensitive labels.

The script intentionally selects frozen training UIDs before attaching or
summarizing any supplemental fields.  It never reads the frozen test UID file
and never evaluates test outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.behavior_extensions import (
    ENGINEERED_BEHAVIOR_FEATURES,
    FULL_ACTIVITY_FEATURES,
    TWO_DAY_ACTIONABLE_FEATURES,
    build_behavior_extension_dataset,
    load_extended_activity,
    medication_augmented_target_audit,
)
from src.modeling import read_uid_file, select_rows_by_uid


ACTIVITY_COMPARISONS = {
    "vigorous_rec_min_week": "vigorous_rec_min_week_extended",
    "moderate_rec_min_week": "moderate_rec_min_week_extended",
    "sedentary_min": "sedentary_min_extended",
}


def _rate(series: pd.Series) -> float:
    return float(series.mean()) if len(series) else float("nan")


def _nullable_transition(before: pd.Series, after: pd.Series) -> pd.Series:
    before_text = before.astype("Int8").astype("string").fillna("NA")
    after_text = after.astype("Int8").astype("string").fillna("NA")
    return before_text + "->" + after_text


def _activity_agreement(
    training: pd.DataFrame,
    raw_dir: Path,
) -> pd.DataFrame:
    derived = load_extended_activity(raw_dir)
    comparison = training[["uid", *ACTIVITY_COMPARISONS]].merge(
        derived[["uid", *ACTIVITY_COMPARISONS.values()]],
        on="uid",
        how="left",
        validate="one_to_one",
    )
    rows = []
    for existing_column, derived_column in ACTIVITY_COMPARISONS.items():
        both = comparison[existing_column].notna() & comparison[derived_column].notna()
        difference = (
            comparison.loc[both, existing_column]
            - comparison.loc[both, derived_column]
        ).abs()
        rows.append(
            {
                "existing_column": existing_column,
                "derived_column": derived_column,
                "training_n": int(len(comparison)),
                "both_observed_n": int(both.sum()),
                "exact_or_tolerance_match_n": int(difference.le(1e-9).sum()),
                "mismatch_n": int(difference.gt(1e-9).sum()),
                "max_absolute_difference": (
                    float(difference.max()) if len(difference) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def run_audit(
    data_path: Path,
    raw_dir: Path,
    train_uid_path: Path,
    output_dir: Path,
) -> dict:
    clean = pd.read_csv(data_path)
    train_uids = read_uid_file(str(train_uid_path))
    training = select_rows_by_uid(clean, train_uids)
    if training["metabolic_syndrome"].isna().any():
        raise ValueError("Frozen training rows contain missing primary targets")

    activity_agreement = _activity_agreement(training, raw_dir)
    if activity_agreement["mismatch_n"].sum() != 0:
        raise AssertionError(
            "Independently rederived recreation/sedentary fields disagree with "
            "the Phase 1 clean data"
        )

    extended = build_behavior_extension_dataset(training, raw_dir)
    if extended["uid"].tolist() != train_uids["uid"].tolist():
        raise AssertionError("Supplemental joins changed frozen training UID order")
    if len(extended) != len(training) or extended["uid"].duplicated().any():
        raise AssertionError("Supplemental joins changed the training cohort")

    target_audit = medication_augmented_target_audit(extended)
    original_match = (
        target_audit["original_primary"].astype("Int8")
        == extended["metabolic_syndrome"].astype("Int8")
    ).fillna(False)
    if not original_match.all():
        raise AssertionError(
            "Recomputed generalized target does not reproduce the frozen training label"
        )
    target_audit["primary_transition"] = _nullable_transition(
        target_audit["original_primary"],
        target_audit["medication_augmented_primary"],
    )
    target_audit["strict_transition"] = _nullable_transition(
        target_audit["original_strict"],
        target_audit["medication_augmented_strict"],
    )
    target_audit = target_audit.merge(
        extended[["uid", "cycle", "age", "sex", "label_basis"]],
        on="uid",
        how="left",
        validate="one_to_one",
    )
    target_audit["primary_changed"] = (
        target_audit["primary_transition"].str.split("->").str[0]
        != target_audit["primary_transition"].str.split("->").str[1]
    )
    target_audit["strict_changed"] = (
        target_audit["strict_transition"].str.split("->").str[0]
        != target_audit["strict_transition"].str.split("->").str[1]
    )

    transition_counts = pd.concat(
        [
            target_audit["primary_transition"]
            .value_counts(dropna=False)
            .rename_axis("transition")
            .rename("n")
            .reset_index()
            .assign(target_definition="primary"),
            target_audit["strict_transition"]
            .value_counts(dropna=False)
            .rename_axis("transition")
            .rename("n")
            .reset_index()
            .assign(target_definition="strict"),
        ],
        ignore_index=True,
    )[["target_definition", "transition", "n"]]

    audit_fields = list(
        dict.fromkeys(
            [
                "day2_recall_reliable",
                "diet_days_n",
                "bp_medication_current",
                "diabetes_medication_current",
                "cholesterol_medication_proxy",
                "current_smoker",
                "alcohol_drinks_per_drinking_day",
                "alcohol_drinking_days_per_year",
                "estimated_drinks_per_week",
                "alcohol_abstinent_past_year",
                *TWO_DAY_ACTIONABLE_FEATURES,
                *FULL_ACTIVITY_FEATURES,
                *ENGINEERED_BEHAVIOR_FEATURES,
            ]
        )
    )
    missingness = pd.DataFrame(
        {
            "field": audit_fields,
            "observed_n": [int(extended[field].notna().sum()) for field in audit_fields],
            "missing_n": [int(extended[field].isna().sum()) for field in audit_fields],
            "missing_rate": [float(extended[field].isna().mean()) for field in audit_fields],
        }
    ).sort_values(["missing_rate", "field"], ascending=[False, True])

    cycle_rows = []
    for cycle, group in extended.groupby("cycle", sort=True):
        audit_group = target_audit.set_index("uid").loc[group["uid"]]
        cycle_rows.append(
            {
                "cycle": cycle,
                "training_n": int(len(group)),
                "day2_reliable_n": int(group["day2_recall_reliable"].eq(True).sum()),
                "day2_reliable_rate": _rate(group["day2_recall_reliable"].eq(True)),
                "current_smoker_observed_rate": _rate(group["current_smoker"].notna()),
                "bp_medication_positive_n": int(group["bp_medication_current"].eq(1).sum()),
                "diabetes_medication_positive_n": int(
                    group["diabetes_medication_current"].eq(1).sum()
                ),
                "primary_target_changed_n": int(audit_group["primary_changed"].sum()),
                "strict_target_changed_n": int(audit_group["strict_changed"].sum()),
            }
        )
    cycle_coverage = pd.DataFrame(cycle_rows)

    summary = {
        "scope": "frozen training participants only; frozen test outcomes not loaded",
        "training_n": int(len(extended)),
        "supplemental_join_preserved_training_n": bool(len(extended) == len(training)),
        "supplemental_join_preserved_uid_order": bool(
            extended["uid"].tolist() == train_uids["uid"].tolist()
        ),
        "day2_reliable_n": int(extended["day2_recall_reliable"].eq(True).sum()),
        "day2_reliable_rate": _rate(extended["day2_recall_reliable"].eq(True)),
        "two_reliable_diet_days_n": int(extended["diet_days_n"].eq(2).sum()),
        "two_reliable_diet_days_rate": _rate(extended["diet_days_n"].eq(2)),
        "current_smoker_observed_n": int(extended["current_smoker"].notna().sum()),
        "current_smoker_observed_rate": _rate(extended["current_smoker"].notna()),
        "harmonized_alcohol_observed_n": int(
            extended["estimated_drinks_per_week"].notna().sum()
        ),
        "harmonized_alcohol_observed_rate": _rate(
            extended["estimated_drinks_per_week"].notna()
        ),
        "past_year_abstinent_n": int(
            extended["alcohol_abstinent_past_year"].eq(1).sum()
        ),
        "alcohol_skip_patterns_recovered_n": int(
            (
                extended["avg_drinks_per_day"].isna()
                & extended["estimated_drinks_per_week"].notna()
            ).sum()
        ),
        "primary_target_changed_n": int(target_audit["primary_changed"].sum()),
        "primary_target_changed_rate": _rate(target_audit["primary_changed"]),
        "strict_target_changed_n": int(target_audit["strict_changed"].sum()),
        "strict_target_changed_rate": _rate(target_audit["strict_changed"]),
        "primary_0_to_1_n": int(
            target_audit["primary_transition"].eq("0->1").sum()
        ),
        "primary_na_to_1_n": int(
            target_audit["primary_transition"].eq("NA->1").sum()
        ),
        "primary_na_to_0_n": int(
            target_audit["primary_transition"].eq("NA->0").sum()
        ),
        "primary_0_to_na_n": int(
            target_audit["primary_transition"].eq("0->NA").sum()
        ),
        "activity_rederivation_mismatch_n": int(
            activity_agreement["mismatch_n"].sum()
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    extended.to_csv(output_dir / "training_behavior_extensions.csv", index=False)
    target_audit.to_csv(output_dir / "target_medication_audit_rows.csv", index=False)
    transition_counts.to_csv(output_dir / "target_transition_counts.csv", index=False)
    missingness.to_csv(output_dir / "supplemental_missingness.csv", index=False)
    cycle_coverage.to_csv(output_dir / "cycle_coverage.csv", index=False)
    activity_agreement.to_csv(output_dir / "activity_rederivation_agreement.csv", index=False)
    with (output_dir / "audit_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--train-uids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_audit(
        args.data,
        args.raw_dir,
        args.train_uids,
        args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
