#!/usr/bin/env python3
"""Run the approved v3 Recommendation Engine coverage audit locally."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.recommendation_engine_v3 import (
    RECOMMENDATION_VERSION,
    load_guideline_registry,
    load_project_support,
    recommend_actions,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behavior", type=Path, required=True)
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--rf-support", type=Path, required=True)
    parser.add_argument("--guidelines", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    for path in (args.behavior, args.food, args.rf_support, args.guidelines):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite v3 recommendation output: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    behavior = pd.read_csv(args.behavior)
    food = pd.read_csv(args.food).drop(columns=["SEQN"], errors="ignore")
    cohort = behavior.merge(food, on="uid", how="left", validate="one_to_one")
    registry = load_guideline_registry(args.guidelines)
    support = load_project_support(args.rf_support)

    records = []
    for row in cohort.to_dict(orient="records"):
        result = recommend_actions(row, registry, project_support=support)
        record = {"uid": row["uid"], "cycle": row["cycle"], **result.to_dict()}
        record["safety_notes"] = " | ".join(record["safety_notes"])
        record["decision_ids"] = " | ".join(record["decision_ids"])
        records.append(record)
    outputs = pd.DataFrame(records)
    outputs.to_csv(args.output_dir / "recommendation_outputs_development.csv", index=False)

    primary = outputs["behavior_domain"].fillna("ABSTAIN").value_counts(dropna=False)
    summary = pd.DataFrame({"behavior_domain": primary.index, "participant_n": primary.values})
    summary["participant_pct"] = summary["participant_n"] / len(outputs)
    summary.to_csv(args.output_dir / "recommendation_primary_domain_summary.csv", index=False)

    coverage_rows = []
    for cycle, group in outputs.groupby("cycle", sort=True):
        coverage_rows.append({
            "cycle": cycle,
            "participant_n": len(group),
            "primary_action_n": int(group["primary_action"].notna().sum()),
            "primary_action_rate": float(group["primary_action"].notna().mean()),
            "secondary_action_n": int(group["secondary_action"].notna().sum()),
            "secondary_action_rate": float(group["secondary_action"].notna().mean()),
            "abstention_n": int(group["abstention_reason"].notna().sum()),
            "abstention_rate": float(group["abstention_reason"].notna().mean()),
        })
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(args.output_dir / "recommendation_coverage_by_cycle.csv", index=False)

    json.dump(
        {
            "recommendation_version": RECOMMENDATION_VERSION,
            "decision_ids": ["D3", "D10", "D11", "D14"],
            "cohort": "frozen training behavior extension cohort; food features available for 2017-2018 only",
            "participant_n": len(outputs),
            "food_feature_observed_participant_n": int(cohort["fruit_cup_eq_day1"].notna().sum()),
            "stable_rf_support_by_domain": support,
            "ranking": "stable project RF support, then observed gap severity, then user preference",
            "guideline_registry_version": registry["registry_version"],
            "input_hashes": {
                "behavior": sha256(args.behavior),
                "food": sha256(args.food),
                "rf_support": sha256(args.rf_support),
                "guidelines": sha256(args.guidelines),
            },
            "guards": {
                "imputed_input_action": False,
                "alcohol_start_action": False,
                "medication_action": False,
                "age_sex_race_income_bmi_direct_action": False,
                "rf_causal_direction": False,
            },
            "limitations": [
                "Development coverage audit only; not evidence that the recommendation changes an outcome.",
                "Food-pattern gaps are available for one cycle and one reliable Day 1 recall only.",
                "RF permutation support is unsigned association evidence and only ranks eligible guideline-linked gaps.",
            ],
        },
        (args.output_dir / "recommendation_run_manifest.json").open("w", encoding="utf-8"),
        indent=2,
    )


if __name__ == "__main__":
    main()
