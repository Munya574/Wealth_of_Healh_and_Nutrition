#!/usr/bin/env python3
"""Rebuild v3 thresholds after adding the post-abstention utility gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.thresholds_v3 import (
    apply_band_policy,
    bootstrap_policy_metrics,
    policy_confusion_summary,
    select_global_band_policy,
    summarize_band_assignments,
)


def run(root: Path, *, bootstrap_replicates: int) -> dict:
    calibration_dir = root / "calibration"
    threshold_dir = root / "thresholds"
    model_dir = root / "models"
    if threshold_dir.exists() or model_dir.exists():
        raise FileExistsError(
            "Preserve previous thresholds/models before running the rebuild"
        )
    threshold_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)

    predictions = pd.read_csv(calibration_dir / "nested_calibration_predictions.csv")
    selections = json.loads(
        (calibration_dir / "calibrator_selection.json").read_text(encoding="utf-8")
    )
    source_models = root / "models_attempt1_pre_post_abstention_gate"
    policies = {}
    assigned_rows = []
    candidates = []
    subgroup_rows = []
    bands = []
    confusion = []
    intervals = []
    for tier, selection in selections.items():
        policy, candidate, subgroup = select_global_band_policy(
            predictions,
            tier=tier,
            calibrator_type=selection["selected_calibrator"],
            exact_probability_supported=selection["exact_probability_supported"],
        )
        policies[tier] = policy
        selected = predictions[
            predictions["tier"].eq(tier)
            & predictions["calibrator_type"].eq(selection["selected_calibrator"])
        ].copy()
        assigned = apply_band_policy(selected, policy)
        assigned_rows.append(assigned)
        candidates.append(candidate.assign(tier=tier))
        if not subgroup.empty:
            subgroup_rows.append(subgroup.assign(tier=tier))
        bands.append(summarize_band_assignments(assigned).assign(tier=tier))
        confusion.append({"tier": tier, **policy_confusion_summary(assigned, policy)})
        intervals.append(
            bootstrap_policy_metrics(
                selected,
                policy,
                replicates=bootstrap_replicates,
            ).assign(tier=tier)
        )
        bundle = joblib.load(source_models / f"{tier}_risk_bundle.joblib")
        bundle["threshold_policy"] = policy
        joblib.dump(bundle, model_dir / f"{tier}_risk_bundle.joblib")

    pd.concat(assigned_rows, ignore_index=True).to_csv(
        threshold_dir / "banded_development_predictions.csv", index=False
    )
    pd.concat(candidates, ignore_index=True).to_csv(
        threshold_dir / "threshold_candidate_audit.csv", index=False
    )
    pd.concat(subgroup_rows, ignore_index=True).to_csv(
        threshold_dir / "subgroup_threshold_metrics.csv", index=False
    )
    pd.concat(bands, ignore_index=True).to_csv(
        threshold_dir / "band_assignment_summary.csv", index=False
    )
    pd.DataFrame(confusion).to_csv(
        threshold_dir / "policy_confusion_summary.csv", index=False
    )
    pd.concat(intervals, ignore_index=True).to_csv(
        threshold_dir / "policy_metric_intervals.csv", index=False
    )
    (threshold_dir / "threshold_policies.json").write_text(
        json.dumps(policies, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "status": "complete",
        "reason": (
            "Added a predeclared post-subgroup-abstention utility gate after the "
            "first threshold run left R2 with three High assignments and zero positives."
        ),
        "bootstrap_replicates": bootstrap_replicates,
        "policies": {
            tier: {
                "supported": policy["global_policy_supported"],
                "low": policy["low_threshold"],
                "high": policy["high_threshold"],
                "failure_reasons": policy["failure_reasons"],
                "post_abstention_gate": policy.get("post_abstention_gate"),
            }
            for tier, policy in policies.items()
        },
        "legacy_holdout_loaded": False,
        "decision_ids": ["D4", "D5", "D6", "D7", "D8", "D14"],
    }
    (root / "threshold_rebuild_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(run(args.root, bootstrap_replicates=args.bootstrap_replicates), indent=2))
