#!/usr/bin/env python3
"""Run approved nested M1 calibration and global-band development policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.calibration_v3 import (
    CALIBRATION_VERSION,
    MODEL_VERSION,
    bootstrap_calibration_intervals,
    calibration_bins,
    fit_final_tier_bundle,
    nested_cross_fitted_tier,
    select_calibrator,
    selected_prediction_rows,
    summarize_calibration_stability,
    summarize_calibrators,
)
from src.modeling import read_uid_file, select_rows_by_uid
from src.modular_risk import partial_clinical_definitions, risk_tier_definitions
from src.thresholds_v3 import (
    THRESHOLD_POLICY_VERSION,
    apply_band_policy,
    bootstrap_policy_metrics,
    policy_confusion_summary,
    select_global_band_policy,
    summarize_band_assignments,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_training(data: Path, train_uids: Path, engineered: Path) -> pd.DataFrame:
    clean = pd.read_csv(data)
    uids = read_uid_file(str(train_uids))
    training = select_rows_by_uid(clean, uids)
    extension_only = [
        feature for feature in ENGINEERED_BEHAVIOR_FEATURES if feature not in training.columns
    ]
    extra = pd.read_csv(engineered, usecols=["uid", *extension_only])
    training = training.merge(extra, on="uid", how="left", validate="one_to_one")
    if len(training) != len(uids):
        raise AssertionError("Behavior extension merge changed frozen training cohort")
    return training


def save_calibration_plots(bins: pd.DataFrame, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for tier, group in bins.groupby("tier", sort=True):
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#80868b", label="Ideal")
        for calibrator, values in group.groupby("calibrator_type", sort=True):
            ax.plot(
                values["mean_predicted"],
                values["fraction_positive"],
                marker="o",
                linewidth=1.8,
                label=calibrator,
            )
        ax.set(
            title=f"{tier}: nested outer-cycle calibration",
            xlabel="Mean predicted score",
            ylabel="Observed positive fraction",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.grid(alpha=0.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        path = output_dir / f"{tier}_calibration.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(path.name)
    return outputs


def run(args: argparse.Namespace) -> dict:
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    calibration_dir = output / "calibration"
    threshold_dir = output / "thresholds"
    model_dir = output / "models"
    figure_dir = output / "figures" / "calibration"
    for path in (calibration_dir, threshold_dir, model_dir, figure_dir):
        path.mkdir(parents=True, exist_ok=True)

    training = load_training(args.data, args.train_uids, args.engineered)
    definitions = {
        **risk_tier_definitions(ENGINEERED_BEHAVIOR_FEATURES),
        **partial_clinical_definitions(),
    }
    predictions = []
    for tier, definition in definitions.items():
        target = (
            "metabolic_syndrome_strict"
            if tier.startswith("D")
            else "metabolic_syndrome"
        )
        predictions.append(
            nested_cross_fitted_tier(training, definition, target_column=target)
        )
    long_predictions = pd.concat(predictions, ignore_index=True)
    summary = summarize_calibrators(long_predictions)
    stability = summarize_calibration_stability(long_predictions)
    bins = calibration_bins(long_predictions)
    intervals = bootstrap_calibration_intervals(
        long_predictions,
        replicates=args.bootstrap_replicates,
    )

    selections = {}
    for tier, tier_summary in summary.groupby("tier", sort=True):
        selection = select_calibrator(
            tier_summary,
            stability[stability["tier"].eq(tier)],
        )
        selection.update(
            {
                "tier": tier,
                "model_version": MODEL_VERSION,
                "calibration_version": CALIBRATION_VERSION,
                "legacy_holdout_loaded": False,
            }
        )
        selections[tier] = selection
    selected = selected_prediction_rows(long_predictions, selections)

    long_predictions.to_csv(calibration_dir / "nested_calibration_predictions.csv", index=False)
    selected.to_csv(calibration_dir / "selected_calibrated_oof_predictions.csv", index=False)
    summary.to_csv(calibration_dir / "calibrator_metric_summary.csv", index=False)
    stability.to_csv(calibration_dir / "calibrator_stability_metrics.csv", index=False)
    bins.to_csv(calibration_dir / "calibration_bins.csv", index=False)
    intervals.to_csv(calibration_dir / "calibration_metric_intervals.csv", index=False)
    (calibration_dir / "calibrator_selection.json").write_text(
        json.dumps(selections, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    plot_names = save_calibration_plots(bins, figure_dir)

    policies = {}
    policy_predictions = []
    policy_candidates = []
    subgroup_tables = []
    band_summaries = []
    confusion_rows = []
    policy_intervals = []
    for tier, selection in selections.items():
        policy, candidates, subgroups = select_global_band_policy(
            long_predictions,
            tier=tier,
            calibrator_type=selection["selected_calibrator"],
            exact_probability_supported=selection["exact_probability_supported"],
        )
        policies[tier] = policy
        tier_predictions = selected[selected["tier"].eq(tier)].copy()
        assigned = apply_band_policy(tier_predictions, policy)
        policy_predictions.append(assigned)
        policy_candidates.append(candidates.assign(tier=tier))
        if not subgroups.empty:
            subgroup_tables.append(subgroups.assign(tier=tier))
        band_summaries.append(summarize_band_assignments(assigned).assign(tier=tier))
        confusion_rows.append({"tier": tier, **policy_confusion_summary(assigned, policy)})
        policy_intervals.append(
            bootstrap_policy_metrics(
                tier_predictions,
                policy,
                replicates=args.bootstrap_replicates,
            ).assign(tier=tier)
        )
        target = (
            "metabolic_syndrome_strict"
            if tier.startswith("D")
            else "metabolic_syndrome"
        )
        bundle = fit_final_tier_bundle(
            training,
            definitions[tier],
            target_column=target,
            calibrator_type=selection["selected_calibrator"],
        )
        bundle["threshold_policy"] = policy
        joblib.dump(bundle, model_dir / f"{tier}_risk_bundle.joblib")

    pd.concat(policy_predictions, ignore_index=True).to_csv(
        threshold_dir / "banded_development_predictions.csv", index=False
    )
    pd.concat(policy_candidates, ignore_index=True).to_csv(
        threshold_dir / "threshold_candidate_audit.csv", index=False
    )
    (
        pd.concat(subgroup_tables, ignore_index=True)
        if subgroup_tables
        else pd.DataFrame()
    ).to_csv(threshold_dir / "subgroup_threshold_metrics.csv", index=False)
    pd.concat(band_summaries, ignore_index=True).to_csv(
        threshold_dir / "band_assignment_summary.csv", index=False
    )
    pd.DataFrame(confusion_rows).to_csv(
        threshold_dir / "policy_confusion_summary.csv", index=False
    )
    pd.concat(policy_intervals, ignore_index=True).to_csv(
        threshold_dir / "policy_metric_intervals.csv", index=False
    )
    (threshold_dir / "threshold_policies.json").write_text(
        json.dumps(policies, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    manifest = {
        "run_label": "calibration-development and threshold-development",
        "architecture": "M1 tier-specific",
        "decision_ids": ["D1", "D4", "D5", "D6", "D7", "D8", "D9", "D13", "D14"],
        "cohort": {
            "frozen_training_n": int(len(training)),
            "cycles": sorted(training["cycle"].astype(str).unique()),
            "complete_five_component_n": int(training["metabolic_syndrome_strict"].notna().sum()),
        },
        "target": {
            "R1_R3": "existing generalized deterministic recovery; unchanged",
            "R4": "strict complete-five-component status",
            "R5": "not calibrated; deterministic rule",
        },
        "validation": {
            "outer": "leave-one-NHANES-cycle-out",
            "inner": "leave-one-cycle-out within the two outer-training cycles",
            "legacy_holdout_loaded": False,
            "bootstrap_replicates": args.bootstrap_replicates,
            "random_seed": 20260803,
        },
        "model": {
            "version": MODEL_VERSION,
            "algorithm": "fixed Logistic Regression",
            "C": 0.1,
            "numeric_preprocessing": "training-fold median imputation and standard scaling",
            "categorical_preprocessing": "training-fold most-frequent imputation and one-hot encoding",
        },
        "calibration": {
            "version": CALIBRATION_VERSION,
            "candidates": ["uncalibrated", "sigmoid", "isotonic"],
            "selection": "Brier, log loss, ECE, slope/intercept, stability, AUC guard, sigmoid preference",
        },
        "threshold": {
            "version": THRESHOLD_POLICY_VERSION,
            "source": "selected calibrated cross-fitted development predictions only",
            "legacy_0_50_used": False,
            "age_specific_thresholds_used": False,
        },
        "inputs": {
            str(args.data.resolve()): sha256(args.data.resolve()),
            str(args.train_uids.resolve()): sha256(args.train_uids.resolve()),
            str(args.engineered.resolve()): sha256(args.engineered.resolve()),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "selected_calibrators": {
            tier: value["selected_calibrator"] for tier, value in selections.items()
        },
        "policy_status": {
            tier: {
                "supported": value["global_policy_supported"],
                "low": value["low_threshold"],
                "high": value["high_threshold"],
                "failure_reasons": value["failure_reasons"],
                "subgroup_restrictions": value["subgroup_restrictions"],
            }
            for tier, value in policies.items()
        },
        "plot_files": plot_names,
        "exact_command": (
            "PYTHONPATH=. python scripts/run_calibration_threshold_v3.py "
            f"--data '{args.data.resolve()}' --train-uids '{args.train_uids.resolve()}' "
            f"--engineered '{args.engineered.resolve()}' --output-dir '{output}' "
            f"--bootstrap-replicates {args.bootstrap_replicates}"
        ),
    }
    (output / "calibration_threshold_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "tier_count": len(definitions),
        "calibration_prediction_rows": int(len(long_predictions)),
        "selected_calibrators": manifest["selected_calibrators"],
        "policy_status": manifest["policy_status"],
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
    result = run(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
