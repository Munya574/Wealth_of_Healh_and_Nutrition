"""Create decision-ready summaries from completed feature-ablation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_ablation import (
    classification_metrics,
    paired_bootstrap_deltas,
)
from src.modeling import select_balanced_threshold, threshold_metrics


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ablation-dir", required=True)
    parser.add_argument("--driver-dir", required=True)
    parser.add_argument("--lean-dir", required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ablation_dir = Path(args.ablation_dir)
    driver_dir = Path(args.driver_dir)
    lean_dir = Path(args.lean_dir)

    participant_predictions = pd.read_csv(
        ablation_dir / "participant_mean_oof_predictions.csv"
    )
    dataset = pd.read_csv(
        args.data,
        usecols=["uid", "metabolic_syndrome_strict", "label_basis"],
    )
    joined = participant_predictions.merge(
        dataset,
        on="uid",
        how="left",
        validate="many_to_one",
    )

    threshold_rows: list[dict] = []
    threshold_metric_rows: list[dict] = []
    for feature_set, feature_rows in participant_predictions.groupby("feature_set"):
        curve = threshold_metrics(feature_rows["y_true"], feature_rows["y_prob"])
        selected_threshold, selected = select_balanced_threshold(curve)
        threshold_rows.append(
            {
                "feature_set": feature_set,
                "threshold": selected_threshold,
                **{
                    key: selected[key]
                    for key in [
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "predicted_positive_rate",
                    ]
                },
            }
        )
        for subgroup_value, subgroup in feature_rows.groupby(
            "age_group",
            observed=True,
        ):
            threshold_metric_rows.append(
                {
                    "feature_set": feature_set,
                    "subgroup": "age_group",
                    "subgroup_value": subgroup_value,
                    "threshold": selected_threshold,
                    **classification_metrics(
                        subgroup["y_true"],
                        subgroup["y_prob"],
                        threshold=selected_threshold,
                    ),
                }
            )

    thresholds = pd.DataFrame(threshold_rows)
    thresholded_subgroups = pd.DataFrame(threshold_metric_rows)
    thresholds.to_csv(ablation_dir / "selected_oof_thresholds.csv", index=False)
    thresholded_subgroups.to_csv(
        ablation_dir / "thresholded_age_metrics.csv",
        index=False,
    )

    gap_rows = []
    for feature_set, feature_rows in thresholded_subgroups.groupby("feature_set"):
        gap_rows.append(
            {
                "feature_set": feature_set,
                "age_recall_gap": (
                    feature_rows["recall"].max() - feature_rows["recall"].min()
                ),
                "age_specificity_gap": (
                    feature_rows["specificity"].max()
                    - feature_rows["specificity"].min()
                ),
                "age_balanced_accuracy_gap": (
                    feature_rows["balanced_accuracy"].max()
                    - feature_rows["balanced_accuracy"].min()
                ),
            }
        )
    subgroup_gaps = pd.DataFrame(gap_rows)
    subgroup_gaps.to_csv(ablation_dir / "thresholded_age_gaps.csv", index=False)

    strict_rows = []
    strict = joined.loc[joined["metabolic_syndrome_strict"].notna()].copy()
    for feature_set, feature_rows in strict.groupby("feature_set"):
        strict_rows.append(
            {
                "feature_set": feature_set,
                "cohort": "all five target components observed",
                **classification_metrics(
                    feature_rows["y_true"],
                    feature_rows["y_prob"],
                ),
            }
        )
    strict_metrics = pd.DataFrame(strict_rows)
    strict_metrics.to_csv(ablation_dir / "strict_cohort_metrics.csv", index=False)

    driver_predictions = pd.read_csv(
        driver_dir / "driver_participant_mean_oof_predictions.csv"
    )
    vigorous_comparison = driver_predictions.loc[
        driver_predictions["feature_set"].isin(
            ["core_plus_vigorous", "behavior_extended"]
        )
    ]
    extended_vs_vigorous = paired_bootstrap_deltas(
        vigorous_comparison,
        baseline="core_plus_vigorous",
        n_bootstrap=args.bootstrap_repeats,
    )
    extended_vs_vigorous.to_csv(
        driver_dir / "extended_vs_vigorous_bootstrap.csv",
        index=False,
    )

    main_metrics = pd.read_csv(ablation_dir / "participant_metrics.csv")
    overall = main_metrics.loc[main_metrics["subgroup"].eq("overall")].set_index(
        "feature_set"
    )
    age_metrics = main_metrics.loc[main_metrics["subgroup"].eq("age_group")]
    age_pivot = age_metrics.pivot(
        index="feature_set",
        columns="subgroup_value",
        values="roc_auc",
    )
    paired = pd.read_csv(ablation_dir / "paired_bootstrap_deltas.csv")

    auc_delta = paired.loc[
        paired["candidate"].eq("behavior_extended")
        & paired["metric"].eq("roc_auc")
    ].iloc[0]
    pr_delta = paired.loc[
        paired["candidate"].eq("behavior_extended")
        & paired["metric"].eq("pr_auc")
    ].iloc[0]
    age_deltas = (
        age_pivot.loc["behavior_extended"] - age_pivot.loc["behavior_core"]
    )
    qualifies = bool(
        auc_delta["delta"] >= 0.01
        and auc_delta["lower_95"] > 0
        and pr_delta["delta"] >= 0
        and age_deltas.min() >= -0.02
    )

    lean_metrics = pd.read_csv(lean_dir / "lean_participant_metrics.csv")
    lean_overall = lean_metrics.loc[lean_metrics["subgroup"].eq("overall")].set_index(
        "feature_set"
    )
    age_sex_gap = subgroup_gaps.set_index("feature_set").loc[
        "behavior_extended_age_sex",
        "age_recall_gap",
    ]
    extended_gap = subgroup_gaps.set_index("feature_set").loc[
        "behavior_extended",
        "age_recall_gap",
    ]

    decision = {
        "question": "Should the current behavior-core Random Forest be replaced?",
        "training_only_evidence": {
            "behavior_core_roc_auc": float(
                overall.loc["behavior_core", "roc_auc"]
            ),
            "behavior_extended_roc_auc": float(
                overall.loc["behavior_extended", "roc_auc"]
            ),
            "behavior_extended_roc_auc_delta": float(auc_delta["delta"]),
            "behavior_extended_roc_auc_delta_95": [
                float(auc_delta["lower_95"]),
                float(auc_delta["upper_95"]),
            ],
            "behavior_extended_pr_auc_delta": float(pr_delta["delta"]),
            "behavior_extended_age_group_auc_deltas": {
                key: float(value) for key, value in age_deltas.items()
            },
            "lean_vigorous_alcohol_roc_auc": float(
                lean_overall.loc[
                    "behavior_plus_vigorous_alcohol",
                    "roc_auc",
                ]
            ),
            "context_age_sex_roc_auc": float(
                overall.loc["behavior_extended_age_sex", "roc_auc"]
            ),
            "bmi_proxy_roc_auc": float(
                overall.loc[
                    "behavior_extended_age_sex_bmi_proxy",
                    "roc_auc",
                ]
            ),
            "behavior_extended_age_recall_gap_at_selected_threshold": float(
                extended_gap
            ),
            "context_age_sex_age_recall_gap_at_selected_threshold": float(
                age_sex_gap
            ),
        },
        "predeclared_behavior_extended_policy_passed": qualifies,
        "recommendation": {
            "current_validated_model": (
                "Keep unchanged as the official already-tested model."
            ),
            "next_candidate": (
                "Create a separately versioned behavior-extended RF candidate "
                "using the four already-declared optional behavior features."
            ),
            "formal_replacement_now": False,
            "why_not_yet": (
                "The frozen test has already been opened. Post-test feature "
                "selection cannot be presented as a new unbiased final-test "
                "result; use an untouched survey cycle or other new evaluation "
                "cohort before formal replacement."
            ),
            "age_sex_model": (
                "Retain only as a separately named context-enhanced research "
                "model. Its global threshold produces a very large age recall "
                "gap even though its overall AUC is higher."
            ),
            "bmi_proxy_model": (
                "Do not use as the primary lifestyle model. Treat its high AUC "
                "as a proxy/ceiling sensitivity result because BMI is closely "
                "related to the waist component of the target."
            ),
        },
        "frozen_test_status": "not loaded or evaluated in this experiment",
    }
    (ablation_dir / "decision_summary.json").write_text(
        json.dumps(json_ready(decision), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(decision), indent=2))


if __name__ == "__main__":
    main()
