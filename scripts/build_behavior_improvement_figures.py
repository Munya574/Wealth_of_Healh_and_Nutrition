#!/usr/bin/env python3
"""Build report figures from the finalized local behavior-improvement outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "navy": "#17324D",
    "blue": "#2E6F9E",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "orange": "#F4A261",
    "red": "#D65A4A",
    "gray": "#667085",
    "light": "#E9EEF3",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D0D5DD",
            "axes.labelcolor": "#344054",
            "xtick.color": "#475467",
            "ytick.color": "#475467",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
        }
    )


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build(base: Path, validation: Path, output: Path) -> None:
    _style()
    output.mkdir(parents=True, exist_ok=True)

    feature_metrics = pd.read_csv(base / "rf_feature_set_participant_metrics.csv")
    feature_metrics = feature_metrics.loc[feature_metrics["subgroup"].eq("overall")]
    feature_order = [
        "current_actionable_14",
        "two_day_actionable_14",
        "full_activity_17",
        "engineered_behavior_23",
    ]
    labels = ["Current 14", "Two-day diet", "Full activity", "Engineered 23"]
    values = [
        float(feature_metrics.loc[feature_metrics["feature_set"].eq(name), "roc_auc"].iloc[0])
        for name in feature_order
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    bars = ax.barh(
        labels,
        values,
        color=[COLORS["gray"], COLORS["blue"], COLORS["teal"], COLORS["gold"]],
    )
    ax.set_xlim(0.50, 0.70)
    ax.set_xlabel("Participant-level repeated-CV ROC-AUC")
    ax.set_title("Behavior measurement improvements increased training-only discrimination")
    ax.grid(axis="x", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 0.001, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    _save(fig, output / "behavior_feature_ablation_auc.png")

    algorithm = pd.read_csv(base / "nested_algorithm_summary.csv")
    intervals = pd.read_csv(base / "nested_algorithm_metric_intervals.csv")
    intervals = intervals.loc[intervals["metric"].eq("roc_auc")]
    algorithm = algorithm.merge(
        intervals[["model", "lower", "upper"]], on="model", validate="one_to_one"
    ).sort_values("roc_auc")
    display = {
        "random_forest": "Random Forest",
        "extra_trees": "Extra Trees",
        "hist_gradient_boosting": "Hist. Gradient Boosting",
        "logistic_regression": "Logistic Regression",
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    y = np.arange(len(algorithm))
    ax.errorbar(
        algorithm["roc_auc"],
        y,
        xerr=np.vstack(
            [
                algorithm["roc_auc"] - algorithm["lower"],
                algorithm["upper"] - algorithm["roc_auc"],
            ]
        ),
        fmt="o",
        color=COLORS["navy"],
        ecolor=COLORS["blue"],
        capsize=4,
    )
    ax.set_yticks(y, [display[name] for name in algorithm["model"]])
    ax.set_xlim(0.50, 0.70)
    ax.set_xlabel("Nested OOF ROC-AUC with 95% participant bootstrap interval")
    ax.set_title("A more complex algorithm did not outperform Random Forest")
    ax.grid(axis="x", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output / "behavior_algorithm_auc.png")

    components = pd.read_csv(base / "component_oof_metrics.csv").sort_values("roc_auc")
    component_labels = (
        components["variant"]
        .str.replace("component_", "", regex=False)
        .str.replace("_flag", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    bars = ax.barh(component_labels, components["roc_auc"], color=COLORS["teal"])
    ax.axvline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1)
    ax.set_xlim(0.50, 0.72)
    ax.set_xlabel("Training-only OOF ROC-AUC")
    ax.set_title("Triglycerides is the least behavior-predictable syndrome component")
    ax.grid(axis="x", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, components["roc_auc"]):
        ax.text(value + 0.003, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    _save(fig, output / "behavior_component_auc.png")

    importance = pd.read_csv(base / "selected_model_permutation_stability.csv")
    importance = importance.head(12).sort_values("importance_mean")
    feature_labels = importance["feature"].str.replace("_", " ", regex=False)
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.barh(
        feature_labels,
        importance["importance_mean"],
        xerr=importance["importance_between_fold_std"],
        color=np.where(importance["stable_top_feature"], COLORS["teal"], COLORS["light"]),
        ecolor=COLORS["gray"],
        capsize=3,
    )
    ax.axvline(0, color=COLORS["gray"], linewidth=0.8)
    ax.set_xlabel("Mean held-out ROC-AUC decrease after permutation")
    ax.set_title("Stable predictive importance is concentrated in a few behavior fields")
    ax.grid(axis="x", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output / "behavior_permutation_importance.png")

    subgroups = pd.read_csv(validation / "behavior_model_test_subgroups.csv")
    ages = subgroups.loc[subgroups["group"].eq("age_group")].copy()
    age_order = ["20-39", "40-59", "60+"]
    ages["value"] = pd.Categorical(ages["value"], categories=age_order, ordered=True)
    ages = ages.sort_values("value")
    x = np.arange(len(ages))
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    width = 0.24
    ax.bar(x - width, ages["roc_auc"], width, label="ROC-AUC", color=COLORS["navy"])
    ax.bar(x, ages["recall"], width, label="Recall", color=COLORS["teal"])
    ax.bar(x + width, ages["specificity"], width, label="Specificity", color=COLORS["gold"])
    ax.axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1)
    ax.set_xticks(x, age_order)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Metric")
    ax.set_title("The locked model does not generalize adequately to ages 20–39")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output / "behavior_test_age_performance.png")

    calibration = pd.read_csv(validation / "behavior_model_test_calibration.csv")
    fig, ax = plt.subplots(figsize=(5.8, 5.3))
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["gray"], label="Perfect calibration")
    ax.plot(
        calibration["mean_predicted"],
        calibration["fraction_positive"],
        marker="o",
        color=COLORS["blue"],
        label="Locked RF",
    )
    ax.set_xlim(0.1, 0.8)
    ax.set_ylim(0.1, 0.8)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Random Forest probabilities are systematically too high")
    ax.legend(frameon=False)
    ax.grid(color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output / "behavior_test_calibration.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args.base_dir, args.validation_dir, args.output_dir)


if __name__ == "__main__":
    main()
