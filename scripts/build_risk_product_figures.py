#!/usr/bin/env python3
"""Build the decision-report figures from frozen risk-product artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "navy": "#17324D",
    "blue": "#3C78A8",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "orange": "#F4A261",
    "red": "#D65A4A",
    "gray": "#667085",
    "light": "#E9EEF3",
    "pale_blue": "#DDEBF4",
}

TIER_LABELS = {
    "A_behavior": "R1\nBehavior",
    "AB_behavior_context": "R2\n+ age/sex",
    "ABC_behavior_context_body": "R3\n+ BMI",
    "D1_waist": "R4-D1\nWaist",
    "D2_waist_hba1c": "R4-D2\n+ HbA1c",
    "D3_waist_hba1c_lipids": "R4-D3\n+ lipids",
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


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_tier_evidence(modular_dir: Path, output_dir: Path) -> None:
    summary = pd.read_csv(modular_dir / "tier_metric_summary.csv")
    intervals = pd.read_csv(modular_dir / "tier_metric_intervals.csv")
    rows = summary.loc[summary["architecture"].eq("M1_tier_specific")].copy()
    auc_ci = intervals.loc[
        intervals["architecture"].eq("M1_tier_specific")
        & intervals["metric"].eq("roc_auc"),
        ["tier", "lower_95", "upper_95"],
    ]
    rows = rows.merge(auc_ci, on="tier", validate="one_to_one")
    order = list(TIER_LABELS)
    rows["tier"] = pd.Categorical(rows["tier"], categories=order, ordered=True)
    rows = rows.sort_values("tier")

    x = np.arange(len(rows))
    y = rows["roc_auc"].to_numpy()
    errors = np.vstack([y - rows["lower_95"], rows["upper_95"] - y])
    colors = [COLORS["gray"]] + [COLORS["blue"], COLORS["teal"]] + [COLORS["gold"]] * 3
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.bar(x, y - 0.5, bottom=0.5, color=colors, width=0.68)
    ax.errorbar(x, y, yerr=errors, fmt="none", ecolor=COLORS["navy"], capsize=4, linewidth=1.3)
    ax.axhline(0.5, linestyle="--", linewidth=1, color=COLORS["gray"])
    ax.set_ylim(0.50, 0.93)
    ax.set_xticks(x, [TIER_LABELS[str(v)] for v in rows["tier"]])
    ax.set_ylabel("Cycle-aware development ROC-AUC")
    ax.set_title("More information improves discrimination, but each tier answers a different task")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    for xpos, value in zip(x, y):
        ax.text(xpos, value + 0.012, f"{value:.3f}", ha="center", fontweight="bold")
    ax.text(
        0.01,
        -0.22,
        "95% participant-bootstrap intervals. R4 uses strict five-component-complete cases; it is not directly interchangeable with R1–R3.",
        transform=ax.transAxes,
        color=COLORS["gray"],
        fontsize=9,
    )
    _save(fig, output_dir, "tier_auc_with_uncertainty")


def build_architecture_comparison(modular_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(modular_dir / "tier_metric_summary.csv")
    data = data.loc[data["tier"].isin(list(TIER_LABELS)[:3])].copy()
    tier_order = list(TIER_LABELS)[:3]
    architecture_order = ["M1_tier_specific", "M2_missingness_aware", "M3_fixed_late_fusion"]
    architecture_labels = {
        "M1_tier_specific": "M1 tier-specific",
        "M2_missingness_aware": "M2 missing-aware",
        "M3_fixed_late_fusion": "M3 late fusion",
    }
    x = np.arange(len(tier_order))
    width = 0.23
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for idx, architecture in enumerate(architecture_order):
        subset = data.loc[data["architecture"].eq(architecture)].set_index("tier")
        values = subset.loc[tier_order, "roc_auc"].to_numpy()
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            values - 0.5,
            bottom=0.5,
            width=width,
            label=architecture_labels[architecture],
            color=[COLORS["navy"], COLORS["blue"], COLORS["gold"]][idx],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.007,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.axhline(0.5, linestyle="--", linewidth=1, color=COLORS["gray"])
    ax.set_ylim(0.50, 0.88)
    ax.set_xticks(x, [TIER_LABELS[tier] for tier in tier_order])
    ax.set_ylabel("Cycle-aware development ROC-AUC")
    ax.set_title("Alternative architectures did not beat the clearer tier-specific design")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output_dir, "architecture_auc_comparison")


def build_age_subgroups(modular_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(modular_dir / "tier_subgroup_metrics.csv")
    tiers = list(TIER_LABELS)[:3]
    data = data.loc[
        data["architecture"].eq("M1_tier_specific")
        & data["subgroup_dimension"].eq("age_group")
        & data["tier"].isin(tiers)
    ].copy()
    age_order = ["20-39", "40-59", "60+"]
    x = np.arange(len(age_order))
    width = 0.23
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for idx, tier in enumerate(tiers):
        subset = data.loc[data["tier"].eq(tier)].set_index("subgroup")
        values = subset.loc[age_order, "roc_auc"].to_numpy()
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            values - 0.5,
            bottom=0.5,
            width=width,
            label=TIER_LABELS[tier].replace("\n", " "),
            color=[COLORS["gray"], COLORS["blue"], COLORS["teal"]][idx],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.007,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.axhline(0.5, linestyle="--", linewidth=1, color=COLORS["gray"])
    ax.set_ylim(0.50, 0.91)
    ax.set_xticks(x, age_order)
    ax.set_xlabel("Age group")
    ax.set_ylabel("Development ROC-AUC")
    ax.set_title("BMI improves ranking across age groups; threshold behavior still needs separate review")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output_dir, "m1_age_group_auc")


def build_food_increment(food_dir: Path, output_dir: Path) -> None:
    metrics = pd.read_csv(food_dir / "food_pattern_metric_summary.csv").set_index("model")
    delta = pd.read_csv(food_dir / "food_pattern_incremental_bootstrap.csv")
    delta = delta.loc[delta["metric"].eq("roc_auc_delta_enhanced_minus_baseline")].iloc[0]
    baseline = float(metrics.loc["behavior_baseline", "roc_auc"])
    enhanced = float(metrics.loc["behavior_plus_food_patterns", "roc_auc"])

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    bars = ax.bar(
        ["Behavior\nbaseline", "+ 8 broad FPED\nfood patterns"],
        [baseline - 0.5, enhanced - 0.5],
        bottom=0.5,
        color=[COLORS["gray"], COLORS["orange"]],
        width=0.58,
    )
    ax.set_ylim(0.50, 0.70)
    ax.set_ylabel("2017–2018 training-cycle CV ROC-AUC")
    ax.set_title("Food patterns did not improve prediction")
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, [baseline, enhanced]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", fontweight="bold")

    ax = axes[1]
    estimate = float(delta["estimate"])
    lower = float(delta["lower_95"])
    upper = float(delta["upper_95"])
    ax.errorbar(
        [estimate],
        [0],
        xerr=[[estimate - lower], [upper - estimate]],
        fmt="o",
        markersize=8,
        color=COLORS["orange"],
        ecolor=COLORS["navy"],
        capsize=5,
    )
    ax.axvline(0, linestyle="--", linewidth=1, color=COLORS["gray"])
    ax.set_xlim(-0.01, 0.01)
    ticks = np.linspace(-0.01, 0.01, 5)
    ax.set_xticks(ticks, [f"{tick:+.3f}" for tick in ticks])
    ax.set_yticks([])
    ax.set_xlabel("Paired ROC-AUC difference")
    ax.set_title("95% interval includes no gain")
    ax.text(0.5, -0.20, f"Δ = {estimate:+.3f} ({lower:+.3f}, {upper:+.3f})", transform=ax.transAxes, ha="center")
    ax.grid(axis="x", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output_dir, "food_pattern_increment")


def build_calibration(modular_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(modular_dir / "tier_calibration_bins.csv")
    tiers = list(TIER_LABELS)[:3]
    data = data.loc[
        data["architecture"].eq("M1_tier_specific") & data["tier"].isin(tiers)
    ]
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["gray"], label="Perfect calibration")
    for tier, color in zip(tiers, [COLORS["gray"], COLORS["blue"], COLORS["teal"]]):
        subset = data.loc[data["tier"].eq(tier)].sort_values("bin")
        ax.plot(
            subset["mean_predicted"],
            subset["fraction_positive"],
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=color,
            label=TIER_LABELS[tier].replace("\n", " "),
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean model score in bin")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Development calibration is acceptable for feasibility, not deployment")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, output_dir, "m1_tier_calibration")


def build(artifact_root: Path, output_dir: Path) -> None:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)
    modular_dir = artifact_root / "modular_risk"
    food_dir = artifact_root / "food_pattern"
    build_tier_evidence(modular_dir, output_dir)
    build_architecture_comparison(modular_dir, output_dir)
    build_age_subgroups(modular_dir, output_dir)
    build_food_increment(food_dir, output_dir)
    build_calibration(modular_dir, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args.artifact_root, args.output_dir)


if __name__ == "__main__":
    main()
