#!/usr/bin/env python3
"""Add participant-bootstrap intervals and paired deltas to nested OOF results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.evaluate import bootstrap_metric_intervals
from src.feature_ablation import paired_bootstrap_deltas


def run(predictions_path: Path, summary_path: Path, output_dir: Path) -> None:
    predictions = pd.read_csv(predictions_path)
    summary = pd.read_csv(summary_path)
    interval_frames = []
    for model_name, model_rows in predictions.groupby("model", observed=True):
        threshold = float(
            summary.loc[summary["model"].eq(model_name), "selected_threshold"].iloc[0]
        )
        standard = model_rows[["uid", "y_true", "y_prob"]].copy()
        standard["y_pred"] = standard["y_prob"].ge(threshold).astype(int)
        intervals = bootstrap_metric_intervals(
            standard,
            n_bootstrap=1000,
            random_state=20260731,
        )
        intervals.insert(0, "model", model_name)
        interval_frames.append(intervals)

    paired = paired_bootstrap_deltas(
        predictions.rename(columns={"model": "feature_set"}),
        baseline="random_forest",
        n_bootstrap=1000,
        random_state=20260731,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(interval_frames, ignore_index=True).to_csv(
        output_dir / "nested_algorithm_metric_intervals.csv",
        index=False,
    )
    paired.to_csv(
        output_dir / "nested_algorithm_vs_rf_bootstrap.csv",
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.predictions, args.summary, args.output_dir)


if __name__ == "__main__":
    main()
