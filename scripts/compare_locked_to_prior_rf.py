#!/usr/bin/env python3
"""Paired bootstrap comparison of the locked v2 RF and the prior RF."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.feature_ablation import paired_bootstrap_deltas


def run(prior_path: Path, locked_path: Path, output_path: Path) -> None:
    prior = pd.read_csv(prior_path)
    locked = pd.read_csv(locked_path)
    if prior["uid"].tolist() != locked["uid"].tolist():
        raise ValueError("Prior and locked predictions do not use identical UID order")
    if prior["y_true"].tolist() != locked["y_true"].tolist():
        raise ValueError("Prior and locked predictions do not use identical labels")
    combined = pd.concat(
        [
            prior.assign(feature_set="prior_random_forest"),
            locked.assign(feature_set="locked_behavior_v2"),
        ],
        ignore_index=True,
    )
    delta = paired_bootstrap_deltas(
        combined[["feature_set", "uid", "y_true", "y_prob"]],
        baseline="prior_random_forest",
        n_bootstrap=2000,
        random_state=20260731,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    delta.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.prior, args.locked, args.output)


if __name__ == "__main__":
    main()
