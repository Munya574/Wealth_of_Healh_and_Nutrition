"""Select and fit K-means without using outcome labels or test metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import KMEANS_FEATURES, build_feature_matrix
from src.modeling import (
    UID_COLUMN,
    build_kmeans_pipeline,
    choose_provisional_k,
    evaluate_kmeans_candidates,
    kmeans_profiles,
    read_uid_file,
    select_rows_by_uid,
    validate_frozen_splits,
)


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
    parser.add_argument("--data", required=True, help="Path to nhanes_clean.csv")
    parser.add_argument("--train-uids", required=True)
    parser.add_argument("--test-uids", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(args.data)
    train_uids = read_uid_file(args.train_uids)
    test_uids = read_uid_file(args.test_uids)
    split_counts = validate_frozen_splits(dataset, train_uids, test_uids)
    train_rows = select_rows_by_uid(dataset, train_uids)
    test_rows = select_rows_by_uid(dataset, test_uids)
    x_train = build_feature_matrix(train_rows, KMEANS_FEATURES, name="K-means training matrix")
    x_test = build_feature_matrix(test_rows, KMEANS_FEATURES, name="K-means test matrix")

    runs, comparison = evaluate_kmeans_candidates(x_train)
    selected_k, selection_reason = choose_provisional_k(comparison)
    runs.to_csv(output_dir / "kmeans_candidate_runs.csv", index=False)
    comparison.to_csv(output_dir / "kmeans_k_comparison.csv", index=False)

    final_pipeline = build_kmeans_pipeline(selected_k)
    final_pipeline.fit(x_train)
    train_labels = final_pipeline.named_steps["model"].labels_
    test_labels = final_pipeline.predict(x_test)
    assignments = pd.concat(
        [
            pd.DataFrame(
                {
                    UID_COLUMN: train_rows[UID_COLUMN],
                    "split": "train",
                    "cluster": train_labels,
                }
            ),
            pd.DataFrame(
                {
                    UID_COLUMN: test_rows[UID_COLUMN],
                    "split": "test",
                    "cluster": test_labels,
                }
            ),
        ],
        ignore_index=True,
    )
    assignments.to_csv(output_dir / "kmeans_cluster_assignments.csv", index=False)

    numeric_profiles, categorical_profiles = kmeans_profiles(train_rows, train_labels)
    numeric_profiles.to_csv(output_dir / "kmeans_numeric_profiles.csv", index=False)
    categorical_profiles.to_csv(output_dir / "kmeans_categorical_profiles.csv", index=False)
    joblib.dump(final_pipeline, output_dir / "kmeans_training_selected.joblib")

    summary = {
        **split_counts,
        "features": KMEANS_FEATURES,
        "k_values_compared": comparison["k"].astype(int).tolist(),
        "seeds": sorted(runs["seed"].astype(int).unique().tolist()),
        "selected_k_provisional": selected_k,
        "selection_reason": selection_reason,
        "test_set_status": (
            "test features received cluster assignments; no test labels or "
            "supervised test metrics were used"
        ),
    }
    (output_dir / "kmeans_training_summary.json").write_text(
        json.dumps(json_ready(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
