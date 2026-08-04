"""Tests for the validation metric functions in src.evaluate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as ev


def _perfect_predictions(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=n)
    return pd.DataFrame({
        "uid": [f"u{i}" for i in range(n)],
        "y_true": y,
        "y_prob": np.where(y == 1, 0.9, 0.1),
        "y_pred": y,
    })


def test_classification_metrics_perfect():
    p = _perfect_predictions()
    m = ev.classification_metrics(p["y_true"], p["y_pred"], p["y_prob"])
    assert m["f1"] == 1.0
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["fp"] == 0 and m["fn"] == 0
    assert m["n"] == len(p)


def test_metrics_without_probability():
    p = _perfect_predictions()
    m = ev.classification_metrics(p["y_true"], p["y_pred"])  # no y_prob
    assert "roc_auc" not in m
    assert m["accuracy"] == 1.0


def test_validate_predictions_rejects_reordered_uids():
    p = _perfect_predictions(10)
    ev.validate_predictions(p, p["uid"], p["y_true"])
    reordered = p.iloc[::-1].reset_index(drop=True)
    try:
        ev.validate_predictions(reordered, p["uid"], p["y_true"])
    except ValueError as error:
        assert "UID" in str(error)
    else:
        raise AssertionError("Reordered predictions were not rejected")


def test_bootstrap_intervals_are_bounded():
    p = _perfect_predictions(100)
    intervals = ev.bootstrap_metric_intervals(p, n_bootstrap=30)
    assert set(intervals["metric"]) >= {"roc_auc", "recall", "f1", "brier"}
    assert (intervals["lower"] <= intervals["estimate"]).all()
    assert (intervals["estimate"] <= intervals["upper"]).all()


def test_no_skill_baseline_predicts_majority():
    # 70% negative -> most_frequent baseline predicts all 0.
    y_train = np.array([0] * 70 + [1] * 30)
    y_test = np.array([0] * 7 + [1] * 3)
    m = ev.no_skill_baseline(y_train, y_test, strategy="most_frequent")
    assert m["tp"] == 0  # never predicts positive
    assert m["recall"] == 0.0
    assert m["accuracy"] == 0.7


def test_compare_models_shape():
    p = _perfect_predictions()
    table = ev.compare_models({"a": p, "b": p})
    assert list(table.index) == ["a", "b"]
    assert "roc_auc" in table.columns


def test_calibration_report():
    p = _perfect_predictions()
    curve, brier = ev.calibration_report(p["y_true"], p["y_prob"], n_bins=5)
    assert {"mean_predicted", "fraction_positive"} <= set(curve.columns)
    assert 0.0 <= brier <= 1.0


def test_subgroup_and_attach():
    p = _perfect_predictions(120)
    dataset = pd.DataFrame({"uid": p["uid"], "sex": ([1, 2] * 60)})
    merged = ev.attach_columns(p, dataset, ["sex"])
    sub = ev.subgroup_metrics(merged, ["sex"], min_n=30)
    assert set(sub["value"]) == {1, 2}
    assert (sub["n"] == 60).all()
    assert (~sub["small"]).all()


def test_save_load_roundtrip(tmp_path):
    p = _perfect_predictions(10)
    out = tmp_path / "preds.csv"
    ev.save_predictions(p["uid"], p["y_true"], p["y_prob"], p["y_pred"], out)
    loaded = ev.load_predictions(out)
    assert list(loaded.columns) == ev.PREDICTION_COLUMNS
    assert len(loaded) == 10


if __name__ == "__main__":
    import tempfile

    test_classification_metrics_perfect()
    test_metrics_without_probability()
    test_no_skill_baseline_predicts_majority()
    test_compare_models_shape()
    test_calibration_report()
    test_subgroup_and_attach()
    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path
        test_save_load_roundtrip(Path(d))
    print("all evaluate tests passed")
