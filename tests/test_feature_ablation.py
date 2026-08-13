import numpy as np
import pandas as pd
import pytest

from src.feature_ablation import (
    ACTIONABILITY_FEATURE_SETS,
    age_group,
    classification_metrics,
    make_repeated_splits,
    paired_fold_deltas,
    validate_feature_sets,
)


def test_age_group_boundaries():
    values = age_group(pd.Series([20, 39, 40, 59, 60, 80]))
    assert values.tolist() == ["20-39", "20-39", "40-59", "40-59", "60+", "60+"]


def test_actionability_feature_sets_change_one_history_field_only():
    core = ACTIONABILITY_FEATURE_SETS["behavior_core"]
    actionable = ACTIONABILITY_FEATURE_SETS["behavior_actionable"]
    extended = ACTIONABILITY_FEATURE_SETS["behavior_extended"]
    assert len(core) == 11
    assert len(actionable) == 14
    assert len(extended) == 15
    assert set(extended).difference(actionable) == {"smoked_100_cigs"}


def test_repeated_splits_are_complete_and_deterministic():
    y = pd.Series([0, 1] * 10)
    first = make_repeated_splits(y, n_splits=2, n_repeats=2, random_state=7)
    second = make_repeated_splits(y, n_splits=2, n_repeats=2, random_state=7)
    assert len(first) == 4
    for left, right in zip(first, second):
        assert left[:2] == right[:2]
        np.testing.assert_array_equal(left[2], right[2])
        np.testing.assert_array_equal(left[3], right[3])
    for repeat in (1, 2):
        validation_rows = np.concatenate(
            [item[3] for item in first if item[0] == repeat]
        )
        assert sorted(validation_rows.tolist()) == list(range(len(y)))


def test_classification_metrics_match_confusion_counts():
    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.4, 0.9],
        threshold=0.5,
    )
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)


def test_validate_feature_sets_rejects_duplicates():
    data = pd.DataFrame({"energy_kcal": [1000.0]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_feature_sets(data, {"bad": ["energy_kcal", "energy_kcal"]})


def test_validate_feature_sets_allows_bmi_only_in_named_proxy_arm():
    data = pd.DataFrame({"bmi": [25.0]})
    validate_feature_sets(
        data,
        {"behavior_extended_age_sex_bmi_proxy": ["bmi"]},
    )
    with pytest.raises(ValueError, match="forbidden"):
        validate_feature_sets(data, {"ordinary_model": ["bmi"]})


def test_paired_fold_deltas_use_matching_repeat_and_fold():
    fold_metrics = pd.DataFrame(
        {
            "feature_set": ["behavior_core", "candidate"] * 2,
            "repeat": [1, 1, 1, 1],
            "fold": [1, 1, 2, 2],
            "subgroup": ["overall"] * 4,
            "roc_auc": [0.50, 0.55, 0.60, 0.62],
        }
    )
    result = paired_fold_deltas(fold_metrics)
    assert result.loc[0, "mean_roc_auc_delta"] == pytest.approx(0.035)
    assert result.loc[0, "positive_fold_fraction"] == 1.0
