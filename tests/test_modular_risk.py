import numpy as np
import pandas as pd
import pytest

from src.modular_risk import (
    build_logistic_pipeline,
    expected_calibration_error,
    iter_cycle_holdouts,
)


def test_cycle_holdouts_keep_entire_cycle_together():
    frame = pd.DataFrame(
        {"cycle": ["a", "a", "b", "b", "c", "c"], "value": range(6)}
    )
    folds = list(iter_cycle_holdouts(frame))
    assert len(folds) == 3
    for cycle, fit, valid in folds:
        assert set(frame.iloc[valid]["cycle"]) == {cycle}
        assert cycle not in set(frame.iloc[fit]["cycle"])


def test_cycle_holdouts_require_three_cycles():
    with pytest.raises(ValueError, match="at least three cycles"):
        list(iter_cycle_holdouts(pd.DataFrame({"cycle": ["a", "b"]})))


def test_pipeline_handles_numeric_missingness_and_categorical_context():
    x = pd.DataFrame(
        {"feature": [1.0, np.nan, 2.0, 4.0], "sex": [1, 2, 1, 2]}
    )
    y = pd.Series([0, 0, 1, 1])
    model = build_logistic_pipeline(["feature", "sex"], categorical_features=["sex"])
    model.fit(x, y)
    probability = model.predict_proba(x)[:, 1]
    assert np.isfinite(probability).all()


def test_expected_calibration_error_is_zero_for_two_perfect_bins():
    assert expected_calibration_error([0, 0, 1, 1], [0, 0, 1, 1], bins=2) == pytest.approx(0)
