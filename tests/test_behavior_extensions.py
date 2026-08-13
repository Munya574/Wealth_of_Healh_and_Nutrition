import numpy as np
import pandas as pd

from src.behavior_extensions import (
    _bounded_ratio,
    _frequency_to_days_per_year,
    _targets_from_flags,
    _weekly_minutes,
    medication_augmented_target_audit,
)


def test_bounded_ratio_rejects_effectively_zero_denominator():
    result = _bounded_ratio(
        pd.Series([140.0, 140.0]),
        pd.Series([5.397605e-79, 700.0]),
        minimum_denominator=1.0,
    )
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == 0.2


def test_alcohol_frequency_quantity_unit_converts_to_annual_days():
    result = _frequency_to_days_per_year(
        pd.Series([2.0, 3.0, 10.0, 0.0]),
        pd.Series([1.0, 2.0, 3.0, np.nan]),
    )
    assert result.tolist() == [104.0, 36.0, 10.0, 0.0]


def test_weekly_minutes_handles_no_and_unknown_without_guessing():
    yes_no = pd.Series([1, 2, 7, 1])
    days = pd.Series([3, np.nan, 4, 8])
    minutes = pd.Series([20, np.nan, 30, 30])
    result = _weekly_minutes(yes_no, days, minutes)
    assert result.iloc[0] == 60
    assert result.iloc[1] == 0
    assert np.isnan(result.iloc[2])
    assert np.isnan(result.iloc[3])


def test_targets_from_flags_generalizes_missing_component_logic():
    flags = pd.DataFrame(
        {
            "waist_flag": [1, 0, 1],
            "bp_flag": [1, 0, pd.NA],
            "triglycerides_flag": [1, pd.NA, 0],
            "hdl_flag": [pd.NA, 0, 1],
            "hba1c_flag": [0, 0, pd.NA],
        }
    )
    targets = _targets_from_flags(flags)
    assert targets["primary"].tolist() == [1, 0, pd.NA]


def test_medication_audit_can_change_components_without_overwriting_source():
    frame = pd.DataFrame(
        {
            "uid": ["a", "b"],
            "waist_flag": [1, 0],
            "bp_flag": [0, pd.NA],
            "triglycerides_flag": [1, 0],
            "hdl_flag": [0, 0],
            "hba1c_flag": [0, 0],
            "bp_medication_current": [1, 0],
            "diabetes_medication_current": [0, 0],
            "cholesterol_medication_proxy": [0, 0],
        }
    )
    audited = medication_augmented_target_audit(frame)
    assert audited.loc[0, "original_primary"] == 0
    assert audited.loc[0, "medication_augmented_primary"] == 1
    assert audited.loc[1, "original_bp_flag"] is pd.NA
    assert frame.loc[0, "bp_flag"] == 0
