import pytest

from src.features import (
    RF_ACTIONABLE_FEATURES,
    RF_EXTENDED_FEATURES,
    RF_FEATURES,
    assert_no_leakage,
)


def test_approved_rf_features_have_no_leakage():
    assert_no_leakage(RF_FEATURES, "RF_FEATURES")
    assert_no_leakage(RF_ACTIONABLE_FEATURES, "RF_ACTIONABLE_FEATURES")
    assert_no_leakage(RF_EXTENDED_FEATURES, "RF_EXTENDED_FEATURES")


def test_actionable_rf_excludes_lifetime_smoking_history():
    assert "smoked_100_cigs" not in RF_ACTIONABLE_FEATURES
    assert "smoked_100_cigs" in RF_EXTENDED_FEATURES
    assert len(RF_FEATURES) == 11
    assert len(RF_ACTIONABLE_FEATURES) == 14
    assert len(RF_EXTENDED_FEATURES) == 15


def test_label_component_is_rejected():
    with pytest.raises(ValueError):
        assert_no_leakage(["energy_kcal", "hba1c"], "bad X")
