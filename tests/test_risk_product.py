import pandas as pd
import pytest

from src.risk_product import (
    build_feature_inventory,
    build_risk_explanation,
    build_rules_first_recommendation,
    classify_feature,
    score_complete_measurement_status,
)


def test_feature_classification_separates_behavior_body_and_target_components():
    assert classify_feature("sleep_hours").data_block.startswith("A_")
    assert classify_feature("bmi").candidate_product_tier == "R3"
    assert classify_feature("waist_cm").candidate_product_tier == "R4 or R5 only"
    assert classify_feature("metabolic_syndrome").leakage_classification == "direct_outcome_leakage"


def test_inventory_reports_empirical_missingness_and_future_schema():
    frame = pd.DataFrame({"uid": ["a", "b"], "age": [20, 30], "bmi": [25.0, None]})
    inventory = build_feature_inventory([frame])
    bmi = inventory.set_index("feature_name").loc["bmi"]
    assert bmi["missing_rate"] == pytest.approx(0.5)
    future = inventory.set_index("feature_name").loc["connected_steps_daily"]
    assert future["current_availability"] == "schema only; not currently available"


def test_recommendation_never_uses_an_imputed_value():
    result = build_rules_first_recommendation(
        {"total_moderate_equivalent_min_week": 20.0},
        imputed_fields={"total_moderate_equivalent_min_week"},
    )
    assert result.abstained
    assert result.primary_action is None


def test_recommendation_uses_observed_activity_and_limits_output():
    result = build_rules_first_recommendation(
        {
            "total_moderate_equivalent_min_week": 30.0,
            "sedentary_min": 600.0,
            "added_sugar_tsp_eq_day1": 8.0,
        }
    )
    assert not result.abstained
    assert "activity" in result.primary_action.lower()
    assert result.optional_secondary_action is not None


def test_explanation_limits_first_glance_reasons_to_two():
    explanation = build_risk_explanation(
        risk_result="INCONCLUSIVE",
        assessment_type="experimental screening signal",
        data_support_tier="basic",
        data_blocks_used=["behavior"],
        data_blocks_missing=["body", "laboratory"],
        observed_reasons=["one", "two", "three"],
    )
    assert explanation.top_observed_reasons == ("one", "two")


def test_full_measurement_rule_requires_all_five_flags():
    flags = {
        "waist_flag": 1,
        "bp_flag": 1,
        "triglycerides_flag": 1,
        "hdl_flag": 0,
        "hba1c_flag": 0,
    }
    assert score_complete_measurement_status(flags) == 1
    flags["hba1c_flag"] = None
    with pytest.raises(ValueError, match="requires all five"):
        score_complete_measurement_status(flags)
