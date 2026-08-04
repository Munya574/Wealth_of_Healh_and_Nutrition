import json
from pathlib import Path

from src.recommendation_engine_v3 import load_guideline_registry, recommend_actions


REGISTRY = Path(__file__).parents[1] / "config" / "guideline_registry_v3.json"


def registry():
    return load_guideline_registry(REGISTRY)


def test_registry_has_required_domains_and_official_links():
    rules = registry()["rules"]
    domains = {rule["behavior_domain"] for rule in rules}
    assert {
        "physical_activity", "sedentary_time", "sleep_duration", "sodium",
        "fiber", "whole_grains", "fruit", "vegetables", "added_sugar",
        "smoking", "alcohol_safety",
    }.issubset(domains)
    assert all(rule["source_url"].startswith("https://") for rule in rules)


def test_imputed_input_never_generates_action():
    result = recommend_actions(
        {"current_smoker": 1, "total_moderate_equivalent_min_week": 10},
        registry(), imputed_fields={"current_smoker", "total_moderate_equivalent_min_week"},
    )
    assert result.primary_action is None
    assert result.abstention_reason


def test_non_drinker_is_never_told_to_start():
    result = recommend_actions(
        {"alcohol_abstinent_past_year": 1, "estimated_drinks_per_week": 0, "sex": 2},
        registry(), project_support={"alcohol_safety": 1.0},
    )
    assert result.primary_action is None
    assert "start" not in json.dumps(result.to_dict()).lower()


def test_model_support_ranks_but_guideline_controls_direction():
    result = recommend_actions(
        {"total_moderate_equivalent_min_week": 25, "sedentary_min": 650},
        registry(), project_support={"physical_activity": .04, "sedentary_time": .003},
    )
    assert result.behavior_domain == "physical_activity"
    assert result.guideline_id == "HHS_PA_ADULT_AEROBIC_2018"
    assert "not a causal effect" in result.project_model_support
    assert result.secondary_action is not None


def test_no_age_sex_or_bmi_action_and_no_medication_advice():
    result = recommend_actions(
        {"age": 67, "sex": 2, "bmi": 38, "current_smoker": 1}, registry()
    )
    text = json.dumps(result.to_dict()).lower()
    assert result.behavior_domain == "smoking"
    assert "medication" not in (result.primary_action or "").lower()
    assert "bmi" not in (result.primary_action or "").lower()
    assert "age" not in (result.primary_action or "").lower()


def test_food_rule_requires_observed_gap_and_can_be_blocked():
    result = recommend_actions(
        {"whole_grain_oz_eq_day1": .2, "refined_grain_oz_eq_day1": 3.0},
        registry(), constraints={"blocked_domains": ["whole_grains"]},
    )
    assert result.primary_action is None
    assert "whole_grains" in result.abstention_reason


def test_valid_output_contains_required_contract_fields():
    result = recommend_actions({"sodium_mg": 3500}, registry())
    required = {
        "primary_action", "secondary_action", "behavior_domain", "observed_gap",
        "gap_severity", "project_model_support", "guideline_id", "guideline_source",
        "user_constraint_used", "difficulty_or_effort", "short_rationale",
        "safety_notes", "follow_up_measure", "abstention_reason",
    }
    assert required.issubset(result.to_dict())
    assert result.guideline_id == "FDA_SODIUM_DV_2300"
