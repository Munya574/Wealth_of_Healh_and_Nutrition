"""Pure app logic: validation, safe routing, demo profiles, and display contract."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from src.recommendation_engine_v3 import recommend_actions
from src.risk_engine_v3 import assess_risk


BEHAVIOR_FEATURES = [
    "energy_kcal_two_day_mean", "protein_pct_energy", "carb_pct_energy", "fat_pct_energy",
    "sat_fat_pct_energy", "sugar_g_per_1000kcal", "fiber_g_per_1000kcal",
    "sodium_mg_per_1000kcal", "potassium_mg_per_1000kcal", "sodium_potassium_ratio",
    "vigorous_work_min_week", "moderate_work_min_week", "transport_min_week",
    "vigorous_rec_min_week", "moderate_rec_min_week", "total_moderate_equivalent_min_week",
    "sedentary_min", "active_sedentary_ratio", "sleep_hours", "sleep_distance_from_7_to_9",
    "estimated_drinks_per_week", "alcohol_abstinent_past_year", "current_smoker",
]

BASE_BEHAVIOR = {
    "energy_kcal_two_day_mean": 2050.0, "protein_pct_energy": 16.0, "carb_pct_energy": 49.0,
    "fat_pct_energy": 34.0, "sat_fat_pct_energy": 11.0, "sugar_g_per_1000kcal": 48.0,
    "fiber_g_per_1000kcal": 7.5, "sodium_mg_per_1000kcal": 1650.0,
    "potassium_mg_per_1000kcal": 1250.0, "sodium_potassium_ratio": 1.32,
    "vigorous_work_min_week": 0.0, "moderate_work_min_week": 30.0, "transport_min_week": 20.0,
    "vigorous_rec_min_week": 20.0, "moderate_rec_min_week": 45.0,
    "total_moderate_equivalent_min_week": 135.0, "sedentary_min": 540.0,
    "active_sedentary_ratio": 0.25, "sleep_hours": 6.5, "sleep_distance_from_7_to_9": 0.5,
    "estimated_drinks_per_week": 2.0, "alcohol_abstinent_past_year": 0.0, "current_smoker": 0.0,
    # Recommendation-only observed quantities; not fabricated model features.
    "sodium_mg_two_day_mean": 3380.0, "fiber_g_two_day_mean": 15.4,
}


def demo_profiles() -> dict[str, dict[str, Any]]:
    behavior = dict(BASE_BEHAVIOR)
    return {
        "R1 — behavior only (must abstain)": {**behavior},
        "R2 — behavior + context (must abstain)": {**behavior, "age": 44.0, "sex": 2.0},
        "R3 — body-supported example": {**behavior, "age": 44.0, "sex": 2.0, "bmi": 30.0},
        "R4-D3 — partial measurements": {
            **behavior, "age": 48.0, "sex": 2.0, "waist_cm": 108.0, "hba1c": 6.2,
            "hdl": 39.0, "triglycerides": 190.0,
        },
        "R5 — complete rule example": {
            **behavior, "waist_flag": 1, "bp_flag": 1, "triglycerides_flag": 1,
            "hdl_flag": 0, "hba1c_flag": 0,
        },
    }


def validate_units(values: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    ranges = {
        "age": (20, 120, "years"), "sex": (1, 2, "coded value 1 or 2"),
        "height_cm": (100, 230, "cm"), "weight_kg": (25, 350, "kg"), "bmi": (8, 80, "kg/m²"),
        "waist_cm": (40, 220, "cm"), "hba1c": (2, 20, "%"), "hdl": (5, 200, "mg/dL"),
        "triglycerides": (10, 2000, "mg/dL"), "sleep_hours": (0, 24, "hours/night"),
        "sedentary_min": (0, 1440, "minutes/day"), "total_moderate_equivalent_min_week": (0, 10080, "minutes/week"),
        "sodium_mg_two_day_mean": (0, 20000, "mg/day"), "fiber_g_two_day_mean": (0, 150, "g/day"),
        "estimated_drinks_per_week": (0, 200, "drinks/week"),
    }
    for field, (low, high, unit) in ranges.items():
        value = values.get(field)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{field} must be numeric ({unit}).")
            continue
        if not low <= number <= high:
            errors.append(f"{field} must be between {low:g} and {high:g} {unit}.")
    for field in ("waist_flag", "bp_flag", "triglycerides_flag", "hdl_flag", "hba1c_flag"):
        if field in values and values[field] not in (None, 0, 1, 0.0, 1.0):
            errors.append(f"{field} must be 0 or 1.")
    return errors


def run_assessment(values: Mapping[str, Any], artifacts: Mapping[str, Any], *, profile_type: str) -> dict[str, Any]:
    errors = validate_units(values)
    if errors:
        return {"errors": errors}
    observed_reasons = []
    if values.get("total_moderate_equivalent_min_week") is not None:
        observed_reasons.append("Directly reported weekly activity was used")
    if values.get("bmi") is not None or (values.get("height_cm") is not None and values.get("weight_kg") is not None):
        observed_reasons.append("Observed body information supported tier selection")
    risk = assess_risk(values, artifacts["bundles"], observed_reasons=observed_reasons)
    rec = recommend_actions(values, artifacts["guidelines"], project_support=artifacts["project_support"])
    return {
        "errors": [], "risk": risk.to_dict(), "recommendation": rec.to_dict(),
        "profile_type": profile_type,
    }


def behavior_profile(values: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Simple questionnaire: recommendations only; never fabricates 23 features."""
    errors = validate_units(values)
    if errors:
        return {"errors": errors}
    rec = recommend_actions(values, artifacts["guidelines"], project_support=artifacts["project_support"])
    return {
        "errors": [], "risk": {
            "risk_result": "INCONCLUSIVE", "data_support_label": "Limited",
            "assessment_tier": "Simple questionnaire — recommendation only",
            "top_observed_reasons": ("The questionnaire does not collect all exact trained-model inputs.",),
            "limitations": ("No risk model was run and no missing advanced feature was fabricated.",),
            "abstention_flags": ("Advanced model mapping incomplete",),
            "model_version": "not_run", "calibration_version": "not_applicable",
            "threshold_policy_version": "not_applicable", "data_blocks_used": ("Observed behavior",),
            "data_blocks_missing": ("Exact 23-feature trained input", "Optional context/body/measurements"),
            "subgroup_restrictions": (),
        },
        "recommendation": rec.to_dict(), "profile_type": "user-entered simple questionnaire",
    }
