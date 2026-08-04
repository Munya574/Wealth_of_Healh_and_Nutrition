"""Versioned data-block, explanation, and recommendation contracts.

This module keeps three responsibilities separate:

* data blocks describe what information is available and whether it is safe;
* risk explanations describe an already-produced assessment without claiming
  causality;
* recommendations use observed values and approved rules, never imputed values
  or global model importance.

The module does not change the project target and does not fit a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


DATA_BLOCK_VERSION = "data_blocks_v1"
TIER_VERSION = "risk_tiers_v1"
RISK_MODEL_VERSION = "risk_feasibility_v1"
SPLIT_VERSION = "training_only_cycle_cv_v1"
VALIDATION_VERSION = "tier_validation_v1"
PROTOTYPE_VERSION = "risk_first_prototype_v1"
CONNECTOR_SCHEMA_VERSION = "connected_health_event_v1"


IDENTIFIER_FIELDS = {"uid", "SEQN", "cycle"}
CONTEXT_FIELDS = {
    "age",
    "sex",
    "race_eth",
    "education",
    "income_poverty_ratio",
    "food_security_adult",
}
BODY_FIELDS = {"bmi"}
DIRECT_TARGET_COMPONENT_FIELDS = {
    "waist_cm",
    "bp_systolic",
    "bp_diastolic",
    "bp_systolic_mean",
    "bp_diastolic_mean",
    "hba1c",
    "hdl",
    "triglycerides",
}
NON_TARGET_CLINICAL_FIELDS = {"total_chol", "ldl"}
SURVEY_DESIGN_FIELDS = {
    "weight_mec_2yr",
    "weight_int_2yr",
    "weight_fasting_2yr",
    "svy_psu",
    "svy_stratum",
}
TARGET_DERIVED_FIELDS = {
    "waist_flag",
    "bp_flag",
    "triglycerides_flag",
    "hdl_flag",
    "hba1c_flag",
    "metabolic_component_count_known",
    "metabolic_component_known_n",
    "metabolic_syndrome_strict",
    "metabolic_syndrome",
    "label_basis",
}
QUALITY_FIELDS = {
    "bp_valid_reading_count",
    "diet_recall_status",
    "diet_recall_reliable",
    "day2_recall_reliable",
    "diet_days_n",
}

BASE_BEHAVIOR_FIELDS = {
    "energy_kcal",
    "protein_g",
    "carb_g",
    "sugar_g",
    "fiber_g",
    "fat_total_g",
    "fat_sat_g",
    "sodium_mg",
    "potassium_mg",
    "vigorous_rec_activity",
    "moderate_rec_activity",
    "vigorous_rec_min_week",
    "moderate_rec_min_week",
    "sedentary_min",
    "smoked_100_cigs",
    "avg_drinks_per_day",
    "sleep_hours",
}

ENGINEERED_BEHAVIOR_FIELDS = {
    "energy_kcal_two_day_mean",
    "protein_pct_energy",
    "carb_pct_energy",
    "fat_pct_energy",
    "sat_fat_pct_energy",
    "sugar_g_per_1000kcal",
    "fiber_g_per_1000kcal",
    "sodium_mg_per_1000kcal",
    "potassium_mg_per_1000kcal",
    "sodium_potassium_ratio",
    "vigorous_work_min_week",
    "moderate_work_min_week",
    "transport_min_week",
    "vigorous_rec_min_week",
    "moderate_rec_min_week",
    "total_moderate_equivalent_min_week",
    "sedentary_min",
    "active_sedentary_ratio",
    "sleep_hours",
    "sleep_distance_from_7_to_9",
    "estimated_drinks_per_week",
    "alcohol_abstinent_past_year",
    "current_smoker",
}

FOOD_PATTERN_FIELDS = {
    "fruit_cup_eq_day1",
    "vegetable_cup_eq_day1",
    "whole_grain_oz_eq_day1",
    "refined_grain_oz_eq_day1",
    "dairy_cup_eq_day1",
    "protein_food_oz_eq_day1",
    "added_sugar_tsp_eq_day1",
    "solid_fat_g_day1",
}

FUTURE_CONNECTED_FIELDS = {
    "connected_steps_daily",
    "connected_active_minutes_daily",
    "connected_sleep_hours_daily",
    "connected_weight_kg",
    "connected_waist_cm",
}

MODIFIABLE_FIELDS = (
    BASE_BEHAVIOR_FIELDS
    | ENGINEERED_BEHAVIOR_FIELDS
    | FOOD_PATTERN_FIELDS
    | FUTURE_CONNECTED_FIELDS
) - {"smoked_100_cigs"}


@dataclass(frozen=True)
class FeatureClassification:
    feature_name: str
    data_block: str
    source_file_or_module: str
    expected_user_availability: str
    modifiable: bool
    target_component: bool
    leakage_classification: str
    candidate_product_tier: str
    future_connected_source: bool
    status_note: str


@dataclass(frozen=True)
class RiskExplanation:
    risk_result: str
    assessment_type: str
    data_support_tier: str
    data_blocks_used: tuple[str, ...]
    data_blocks_missing: tuple[str, ...]
    top_observed_reasons: tuple[str, ...]
    top_model_associations: tuple[str, ...]
    modifiable_opportunities: tuple[str, ...]
    limitations: tuple[str, ...]
    abstention_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecommendationResult:
    primary_action: str | None
    optional_secondary_action: str | None
    short_rationale: str
    behavior_domain: str | None
    evidence_source: str | None
    difficulty_or_effort: str | None
    safety_notes: tuple[str, ...]
    follow_up_measure: str | None
    abstained: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_feature(feature_name: str) -> FeatureClassification:
    """Return the product block and leakage classification for one feature."""
    if feature_name in IDENTIFIER_FIELDS:
        return FeatureClassification(
            feature_name,
            "administrative",
            "clean dataset / split manifest",
            "not a user input",
            False,
            False,
            "administrative_only",
            "none",
            False,
            "Allowed for joins, grouping, and audit only; never a predictor.",
        )
    if feature_name in TARGET_DERIVED_FIELDS:
        return FeatureClassification(
            feature_name,
            "outcome",
            "src.target",
            "not a user input",
            False,
            False,
            "direct_outcome_leakage",
            "R5 output only",
            False,
            "Never eligible as a model input.",
        )
    if feature_name in DIRECT_TARGET_COMPONENT_FIELDS:
        return FeatureClassification(
            feature_name,
            "D_partial_clinical",
            "clean dataset / src.preprocessing",
            "optional measurement or laboratory result",
            False,
            True,
            "direct_target_component_restricted",
            "R4 or R5 only",
            feature_name in {"waist_cm"},
            "Restricted to partial-information screening or transparent rule scoring.",
        )
    if feature_name in BODY_FIELDS:
        return FeatureClassification(
            feature_name,
            "C_body",
            "clean dataset",
            "optional body measurement",
            True,
            False,
            "high_proximity_target_proxy_reviewed",
            "R3",
            True,
            "Not a target component, but strongly outcome-adjacent; requires separate ablation.",
        )
    if feature_name in NON_TARGET_CLINICAL_FIELDS:
        return FeatureClassification(
            feature_name,
            "D_other_laboratory",
            "clean dataset",
            "optional laboratory result",
            False,
            False,
            "clinical_proximity_not_approved",
            "paused",
            False,
            "Not required for the first feasibility test and not approved for R2/R3.",
        )
    if feature_name in CONTEXT_FIELDS:
        caution = feature_name in {"race_eth", "income_poverty_ratio"}
        return FeatureClassification(
            feature_name,
            "B_context",
            "clean dataset",
            "known or optional context",
            False,
            False,
            "independent_context_caution" if caution else "independent_context",
            "R2" if feature_name in {"age", "sex"} else "R2 candidate",
            False,
            "Must never be translated into a recommended action.",
        )
    if feature_name in SURVEY_DESIGN_FIELDS:
        return FeatureClassification(
            feature_name,
            "survey_design",
            "clean dataset",
            "not a user input",
            False,
            False,
            "survey_estimation_only",
            "none",
            False,
            "For population estimates, not individual model input.",
        )
    if feature_name in QUALITY_FIELDS:
        return FeatureClassification(
            feature_name,
            "data_quality",
            "src.preprocessing / src.behavior_extensions",
            "derived internally",
            False,
            False,
            "quality_control_only",
            "internal",
            False,
            "May gate data quality but is not a health-risk reason or action.",
        )
    if feature_name in FOOD_PATTERN_FIELDS:
        return FeatureClassification(
            feature_name,
            "A_food_pattern",
            "CDC DR1IFF_J + USDA FPED 2017-2018",
            "self-reported day-one diet recall",
            True,
            False,
            "independent_behavior",
            "R1 food-pattern extension",
            False,
            "One recall day is not usual intake; use as a feasibility feature only.",
        )
    if feature_name in ENGINEERED_BEHAVIOR_FIELDS:
        return FeatureClassification(
            feature_name,
            "A_behavior_engineered",
            "src.behavior_extensions",
            "self-report or derived from self-report",
            feature_name in MODIFIABLE_FIELDS,
            False,
            "independent_behavior",
            "R1",
            feature_name in {
                "total_moderate_equivalent_min_week",
                "sedentary_min",
                "sleep_hours",
            },
            "Model association is not a causal effect.",
        )
    if feature_name in BASE_BEHAVIOR_FIELDS:
        return FeatureClassification(
            feature_name,
            "A_behavior_base",
            "clean dataset / src.preprocessing",
            "self-report",
            feature_name in MODIFIABLE_FIELDS,
            False,
            "independent_behavior",
            "R1 source",
            feature_name in {
                "vigorous_rec_min_week",
                "moderate_rec_min_week",
                "sedentary_min",
                "sleep_hours",
            },
            "Prefer engineered definitions for the model when available.",
        )
    if feature_name in FUTURE_CONNECTED_FIELDS:
        return FeatureClassification(
            feature_name,
            "E_connected_longitudinal",
            "future connector contract",
            "future connected source",
            True,
            False,
            "not_currently_available",
            "future",
            True,
            "Schema only; no current connector or availability claim.",
        )
    raise KeyError(f"No data-block classification exists for {feature_name!r}")


def build_feature_inventory(
    frames: Sequence[pd.DataFrame],
    *,
    include_future_fields: bool = True,
) -> pd.DataFrame:
    """Build an auditable feature-to-block table with empirical missingness."""
    if not frames:
        raise ValueError("At least one frame is required")
    row_count = len(frames[0])
    if any(len(frame) != row_count for frame in frames):
        raise ValueError("Inventory frames must describe the same participant cohort")

    observed: dict[str, pd.Series] = {}
    for frame in frames:
        for column in frame.columns:
            if column not in observed:
                observed[column] = frame[column]
    names = list(observed)
    if include_future_fields:
        names.extend(sorted(FUTURE_CONNECTED_FIELDS.difference(names)))

    rows: list[dict[str, Any]] = []
    for name in names:
        spec = classify_feature(name)
        if name in observed:
            series = observed[name]
            current_availability = "available"
            observed_n = int(series.notna().sum())
            missing_n = int(series.isna().sum())
            missing_rate = float(series.isna().mean())
        else:
            current_availability = "schema only; not currently available"
            observed_n = 0
            missing_n = row_count
            missing_rate = 1.0
        rows.append(
            {
                **asdict(spec),
                "current_availability": current_availability,
                "cohort_n": row_count,
                "observed_n": observed_n,
                "missing_n": missing_n,
                "missing_rate": missing_rate,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["data_block", "candidate_product_tier", "feature_name"]
    ).reset_index(drop=True)


def _observed_number(
    values: Mapping[str, Any],
    field: str,
    imputed_fields: set[str],
) -> float | None:
    if field in imputed_fields or field not in values:
        return None
    try:
        number = float(values[field])
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def build_rules_first_recommendation(
    observed_values: Mapping[str, Any],
    *,
    imputed_fields: Iterable[str] = (),
    constraints: Mapping[str, Any] | None = None,
) -> RecommendationResult:
    """Select at most two low-risk actions using observed data only."""
    imputed = set(imputed_fields)
    constraints = dict(constraints or {})
    candidates: list[dict[str, Any]] = []

    activity = _observed_number(
        observed_values, "total_moderate_equivalent_min_week", imputed
    )
    if activity is None:
        moderate = _observed_number(
            observed_values, "moderate_rec_min_week", imputed
        )
        vigorous = _observed_number(
            observed_values, "vigorous_rec_min_week", imputed
        )
        if moderate is not None or vigorous is not None:
            activity = (moderate or 0.0) + 2.0 * (vigorous or 0.0)
    if activity is not None and activity < 150 and not constraints.get("avoid_activity"):
        candidates.append(
            {
                "priority": 10,
                "action": "Add two short moderate-activity sessions this week.",
                "rationale": (
                    f"The observed activity estimate was {activity:.0f} moderate-equivalent "
                    "minutes this week; the federal adult guideline is at least 150 minutes."
                ),
                "domain": "physical_activity",
                "source": "HHS Physical Activity Guidelines for Americans, 2nd edition",
                "effort": "Start with sessions that fit current ability and schedule.",
                "safety": (
                    "Stop if symptoms occur and seek appropriate medical advice.",
                    "People with health or mobility constraints should adapt the activity with a clinician.",
                ),
                "follow_up": "Recheck observed weekly moderate-equivalent minutes.",
            }
        )

    sedentary = _observed_number(observed_values, "sedentary_min", imputed)
    if sedentary is not None and sedentary >= 480:
        candidates.append(
            {
                "priority": 8,
                "action": "Replace one longer sitting period with a brief movement break.",
                "rationale": (
                    "The observed sedentary estimate was at least eight hours per day. "
                    "Federal guidance recommends moving more and sitting less, without setting a single daily cutoff."
                ),
                "domain": "sedentary_time",
                "source": "HHS Physical Activity Guidelines for Americans, 2nd edition",
                "effort": "One brief break during a routine sitting period.",
                "safety": ("Choose a movement that is safe for current mobility.",),
                "follow_up": "Recheck observed sedentary minutes and completed movement breaks.",
            }
        )

    whole_grain = _observed_number(
        observed_values, "whole_grain_oz_eq_day1", imputed
    )
    refined_grain = _observed_number(
        observed_values, "refined_grain_oz_eq_day1", imputed
    )
    if (
        whole_grain is not None
        and refined_grain is not None
        and refined_grain > whole_grain
    ):
        candidates.append(
            {
                "priority": 7,
                "action": "Swap one refined-grain choice for a whole-grain option.",
                "rationale": (
                    "The observed one-day recall contained more refined-grain than whole-grain equivalents."
                ),
                "domain": "food_pattern",
                "source": "Dietary Guidelines for Americans, 2025–2030",
                "effort": "One substitution at a meal or snack.",
                "safety": (
                    "A single 24-hour recall may not represent usual intake.",
                    "Adapt choices for allergies, intolerances, and clinician-directed diets.",
                ),
                "follow_up": "Track the number of refined-to-whole-grain substitutions.",
            }
        )

    added_sugar = _observed_number(
        observed_values, "added_sugar_tsp_eq_day1", imputed
    )
    if added_sugar is not None and added_sugar > 0:
        candidates.append(
            {
                "priority": 6,
                "action": "Choose one unsweetened option in place of an added-sugar item.",
                "rationale": (
                    "Added sugars appeared in the observed one-day recall; current federal guidance recommends avoiding added sugars."
                ),
                "domain": "food_pattern",
                "source": "Dietary Guidelines for Americans, 2025–2030",
                "effort": "One substitution.",
                "safety": (
                    "A single 24-hour recall may not represent usual intake.",
                    "Do not make restrictive dietary changes that conflict with medical nutrition advice.",
                ),
                "follow_up": "Track observed added-sugar substitutions.",
            }
        )

    sleep = _observed_number(observed_values, "sleep_hours", imputed)
    if sleep is not None and (sleep < 7 or sleep > 9):
        candidates.append(
            {
                "priority": 4,
                "action": "Choose one consistent sleep and wake time to try this week.",
                "rationale": (
                    f"The observed usual sleep duration was {sleep:.1f} hours, outside the project's 7–9 hour review range."
                ),
                "domain": "sleep_routine",
                "source": "Project behavior rule; not a diagnostic sleep recommendation",
                "effort": "One schedule adjustment.",
                "safety": (
                    "Persistent sleep problems or excessive sleepiness warrant professional evaluation.",
                ),
                "follow_up": "Recheck observed sleep duration and consistency.",
            }
        )

    candidates.sort(key=lambda row: (-row["priority"], row["domain"]))
    if not candidates:
        return RecommendationResult(
            None,
            None,
            "No approved rule had enough observed information to select an action.",
            None,
            None,
            None,
            ("No action is generated from imputed or unavailable values.",),
            None,
            True,
        )

    primary = candidates[0]
    secondary = next(
        (row for row in candidates[1:] if row["domain"] != primary["domain"]),
        None,
    )
    return RecommendationResult(
        primary["action"],
        secondary["action"] if secondary else None,
        primary["rationale"],
        primary["domain"],
        primary["source"],
        primary["effort"],
        tuple(primary["safety"]),
        primary["follow_up"],
        False,
    )


def build_risk_explanation(
    *,
    risk_result: str,
    assessment_type: str,
    data_support_tier: str,
    data_blocks_used: Sequence[str],
    data_blocks_missing: Sequence[str],
    observed_reasons: Sequence[str] = (),
    local_model_associations: Sequence[str] = (),
    modifiable_opportunities: Sequence[str] = (),
    limitations: Sequence[str] = (),
    abstention_flags: Sequence[str] = (),
) -> RiskExplanation:
    """Create a compact first-glance explanation plus expandable details."""
    allowed_results = {"LOW", "ELEVATED", "HIGH", "INCONCLUSIVE"}
    if risk_result not in allowed_results:
        raise ValueError(f"risk_result must be one of {sorted(allowed_results)}")
    first_glance = list(dict.fromkeys(observed_reasons))[:2]
    return RiskExplanation(
        risk_result=risk_result,
        assessment_type=assessment_type,
        data_support_tier=data_support_tier,
        data_blocks_used=tuple(data_blocks_used),
        data_blocks_missing=tuple(data_blocks_missing),
        top_observed_reasons=tuple(first_glance),
        top_model_associations=tuple(dict.fromkeys(local_model_associations)),
        modifiable_opportunities=tuple(dict.fromkeys(modifiable_opportunities)),
        limitations=tuple(dict.fromkeys(limitations)),
        abstention_flags=tuple(dict.fromkeys(abstention_flags)),
    )


def score_complete_measurement_status(component_flags: Mapping[str, Any]) -> int:
    """Apply the transparent project rule when all five flags are observed."""
    required = {
        "waist_flag",
        "bp_flag",
        "triglycerides_flag",
        "hdl_flag",
        "hba1c_flag",
    }
    missing = [field for field in required if component_flags.get(field) is None]
    if missing:
        raise ValueError(
            "Full measurement status requires all five observed component flags: "
            f"{sorted(missing)} missing"
        )
    values = [int(component_flags[field]) for field in required]
    if any(value not in {0, 1} for value in values):
        raise ValueError("Component flags must be binary")
    return int(sum(values) >= 3)
