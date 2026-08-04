"""Approved R1–R5 Risk Engine router for the local course prototype.

Decision traceability: D1, D3, D4, D5, D6, D7, D8, D9, D14.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from src.risk_product import score_complete_measurement_status
from src.thresholds_v3 import apply_band_policy


RISK_ENGINE_VERSION = "m1_risk_engine_router_v3"
MIN_OBSERVED_BEHAVIOR_FIELDS = 5
COMPONENT_FLAGS = (
    "waist_flag",
    "bp_flag",
    "triglycerides_flag",
    "hdl_flag",
    "hba1c_flag",
)
PARTIAL_TIER_FIELDS = {
    "D3_waist_hba1c_lipids": ("waist_cm", "hba1c", "hdl", "triglycerides"),
    "D2_waist_hba1c": ("waist_cm", "hba1c"),
    "D1_waist": ("waist_cm",),
}


@dataclass(frozen=True)
class RiskEngineResult:
    risk_result: str
    raw_score: float | None
    calibrated_score_internal: float | None
    numeric_probability_display_allowed: bool
    assessment_type: str
    assessment_tier: str
    data_support_label: str
    data_blocks_used: tuple[str, ...]
    data_blocks_missing: tuple[str, ...]
    model_version: str
    calibration_version: str
    threshold_policy_version: str
    low_threshold: float | None
    high_threshold: float | None
    top_observed_reasons: tuple[str, ...]
    top_model_associations: tuple[str, ...]
    limitations: tuple[str, ...]
    subgroup_restrictions: tuple[str, ...]
    abstention_flags: tuple[str, ...]
    decision_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_risk_bundles(model_dir: str | Path) -> dict[str, dict[str, Any]]:
    root = Path(model_dir)
    bundles = {}
    for path in sorted(root.glob("*_risk_bundle.joblib")):
        bundle = joblib.load(path)
        tier = str(bundle["tier"])
        if tier in bundles:
            raise ValueError(f"Duplicate risk bundle for {tier}")
        bundles[tier] = bundle
    required = {
        "A_behavior",
        "AB_behavior_context",
        "ABC_behavior_context_body",
        *PARTIAL_TIER_FIELDS,
    }
    missing = sorted(required.difference(bundles))
    if missing:
        raise FileNotFoundError(f"Missing risk bundles: {missing}")
    return bundles


def derive_observed_bmi(
    inputs: Mapping[str, Any], imputed_fields: set[str]
) -> tuple[float | None, str | None]:
    bmi = inputs.get("bmi")
    if bmi is not None and "bmi" not in imputed_fields:
        value = float(bmi)
        if np.isfinite(value) and 8 <= value <= 80:
            return value, "observed BMI"
    height = inputs.get("height_cm")
    weight = inputs.get("weight_kg")
    if (
        height is not None
        and weight is not None
        and not {"height_cm", "weight_kg"}.intersection(imputed_fields)
    ):
        height_m = float(height) / 100
        value = float(weight) / (height_m**2) if height_m > 0 else float("nan")
        if np.isfinite(value) and 8 <= value <= 80:
            return value, "BMI derived from observed height and weight"
    return None, None


def _has_observed(
    inputs: Mapping[str, Any], fields: Sequence[str], imputed_fields: set[str]
) -> bool:
    return all(
        inputs.get(field) is not None
        and pd.notna(inputs.get(field))
        and field not in imputed_fields
        for field in fields
    )


def _select_tier(
    inputs: Mapping[str, Any],
    bundles: Mapping[str, Mapping[str, Any]],
    imputed_fields: set[str],
) -> tuple[str, dict[str, Any], str | None]:
    for tier, fields in PARTIAL_TIER_FIELDS.items():
        if _has_observed(inputs, fields, imputed_fields):
            return tier, dict(inputs), None
    bmi, bmi_basis = derive_observed_bmi(inputs, imputed_fields)
    has_context = _has_observed(inputs, ("age", "sex"), imputed_fields)
    behavior_features = bundles["A_behavior"]["features"]
    observed_behavior_n = sum(
        inputs.get(field) is not None and field not in imputed_fields
        for field in behavior_features
    )
    working = dict(inputs)
    if has_context and bmi is not None:
        working["bmi"] = bmi
        return "ABC_behavior_context_body", working, bmi_basis
    if has_context:
        return "AB_behavior_context", working, None
    if observed_behavior_n:
        return "A_behavior", working, None
    return "A_behavior", working, None


def _data_contract(tier: str) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    if tier == "A_behavior":
        return "R1_behavior_only_screening", "Limited", ("A_behavior",), ("B_context", "C_body", "D_partial_clinical")
    if tier == "AB_behavior_context":
        return "R2_context_plus_behavior", "Context-supported", ("A_behavior", "B_context"), ("C_body", "D_partial_clinical")
    if tier == "ABC_behavior_context_body":
        return "R3_body_supported_screening", "Body-supported", ("A_behavior", "B_context", "C_body"), ("D_partial_clinical",)
    return "R4_partial_information_clinical_screening", "Measurement-supported", ("D_partial_clinical",), ("complete_five_component_status",)


def _complete_rule_result(inputs: Mapping[str, Any]) -> RiskEngineResult:
    positive = score_complete_measurement_status(inputs)
    return RiskEngineResult(
        risk_result="HIGH" if positive else "LOW",
        raw_score=None,
        calibrated_score_internal=None,
        numeric_probability_display_allowed=False,
        assessment_type="R5_deterministic_complete_measurement_status",
        assessment_tier="R5_complete_rule",
        data_support_label="Complete-rule status",
        data_blocks_used=("D_complete_measurements",),
        data_blocks_missing=(),
        model_version="deterministic_3_of_5_v3",
        calibration_version="not_applicable",
        threshold_policy_version="deterministic_rule_v3",
        low_threshold=None,
        high_threshold=None,
        top_observed_reasons=(
            f"{sum(int(inputs[field]) for field in COMPONENT_FLAGS)} of 5 observed components met the project threshold",
        ),
        top_model_associations=(),
        limitations=(
            "This is the project-defined current measurement status, not future disease risk.",
        ),
        subgroup_restrictions=(),
        abstention_flags=(),
        decision_ids=("D1", "D3", "D7", "D8", "D14"),
    )


def assess_risk(
    inputs: Mapping[str, Any],
    bundles: Mapping[str, Mapping[str, Any]],
    *,
    imputed_fields: Sequence[str] = (),
    input_quality_sufficient: bool = True,
    observed_reasons: Sequence[str] = (),
    model_associations: Sequence[str] = (),
) -> RiskEngineResult:
    """Select R1–R5 and return the complete, non-display probability contract."""
    imputed = set(imputed_fields)
    if _has_observed(inputs, COMPONENT_FLAGS, imputed):
        return _complete_rule_result(inputs)

    tier, working, bmi_basis = _select_tier(inputs, bundles, imputed)
    bundle = bundles[tier]
    assessment_type, support, used, missing = _data_contract(tier)
    behavior_features = bundles["A_behavior"]["features"]
    observed_behavior_n = sum(
        working.get(field) is not None and field not in imputed
        for field in behavior_features
    )
    abstentions = []
    limitations = [
        "Educational contemporaneous screening only; not diagnosis or future-risk prediction.",
        "Exact personal percentages are intentionally not displayed (D8).",
    ]
    if tier.startswith(("A_", "AB_", "ABC_")) and observed_behavior_n < MIN_OBSERVED_BEHAVIOR_FIELDS:
        abstentions.append(
            f"only {observed_behavior_n} directly observed behavior fields; minimum is {MIN_OBSERVED_BEHAVIOR_FIELDS}"
        )
    if not input_quality_sufficient:
        abstentions.append("input quality marked insufficient")

    feature_row = {feature: working.get(feature, np.nan) for feature in bundle["features"]}
    raw = float(bundle["base_model"].predict_proba(pd.DataFrame([feature_row]))[0, 1])
    calibrated = float(bundle["calibrator"].predict([raw])[0])
    policy = bundle["threshold_policy"]

    # Any policy with subgroup restrictions requires observed age/sex so the
    # abstention rule can actually be checked, even when those fields are not
    # model inputs for R4.
    required_restriction_fields = {
        "age" if item["dimension"] == "age_group" else "sex"
        for item in policy.get("subgroup_restrictions", [])
    }
    unavailable_restriction_fields = sorted(
        field
        for field in required_restriction_fields
        if working.get(field) is None or field in imputed
    )
    if unavailable_restriction_fields:
        abstentions.append(
            "cannot evaluate subgroup restriction without observed "
            + ", ".join(unavailable_restriction_fields)
        )

    single = pd.DataFrame(
        [
            {
                "calibrated_score": calibrated,
                "age": working.get("age", np.nan),
                "sex": working.get("sex", np.nan),
            }
        ]
    )
    assigned = apply_band_policy(single, policy).iloc[0]
    risk_result = str(assigned["risk_band"])
    if assigned["abstention_reason"]:
        abstentions.append(str(assigned["abstention_reason"]))
    if abstentions:
        risk_result = "INCONCLUSIVE"
    if tier == "A_behavior":
        risk_result = "INCONCLUSIVE"
        abstentions.append("R1 is LIMITED SUPPORT under D4")
    if not policy["global_policy_supported"]:
        risk_result = "INCONCLUSIVE"
        abstentions.extend(policy["failure_reasons"])

    reasons = list(dict.fromkeys(observed_reasons))
    if bmi_basis:
        reasons.append(bmi_basis)
    restriction_text = tuple(
        f"{item['dimension']}={item['value']}: {item['reason']}"
        for item in policy.get("subgroup_restrictions", [])
    )
    return RiskEngineResult(
        risk_result=risk_result,
        raw_score=raw,
        calibrated_score_internal=calibrated,
        numeric_probability_display_allowed=False,
        assessment_type=assessment_type,
        assessment_tier=tier,
        data_support_label=support,
        data_blocks_used=used,
        data_blocks_missing=missing,
        model_version=str(bundle["model_version"]),
        calibration_version=str(bundle["calibration_version"]),
        threshold_policy_version=str(policy["threshold_policy_version"]),
        low_threshold=policy["low_threshold"],
        high_threshold=policy["high_threshold"],
        top_observed_reasons=tuple(reasons[:2]),
        top_model_associations=tuple(dict.fromkeys(model_associations))[:2],
        limitations=tuple(limitations),
        subgroup_restrictions=restriction_text,
        abstention_flags=tuple(dict.fromkeys(abstentions)),
        decision_ids=("D1", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D14"),
    )
