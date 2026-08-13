import numpy as np

from src.risk_engine_v3 import assess_risk
from src.thresholds_v3 import THRESHOLD_POLICY_VERSION


class _BaseModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, frame):
        return np.tile([1 - self.probability, self.probability], (len(frame), 1))


class _Calibrator:
    def predict(self, scores):
        return np.asarray(scores, dtype=float)


def _policy(supported=True):
    return {
        "global_policy_supported": supported,
        "low_threshold": 0.25 if supported else None,
        "high_threshold": 0.65 if supported else None,
        "threshold_policy_version": THRESHOLD_POLICY_VERSION,
        "subgroup_restrictions": [],
        "failure_reasons": [] if supported else ["unsupported test tier"],
    }


def _bundle(tier, features, probability=0.7, supported=True):
    return {
        "tier": tier,
        "features": list(features),
        "base_model": _BaseModel(probability),
        "calibrator": _Calibrator(),
        "model_version": "test_model",
        "calibration_version": "test_calibration",
        "threshold_policy": _policy(supported),
    }


def _bundles():
    behavior = [f"b{i}" for i in range(6)]
    return {
        "A_behavior": _bundle("A_behavior", behavior, supported=False),
        "AB_behavior_context": _bundle(
            "AB_behavior_context", [*behavior, "age", "sex"], supported=False
        ),
        "ABC_behavior_context_body": _bundle(
            "ABC_behavior_context_body", [*behavior, "age", "sex", "bmi"]
        ),
        "D1_waist": _bundle("D1_waist", ["waist_cm"]),
        "D2_waist_hba1c": _bundle("D2_waist_hba1c", ["waist_cm", "hba1c"]),
        "D3_waist_hba1c_lipids": _bundle(
            "D3_waist_hba1c_lipids",
            ["waist_cm", "hba1c", "hdl", "triglycerides"],
        ),
    }


def _behavior_inputs():
    return {f"b{i}": float(i) for i in range(6)}


def test_r1_r2_r3_routing_and_internal_probability_not_displayed():
    bundles = _bundles()
    r1 = assess_risk(_behavior_inputs(), bundles)
    assert r1.assessment_tier == "A_behavior"
    assert r1.risk_result == "INCONCLUSIVE"

    r2 = assess_risk({**_behavior_inputs(), "age": 45, "sex": 2}, bundles)
    assert r2.assessment_tier == "AB_behavior_context"
    assert r2.risk_result == "INCONCLUSIVE"

    r3 = assess_risk(
        {**_behavior_inputs(), "age": 45, "sex": 2, "bmi": 31}, bundles
    )
    assert r3.assessment_tier == "ABC_behavior_context_body"
    assert r3.risk_result == "HIGH"
    assert r3.calibrated_score_internal == 0.7
    assert r3.numeric_probability_display_allowed is False


def test_r3_derives_bmi_only_from_observed_height_and_weight():
    bundles = _bundles()
    inputs = {
        **_behavior_inputs(),
        "age": 42,
        "sex": 1,
        "height_cm": 180,
        "weight_kg": 90,
    }
    result = assess_risk(inputs, bundles)
    assert result.assessment_tier == "ABC_behavior_context_body"
    assert "derived from observed" in result.top_observed_reasons[0]

    imputed = assess_risk(inputs, bundles, imputed_fields=["weight_kg"])
    assert imputed.assessment_tier == "AB_behavior_context"


def test_partial_clinical_routes_to_most_supported_available_tier():
    bundles = _bundles()
    d1 = assess_risk({"waist_cm": 104}, bundles)
    assert d1.assessment_tier == "D1_waist"
    d2 = assess_risk({"waist_cm": 104, "hba1c": 6.1}, bundles)
    assert d2.assessment_tier == "D2_waist_hba1c"
    d3 = assess_risk(
        {"waist_cm": 104, "hba1c": 6.1, "hdl": 38, "triglycerides": 180},
        bundles,
    )
    assert d3.assessment_tier == "D3_waist_hba1c_lipids"


def test_r5_rule_has_priority_and_is_deterministic():
    flags = {
        "waist_flag": 1,
        "bp_flag": 1,
        "triglycerides_flag": 1,
        "hdl_flag": 0,
        "hba1c_flag": 0,
    }
    result = assess_risk(flags, _bundles())
    assert result.assessment_tier == "R5_complete_rule"
    assert result.risk_result == "HIGH"
    assert result.raw_score is None
    assert result.calibration_version == "not_applicable"


def test_imputed_clinical_value_does_not_select_partial_tier():
    result = assess_risk(
        {"waist_cm": 104, "hba1c": 6.1},
        _bundles(),
        imputed_fields=["waist_cm"],
    )
    assert not result.assessment_tier.startswith("D")
    assert result.risk_result == "INCONCLUSIVE"


def test_output_contract_contains_required_fields():
    result = assess_risk(
        {**_behavior_inputs(), "age": 45, "sex": 2, "bmi": 29}, _bundles()
    ).to_dict()
    required = {
        "risk_result",
        "raw_score",
        "calibrated_score_internal",
        "numeric_probability_display_allowed",
        "assessment_type",
        "assessment_tier",
        "data_support_label",
        "data_blocks_used",
        "data_blocks_missing",
        "model_version",
        "calibration_version",
        "threshold_policy_version",
        "low_threshold",
        "high_threshold",
        "top_observed_reasons",
        "top_model_associations",
        "limitations",
        "subgroup_restrictions",
        "abstention_flags",
    }
    assert required.issubset(result)
