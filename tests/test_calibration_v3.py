import pickle

import numpy as np
import pandas as pd

from src.calibration_v3 import (
    CALIBRATOR_TYPES,
    ProbabilityCalibrator,
    nested_cross_fitted_tier,
    select_calibrator,
    summarize_calibration_stability,
    summarize_calibrators,
)
from src.modular_risk import TierDefinition
from src.thresholds_v3 import apply_band_policy, select_global_band_policy


def _synthetic_tier_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20260803)
    rows = []
    for cycle_index, cycle in enumerate(("A", "B", "C")):
        for index in range(60):
            x = rng.normal() + cycle_index * 0.1
            probability = 1 / (1 + np.exp(-(1.2 * x - 0.2)))
            rows.append(
                {
                    "uid": f"{cycle}_{index}",
                    "cycle": cycle,
                    "age": 20 + index % 60,
                    "sex": 1 + index % 2,
                    "x": x,
                    "target": int(rng.random() < probability),
                }
            )
    return pd.DataFrame(rows)


def test_nested_calibration_is_outer_cycle_oof_and_bounded():
    frame = _synthetic_tier_frame()
    definition = TierDefinition(
        "synthetic",
        "synthetic_task",
        ("x",),
        (),
        (),
        "test",
    )
    predictions = nested_cross_fitted_tier(frame, definition, target_column="target")
    assert len(predictions) == len(frame) * len(CALIBRATOR_TYPES)
    assert predictions.groupby(["uid", "calibrator_type"]).size().eq(1).all()
    assert predictions["cycle"].eq(predictions["outer_validation_cycle"]).all()
    assert predictions["calibrated_score"].between(0, 1).all()


def test_calibrators_serialize_and_keep_probability_bounds():
    scores = np.linspace(0.02, 0.98, 100)
    labels = (scores + np.sin(scores * 10) * 0.05 > 0.5).astype(int)
    for kind in CALIBRATOR_TYPES:
        fitted = ProbabilityCalibrator(kind).fit(scores, labels)
        restored = pickle.loads(pickle.dumps(fitted))
        prediction = restored.predict([-0.5, 0.2, 0.8, 1.5])
        assert np.isfinite(prediction).all()
        assert ((prediction > 0) & (prediction < 1)).all()


def test_calibrator_selection_returns_supported_candidate_metadata():
    frame = _synthetic_tier_frame()
    definition = TierDefinition("synthetic", "task", ("x",), (), (), "test")
    predictions = nested_cross_fitted_tier(frame, definition, target_column="target")
    summary = summarize_calibrators(predictions)
    stability = summarize_calibration_stability(predictions)
    selection = select_calibrator(summary, stability)
    assert selection["selected_calibrator"] in CALIBRATOR_TYPES
    assert set(selection["candidate_diagnostics"]) == set(CALIBRATOR_TYPES)
    assert selection["decision_ids"] == ["D1", "D4", "D5", "D6", "D7", "D8"]


def _threshold_frame(tier: str = "ABC_behavior_context_body") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    scores = np.linspace(0.01, 0.99, 600)
    labels = (rng.random(600) < scores).astype(int)
    return pd.DataFrame(
        {
            "uid": [f"u{i}" for i in range(600)],
            "tier": tier,
            "calibrator_type": "sigmoid",
            "calibration_version": "test",
            "calibrated_score": scores,
            "y_true": labels,
            "cycle": np.repeat(["A", "B", "C"], 200),
            "age": np.tile(np.arange(20, 80), 10),
            "sex": np.tile([1, 2], 300),
        }
    )


def test_r1_never_uses_automatic_point_five_fallback():
    frame = _threshold_frame("A_behavior")
    policy, _, _ = select_global_band_policy(
        frame,
        tier="A_behavior",
        calibrator_type="sigmoid",
        exact_probability_supported=True,
    )
    assert not policy["global_policy_supported"]
    assert policy["low_threshold"] is None
    assert policy["high_threshold"] is None
    assert "D4" in " ".join(policy["failure_reasons"])
    assigned = apply_band_policy(frame, policy)
    assert assigned["risk_band"].eq("INCONCLUSIVE").all()


def test_band_boundaries_apply_low_elevated_high_without_point_five_default():
    frame = _threshold_frame()
    policy, _, _ = select_global_band_policy(
        frame,
        tier="ABC_behavior_context_body",
        calibrator_type="sigmoid",
        exact_probability_supported=True,
    )
    if policy["global_policy_supported"]:
        assert policy["low_threshold"] < policy["high_threshold"]
        assert not (
            policy["low_threshold"] == 0.5 or policy["high_threshold"] == 0.5
        )
        assigned = apply_band_policy(frame, policy)
        assert set(assigned["risk_band"]).issubset(
            {"LOW", "ELEVATED", "HIGH", "INCONCLUSIVE"}
        )
