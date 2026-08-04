import pandas as pd

from src.external_cycle_v3 import freeze_eligibility


def test_freeze_uses_observability_not_outcome_values():
    row = {"uid": "x", "cycle": "2011-2012", "age": 40, "sex": 2, "bmi": 25,
           "waist_cm": 90, "bp_systolic_mean": 120, "bp_diastolic_mean": 80,
           "hba1c": 5.4, "hdl": 55, "triglycerides": 100}
    from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
    row.update({feature: 1.0 for feature in ENGINEERED_BEHAVIOR_FEATURES})
    frozen = freeze_eligibility(pd.DataFrame([row])).iloc[0]
    assert frozen["R3_feature_eligible"]
    assert frozen["R5_complete_measurement_eligible"]
    assert "metabolic_syndrome" not in frozen.index
