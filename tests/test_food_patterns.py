import pandas as pd
import pytest

from src.food_patterns import FOOD_PATTERN_FEATURES, aggregate_day1_food_patterns


def test_fped_values_are_scaled_by_grams_and_summed_by_participant():
    foods = pd.DataFrame(
        {
            "SEQN": [1, 1, 2],
            "DR1ILINE": [1, 2, 1],
            "DR1DRSTZ": [1, 1, 1],
            "DR1IFDCD": [100, 200, 999],
            "DR1IGRMS": [50.0, 100.0, 10.0],
        }
    )
    base = {
        "FOODCODE": [100, 200],
        "F_TOTAL (cup eq.)": [2.0, 1.0],
        "V_TOTAL (cup eq.)": [0.0, 1.0],
        "G_WHOLE (oz. eq.)": [0.0, 0.0],
        "G_REFINED (oz. eq.)": [0.0, 0.0],
        "D_TOTAL (cup eq.)": [0.0, 0.0],
        "PF_TOTAL (oz. eq.)": [0.0, 0.0],
        "ADD_SUGARS (tsp. eq.)": [0.0, 0.0],
        "SOLID_FATS (grams)": [0.0, 0.0],
    }
    aggregated, failures, audit = aggregate_day1_food_patterns(foods, pd.DataFrame(base))
    assert aggregated.loc[0, "fruit_cup_eq_day1"] == pytest.approx(2.0)
    assert aggregated.loc[0, "vegetable_cup_eq_day1"] == pytest.approx(1.0)
    assert set(FOOD_PATTERN_FEATURES).issubset(aggregated.columns)
    assert failures.iloc[0]["food_code"] == 999
    assert audit["unmapped_food_record_n"] == 1
