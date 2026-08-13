"""Single-cycle NHANES Individual Foods × USDA FPED feature construction."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


FPED_COLUMN_MAP: Mapping[str, str] = {
    "F_TOTAL (cup eq.)": "fruit_cup_eq_day1",
    "V_TOTAL (cup eq.)": "vegetable_cup_eq_day1",
    "G_WHOLE (oz. eq.)": "whole_grain_oz_eq_day1",
    "G_REFINED (oz. eq.)": "refined_grain_oz_eq_day1",
    "D_TOTAL (cup eq.)": "dairy_cup_eq_day1",
    "PF_TOTAL (oz. eq.)": "protein_food_oz_eq_day1",
    "ADD_SUGARS (tsp. eq.)": "added_sugar_tsp_eq_day1",
    "SOLID_FATS (grams)": "solid_fat_g_day1",
}

FOOD_PATTERN_FEATURES = list(FPED_COLUMN_MAP.values())


def aggregate_day1_food_patterns(
    individual_foods: pd.DataFrame,
    fped_per_100g: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Map reliable Day 1 foods to eight transparent FPED aggregates.

    FPED values are defined per 100 grams. Each food-record component is
    therefore ``reported grams / 100 × FPED value`` before participant-level
    summation.
    """
    individual_required = {
        "SEQN",
        "DR1ILINE",
        "DR1DRSTZ",
        "DR1IFDCD",
        "DR1IGRMS",
    }
    fped_required = {"FOODCODE", *FPED_COLUMN_MAP}
    missing_individual = sorted(individual_required.difference(individual_foods.columns))
    missing_fped = sorted(fped_required.difference(fped_per_100g.columns))
    if missing_individual:
        raise KeyError(f"Individual Foods missing columns: {missing_individual}")
    if missing_fped:
        raise KeyError(f"FPED missing columns: {missing_fped}")

    foods = individual_foods.loc[
        individual_foods["DR1DRSTZ"].eq(1), list(individual_required)
    ].copy()
    foods["SEQN"] = pd.to_numeric(foods["SEQN"], errors="raise").astype("Int64")
    foods["food_code"] = pd.to_numeric(
        foods["DR1IFDCD"], errors="coerce"
    ).astype("Int64")
    foods["reported_grams"] = pd.to_numeric(foods["DR1IGRMS"], errors="coerce")
    if foods[["SEQN", "DR1ILINE"]].duplicated().any():
        raise ValueError("Reliable Individual Foods rows are not unique by SEQN + line")

    fped = fped_per_100g[["FOODCODE", *FPED_COLUMN_MAP]].copy()
    fped["food_code"] = pd.to_numeric(fped["FOODCODE"], errors="raise").astype("Int64")
    if fped["food_code"].duplicated().any():
        raise ValueError("FPED contains duplicate food codes")
    fped = fped.drop(columns="FOODCODE").rename(columns=FPED_COLUMN_MAP)

    merged = foods.merge(
        fped,
        on="food_code",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    component_observed = merged[FOOD_PATTERN_FEATURES].notna().all(axis=1)
    merged["mapping_ok"] = merged["_merge"].eq("both") & component_observed

    failures = (
        merged.loc[~merged["mapping_ok"]]
        .groupby("food_code", dropna=False)
        .agg(
            food_record_n=("DR1ILINE", "size"),
            participant_n=("SEQN", "nunique"),
            reported_grams=("reported_grams", "sum"),
        )
        .reset_index()
        .sort_values("food_record_n", ascending=False)
    )

    mapped = merged.loc[merged["mapping_ok"]].copy()
    for feature in FOOD_PATTERN_FEATURES:
        mapped[feature] = mapped[feature] * mapped["reported_grams"] / 100.0
    aggregated = (
        mapped.groupby("SEQN", as_index=False)[FOOD_PATTERN_FEATURES]
        .sum(min_count=1)
        .sort_values("SEQN")
        .reset_index(drop=True)
    )
    aggregated.insert(0, "uid", "2017-2018_" + aggregated["SEQN"].astype("string"))

    audit = {
        "reliable_food_record_n": int(len(foods)),
        "reliable_participant_n": int(foods["SEQN"].nunique()),
        "mapped_food_record_n": int(merged["mapping_ok"].sum()),
        "unmapped_food_record_n": int((~merged["mapping_ok"]).sum()),
        "food_record_mapping_rate": float(merged["mapping_ok"].mean()),
        "mapped_participant_n": int(aggregated["SEQN"].nunique()),
        "unmapped_unique_food_code_n": int(failures["food_code"].nunique(dropna=True)),
        "formula": "reported grams / 100 × FPED component per 100 grams; sum by SEQN",
        "cycle": "2017-2018",
        "day": "Day 1 reliable recall only",
    }
    return aggregated, failures, audit


def food_pattern_feature_decisions(fped_columns: list[str]) -> pd.DataFrame:
    """Record included and rejected FPED components without hiding negatives."""
    rows = []
    for column in fped_columns:
        if column in {"FOODCODE", "DESCRIPTION"}:
            continue
        if column in FPED_COLUMN_MAP:
            decision = "included"
            output = FPED_COLUMN_MAP[column]
            reason = "Broad, understandable food-pattern domain with direct recommendation utility."
        else:
            decision = "rejected_for_first_demo"
            output = ""
            reason = (
                "Fine-grained FPED subcomponent or overlapping total; deferred to avoid redundant "
                "features, unstable importance, and an unnecessarily complex first demo."
            )
        rows.append(
            {
                "fped_source_column": column,
                "decision": decision,
                "output_feature": output,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)
