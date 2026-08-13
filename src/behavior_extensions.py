"""Training-only behavior extensions and target-quality sensitivity helpers.

This module deliberately leaves the Phase 1 clean dataset unchanged.  It reads
official NHANES supplemental files, merges them by cycle plus ``SEQN``, and
creates candidate fields for controlled development experiments.  The frozen
test cohort is not selected or scored here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


CYCLE_FILES = {
    "2013-2014": "H",
    "2015-2016": "I",
    "2017-2018": "J",
}

NUTRIENT_DAY2_COLUMNS: Mapping[str, str] = {
    "energy_kcal": "DR2TKCAL",
    "protein_g": "DR2TPROT",
    "carb_g": "DR2TCARB",
    "sugar_g": "DR2TSUGR",
    "fiber_g": "DR2TFIBE",
    "fat_total_g": "DR2TTFAT",
    "fat_sat_g": "DR2TSFAT",
    "sodium_mg": "DR2TSODI",
    "potassium_mg": "DR2TPOTA",
}

CURRENT_ACTIONABLE_FEATURES = [
    "energy_kcal",
    "protein_g",
    "carb_g",
    "sugar_g",
    "fat_total_g",
    "fat_sat_g",
    "fiber_g",
    "sodium_mg",
    "potassium_mg",
    "moderate_rec_min_week",
    "sedentary_min",
    "sleep_hours",
    "vigorous_rec_min_week",
    "avg_drinks_per_day",
]

TWO_DAY_ACTIONABLE_FEATURES = [
    f"{column}_two_day_mean" for column in NUTRIENT_DAY2_COLUMNS
] + [
    "moderate_rec_min_week",
    "sedentary_min",
    "sleep_hours",
    "vigorous_rec_min_week",
    "avg_drinks_per_day",
]

FULL_ACTIVITY_FEATURES = [
    f"{column}_two_day_mean" for column in NUTRIENT_DAY2_COLUMNS
] + [
    "vigorous_work_min_week",
    "moderate_work_min_week",
    "transport_min_week",
    "vigorous_rec_min_week",
    "moderate_rec_min_week",
    "sedentary_min",
    "sleep_hours",
    "avg_drinks_per_day",
]

ENGINEERED_BEHAVIOR_FEATURES = [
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
]

COMPONENT_FLAGS = [
    "waist_flag",
    "bp_flag",
    "triglycerides_flag",
    "hdl_flag",
    "hba1c_flag",
]


def _load_xpt(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_sas(path, format="xport")
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{path.name} missing required columns: {missing}")
    out = frame.loc[:, columns].copy()
    # pandas' XPORT reader can decode SAS/IBM numeric zero as a tiny positive
    # subnormal value (approximately 5.4e-79). Normalize only values far below
    # any physically meaningful questionnaire or measurement value.
    numeric = out.select_dtypes(include=["number"]).columns
    for column in numeric:
        tiny = out[column].notna() & out[column].abs().lt(1e-50)
        out.loc[tiny, column] = 0.0
    return out


def _with_uid(frame: pd.DataFrame, cycle: str) -> pd.DataFrame:
    out = frame.copy()
    out["SEQN"] = pd.to_numeric(out["SEQN"], errors="raise").astype("Int64")
    out.insert(0, "uid", cycle + "_" + out["SEQN"].astype("string"))
    if out["uid"].duplicated().any():
        raise ValueError(f"Duplicate UID in supplemental component for {cycle}")
    return out


def _pool_component(
    raw_dir: str | Path,
    stem: str,
    columns: list[str],
) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    frames = []
    for cycle, suffix in CYCLE_FILES.items():
        path = raw_dir / f"{stem}_{suffix}.xpt"
        frames.append(_with_uid(_load_xpt(path, columns), cycle))
    pooled = pd.concat(frames, ignore_index=True)
    if pooled["uid"].duplicated().any():
        raise ValueError(f"Pooled {stem} component contains duplicate UIDs")
    return pooled


def load_day2_nutrients(raw_dir: str | Path) -> pd.DataFrame:
    """Load reliable Day 2 total nutrients for all project cycles."""
    source_columns = ["SEQN", "DR2DRSTZ", *NUTRIENT_DAY2_COLUMNS.values()]
    pooled = _pool_component(raw_dir, "DR2TOT", source_columns)
    pooled["day2_recall_reliable"] = pooled["DR2DRSTZ"].eq(1)
    rename = {
        source: f"{clean_name}_day2"
        for clean_name, source in NUTRIENT_DAY2_COLUMNS.items()
    }
    pooled = pooled.rename(columns=rename)
    day2_columns = list(rename.values())
    pooled.loc[~pooled["day2_recall_reliable"], day2_columns] = np.nan
    return pooled[["uid", "day2_recall_reliable", *day2_columns]].copy()


def _clean_codes(series: pd.Series, sentinels: list[int]) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace(sentinels, np.nan)


def _weekly_minutes(
    yes_no: pd.Series,
    days: pd.Series,
    minutes: pd.Series,
) -> pd.Series:
    result = pd.Series(np.nan, index=yes_no.index, dtype="float64")
    result.loc[yes_no.eq(2)] = 0.0
    observed = yes_no.eq(1) & days.between(0, 7) & minutes.between(0, 1440)
    result.loc[observed] = days.loc[observed] * minutes.loc[observed]
    return result


def load_extended_activity(raw_dir: str | Path) -> pd.DataFrame:
    """Derive work, transport, recreation, and total weekly activity."""
    columns = [
        "SEQN",
        "PAQ605", "PAQ610", "PAD615",
        "PAQ620", "PAQ625", "PAD630",
        "PAQ635", "PAQ640", "PAD645",
        "PAQ650", "PAQ655", "PAD660",
        "PAQ665", "PAQ670", "PAD675",
        "PAD680",
    ]
    pooled = _pool_component(raw_dir, "PAQ", columns)
    for column in ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"]:
        pooled[column] = _clean_codes(pooled[column], [7, 9])
    for column in ["PAQ610", "PAQ625", "PAQ640", "PAQ655", "PAQ670"]:
        pooled[column] = _clean_codes(pooled[column], [77, 99])
    for column in ["PAD615", "PAD630", "PAD645", "PAD660", "PAD675", "PAD680"]:
        pooled[column] = _clean_codes(pooled[column], [7777, 9999])

    out = pooled[["uid"]].copy()
    out["vigorous_work_min_week"] = _weekly_minutes(
        pooled["PAQ605"], pooled["PAQ610"], pooled["PAD615"]
    )
    out["moderate_work_min_week"] = _weekly_minutes(
        pooled["PAQ620"], pooled["PAQ625"], pooled["PAD630"]
    )
    out["transport_min_week"] = _weekly_minutes(
        pooled["PAQ635"], pooled["PAQ640"], pooled["PAD645"]
    )
    out["vigorous_rec_min_week_extended"] = _weekly_minutes(
        pooled["PAQ650"], pooled["PAQ655"], pooled["PAD660"]
    )
    out["moderate_rec_min_week_extended"] = _weekly_minutes(
        pooled["PAQ665"], pooled["PAQ670"], pooled["PAD675"]
    )
    out["sedentary_min_extended"] = pooled["PAD680"]
    out["total_activity_min_week"] = out[
        [
            "vigorous_work_min_week",
            "moderate_work_min_week",
            "transport_min_week",
            "vigorous_rec_min_week_extended",
            "moderate_rec_min_week_extended",
        ]
    ].sum(axis=1, min_count=1)
    out["total_moderate_equivalent_min_week"] = (
        2 * out["vigorous_work_min_week"].fillna(0)
        + out["moderate_work_min_week"].fillna(0)
        + out["transport_min_week"].fillna(0)
        + 2 * out["vigorous_rec_min_week_extended"].fillna(0)
        + out["moderate_rec_min_week_extended"].fillna(0)
    )
    all_activity_missing = out[
        [
            "vigorous_work_min_week",
            "moderate_work_min_week",
            "transport_min_week",
            "vigorous_rec_min_week_extended",
            "moderate_rec_min_week_extended",
        ]
    ].isna().all(axis=1)
    out.loc[all_activity_missing, "total_moderate_equivalent_min_week"] = np.nan
    return out


def _yes_no_treatment(
    positive_sources: list[pd.Series],
    known_negative: pd.Series,
) -> pd.Series:
    result = pd.Series(np.nan, index=known_negative.index, dtype="float64")
    positive = pd.concat(positive_sources, axis=1).eq(1).any(axis=1)
    result.loc[known_negative] = 0.0
    result.loc[positive] = 1.0
    return result


def load_medication_and_smoking(raw_dir: str | Path) -> pd.DataFrame:
    """Load treatment indicators and a current-smoking behavior field."""
    bpq = _pool_component(
        raw_dir,
        "BPQ",
        ["SEQN", "BPQ020", "BPQ050A", "BPQ080", "BPQ100D"],
    )
    diq = _pool_component(
        raw_dir,
        "DIQ",
        ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    )
    smq = _pool_component(
        raw_dir,
        "SMQ",
        ["SEQN", "SMQ020", "SMQ040"],
    )
    for frame, columns in [
        (bpq, ["BPQ020", "BPQ050A", "BPQ080", "BPQ100D"]),
        (diq, ["DIQ010", "DIQ050", "DIQ070"]),
        (smq, ["SMQ020", "SMQ040"]),
    ]:
        for column in columns:
            frame[column] = _clean_codes(frame[column], [7, 9])

    bpq["bp_medication_current"] = _yes_no_treatment(
        [bpq["BPQ050A"]],
        bpq["BPQ020"].eq(2) | bpq["BPQ050A"].eq(2),
    )
    bpq["cholesterol_medication_proxy"] = _yes_no_treatment(
        [bpq["BPQ100D"]],
        bpq["BPQ080"].eq(2) | bpq["BPQ100D"].eq(2),
    )
    diq["diabetes_medication_current"] = _yes_no_treatment(
        [diq["DIQ050"], diq["DIQ070"]],
        diq["DIQ010"].isin([2, 3])
        | (diq["DIQ050"].eq(2) & diq["DIQ070"].eq(2)),
    )

    smq["current_smoker"] = np.nan
    smq.loc[smq["SMQ020"].eq(2), "current_smoker"] = 0.0
    smq.loc[
        smq["SMQ020"].eq(1) & smq["SMQ040"].isin([1, 2]),
        "current_smoker",
    ] = 1.0
    smq.loc[
        smq["SMQ020"].eq(1) & smq["SMQ040"].eq(3),
        "current_smoker",
    ] = 0.0

    out = bpq[
        ["uid", "bp_medication_current", "cholesterol_medication_proxy"]
    ].merge(
        diq[["uid", "diabetes_medication_current"]],
        on="uid",
        how="outer",
        validate="one_to_one",
    ).merge(
        smq[["uid", "current_smoker"]],
        on="uid",
        how="outer",
        validate="one_to_one",
    )
    return out


def _frequency_to_days_per_year(
    quantity: pd.Series,
    unit: pd.Series,
) -> pd.Series:
    """Convert H/I quantity-plus-unit drinking frequency to annual days."""
    out = pd.Series(np.nan, index=quantity.index, dtype="float64")
    valid_quantity = quantity.between(0, 366)
    multipliers = unit.map({1.0: 52.0, 2.0: 12.0, 3.0: 1.0})
    valid = valid_quantity & multipliers.notna()
    out.loc[valid] = quantity.loc[valid] * multipliers.loc[valid]
    out.loc[quantity.eq(0)] = 0.0
    return out.clip(upper=365)


def load_harmonized_alcohol(raw_dir: str | Path) -> pd.DataFrame:
    """Harmonize past-year alcohol volume across the questionnaire redesign.

    ALQ130 is drinks per *drinking day*, not drinks per calendar day. Past-year
    abstainers legitimately skip it. This loader reconstructs an approximate
    drinks/week exposure and an explicit abstinence indicator rather than
    treating every skip as generic missingness.
    """
    raw_dir = Path(raw_dir)
    frames = []
    for cycle, suffix in CYCLE_FILES.items():
        if suffix in {"H", "I"}:
            source = _with_uid(
                _load_xpt(
                    raw_dir / f"ALQ_{suffix}.xpt",
                    ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"],
                ),
                cycle,
            )
            for column in ["ALQ101", "ALQ110", "ALQ120U"]:
                source[column] = _clean_codes(source[column], [7, 9])
            source["ALQ120Q"] = _clean_codes(source["ALQ120Q"], [777, 999])
            source["ALQ130"] = _clean_codes(source["ALQ130"], [777, 999])
            annual_days = _frequency_to_days_per_year(
                source["ALQ120Q"],
                source["ALQ120U"],
            )
            abstinent = pd.Series(np.nan, index=source.index, dtype="float64")
            abstinent.loc[annual_days.eq(0)] = 1.0
            abstinent.loc[annual_days.gt(0)] = 0.0
        else:
            source = _with_uid(
                _load_xpt(
                    raw_dir / f"ALQ_{suffix}.xpt",
                    ["SEQN", "ALQ111", "ALQ121", "ALQ130"],
                ),
                cycle,
            )
            source["ALQ111"] = _clean_codes(source["ALQ111"], [7, 9])
            source["ALQ121"] = _clean_codes(source["ALQ121"], [77, 99])
            source["ALQ130"] = _clean_codes(source["ALQ130"], [777, 999])
            category_days = {
                0.0: 0.0,
                1.0: 365.0,
                2.0: 300.0,
                3.0: 182.0,
                4.0: 104.0,
                5.0: 52.0,
                6.0: 30.0,
                7.0: 12.0,
                8.0: 9.0,
                9.0: 4.5,
                10.0: 1.5,
            }
            annual_days = source["ALQ121"].map(category_days).astype("float64")
            abstinent = pd.Series(np.nan, index=source.index, dtype="float64")
            abstinent.loc[source["ALQ111"].eq(2) | annual_days.eq(0)] = 1.0
            abstinent.loc[source["ALQ111"].eq(1) & annual_days.gt(0)] = 0.0

        drinks_per_drinking_day = source["ALQ130"].where(
            source["ALQ130"].between(1, 95)
        )
        drinks_per_drinking_day.loc[abstinent.eq(1)] = 0.0
        annual_days.loc[abstinent.eq(1)] = 0.0
        estimated_weekly = drinks_per_drinking_day * annual_days / 52.0
        frame = source[["uid"]].copy()
        frame["alcohol_drinks_per_drinking_day"] = drinks_per_drinking_day
        frame["alcohol_drinking_days_per_year"] = annual_days
        frame["estimated_drinks_per_week"] = estimated_weekly
        frame["alcohol_abstinent_past_year"] = abstinent
        frames.append(frame)

    pooled = pd.concat(frames, ignore_index=True)
    if pooled["uid"].duplicated().any():
        raise ValueError("Pooled alcohol component contains duplicate UIDs")
    return pooled


def _bounded_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    minimum_denominator: float = 0.0,
) -> pd.Series:
    """Divide only when the denominator is observed and meaningfully positive."""
    valid = numerator.notna() & denominator.gt(minimum_denominator)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return result


def build_behavior_extension_dataset(
    clean: pd.DataFrame,
    raw_dir: str | Path,
) -> pd.DataFrame:
    """Attach supplemental fields and create behavior-engineering candidates."""
    if clean["uid"].isna().any() or clean["uid"].duplicated().any():
        raise ValueError("Clean dataset must contain unique, non-missing UIDs")
    out = clean.copy()
    out = out.merge(load_day2_nutrients(raw_dir), on="uid", how="left", validate="one_to_one")
    out = out.merge(load_extended_activity(raw_dir), on="uid", how="left", validate="one_to_one")
    out = out.merge(
        load_medication_and_smoking(raw_dir),
        on="uid",
        how="left",
        validate="one_to_one",
    )
    out = out.merge(
        load_harmonized_alcohol(raw_dir),
        on="uid",
        how="left",
        validate="one_to_one",
    )

    for clean_name in NUTRIENT_DAY2_COLUMNS:
        day1 = out[clean_name].where(out["diet_recall_status"].eq(1))
        day2 = out[f"{clean_name}_day2"]
        out[f"{clean_name}_two_day_mean"] = pd.concat([day1, day2], axis=1).mean(
            axis=1,
            skipna=True,
        )
    out["diet_days_n"] = (
        out["diet_recall_status"].eq(1).astype("int8")
        + out["day2_recall_reliable"].fillna(False).astype("int8")
    )

    # Use the independently rederived PAQ fields after checking they agree with
    # the existing recreation and sedentary columns.
    out["vigorous_rec_min_week"] = out[
        "vigorous_rec_min_week_extended"
    ].combine_first(out["vigorous_rec_min_week"])
    out["moderate_rec_min_week"] = out[
        "moderate_rec_min_week_extended"
    ].combine_first(out["moderate_rec_min_week"])
    out["sedentary_min"] = out["sedentary_min_extended"].combine_first(
        out["sedentary_min"]
    )

    energy = out["energy_kcal_two_day_mean"]
    out["protein_pct_energy"] = 100 * _bounded_ratio(
        4 * out["protein_g_two_day_mean"], energy
    )
    out["carb_pct_energy"] = 100 * _bounded_ratio(
        4 * out["carb_g_two_day_mean"], energy
    )
    out["fat_pct_energy"] = 100 * _bounded_ratio(
        9 * out["fat_total_g_two_day_mean"], energy
    )
    out["sat_fat_pct_energy"] = 100 * _bounded_ratio(
        9 * out["fat_sat_g_two_day_mean"], energy
    )
    for nutrient in ["sugar_g", "fiber_g", "sodium_mg", "potassium_mg"]:
        out[f"{nutrient}_per_1000kcal"] = 1000 * _bounded_ratio(
            out[f"{nutrient}_two_day_mean"],
            energy,
        )
    out["sodium_potassium_ratio"] = _bounded_ratio(
        out["sodium_mg_two_day_mean"],
        out["potassium_mg_two_day_mean"],
    )
    out["active_sedentary_ratio"] = _bounded_ratio(
        out["total_moderate_equivalent_min_week"],
        7 * out["sedentary_min"],
        minimum_denominator=1.0,
    )
    out["sleep_distance_from_7_to_9"] = np.select(
        [out["sleep_hours"].lt(7), out["sleep_hours"].gt(9)],
        [7 - out["sleep_hours"], out["sleep_hours"] - 9],
        default=0.0,
    )
    out.loc[out["sleep_hours"].isna(), "sleep_distance_from_7_to_9"] = np.nan
    return out


def _targets_from_flags(flags: pd.DataFrame) -> pd.DataFrame:
    """Reapply the existing generalized deterministic rule to supplied flags."""
    out = flags.loc[:, COMPONENT_FLAGS].astype("Int8").copy()
    out["component_count_known"] = out[COMPONENT_FLAGS].sum(
        axis=1,
        min_count=1,
    ).astype("Int8")
    out["component_known_n"] = out[COMPONENT_FLAGS].notna().sum(axis=1).astype("Int8")
    all_five = out[COMPONENT_FLAGS].notna().all(axis=1)
    known_positive = out["component_count_known"]
    missing_n = len(COMPONENT_FLAGS) - out["component_known_n"]
    definitely_positive = known_positive.ge(3).fillna(False)
    definitely_negative = known_positive.add(missing_n).lt(3).fillna(False)
    determinable = definitely_positive | definitely_negative

    strict = pd.Series(pd.NA, index=out.index, dtype="Int8")
    strict.loc[all_five] = out.loc[all_five, COMPONENT_FLAGS].sum(axis=1).ge(3).astype("int8")
    primary = pd.Series(pd.NA, index=out.index, dtype="Int8")
    primary.loc[determinable] = definitely_positive.loc[determinable].astype("int8")
    out["strict"] = strict
    out["primary"] = primary
    return out


def medication_augmented_target_audit(extended: pd.DataFrame) -> pd.DataFrame:
    """Create a BP/diabetes-treatment target sensitivity without overwriting it.

    Current hypertension treatment makes the BP component positive. Current
    insulin or diabetes-pill use makes the project's HbA1c/glucose proxy
    component positive. The cholesterol-treatment field is retained only as an
    audit proxy because it cannot identify whether triglyceride or HDL treatment
    is the relevant indication.
    """
    required = set(COMPONENT_FLAGS + [
        "bp_medication_current",
        "diabetes_medication_current",
    ])
    missing = sorted(required.difference(extended.columns))
    if missing:
        raise KeyError(f"Target audit missing columns: {missing}")
    original = _targets_from_flags(extended[COMPONENT_FLAGS])
    augmented_flags = extended[COMPONENT_FLAGS].copy()
    augmented_flags.loc[extended["bp_medication_current"].eq(1), "bp_flag"] = 1
    augmented_flags.loc[
        extended["diabetes_medication_current"].eq(1),
        "hba1c_flag",
    ] = 1
    augmented = _targets_from_flags(augmented_flags)

    return pd.DataFrame(
        {
            "uid": extended["uid"],
            "original_primary": original["primary"],
            "medication_augmented_primary": augmented["primary"],
            "original_strict": original["strict"],
            "medication_augmented_strict": augmented["strict"],
            "original_bp_flag": original["bp_flag"],
            "medication_augmented_bp_flag": augmented["bp_flag"],
            "original_hba1c_flag": original["hba1c_flag"],
            "medication_augmented_hba1c_flag": augmented["hba1c_flag"],
            "bp_medication_current": extended["bp_medication_current"],
            "diabetes_medication_current": extended["diabetes_medication_current"],
            "cholesterol_medication_proxy": extended[
                "cholesterol_medication_proxy"
            ],
        }
    )
