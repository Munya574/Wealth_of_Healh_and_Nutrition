"""Harmonize untouched NHANES 2011–2012 for one locked v3 evaluation (D13)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.preprocessing import derive_bp_means, normalize_xpt_zero_artifact
from src.target import add_metabolic_targets


EXTERNAL_CYCLE = "2011-2012"


def _read(root: Path, stem: str, columns: list[str]) -> pd.DataFrame:
    path = root / f"{stem}_G.xpt"
    frame = normalize_xpt_zero_artifact(pd.read_sas(path, format="xport"))
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")
    return frame[columns].copy()


def _clean(series: pd.Series, codes: list[int]) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace(codes, np.nan)


def _weekly(yes: pd.Series, days: pd.Series, minutes: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=yes.index, dtype="float64")
    result.loc[yes.eq(2)] = 0.0
    observed = yes.eq(1) & days.between(0, 7) & minutes.between(0, 1440)
    result.loc[observed] = days.loc[observed] * minutes.loc[observed]
    return result


def _ratio(numerator: pd.Series, denominator: pd.Series, minimum: float = 0) -> pd.Series:
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    valid = numerator.notna() & denominator.gt(minimum)
    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return result


def build_external_features(root: str | Path, *, add_outcomes: bool) -> pd.DataFrame:
    root = Path(root)
    demo = _read(root, "DEMO", ["SEQN", "RIAGENDR", "RIDAGEYR", "DMDEDUC2", "INDFMPIR"])
    demo = demo.rename(columns={
        "RIAGENDR": "sex", "RIDAGEYR": "age", "DMDEDUC2": "education",
        "INDFMPIR": "income_poverty_ratio",
    })
    demo = demo[demo["age"].ge(20)].copy()
    demo.insert(0, "uid", EXTERNAL_CYCLE + "_" + demo["SEQN"].astype("int64").astype(str))
    demo.insert(2, "cycle", EXTERNAL_CYCLE)

    day1_columns = {
        "energy_kcal": "DR1TKCAL", "protein_g": "DR1TPROT", "carb_g": "DR1TCARB",
        "sugar_g": "DR1TSUGR", "fiber_g": "DR1TFIBE", "fat_total_g": "DR1TTFAT",
        "fat_sat_g": "DR1TSFAT", "sodium_mg": "DR1TSODI", "potassium_mg": "DR1TPOTA",
    }
    day2_columns = {name: source.replace("DR1", "DR2") for name, source in day1_columns.items()}
    day1 = _read(root, "DR1TOT", ["SEQN", "DR1DRSTZ", *day1_columns.values()])
    day2 = _read(root, "DR2TOT", ["SEQN", "DR2DRSTZ", *day2_columns.values()])
    day1 = day1.rename(columns={source: name for name, source in day1_columns.items()})
    day2 = day2.rename(columns={source: f"{name}_day2" for name, source in day2_columns.items()})
    day1["diet_recall_status"] = day1["DR1DRSTZ"]
    day1["diet_recall_reliable"] = day1["DR1DRSTZ"].eq(1)
    day1.loc[~day1["diet_recall_reliable"], list(day1_columns)] = np.nan
    day2["day2_recall_reliable"] = day2["DR2DRSTZ"].eq(1)
    day2_names = [f"{name}_day2" for name in day2_columns]
    day2.loc[~day2["day2_recall_reliable"], day2_names] = np.nan

    paq_columns = [
        "SEQN", "PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630",
        "PAQ635", "PAQ640", "PAD645", "PAQ650", "PAQ655", "PAD660",
        "PAQ665", "PAQ670", "PAD675", "PAD680",
    ]
    paq = _read(root, "PAQ", paq_columns)
    for column in ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"]:
        paq[column] = _clean(paq[column], [7, 9])
    for column in ["PAQ610", "PAQ625", "PAQ640", "PAQ655", "PAQ670"]:
        paq[column] = _clean(paq[column], [77, 99])
    for column in ["PAD615", "PAD630", "PAD645", "PAD660", "PAD675", "PAD680"]:
        paq[column] = _clean(paq[column], [7777, 9999])
    activity = paq[["SEQN"]].copy()
    activity["vigorous_work_min_week"] = _weekly(paq.PAQ605, paq.PAQ610, paq.PAD615)
    activity["moderate_work_min_week"] = _weekly(paq.PAQ620, paq.PAQ625, paq.PAD630)
    activity["transport_min_week"] = _weekly(paq.PAQ635, paq.PAQ640, paq.PAD645)
    activity["vigorous_rec_min_week"] = _weekly(paq.PAQ650, paq.PAQ655, paq.PAD660)
    activity["moderate_rec_min_week"] = _weekly(paq.PAQ665, paq.PAQ670, paq.PAD675)
    activity["sedentary_min"] = paq.PAD680
    components = [
        "vigorous_work_min_week", "moderate_work_min_week", "transport_min_week",
        "vigorous_rec_min_week", "moderate_rec_min_week",
    ]
    activity["total_moderate_equivalent_min_week"] = (
        2 * activity["vigorous_work_min_week"].fillna(0)
        + activity["moderate_work_min_week"].fillna(0)
        + activity["transport_min_week"].fillna(0)
        + 2 * activity["vigorous_rec_min_week"].fillna(0)
        + activity["moderate_rec_min_week"].fillna(0)
    )
    activity.loc[activity[components].isna().all(axis=1), "total_moderate_equivalent_min_week"] = np.nan

    smq = _read(root, "SMQ", ["SEQN", "SMQ020", "SMQ040"])
    smq["current_smoker"] = np.nan
    smq.loc[smq.SMQ020.eq(2), "current_smoker"] = 0.0
    smq.loc[smq.SMQ020.eq(1) & smq.SMQ040.isin([1, 2]), "current_smoker"] = 1.0
    smq.loc[smq.SMQ020.eq(1) & smq.SMQ040.eq(3), "current_smoker"] = 0.0

    alcohol = _read(root, "ALQ", ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"])
    for column in ["ALQ101", "ALQ110", "ALQ120U"]:
        alcohol[column] = _clean(alcohol[column], [7, 9])
    alcohol["ALQ120Q"] = _clean(alcohol["ALQ120Q"], [777, 999])
    alcohol["ALQ130"] = _clean(alcohol["ALQ130"], [777, 999])
    annual_days = alcohol["ALQ120Q"] * alcohol["ALQ120U"].map({1.0: 52, 2.0: 12, 3.0: 1})
    annual_days = annual_days.clip(upper=365)
    abstinent = pd.Series(np.nan, index=alcohol.index, dtype="float64")
    abstinent.loc[annual_days.eq(0)] = 1.0
    abstinent.loc[annual_days.gt(0)] = 0.0
    drinks = alcohol["ALQ130"].where(alcohol["ALQ130"].between(1, 95))
    drinks.loc[abstinent.eq(1)] = 0
    annual_days.loc[abstinent.eq(1)] = 0
    alcohol["estimated_drinks_per_week"] = drinks * annual_days / 52
    alcohol["alcohol_abstinent_past_year"] = abstinent

    sleep = _read(root, "SLQ", ["SEQN", "SLD010H"]).rename(columns={"SLD010H": "sleep_hours"})
    sleep["sleep_hours"] = _clean(sleep["sleep_hours"], [77, 99])

    body = _read(root, "BMX", ["SEQN", "BMXBMI", "BMXWAIST"]).rename(
        columns={"BMXBMI": "bmi", "BMXWAIST": "waist_cm"}
    )
    bp = derive_bp_means(_read(root, "BPX", [
        "SEQN", "BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3", "BPXSY4", "BPXDI4",
    ]))
    ghb = _read(root, "GHB", ["SEQN", "LBXGH"]).rename(columns={"LBXGH": "hba1c"})
    hdl = _read(root, "HDL", ["SEQN", "LBDHDD"]).rename(columns={"LBDHDD": "hdl"})
    trig = _read(root, "TRIGLY", ["SEQN", "LBXTR"]).rename(columns={"LBXTR": "triglycerides"})

    out = demo.copy()
    for frame in (day1, day2, activity, smq[["SEQN", "current_smoker"]], alcohol[["SEQN", "estimated_drinks_per_week", "alcohol_abstinent_past_year"]], sleep, body, bp, ghb, hdl, trig):
        out = out.merge(frame, on="SEQN", how="left", validate="one_to_one")

    for name in day1_columns:
        out[f"{name}_two_day_mean"] = out[[name, f"{name}_day2"]].mean(axis=1, skipna=True)
    energy = out["energy_kcal_two_day_mean"]
    out["protein_pct_energy"] = 100 * _ratio(4 * out["protein_g_two_day_mean"], energy)
    out["carb_pct_energy"] = 100 * _ratio(4 * out["carb_g_two_day_mean"], energy)
    out["fat_pct_energy"] = 100 * _ratio(9 * out["fat_total_g_two_day_mean"], energy)
    out["sat_fat_pct_energy"] = 100 * _ratio(9 * out["fat_sat_g_two_day_mean"], energy)
    for nutrient in ["sugar_g", "fiber_g", "sodium_mg", "potassium_mg"]:
        out[f"{nutrient}_per_1000kcal"] = 1000 * _ratio(out[f"{nutrient}_two_day_mean"], energy)
    out["sodium_potassium_ratio"] = _ratio(out["sodium_mg_two_day_mean"], out["potassium_mg_two_day_mean"])
    out["active_sedentary_ratio"] = _ratio(out["total_moderate_equivalent_min_week"], 7 * out["sedentary_min"], 1)
    out["sleep_distance_from_7_to_9"] = np.select(
        [out["sleep_hours"].lt(7), out["sleep_hours"].gt(9)],
        [7 - out["sleep_hours"], out["sleep_hours"] - 9], default=0.0,
    )
    out.loc[out["sleep_hours"].isna(), "sleep_distance_from_7_to_9"] = np.nan
    missing = sorted(set(ENGINEERED_BEHAVIOR_FEATURES).difference(out.columns))
    if missing:
        raise AssertionError(f"External feature harmonization missing: {missing}")
    if add_outcomes:
        out = add_metabolic_targets(out)
    return out


def freeze_eligibility(features: pd.DataFrame) -> pd.DataFrame:
    behavior_observed_n = features[ENGINEERED_BEHAVIOR_FEATURES].notna().sum(axis=1)
    complete_measurements = features[[
        "waist_cm", "bp_systolic_mean", "bp_diastolic_mean", "hba1c", "hdl", "triglycerides",
    ]].notna().all(axis=1)
    return pd.DataFrame({
        "uid": features["uid"], "cycle": features["cycle"],
        "adult_age_20_plus": True,
        "observed_behavior_n": behavior_observed_n,
        "R1_feature_eligible": behavior_observed_n.ge(5),
        "R2_feature_eligible": behavior_observed_n.ge(5) & features[["age", "sex"]].notna().all(axis=1),
        "R3_feature_eligible": behavior_observed_n.ge(5) & features[["age", "sex", "bmi"]].notna().all(axis=1),
        "D1_feature_eligible": features["waist_cm"].notna(),
        "D2_feature_eligible": features[["waist_cm", "hba1c"]].notna().all(axis=1),
        "D3_feature_eligible": features[["waist_cm", "hba1c", "hdl", "triglycerides"]].notna().all(axis=1),
        "R5_complete_measurement_eligible": complete_measurements,
    })
