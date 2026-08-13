"""Diet–metabolic association helpers, kept separate from prediction (D11–D12)."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


OUTCOMES = {
    "overall_metabolic_syndrome": "metabolic_syndrome",
    "waist_component": "waist_flag",
    "hba1c_component": "hba1c_flag",
    "hdl_component": "hdl_flag",
    "triglyceride_component": "triglycerides_flag",
    "blood_pressure_component": "bp_flag",
}

NUTRIENT_EXPOSURES = [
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
]

FOOD_PATTERN_EXPOSURES = [
    "fruit_cup_eq_day1",
    "vegetable_cup_eq_day1",
    "whole_grain_oz_eq_day1",
    "refined_grain_oz_eq_day1",
    "dairy_cup_eq_day1",
    "protein_food_oz_eq_day1",
    "added_sugar_tsp_eq_day1",
    "solid_fat_g_day1",
]


def standardize(series: pd.Series) -> tuple[pd.Series, float, float]:
    numeric = pd.to_numeric(series, errors="coerce")
    mean = float(numeric.mean())
    sd = float(numeric.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Exposure has no usable variation")
    return (numeric - mean) / sd, mean, sd


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return result
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    result[valid] = restored
    return result


def evidence_label(
    *, q_value: float, ci_low: float, ci_high: float,
    cycle_concordance: float | None, cycle_n: int,
) -> str:
    if cycle_n < 2 or cycle_concordance is None or not np.isfinite(cycle_concordance):
        return "uncertain" if q_value < 0.05 or not (ci_low <= 1 <= ci_high) else "unsupported"
    if cycle_concordance < 2 / 3:
        return "inconsistent"
    if q_value < 0.05 and not (ci_low <= 1 <= ci_high):
        return "directionally stable"
    if q_value < 0.10 or not (ci_low <= 1 <= ci_high):
        return "uncertain"
    return "unsupported"


def _prepared_frame(
    data: pd.DataFrame,
    *, outcome: str,
    exposure: str,
    expanded: bool,
    include_bmi: bool,
) -> tuple[pd.DataFrame, list[str], float, float]:
    covariates = ["age", "sex", "cycle"]
    numeric_covariates: list[str] = ["age"]
    categorical_covariates: list[str] = ["sex", "cycle"]
    if expanded:
        if exposure != "energy_kcal_two_day_mean":
            numeric_covariates.append("energy_kcal_two_day_mean")
        numeric_covariates.extend([
            "total_moderate_equivalent_min_week", "sleep_hours",
            "income_poverty_ratio",
        ])
        categorical_covariates.extend(["current_smoker", "education"])
    if include_bmi:
        numeric_covariates.append("bmi")

    needed = [
        outcome, exposure, *numeric_covariates, *categorical_covariates,
        "WTDRD1", "stratum_id", "psu_id",
    ]
    needed = list(dict.fromkeys(needed))
    frame = data.loc[:, needed].replace([np.inf, -np.inf], np.nan).dropna().copy()
    frame = frame[frame["WTDRD1"].gt(0)].copy()
    if len(frame) < 150 or frame[outcome].nunique() < 2:
        raise ValueError("Insufficient complete cases or outcome variation")
    frame["exposure_z"], exposure_mean, exposure_sd = standardize(frame[exposure])
    terms = ["exposure_z"]
    for column in numeric_covariates:
        frame[f"z_{column}"], _, _ = standardize(frame[column])
        terms.append(f"z_{column}")
    for column in categorical_covariates:
        if frame[column].nunique(dropna=True) > 1:
            terms.append(f"C({column})")
    return frame, terms, exposure_mean, exposure_sd


def fit_association(
    data: pd.DataFrame,
    *, outcome: str,
    exposure: str,
    model_name: str,
    weighted_design: bool,
    expanded: bool,
    include_bmi: bool = False,
) -> dict[str, Any]:
    """Fit an odds ratio per one analytic-sample SD of exposure.

    The weighted implementation is a transparent approximation: pooled Day 1
    diet weights, stratum fixed effects, and PSU-clustered covariance.  Python's
    statsmodels does not provide the full NHANES Taylor-series survey estimator,
    so the limitation is returned in every result row.
    """
    frame, terms, exposure_mean, exposure_sd = _prepared_frame(
        data, outcome=outcome, exposure=exposure, expanded=expanded,
        include_bmi=include_bmi,
    )
    if weighted_design and frame["stratum_id"].nunique() > 1:
        terms.append("C(stratum_id)")
    formula = f"{outcome} ~ " + " + ".join(terms)
    fit_kwargs: dict[str, Any] = {}
    if weighted_design:
        weights = frame["WTDRD1"] / frame["WTDRD1"].mean()
        fit_kwargs["freq_weights"] = weights
    model = smf.glm(
        formula, data=frame, family=sm.families.Binomial(), **fit_kwargs
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if weighted_design:
            result = model.fit(
                cov_type="cluster", cov_kwds={"groups": frame["psu_id"]},
                maxiter=200,
            )
            method = "diet-weighted GLM; cycle-nested stratum fixed effects; PSU-clustered covariance"
        else:
            result = model.fit(cov_type="HC1", maxiter=200)
            method = "unweighted GLM with HC1 covariance sensitivity analysis"
    beta = float(result.params["exposure_z"])
    se = float(result.bse["exposure_z"])
    return {
        "model": model_name,
        "weighted_design": weighted_design,
        "design_method": method,
        "n": int(len(frame)),
        "event_n": int(frame[outcome].sum()),
        "event_rate_unweighted": float(frame[outcome].mean()),
        "exposure_mean": exposure_mean,
        "exposure_sd": exposure_sd,
        "log_odds_beta_per_sd": beta,
        "standard_error": se,
        "odds_ratio_per_sd": exp(beta),
        "ci_low_95": exp(beta - 1.96 * se),
        "ci_high_95": exp(beta + 1.96 * se),
        "p_value": float(result.pvalues["exposure_z"]),
        "converged": bool(result.converged),
        "warning_count": len(caught),
        "warning_text": " | ".join(sorted({str(w.message) for w in caught})),
        "survey_estimator_limitation": (
            "Approximate design-aware inference, not a full Taylor-series NHANES survey estimator; "
            "statsmodels warns that clustered covariance is not fully supported with frequency weights."
            if weighted_design else "Unweighted sensitivity; not population-representative."
        ),
    }
