"""Global three-band screening thresholds with subgroup abstention.

Decision traceability: D4, D5, D6, D7, D8, D14.
Thresholds are derived only from calibrated development OOF predictions.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


THRESHOLD_POLICY_VERSION = "global_bands_subgroup_abstention_v3"
LOW_NPV_MIN = 0.90
LOW_MAX_POSITIVE_CAPTURE = 0.15
HIGH_SPECIFICITY_MIN = 0.85
HIGH_PPV_PREVALENCE_MARGIN = 0.05
CYCLE_LOW_NPV_FLOOR = 0.85
CYCLE_HIGH_SPECIFICITY_FLOOR = 0.80
SUBGROUP_LOW_NPV_FLOOR = 0.85
SUBGROUP_HIGH_SPECIFICITY_FLOOR = 0.80
MIN_BAND_SUBGROUP_N = 20
MIN_DISCRIMINATION_AUC = 0.70


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def binary_operating_metrics(
    labels: Sequence[int], scores: Sequence[float], cutoff: float
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    pred = (p >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(cutoff),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensitivity": _safe_ratio(tp, tp + fn),
        "specificity": _safe_ratio(tn, tn + fp),
        "ppv": _safe_ratio(tp, tp + fp),
        "npv": _safe_ratio(tn, tn + fn),
        "balanced_accuracy": float(
            np.nanmean([_safe_ratio(tp, tp + fn), _safe_ratio(tn, tn + fp)])
        ),
    }


def _candidate_cutoffs(scores: pd.Series) -> np.ndarray:
    quantiles = np.linspace(0.005, 0.995, 199)
    values = np.unique(scores.quantile(quantiles).to_numpy(dtype=float))
    return values[np.isfinite(values)]


def _low_candidate_metrics(frame: pd.DataFrame, cutoff: float) -> dict[str, Any]:
    low = frame[frame["calibrated_score"].le(cutoff)]
    positives = int(frame["y_true"].sum())
    false_negatives = int(low["y_true"].sum())
    cycle_npvs = []
    for _, group in low.groupby("cycle"):
        if len(group) >= MIN_BAND_SUBGROUP_N:
            cycle_npvs.append(float(1 - group["y_true"].mean()))
    return {
        "cutoff": float(cutoff),
        "band_n": int(len(low)),
        "npv": float(1 - low["y_true"].mean()) if len(low) else float("nan"),
        "false_negatives": false_negatives,
        "positive_capture_rate": _safe_ratio(false_negatives, positives),
        "cycle_npv_min": min(cycle_npvs) if cycle_npvs else float("nan"),
    }


def _high_candidate_metrics(frame: pd.DataFrame, cutoff: float) -> dict[str, Any]:
    y = frame["y_true"].astype(int)
    p = frame["calibrated_score"].astype(float)
    metrics = binary_operating_metrics(y, p, cutoff)
    high = frame[p.ge(cutoff)]
    cycle_specificities = []
    for _, group in frame.groupby("cycle"):
        if len(group) >= MIN_BAND_SUBGROUP_N and group["y_true"].nunique() == 2:
            cycle_specificities.append(
                binary_operating_metrics(
                    group["y_true"], group["calibrated_score"], cutoff
                )["specificity"]
            )
    return {
        "cutoff": float(cutoff),
        "band_n": int(len(high)),
        "specificity": metrics["specificity"],
        "ppv": metrics["ppv"],
        "cycle_specificity_min": (
            min(cycle_specificities) if cycle_specificities else float("nan")
        ),
    }


def _subgroup_restrictions(
    frame: pd.DataFrame, low: float, high: float
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    work = frame.copy()
    work["age_group"] = pd.cut(
        work["age"], [19, 39, 59, np.inf], labels=["20-39", "40-59", "60+"]
    ).astype("string")
    restrictions: list[dict[str, Any]] = []
    rows = []
    for dimension in ("age_group", "sex"):
        for subgroup, group in work.groupby(dimension, dropna=False):
            low_group = group[group["calibrated_score"].le(low)]
            low_npv = (
                float(1 - low_group["y_true"].mean())
                if len(low_group)
                else float("nan")
            )
            high_metrics = binary_operating_metrics(
                group["y_true"], group["calibrated_score"], high
            )
            auc = (
                float(roc_auc_score(group["y_true"], group["calibrated_score"]))
                if group["y_true"].nunique() == 2
                else float("nan")
            )
            reasons = []
            if len(low_group) >= MIN_BAND_SUBGROUP_N and low_npv < SUBGROUP_LOW_NPV_FLOOR:
                reasons.append(f"Low-band NPV {low_npv:.3f} < {SUBGROUP_LOW_NPV_FLOOR:.2f}")
            if (
                int((group["calibrated_score"] >= high).sum()) >= MIN_BAND_SUBGROUP_N
                and high_metrics["specificity"] < SUBGROUP_HIGH_SPECIFICITY_FLOOR
            ):
                reasons.append(
                    f"High-band specificity {high_metrics['specificity']:.3f} < "
                    f"{SUBGROUP_HIGH_SPECIFICITY_FLOOR:.2f}"
                )
            if np.isfinite(auc) and auc < 0.60:
                reasons.append(f"subgroup ROC-AUC {auc:.3f} < 0.60")
            restriction = bool(reasons)
            rows.append(
                {
                    "subgroup_dimension": dimension,
                    "subgroup": str(subgroup),
                    "n": int(len(group)),
                    "prevalence": float(group["y_true"].mean()),
                    "roc_auc": auc,
                    "low_band_n": int(len(low_group)),
                    "low_band_npv": low_npv,
                    "high_band_n": int((group["calibrated_score"] >= high).sum()),
                    "high_band_specificity": high_metrics["specificity"],
                    "high_band_ppv": high_metrics["ppv"],
                    "abstain": restriction,
                    "reason": "; ".join(reasons),
                }
            )
            if restriction:
                restrictions.append(
                    {
                        "dimension": dimension,
                        "value": str(subgroup),
                        "action": "INCONCLUSIVE",
                        "reason": "; ".join(reasons),
                    }
                )
    return restrictions, pd.DataFrame(rows)


def select_global_band_policy(
    predictions: pd.DataFrame,
    *,
    tier: str,
    calibrator_type: str,
    exact_probability_supported: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Select global Low/High cutoffs or retain an evidence-driven abstention."""
    frame = predictions[
        predictions["tier"].eq(tier)
        & predictions["calibrator_type"].eq(calibrator_type)
    ].copy()
    if frame.empty:
        raise ValueError(f"No calibrated predictions for {tier}/{calibrator_type}")
    auc = float(roc_auc_score(frame["y_true"], frame["calibrated_score"]))
    prevalence = float(frame["y_true"].mean())
    failure_reasons = []
    if tier == "A_behavior":
        failure_reasons.append("D4 requires R1 LIMITED SUPPORT/INCONCLUSIVE")
    if auc < MIN_DISCRIMINATION_AUC:
        failure_reasons.append(
            f"development ROC-AUC {auc:.3f} < {MIN_DISCRIMINATION_AUC:.2f}"
        )
    if not exact_probability_supported:
        failure_reasons.append("no fitted calibrator passed the calibration selection policy")

    candidates = _candidate_cutoffs(frame["calibrated_score"])
    low_rows = [_low_candidate_metrics(frame, value) for value in candidates]
    high_rows = [_high_candidate_metrics(frame, value) for value in candidates]
    low_table = pd.DataFrame(low_rows)
    high_table = pd.DataFrame(high_rows)
    low_valid = low_table[
        low_table["npv"].ge(LOW_NPV_MIN)
        & low_table["positive_capture_rate"].le(LOW_MAX_POSITIVE_CAPTURE)
        & low_table["cycle_npv_min"].ge(CYCLE_LOW_NPV_FLOOR)
        & low_table["band_n"].ge(MIN_BAND_SUBGROUP_N)
    ]
    high_valid = high_table[
        high_table["specificity"].ge(HIGH_SPECIFICITY_MIN)
        & high_table["ppv"].ge(prevalence + HIGH_PPV_PREVALENCE_MARGIN)
        & high_table["cycle_specificity_min"].ge(CYCLE_HIGH_SPECIFICITY_FLOOR)
        & high_table["band_n"].ge(MIN_BAND_SUBGROUP_N)
    ]
    if low_valid.empty:
        failure_reasons.append("no Low cutoff met NPV, false-negative, and cycle-stability gates")
    if high_valid.empty:
        failure_reasons.append("no High cutoff met specificity, PPV, and cycle-stability gates")

    low = float(low_valid["cutoff"].max()) if not low_valid.empty else None
    high = float(high_valid["cutoff"].min()) if not high_valid.empty else None
    if low is not None and high is not None and low >= high:
        failure_reasons.append("selected Low cutoff was not below selected High cutoff")
    supported = not failure_reasons
    restrictions: list[dict[str, Any]] = []
    subgroup_table = pd.DataFrame()
    if supported:
        restrictions, subgroup_table = _subgroup_restrictions(frame, low, high)

    policy = {
        "tier": tier,
        "calibrator_type": calibrator_type,
        "calibration_version": str(frame["calibration_version"].iloc[0]),
        "threshold_policy_version": THRESHOLD_POLICY_VERSION,
        "low_threshold": low if supported else None,
        "high_threshold": high if supported else None,
        "global_policy_supported": supported,
        "default_result_when_unsupported": "INCONCLUSIVE",
        "failure_reasons": failure_reasons,
        "subgroup_restrictions": restrictions,
        "selection_standards": {
            "low_npv_min": LOW_NPV_MIN,
            "low_max_fraction_of_all_positives": LOW_MAX_POSITIVE_CAPTURE,
            "cycle_low_npv_floor": CYCLE_LOW_NPV_FLOOR,
            "high_specificity_min": HIGH_SPECIFICITY_MIN,
            "high_ppv_min": prevalence + HIGH_PPV_PREVALENCE_MARGIN,
            "cycle_high_specificity_floor": CYCLE_HIGH_SPECIFICITY_FLOOR,
            "min_discrimination_auc": MIN_DISCRIMINATION_AUC,
        },
        "development_n": int(len(frame)),
        "development_prevalence": prevalence,
        "development_roc_auc": auc,
        "age_specific_thresholds_used": False,
        "legacy_holdout_loaded": False,
        "decision_ids": ["D4", "D5", "D6", "D7", "D8"],
    }
    if supported:
        assigned = apply_band_policy(frame, policy)
        low_after = assigned[assigned["risk_band"].eq("LOW")]
        high_after = assigned[assigned["risk_band"].eq("HIGH")]
        low_npv_after = (
            float(1 - low_after["y_true"].mean())
            if len(low_after)
            else float("nan")
        )
        high_ppv_after = (
            float(high_after["y_true"].mean())
            if len(high_after)
            else float("nan")
        )
        post_restriction_failures = []
        if len(low_after) < MIN_BAND_SUBGROUP_N or low_npv_after < LOW_NPV_MIN:
            post_restriction_failures.append(
                "Low band failed NPV or minimum-size gate after subgroup abstention"
            )
        if (
            len(high_after) < MIN_BAND_SUBGROUP_N
            or high_ppv_after < prevalence + HIGH_PPV_PREVALENCE_MARGIN
        ):
            post_restriction_failures.append(
                "High band failed PPV or minimum-size gate after subgroup abstention"
            )
        if post_restriction_failures:
            policy["global_policy_supported"] = False
            policy["low_threshold"] = None
            policy["high_threshold"] = None
            policy["failure_reasons"].extend(post_restriction_failures)
            policy["post_abstention_gate"] = {
                "passed": False,
                "low_band_n": int(len(low_after)),
                "low_band_npv": low_npv_after,
                "high_band_n": int(len(high_after)),
                "high_band_ppv": high_ppv_after,
            }
        else:
            policy["post_abstention_gate"] = {
                "passed": True,
                "low_band_n": int(len(low_after)),
                "low_band_npv": low_npv_after,
                "high_band_n": int(len(high_after)),
                "high_band_ppv": high_ppv_after,
            }
    candidate_table = pd.concat(
        [
            low_table.assign(candidate_role="low"),
            high_table.assign(candidate_role="high"),
        ],
        ignore_index=True,
        sort=False,
    )
    return policy, candidate_table, subgroup_table


def _restriction_match(row: pd.Series, restriction: Mapping[str, Any]) -> bool:
    if restriction["dimension"] == "age_group":
        age_group = pd.cut(
            pd.Series([row["age"]]),
            [19, 39, 59, np.inf],
            labels=["20-39", "40-59", "60+"],
        ).astype("string").iloc[0]
        return str(age_group) == restriction["value"]
    return str(row["sex"]) == restriction["value"]


def apply_band_policy(frame: pd.DataFrame, policy: Mapping[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    result["risk_band"] = "INCONCLUSIVE"
    result["abstention_reason"] = ""
    if not policy["global_policy_supported"]:
        result["abstention_reason"] = "; ".join(policy["failure_reasons"])
        return result
    low = float(policy["low_threshold"])
    high = float(policy["high_threshold"])
    result.loc[result["calibrated_score"].le(low), "risk_band"] = "LOW"
    result.loc[
        result["calibrated_score"].gt(low)
        & result["calibrated_score"].lt(high),
        "risk_band",
    ] = "ELEVATED"
    result.loc[result["calibrated_score"].ge(high), "risk_band"] = "HIGH"
    age_group = pd.cut(
        result["age"],
        [19, 39, 59, np.inf],
        labels=["20-39", "40-59", "60+"],
    ).astype("string")
    for restriction in policy["subgroup_restrictions"]:
        if restriction["dimension"] == "age_group":
            mask = age_group.astype(str).eq(restriction["value"])
        else:
            mask = result["sex"].astype(str).eq(restriction["value"])
        if not mask.any():
            continue
        existing = result.loc[mask, "abstention_reason"]
        separator = np.where(existing.eq(""), "", "; ")
        result.loc[mask, "abstention_reason"] = (
            existing + separator + restriction["reason"]
        )
        result.loc[mask, "risk_band"] = "INCONCLUSIVE"
    return result


def summarize_band_assignments(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(frame)
    for band in ("LOW", "ELEVATED", "HIGH", "INCONCLUSIVE"):
        group = frame[frame["risk_band"].eq(band)]
        rows.append(
            {
                "risk_band": band,
                "n": int(len(group)),
                "rate": _safe_ratio(len(group), total),
                "observed_prevalence": (
                    float(group["y_true"].mean()) if len(group) else float("nan")
                ),
                "positives": int(group["y_true"].sum()),
                "negatives": int((1 - group["y_true"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def policy_confusion_summary(
    frame: pd.DataFrame, policy: Mapping[str, Any]
) -> dict[str, Any]:
    if not policy["global_policy_supported"]:
        return {
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "ppv": float("nan"),
            "npv": float("nan"),
            "false_positives": 0,
            "false_negatives": 0,
            "balanced_accuracy": float("nan"),
            "note": "No valid global policy; all results inconclusive",
        }
    conclusive = frame[frame["risk_band"].ne("INCONCLUSIVE")].copy()
    high_metrics = binary_operating_metrics(
        conclusive["y_true"],
        conclusive["calibrated_score"],
        float(policy["high_threshold"]),
    )
    low = conclusive[conclusive["risk_band"].eq("LOW")]
    high_metrics.update(
        {
            "npv_low_band": (
                float(1 - low["y_true"].mean()) if len(low) else float("nan")
            ),
            "conclusive_n": int(len(conclusive)),
            "inconclusive_n": int(len(frame) - len(conclusive)),
            "false_positives": high_metrics.pop("fp"),
            "false_negatives": int(low["y_true"].sum()),
        }
    )
    high_metrics.pop("tn")
    high_metrics.pop("fn")
    high_metrics.pop("tp")
    return high_metrics


def bootstrap_policy_metrics(
    frame: pd.DataFrame,
    policy: Mapping[str, Any],
    *,
    replicates: int = 500,
    random_state: int = 20260803,
) -> pd.DataFrame:
    """Bootstrap a fixed, already-selected policy without reselecting cutoffs."""
    if not policy["global_policy_supported"]:
        return pd.DataFrame(
            [
                {
                    "metric": "policy_supported",
                    "estimate": 0.0,
                    "lower_95": 0.0,
                    "upper_95": 0.0,
                    "bootstrap_replicates": 0,
                }
            ]
        )
    rng = np.random.default_rng(random_state)
    metrics = ("sensitivity", "specificity", "ppv", "npv_low_band")
    values = {metric: [] for metric in metrics}
    point_frame = apply_band_policy(frame, policy)
    point = policy_confusion_summary(point_frame, policy)
    for _ in range(replicates):
        sample = frame.iloc[rng.integers(0, len(frame), len(frame))].reset_index(drop=True)
        if sample["y_true"].nunique() < 2:
            continue
        summary = policy_confusion_summary(apply_band_policy(sample, policy), policy)
        for metric in metrics:
            values[metric].append(summary[metric])
    rows = []
    for metric in metrics:
        sample_values = np.asarray(values[metric], dtype=float)
        rows.append(
            {
                "metric": metric,
                "estimate": point[metric],
                "lower_95": float(np.nanquantile(sample_values, 0.025)),
                "upper_95": float(np.nanquantile(sample_values, 0.975)),
                "bootstrap_replicates": int(np.isfinite(sample_values).sum()),
            }
        )
    return pd.DataFrame(rows)
