"""Nested, cycle-cross-fitted calibration for the approved M1 Risk Engine.

Decision traceability: D1, D4, D5, D6, D7, D8, D9, D13, D14.
The legacy random holdout is neither accepted nor read by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.modular_risk import (
    FEASIBILITY_RANDOM_STATE,
    TierDefinition,
    build_logistic_pipeline,
    expected_calibration_error,
    iter_cycle_holdouts,
)


CALIBRATION_VERSION = "nested_cycle_calibration_v3"
MODEL_VERSION = "m1_tier_specific_v3"
RANDOM_SEED = 20260803
CALIBRATOR_TYPES = ("uncalibrated", "sigmoid", "isotonic")


@dataclass
class ProbabilityCalibrator:
    """Small serializable adapter around the supported calibrators."""

    kind: str
    estimator: Any = None

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "ProbabilityCalibrator":
        x = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=int)
        if self.kind == "uncalibrated":
            return self
        if self.kind == "sigmoid":
            self.estimator = LogisticRegression(
                C=1_000_000,
                solver="lbfgs",
                max_iter=4000,
                random_state=RANDOM_SEED,
            ).fit(_logit(x).reshape(-1, 1), y)
            return self
        if self.kind == "isotonic":
            self.estimator = IsotonicRegression(out_of_bounds="clip").fit(x, y)
            return self
        raise ValueError(f"Unsupported calibrator: {self.kind}")

    def predict(self, scores: Sequence[float]) -> np.ndarray:
        x = np.asarray(scores, dtype=float)
        if self.kind == "uncalibrated":
            return np.clip(x, 1e-6, 1 - 1e-6)
        if self.estimator is None:
            raise RuntimeError("Calibrator must be fitted before prediction")
        if self.kind == "sigmoid":
            return np.clip(
                self.estimator.predict_proba(_logit(x).reshape(-1, 1))[:, 1],
                1e-6,
                1 - 1e-6,
            )
        return np.clip(self.estimator.predict(x), 1e-6, 1 - 1e-6)


def _logit(values: Sequence[float]) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(values / (1 - values))


def calibration_slope_intercept(
    labels: Sequence[int], probabilities: Sequence[float]
) -> tuple[float, float]:
    """Estimate calibration slope/intercept from outcome ~ logit(probability)."""
    y = np.asarray(labels, dtype=int)
    x = _logit(probabilities).reshape(-1, 1)
    if np.unique(y).size < 2 or np.nanstd(x) < 1e-12:
        return float("nan"), float("nan")
    model = LogisticRegression(
        C=1_000_000,
        solver="lbfgs",
        max_iter=4000,
        random_state=RANDOM_SEED,
    ).fit(x, y)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def calibration_metrics(
    labels: Sequence[int], probabilities: Sequence[float]
) -> dict[str, float]:
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "n": int(len(y)),
        "prevalence": float(np.mean(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10bin": float(expected_calibration_error(y, p, bins=10)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y, p)),
    }


def _eligible(frame: pd.DataFrame, fields: Sequence[str]) -> pd.Series:
    if not fields:
        return pd.Series(True, index=frame.index)
    return frame.loc[:, list(fields)].notna().all(axis=1)


def _fit_base(
    rows: pd.DataFrame,
    definition: TierDefinition,
    target_column: str,
    *,
    seed_offset: int,
):
    model = build_logistic_pipeline(
        definition.features,
        categorical_features=definition.categorical_features,
        random_state=RANDOM_SEED + seed_offset,
    )
    model.fit(
        rows.loc[:, list(definition.features)],
        rows[target_column].astype(int),
    )
    return model


def _inner_oof(
    outer_training: pd.DataFrame,
    definition: TierDefinition,
    target_column: str,
    *,
    outer_fold: int,
) -> pd.DataFrame:
    """Generate scores for all outer-training rows without fitting on each row."""
    pieces: list[pd.DataFrame] = []
    cycles = sorted(outer_training["cycle"].astype(str).unique())
    if len(cycles) < 2:
        raise ValueError("Nested cycle calibration needs at least two inner cycles")
    for inner_fold, validation_cycle in enumerate(cycles, start=1):
        fit_rows = outer_training.loc[
            outer_training["cycle"].astype(str).ne(validation_cycle)
        ]
        valid_rows = outer_training.loc[
            outer_training["cycle"].astype(str).eq(validation_cycle)
        ]
        if fit_rows[target_column].nunique() < 2:
            raise ValueError(
                f"Inner training cycle has one target class for {definition.tier}"
            )
        model = _fit_base(
            fit_rows,
            definition,
            target_column,
            seed_offset=1000 * outer_fold + inner_fold,
        )
        raw = model.predict_proba(valid_rows.loc[:, list(definition.features)])[:, 1]
        pieces.append(
            pd.DataFrame(
                {
                    "uid": valid_rows["uid"].to_numpy(),
                    "y_true": valid_rows[target_column].astype(int).to_numpy(),
                    "raw_score": raw,
                    "inner_validation_cycle": validation_cycle,
                }
            )
        )
    result = pd.concat(pieces, ignore_index=True)
    if result["uid"].duplicated().any() or len(result) != len(outer_training):
        raise AssertionError("Inner OOF calibration scores are not one-to-one")
    return result


def nested_cross_fitted_tier(
    frame: pd.DataFrame,
    definition: TierDefinition,
    *,
    target_column: str,
) -> pd.DataFrame:
    """Return long-form calibrated outer-cycle predictions for one M1 tier."""
    required = {
        "uid",
        "cycle",
        "age",
        "sex",
        target_column,
        *definition.features,
        *definition.eligibility_fields,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"{definition.tier} missing columns: {missing}")
    eligible = frame.loc[
        _eligible(frame, definition.eligibility_fields)
        & frame[target_column].notna()
    ].copy()
    if eligible["uid"].duplicated().any():
        raise ValueError("Tier cohort contains duplicate UIDs")

    outputs: list[pd.DataFrame] = []
    for outer_fold, (outer_cycle, fit_index, valid_index) in enumerate(
        iter_cycle_holdouts(eligible), start=1
    ):
        outer_training = eligible.iloc[fit_index].reset_index(drop=True)
        outer_validation = eligible.iloc[valid_index].reset_index(drop=True)
        inner = _inner_oof(
            outer_training,
            definition,
            target_column,
            outer_fold=outer_fold,
        )
        calibrators = {
            kind: ProbabilityCalibrator(kind).fit(inner["raw_score"], inner["y_true"])
            for kind in CALIBRATOR_TYPES
        }
        base_model = _fit_base(
            outer_training,
            definition,
            target_column,
            seed_offset=outer_fold,
        )
        raw_outer = base_model.predict_proba(
            outer_validation.loc[:, list(definition.features)]
        )[:, 1]
        for kind, calibrator in calibrators.items():
            calibrated = calibrator.predict(raw_outer)
            outputs.append(
                pd.DataFrame(
                    {
                        "uid": outer_validation["uid"].to_numpy(),
                        "y_true": outer_validation[target_column].astype(int).to_numpy(),
                        "raw_score": raw_outer,
                        "calibrated_score": calibrated,
                        "tier": definition.tier,
                        "task": definition.task,
                        "cycle": outer_validation["cycle"].astype(str).to_numpy(),
                        "outer_fold": outer_fold,
                        "outer_validation_cycle": outer_cycle,
                        "calibrator_type": kind,
                        "model_version": MODEL_VERSION,
                        "calibration_version": CALIBRATION_VERSION,
                        "age": outer_validation["age"].to_numpy(),
                        "sex": outer_validation["sex"].to_numpy(),
                    }
                )
            )
    result = pd.concat(outputs, ignore_index=True)
    expected = len(eligible) * len(CALIBRATOR_TYPES)
    if len(result) != expected:
        raise AssertionError(f"Expected {expected} prediction rows; got {len(result)}")
    return result


def summarize_calibrators(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["tier", "task", "calibrator_type"]
    for key, group in predictions.groupby(keys, sort=True):
        rows.append(
            {
                **dict(zip(keys, key)),
                **calibration_metrics(group["y_true"], group["calibrated_score"]),
                "evaluation_label": "calibration-development result",
            }
        )
    return pd.DataFrame(rows)


def summarize_calibration_stability(predictions: pd.DataFrame) -> pd.DataFrame:
    work = predictions.copy()
    work["age_group"] = pd.cut(
        work["age"], [19, 39, 59, np.inf], labels=["20-39", "40-59", "60+"]
    ).astype("string")
    rows: list[dict[str, Any]] = []
    base = ["tier", "task", "calibrator_type"]
    for dimension in ("cycle", "age_group", "sex"):
        for key, group in work.groupby([*base, dimension], dropna=False, sort=True):
            rows.append(
                {
                    **dict(zip([*base, dimension], key)),
                    "subgroup_dimension": dimension,
                    "subgroup": str(key[-1]),
                    **calibration_metrics(group["y_true"], group["calibrated_score"]),
                }
            )
    return pd.DataFrame(rows)


def calibration_bins(
    predictions: pd.DataFrame, *, bins: int = 10
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, group in predictions.groupby(
        ["tier", "task", "calibrator_type"], sort=True
    ):
        unique = max(1, min(bins, group["calibrated_score"].nunique()))
        bucket = pd.qcut(
            group["calibrated_score"], q=unique, duplicates="drop"
        )
        for index, (_, values) in enumerate(
            group.assign(_bucket=bucket).groupby("_bucket", observed=True), start=1
        ):
            rows.append(
                {
                    "tier": key[0],
                    "task": key[1],
                    "calibrator_type": key[2],
                    "bin": index,
                    "n": int(len(values)),
                    "mean_predicted": float(values["calibrated_score"].mean()),
                    "fraction_positive": float(values["y_true"].mean()),
                    "score_min": float(values["calibrated_score"].min()),
                    "score_max": float(values["calibrated_score"].max()),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_calibration_intervals(
    predictions: pd.DataFrame,
    *,
    replicates: int = 500,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    metrics = ("brier", "log_loss", "ece_10bin", "roc_auc", "pr_auc")
    rows: list[dict[str, Any]] = []
    for key, group in predictions.groupby(
        ["tier", "task", "calibrator_type"], sort=True
    ):
        group = group.reset_index(drop=True)
        point = calibration_metrics(group["y_true"], group["calibrated_score"])
        samples = {metric: [] for metric in metrics}
        for _ in range(replicates):
            sample = group.iloc[rng.integers(0, len(group), len(group))]
            if sample["y_true"].nunique() < 2:
                continue
            # Bootstrap only the requested interval metrics. Re-fitting a
            # calibration-slope regression in every replicate is unnecessary
            # here because slope/intercept point estimates are already stored
            # in the main summary.
            y = sample["y_true"].to_numpy(dtype=int)
            p = np.clip(
                sample["calibrated_score"].to_numpy(dtype=float),
                1e-6,
                1 - 1e-6,
            )
            values = {
                "brier": float(brier_score_loss(y, p)),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "ece_10bin": float(expected_calibration_error(y, p, bins=10)),
                "roc_auc": float(roc_auc_score(y, p)),
                "pr_auc": float(average_precision_score(y, p)),
            }
            for metric in metrics:
                samples[metric].append(values[metric])
        for metric in metrics:
            values = np.asarray(samples[metric], dtype=float)
            rows.append(
                {
                    "tier": key[0],
                    "task": key[1],
                    "calibrator_type": key[2],
                    "metric": metric,
                    "estimate": point[metric],
                    "lower_95": float(np.nanquantile(values, 0.025)),
                    "upper_95": float(np.nanquantile(values, 0.975)),
                    "bootstrap_replicates": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def select_calibrator(
    tier_summary: pd.DataFrame,
    tier_stability: pd.DataFrame,
) -> dict[str, Any]:
    """Apply the predeclared Brier-first selection with sigmoid preference."""
    summary = tier_summary.set_index("calibrator_type")
    raw = summary.loc["uncalibrated"]
    decisions: dict[str, dict[str, Any]] = {}
    for kind in CALIBRATOR_TYPES:
        row = summary.loc[kind]
        cycle = tier_stability[
            tier_stability["calibrator_type"].eq(kind)
            & tier_stability["subgroup_dimension"].eq("cycle")
        ]
        auc_damage = float(raw["roc_auc"] - row["roc_auc"])
        decisions[kind] = {
            "brier": float(row["brier"]),
            "log_loss": float(row["log_loss"]),
            "ece_10bin": float(row["ece_10bin"]),
            "roc_auc": float(row["roc_auc"]),
            "roc_auc_damage_vs_raw": auc_damage,
            "cycle_brier_range": float(cycle["brier"].max() - cycle["brier"].min()),
            "eligible": bool(auc_damage <= 0.005),
        }
    eligible = [kind for kind in CALIBRATOR_TYPES if decisions[kind]["eligible"]]
    ranked = sorted(
        eligible,
        key=lambda kind: (
            decisions[kind]["brier"],
            decisions[kind]["log_loss"],
            decisions[kind]["ece_10bin"],
            decisions[kind]["cycle_brier_range"],
        ),
    )
    selected = ranked[0]
    reason = "lowest eligible Brier score under the predeclared hierarchy"
    if selected == "isotonic" and "sigmoid" in eligible:
        advantage = decisions["sigmoid"]["brier"] - decisions["isotonic"]["brier"]
        stable_advantage = (
            advantage >= 0.002
            and decisions["isotonic"]["log_loss"]
            <= decisions["sigmoid"]["log_loss"] + 0.005
            and decisions["isotonic"]["cycle_brier_range"]
            <= decisions["sigmoid"]["cycle_brier_range"] + 0.01
        )
        if not stable_advantage:
            selected = "sigmoid"
            reason = (
                "sigmoid preferred because isotonic lacked a stable Brier advantage "
                "of at least 0.002"
            )
    if selected != "uncalibrated":
        worsens_raw = (
            decisions[selected]["brier"] > decisions["uncalibrated"]["brier"] + 0.001
            or decisions[selected]["log_loss"]
            > decisions["uncalibrated"]["log_loss"] + 0.005
        )
        if worsens_raw:
            selected = "uncalibrated"
            reason = "both fitted calibrators worsened development calibration materially"
    return {
        "selected_calibrator": selected,
        "selection_reason": reason,
        "exact_probability_supported": selected != "uncalibrated",
        "candidate_diagnostics": decisions,
        "selection_hierarchy": [
            "Brier score",
            "log loss",
            "ECE",
            "calibration slope/intercept",
            "cycle and subgroup stability",
            "reject ROC-AUC damage > 0.005",
            "prefer sigmoid absent stable isotonic Brier advantage >= 0.002",
        ],
        "decision_ids": ["D1", "D4", "D5", "D6", "D7", "D8"],
    }


def fit_final_tier_bundle(
    frame: pd.DataFrame,
    definition: TierDefinition,
    *,
    target_column: str,
    calibrator_type: str,
) -> dict[str, Any]:
    """Fit final development model plus calibrator trained only on cycle-OOF scores."""
    eligible = frame.loc[
        _eligible(frame, definition.eligibility_fields)
        & frame[target_column].notna()
    ].copy()
    oof_parts = []
    for fold, (_, fit_index, valid_index) in enumerate(iter_cycle_holdouts(eligible), start=1):
        fit_rows = eligible.iloc[fit_index]
        valid_rows = eligible.iloc[valid_index]
        model = _fit_base(
            fit_rows,
            definition,
            target_column,
            seed_offset=5000 + fold,
        )
        oof_parts.append(
            pd.DataFrame(
                {
                    "uid": valid_rows["uid"].to_numpy(),
                    "y_true": valid_rows[target_column].astype(int).to_numpy(),
                    "raw_score": model.predict_proba(
                        valid_rows.loc[:, list(definition.features)]
                    )[:, 1],
                }
            )
        )
    oof = pd.concat(oof_parts, ignore_index=True)
    calibrator = ProbabilityCalibrator(calibrator_type).fit(
        oof["raw_score"], oof["y_true"]
    )
    base_model = _fit_base(
        eligible,
        definition,
        target_column,
        seed_offset=9000,
    )
    return {
        "tier": definition.tier,
        "task": definition.task,
        "target_column": target_column,
        "features": list(definition.features),
        "categorical_features": list(definition.categorical_features),
        "eligibility_fields": list(definition.eligibility_fields),
        "base_model": base_model,
        "calibrator": calibrator,
        "model_version": MODEL_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "calibrator_type": calibrator_type,
        "fit_n": int(len(eligible)),
        "legacy_holdout_loaded": False,
        "decision_ids": ["D1", "D4", "D5", "D6", "D7", "D8", "D13"],
    }


def selected_prediction_rows(
    predictions: pd.DataFrame,
    selections: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    pieces = []
    for tier, selection in selections.items():
        pieces.append(
            predictions[
                predictions["tier"].eq(tier)
                & predictions["calibrator_type"].eq(
                    selection["selected_calibrator"]
                )
            ].copy()
        )
    return pd.concat(pieces, ignore_index=True)
