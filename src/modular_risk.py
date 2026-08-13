"""Development-only feasibility utilities for modular metabolic screening.

The functions use NHANES cycle holdouts inside the frozen training cohort.
They never read the legacy holdout and they keep ordinary screening tasks
separate from partial-information measurement completion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import classification_metrics


FEASIBILITY_RANDOM_STATE = 20260803
FIXED_THRESHOLD = 0.50

RISK_TIER_BLOCKS: Mapping[str, tuple[str, ...]] = {
    "A_behavior": ("behavior",),
    "AB_behavior_context": ("behavior", "context"),
    "ABC_behavior_context_body": ("behavior", "context", "body"),
}

PARTIAL_CLINICAL_TIERS: Mapping[str, tuple[str, ...]] = {
    "D1_waist": ("waist_cm",),
    "D2_waist_hba1c": ("waist_cm", "hba1c"),
    "D3_waist_hba1c_lipids": (
        "waist_cm",
        "hba1c",
        "hdl",
        "triglycerides",
    ),
}


@dataclass(frozen=True)
class TierDefinition:
    tier: str
    task: str
    features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    eligibility_fields: tuple[str, ...]
    description: str


def risk_tier_definitions(
    behavior_features: Sequence[str],
) -> dict[str, TierDefinition]:
    behavior = tuple(behavior_features)
    return {
        "A_behavior": TierDefinition(
            "A_behavior",
            "R1_behavior_only_screening",
            behavior,
            (),
            (),
            "Experimental behavior-only population screening signal.",
        ),
        "AB_behavior_context": TierDefinition(
            "AB_behavior_context",
            "R2_context_plus_behavior",
            (*behavior, "age", "sex"),
            ("sex",),
            ("age", "sex"),
            "Behavior signal adjusted by age and sex context; context is never an action.",
        ),
        "ABC_behavior_context_body": TierDefinition(
            "ABC_behavior_context_body",
            "R3_non_target_body_enhancement",
            (*behavior, "age", "sex", "bmi"),
            ("sex",),
            ("age", "sex", "bmi"),
            "Separate BMI enhancement after leakage and target-proximity review.",
        ),
    }


def partial_clinical_definitions() -> dict[str, TierDefinition]:
    return {
        name: TierDefinition(
            tier=name,
            task="R4_partial_information_clinical_screening",
            features=tuple(features),
            categorical_features=(),
            eligibility_fields=tuple(features),
            description=(
                "Measurement-completion support on a development cohort with all five "
                "target components truly observed; not future-disease prediction."
            ),
        )
        for name, features in PARTIAL_CLINICAL_TIERS.items()
    }


def iter_cycle_holdouts(
    frame: pd.DataFrame,
    *,
    cycle_column: str = "cycle",
) -> Iterable[tuple[str, np.ndarray, np.ndarray]]:
    """Yield leave-one-NHANES-cycle-out development folds."""
    if cycle_column not in frame.columns:
        raise KeyError(f"Missing cycle column {cycle_column!r}")
    cycles = sorted(frame[cycle_column].dropna().astype(str).unique())
    if len(cycles) < 3:
        raise ValueError("Cycle-aware feasibility requires at least three cycles")
    values = frame[cycle_column].astype(str).to_numpy()
    for cycle in cycles:
        valid = np.flatnonzero(values == cycle)
        fit = np.flatnonzero(values != cycle)
        if not len(fit) or not len(valid):
            raise AssertionError("Cycle split produced an empty fit or validation set")
        yield cycle, fit, valid


def build_logistic_pipeline(
    features: Sequence[str],
    *,
    categorical_features: Sequence[str] = (),
    random_state: int = FEASIBILITY_RANDOM_STATE,
) -> Pipeline:
    """Build a fixed, fold-safe feasibility pipeline.

    The settings are predeclared rather than selected from the evaluation
    folds. This is a feasibility comparison, not final hyperparameter tuning.
    """
    features = list(features)
    categorical = list(categorical_features)
    missing = sorted(set(categorical).difference(features))
    if missing:
        raise ValueError(f"Categorical features are absent from feature list: {missing}")
    numeric = [feature for feature in features if feature not in categorical]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                drop="if_binary",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    C=0.1,
                    class_weight=None,
                    max_iter=4000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )


def _eligible(frame: pd.DataFrame, fields: Sequence[str]) -> pd.Series:
    return (
        frame.loc[:, list(fields)].notna().all(axis=1)
        if fields
        else pd.Series(True, index=frame.index)
    )


def _prediction_frame(
    rows: pd.DataFrame,
    probability: np.ndarray,
    *,
    architecture: str,
    tier: str,
    task: str,
    validation_cycle: str,
    target_column: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "architecture": architecture,
            "tier": tier,
            "task": task,
            "validation_cycle": validation_cycle,
            "uid": rows["uid"].to_numpy(),
            "cycle": rows["cycle"].to_numpy(),
            "age": rows["age"].to_numpy(),
            "sex": rows["sex"].to_numpy(),
            "y_true": rows[target_column].astype(int).to_numpy(),
            "y_prob": np.asarray(probability, dtype=float),
            "y_pred": (np.asarray(probability) >= FIXED_THRESHOLD).astype(int),
        }
    )


def _mask_risk_tier(
    frame: pd.DataFrame,
    tier: str,
    *,
    behavior_features: Sequence[str],
) -> pd.DataFrame:
    all_features = [*behavior_features, "age", "sex", "bmi"]
    out = frame.loc[:, all_features].copy()
    has_context = tier in {"AB_behavior_context", "ABC_behavior_context_body"}
    has_body = tier == "ABC_behavior_context_body"
    if not has_context:
        out.loc[:, ["age", "sex"]] = np.nan
    if not has_body:
        out.loc[:, "bmi"] = np.nan
    out["context_available"] = int(has_context)
    out["body_available"] = int(has_body)
    return out


def run_risk_architecture_feasibility(
    training: pd.DataFrame,
    behavior_features: Sequence[str],
) -> pd.DataFrame:
    """Compare M1, M2, and a fixed-weight M3 on R1-R3."""
    definitions = risk_tier_definitions(behavior_features)
    required = {
        "uid",
        "cycle",
        "age",
        "sex",
        "bmi",
        "metabolic_syndrome",
        *behavior_features,
    }
    missing = sorted(required.difference(training.columns))
    if missing:
        raise KeyError(f"Risk feasibility data missing columns: {missing}")
    if training["uid"].duplicated().any():
        raise ValueError("Training UIDs must be unique")
    if training["metabolic_syndrome"].isna().any():
        raise ValueError("Risk feasibility requires observed primary labels")

    predictions: list[pd.DataFrame] = []
    for fold_number, (cycle, fit_index, valid_index) in enumerate(
        iter_cycle_holdouts(training), start=1
    ):
        fit_rows = training.iloc[fit_index].reset_index(drop=True)
        valid_rows = training.iloc[valid_index].reset_index(drop=True)

        # M1: one explicit model per supported tier.
        for tier, definition in definitions.items():
            fit_ok = _eligible(fit_rows, definition.eligibility_fields)
            valid_ok = _eligible(valid_rows, definition.eligibility_fields)
            model = build_logistic_pipeline(
                definition.features,
                categorical_features=definition.categorical_features,
                random_state=FEASIBILITY_RANDOM_STATE + fold_number,
            )
            model.fit(
                fit_rows.loc[fit_ok, list(definition.features)],
                fit_rows.loc[fit_ok, "metabolic_syndrome"].astype(int),
            )
            probability = model.predict_proba(
                valid_rows.loc[valid_ok, list(definition.features)]
            )[:, 1]
            predictions.append(
                _prediction_frame(
                    valid_rows.loc[valid_ok],
                    probability,
                    architecture="M1_tier_specific",
                    tier=tier,
                    task=definition.task,
                    validation_cycle=cycle,
                    target_column="metabolic_syndrome",
                )
            )

        # M2: one model trained with controlled missing-block simulation.
        augmented_frames = []
        augmented_targets = []
        for tier, definition in definitions.items():
            eligible = _eligible(fit_rows, definition.eligibility_fields)
            augmented_frames.append(
                _mask_risk_tier(
                    fit_rows.loc[eligible], tier, behavior_features=behavior_features
                )
            )
            augmented_targets.append(
                fit_rows.loc[eligible, "metabolic_syndrome"].astype(int)
            )
        x_augmented = pd.concat(augmented_frames, ignore_index=True)
        y_augmented = pd.concat(augmented_targets, ignore_index=True)
        m2_features = [
            *behavior_features,
            "age",
            "sex",
            "bmi",
            "context_available",
            "body_available",
        ]
        m2_model = build_logistic_pipeline(
            m2_features,
            categorical_features=("sex",),
            random_state=FEASIBILITY_RANDOM_STATE + 100 + fold_number,
        )
        m2_model.fit(x_augmented, y_augmented)
        for tier, definition in definitions.items():
            valid_ok = _eligible(valid_rows, definition.eligibility_fields)
            masked = _mask_risk_tier(
                valid_rows.loc[valid_ok], tier, behavior_features=behavior_features
            )
            probability = m2_model.predict_proba(masked)[:, 1]
            predictions.append(
                _prediction_frame(
                    valid_rows.loc[valid_ok],
                    probability,
                    architecture="M2_missingness_aware",
                    tier=tier,
                    task=definition.task,
                    validation_cycle=cycle,
                    target_column="metabolic_syndrome",
                )
            )

        # M3: independent modules with a predeclared equal-weight average.
        module_specs = {
            "behavior": (tuple(behavior_features), (), ()),
            "context": (("age", "sex"), ("sex",), ("age", "sex")),
            "body": (("bmi",), (), ("bmi",)),
        }
        module_predictions: dict[str, pd.Series] = {}
        for module_name, (features, categorical, eligibility) in module_specs.items():
            fit_ok = _eligible(fit_rows, eligibility)
            valid_ok = _eligible(valid_rows, eligibility)
            model = build_logistic_pipeline(
                features,
                categorical_features=categorical,
                random_state=FEASIBILITY_RANDOM_STATE + 200 + fold_number,
            )
            model.fit(
                fit_rows.loc[fit_ok, list(features)],
                fit_rows.loc[fit_ok, "metabolic_syndrome"].astype(int),
            )
            probability = model.predict_proba(
                valid_rows.loc[valid_ok, list(features)]
            )[:, 1]
            module_predictions[module_name] = pd.Series(
                probability,
                index=valid_rows.loc[valid_ok, "uid"].to_numpy(),
            )
        for tier, definition in definitions.items():
            valid_ok = _eligible(valid_rows, definition.eligibility_fields)
            eligible_rows = valid_rows.loc[valid_ok]
            modules = list(RISK_TIER_BLOCKS[tier])
            probability = np.mean(
                [
                    module_predictions[module].loc[eligible_rows["uid"]].to_numpy()
                    for module in modules
                ],
                axis=0,
            )
            predictions.append(
                _prediction_frame(
                    eligible_rows,
                    probability,
                    architecture="M3_fixed_late_fusion",
                    tier=tier,
                    task=definition.task,
                    validation_cycle=cycle,
                    target_column="metabolic_syndrome",
                )
            )
    return pd.concat(predictions, ignore_index=True)


def _mask_partial_tier(
    frame: pd.DataFrame,
    tier: str,
) -> pd.DataFrame:
    all_features = list(PARTIAL_CLINICAL_TIERS["D3_waist_hba1c_lipids"])
    allowed = set(PARTIAL_CLINICAL_TIERS[tier])
    out = frame.loc[:, all_features].copy()
    for feature in all_features:
        if feature not in allowed:
            out[feature] = np.nan
        out[f"{feature}_available"] = int(feature in allowed)
    return out


def run_partial_clinical_feasibility(training: pd.DataFrame) -> pd.DataFrame:
    """Compare tier-specific and missingness-aware R4 models.

    Blood pressure is intentionally not used as an input because that input
    decision is paused. The unchanged strict five-component status remains the
    development outcome.
    """
    definitions = partial_clinical_definitions()
    strict = training.loc[training["metabolic_syndrome_strict"].notna()].copy()
    required = {
        "uid",
        "cycle",
        "age",
        "sex",
        "metabolic_syndrome_strict",
        *PARTIAL_CLINICAL_TIERS["D3_waist_hba1c_lipids"],
    }
    missing = sorted(required.difference(strict.columns))
    if missing:
        raise KeyError(f"Partial-clinical data missing columns: {missing}")
    if strict[list(PARTIAL_CLINICAL_TIERS["D3_waist_hba1c_lipids"])].isna().any().any():
        raise ValueError("Strict development cohort must truly observe all simulated inputs")

    predictions: list[pd.DataFrame] = []
    for fold_number, (cycle, fit_index, valid_index) in enumerate(
        iter_cycle_holdouts(strict), start=1
    ):
        fit_rows = strict.iloc[fit_index].reset_index(drop=True)
        valid_rows = strict.iloc[valid_index].reset_index(drop=True)
        for tier, definition in definitions.items():
            model = build_logistic_pipeline(
                definition.features,
                random_state=FEASIBILITY_RANDOM_STATE + 300 + fold_number,
            )
            model.fit(
                fit_rows.loc[:, list(definition.features)],
                fit_rows["metabolic_syndrome_strict"].astype(int),
            )
            probability = model.predict_proba(
                valid_rows.loc[:, list(definition.features)]
            )[:, 1]
            predictions.append(
                _prediction_frame(
                    valid_rows,
                    probability,
                    architecture="M1_tier_specific",
                    tier=tier,
                    task=definition.task,
                    validation_cycle=cycle,
                    target_column="metabolic_syndrome_strict",
                )
            )

        augmented = pd.concat(
            [_mask_partial_tier(fit_rows, tier) for tier in definitions],
            ignore_index=True,
        )
        target = pd.concat(
            [fit_rows["metabolic_syndrome_strict"].astype(int) for _ in definitions],
            ignore_index=True,
        )
        m2_features = list(augmented.columns)
        model = build_logistic_pipeline(
            m2_features,
            random_state=FEASIBILITY_RANDOM_STATE + 400 + fold_number,
        )
        model.fit(augmented, target)
        for tier, definition in definitions.items():
            probability = model.predict_proba(_mask_partial_tier(valid_rows, tier))[:, 1]
            predictions.append(
                _prediction_frame(
                    valid_rows,
                    probability,
                    architecture="M2_missingness_aware",
                    tier=tier,
                    task=definition.task,
                    validation_cycle=cycle,
                    target_column="metabolic_syndrome_strict",
                )
            )
    return pd.concat(predictions, ignore_index=True)


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Return weighted absolute calibration error in quantile bins."""
    frame = pd.DataFrame({"y": y_true, "p": y_prob}).dropna()
    if frame.empty:
        return float("nan")
    quantile = pd.qcut(frame["p"], q=min(bins, frame["p"].nunique()), duplicates="drop")
    grouped = frame.groupby(quantile, observed=True)
    error = 0.0
    for _, group in grouped:
        error += len(group) / len(frame) * abs(group["y"].mean() - group["p"].mean())
    return float(error)


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize discrimination, calibration, and operating behavior."""
    rows = []
    keys = ["task", "architecture", "tier"]
    for key, group in predictions.groupby(keys, sort=True):
        metrics = classification_metrics(group["y_true"], group["y_pred"], group["y_prob"])
        rows.append(
            {
                **dict(zip(keys, key)),
                **metrics,
                "ece_10bin": expected_calibration_error(group["y_true"], group["y_prob"]),
                "threshold": FIXED_THRESHOLD,
                "validation_design": "leave-one-NHANES-cycle-out on frozen training participants",
            }
        )
    return pd.DataFrame(rows)


def summarize_fold_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["task", "architecture", "tier", "validation_cycle"]
    for key, group in predictions.groupby(keys, sort=True):
        rows.append(
            {
                **dict(zip(keys, key)),
                **classification_metrics(
                    group["y_true"], group["y_pred"], group["y_prob"]
                ),
                "ece_10bin": expected_calibration_error(group["y_true"], group["y_prob"]),
            }
        )
    return pd.DataFrame(rows)


def summarize_subgroups(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["age_group"] = pd.cut(
        frame["age"],
        bins=[19, 39, 59, np.inf],
        labels=["20-39", "40-59", "60+"],
    ).astype("string")
    rows = []
    base_keys = ["task", "architecture", "tier"]
    for dimension in ["age_group", "sex"]:
        for key, group in frame.groupby([*base_keys, dimension], dropna=False, sort=True):
            values = dict(zip([*base_keys, dimension], key))
            if group["y_true"].nunique() < 2:
                roc_auc = float("nan")
            else:
                roc_auc = float(roc_auc_score(group["y_true"], group["y_prob"]))
            metrics = classification_metrics(group["y_true"], group["y_pred"], group["y_prob"])
            rows.append(
                {
                    **{k: values[k] for k in base_keys},
                    "subgroup_dimension": dimension,
                    "subgroup": str(values[dimension]),
                    **metrics,
                    "roc_auc": roc_auc,
                    "ece_10bin": expected_calibration_error(group["y_true"], group["y_prob"]),
                }
            )
    return pd.DataFrame(rows)


def calibration_bins(predictions: pd.DataFrame, *, bins: int = 10) -> pd.DataFrame:
    rows = []
    keys = ["task", "architecture", "tier"]
    for key, group in predictions.groupby(keys, sort=True):
        fraction, mean = calibration_curve(
            group["y_true"], group["y_prob"], n_bins=bins, strategy="quantile"
        )
        for index, (mean_probability, observed_fraction) in enumerate(
            zip(mean, fraction), start=1
        ):
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "bin": index,
                    "mean_predicted": float(mean_probability),
                    "fraction_positive": float(observed_fraction),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_metric_intervals(
    predictions: pd.DataFrame,
    *,
    replicates: int = 500,
    random_state: int = FEASIBILITY_RANDOM_STATE,
) -> pd.DataFrame:
    """Participant bootstrap intervals for each task/architecture/tier."""
    rng = np.random.default_rng(random_state)
    metric_names = [
        "roc_auc",
        "pr_auc",
        "brier",
        "balanced_accuracy",
        "recall",
        "specificity",
        "f1",
    ]
    rows = []
    keys = ["task", "architecture", "tier"]
    for key, group in predictions.groupby(keys, sort=True):
        group = group.reset_index(drop=True)
        point = classification_metrics(group["y_true"], group["y_pred"], group["y_prob"])
        samples = {metric: [] for metric in metric_names}
        for _ in range(replicates):
            sample = group.iloc[rng.integers(0, len(group), len(group))]
            if sample["y_true"].nunique() < 2:
                continue
            metrics = classification_metrics(
                sample["y_true"], sample["y_pred"], sample["y_prob"]
            )
            for metric in metric_names:
                samples[metric].append(metrics[metric])
        for metric in metric_names:
            values = np.asarray(samples[metric], dtype=float)
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "metric": metric,
                    "estimate": float(point[metric]),
                    "lower_95": float(np.quantile(values, 0.025)),
                    "upper_95": float(np.quantile(values, 0.975)),
                    "bootstrap_replicates": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def paired_tier_auc_deltas(
    predictions: pd.DataFrame,
    *,
    replicates: int = 500,
    random_state: int = FEASIBILITY_RANDOM_STATE,
) -> pd.DataFrame:
    """Estimate paired AUC changes for A→AB and AB→ABC on common UIDs."""
    rng = np.random.default_rng(random_state)
    comparisons = [
        ("A_behavior", "AB_behavior_context"),
        ("AB_behavior_context", "ABC_behavior_context_body"),
    ]
    rows = []
    risk = predictions[predictions["task"].str.startswith(("R1", "R2", "R3"))]
    for architecture, group in risk.groupby("architecture", sort=True):
        for baseline, enhanced in comparisons:
            left = group[group["tier"].eq(baseline)][["uid", "y_true", "y_prob"]]
            right = group[group["tier"].eq(enhanced)][["uid", "y_true", "y_prob"]]
            paired = left.merge(
                right,
                on=["uid", "y_true"],
                how="inner",
                suffixes=("_baseline", "_enhanced"),
                validate="one_to_one",
            )
            point = roc_auc_score(paired["y_true"], paired["y_prob_enhanced"]) - roc_auc_score(
                paired["y_true"], paired["y_prob_baseline"]
            )
            deltas = []
            for _ in range(replicates):
                sample = paired.iloc[rng.integers(0, len(paired), len(paired))]
                if sample["y_true"].nunique() < 2:
                    continue
                deltas.append(
                    roc_auc_score(sample["y_true"], sample["y_prob_enhanced"])
                    - roc_auc_score(sample["y_true"], sample["y_prob_baseline"])
                )
            rows.append(
                {
                    "architecture": architecture,
                    "baseline_tier": baseline,
                    "enhanced_tier": enhanced,
                    "common_n": int(len(paired)),
                    "auc_delta": float(point),
                    "lower_95": float(np.quantile(deltas, 0.025)),
                    "upper_95": float(np.quantile(deltas, 0.975)),
                    "bootstrap_replicates": int(len(deltas)),
                }
            )
    return pd.DataFrame(rows)


def provisional_promotion_table(
    summary: pd.DataFrame,
    intervals: pd.DataFrame,
    subgroups: pd.DataFrame,
) -> pd.DataFrame:
    """Apply a documented conservative gate; failures return INCONCLUSIVE."""
    auc_intervals = intervals[intervals["metric"].eq("roc_auc")][
        ["task", "architecture", "tier", "lower_95", "upper_95"]
    ]
    rows = []
    for _, metric in summary.merge(
        auc_intervals,
        on=["task", "architecture", "tier"],
        how="left",
        validate="one_to_one",
    ).iterrows():
        subgroup = subgroups[
            subgroups["task"].eq(metric["task"])
            & subgroups["architecture"].eq(metric["architecture"])
            & subgroups["tier"].eq(metric["tier"])
            & subgroups["subgroup_dimension"].eq("age_group")
        ]
        age_auc_min = float(subgroup["roc_auc"].min()) if len(subgroup) else float("nan")
        checks = {
            "overall_auc_at_least_0_65": bool(metric["roc_auc"] >= 0.65),
            "auc_lower_ci_at_least_0_60": bool(metric["lower_95"] >= 0.60),
            "brier_better_than_constant_prevalence": bool(
                metric["brier"] < metric["prevalence"] * (1.0 - metric["prevalence"])
            ),
            "ece_at_most_0_08": bool(metric["ece_10bin"] <= 0.08),
            "all_age_group_auc_at_least_0_55": bool(age_auc_min >= 0.55),
        }
        passed = all(checks.values())
        rows.append(
            {
                "task": metric["task"],
                "architecture": metric["architecture"],
                "tier": metric["tier"],
                "provisional_status": "SUPPORTED_FOR_PROTOTYPE" if passed else "INCONCLUSIVE",
                "overall_roc_auc": float(metric["roc_auc"]),
                "auc_lower_95": float(metric["lower_95"]),
                "brier": float(metric["brier"]),
                "ece_10bin": float(metric["ece_10bin"]),
                "minimum_age_group_auc": age_auc_min,
                **checks,
            }
        )
    return pd.DataFrame(rows)
