"""Training-only Random Forest feature-ablation utilities.

This module compares feature sets while holding the participant cohort, CV
folds, estimator parameters, preprocessing, and metric definitions constant.
It never loads or evaluates the frozen test cohort.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from src.features import (
    LABEL_COLUMNS,
    NEVER_FEATURES,
    RF_ACTIONABLE_FEATURES,
    RF_EXTENDED_FEATURES,
    RF_FEATURES,
    RF_OPTIONAL_FEATURES,
    assert_columns_exist,
)
from src.modeling import TARGET_COLUMN, UID_COLUMN, build_random_forest_pipeline


ABLATION_RANDOM_STATE = 20260729
CURRENT_RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_split": 40,
    "min_samples_leaf": 25,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

FEATURE_SETS: dict[str, list[str]] = {
    "behavior_core": list(RF_FEATURES),
    "behavior_actionable": list(RF_ACTIONABLE_FEATURES),
    "behavior_extended": list(RF_FEATURES) + list(RF_OPTIONAL_FEATURES),
    "behavior_core_age_sex": list(RF_FEATURES) + ["age", "sex"],
    "behavior_extended_age_sex": (
        list(RF_FEATURES) + list(RF_OPTIONAL_FEATURES) + ["age", "sex"]
    ),
    "behavior_extended_age_sex_bmi_proxy": (
        list(RF_FEATURES) + list(RF_OPTIONAL_FEATURES) + ["age", "sex", "bmi"]
    ),
}
BMI_PROXY_FEATURE_SET = "behavior_extended_age_sex_bmi_proxy"

ACTIONABILITY_FEATURE_SETS: dict[str, list[str]] = {
    "behavior_core": list(RF_FEATURES),
    "behavior_actionable": list(RF_ACTIONABLE_FEATURES),
    "behavior_extended": list(RF_EXTENDED_FEATURES),
}

DRIVER_FEATURE_SETS: dict[str, list[str]] = {
    "core_plus_sleep": list(RF_FEATURES) + ["sleep_hours"],
    "core_plus_vigorous": list(RF_FEATURES) + ["vigorous_rec_min_week"],
    "core_plus_smoking": list(RF_FEATURES) + ["smoked_100_cigs"],
    "core_plus_alcohol": list(RF_FEATURES) + ["avg_drinks_per_day"],
    "behavior_extended_age": (
        list(RF_FEATURES) + list(RF_OPTIONAL_FEATURES) + ["age"]
    ),
    "behavior_extended_sex": (
        list(RF_FEATURES) + list(RF_OPTIONAL_FEATURES) + ["sex"]
    ),
}


def age_group(age: pd.Series) -> pd.Series:
    """Map adult ages to the pre-specified validation groups."""
    return pd.cut(
        age,
        bins=[19, 39, 59, np.inf],
        labels=["20-39", "40-59", "60+"],
        include_lowest=True,
    ).astype("string")


def validate_feature_sets(
    dataset: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
) -> None:
    """Reject missing, duplicate, empty, or leakage-prone feature sets."""
    if not feature_sets:
        raise ValueError("At least one feature set is required")
    for name, features in feature_sets.items():
        if not features:
            raise ValueError(f"Feature set '{name}' is empty")
        if len(features) != len(set(features)):
            raise ValueError(f"Feature set '{name}' contains duplicate columns")
        assert_columns_exist(dataset, features, name=f"feature set '{name}'")
        forbidden = set(features).intersection(LABEL_COLUMNS + NEVER_FEATURES)
        permitted_proxy = name == BMI_PROXY_FEATURE_SET and forbidden == {"bmi"}
        if forbidden and not permitted_proxy:
            raise ValueError(
                f"Feature set '{name}' contains leakage/forbidden columns: "
                f"{sorted(forbidden)}"
            )


def make_repeated_splits(
    y: pd.Series,
    *,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = ABLATION_RANDOM_STATE,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Return reusable, deterministic splits shared by every feature set."""
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    dummy = np.zeros((len(y), 1))
    splits = []
    for split_index, (train_index, validation_index) in enumerate(splitter.split(dummy, y)):
        repeat = split_index // n_splits + 1
        fold = split_index % n_splits + 1
        splits.append((repeat, fold, train_index, validation_index))
    return splits


def classification_metrics(
    y_true,
    y_prob,
    *,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Calculate threshold-free and threshold-specific binary metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "n": int(len(y_true)),
        "positive_n": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_repeated_rf_ablation(
    train_rows: pd.DataFrame,
    *,
    feature_sets: Mapping[str, Sequence[str]] = FEATURE_SETS,
    model_params: Mapping | None = None,
    n_splits: int = 5,
    n_repeats: int = 3,
    threshold: float = 0.50,
    random_state: int = ABLATION_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit identical RFs on identical repeated folds for each feature set."""
    required = {UID_COLUMN, TARGET_COLUMN, "age"}
    missing = sorted(required.difference(train_rows.columns))
    if missing:
        raise KeyError(f"Training rows missing required columns: {missing}")
    if train_rows[UID_COLUMN].duplicated().any():
        raise ValueError("Training rows must contain one row per UID")
    if train_rows[TARGET_COLUMN].isna().any():
        raise ValueError("Training target contains missing values")

    validate_feature_sets(train_rows, feature_sets)
    y = train_rows[TARGET_COLUMN].astype(int).reset_index(drop=True)
    uids = train_rows[UID_COLUMN].reset_index(drop=True)
    ages = train_rows["age"].reset_index(drop=True)
    groups = age_group(ages)
    splits = make_repeated_splits(
        y,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    selected_params = dict(CURRENT_RF_PARAMS)
    if model_params:
        selected_params.update(model_params)

    prediction_frames: list[pd.DataFrame] = []
    fold_metric_rows: list[dict] = []
    missingness_rows: list[dict] = []

    for feature_set_name, features in feature_sets.items():
        x = train_rows.reset_index(drop=True).loc[:, list(features)].copy()
        for feature in features:
            missingness_rows.append(
                {
                    "feature_set": feature_set_name,
                    "feature": feature,
                    "missing_n": int(x[feature].isna().sum()),
                    "missing_rate": float(x[feature].isna().mean()),
                }
            )

        for repeat, fold, fit_index, validation_index in splits:
            fold_seed = random_state + repeat * 100 + fold
            pipeline = build_random_forest_pipeline(
                random_state=fold_seed,
                model_params=selected_params,
            )
            pipeline.fit(x.iloc[fit_index], y.iloc[fit_index])
            probabilities = pipeline.predict_proba(x.iloc[validation_index])[:, 1]

            fold_frame = pd.DataFrame(
                {
                    "feature_set": feature_set_name,
                    "repeat": repeat,
                    "fold": fold,
                    UID_COLUMN: uids.iloc[validation_index].to_numpy(),
                    "age_group": groups.iloc[validation_index].to_numpy(),
                    "y_true": y.iloc[validation_index].to_numpy(),
                    "y_prob": probabilities,
                }
            )
            fold_frame["y_pred_0_50"] = (
                fold_frame["y_prob"] >= threshold
            ).astype(int)
            prediction_frames.append(fold_frame)

            overall = classification_metrics(
                fold_frame["y_true"],
                fold_frame["y_prob"],
                threshold=threshold,
            )
            fold_metric_rows.append(
                {
                    "feature_set": feature_set_name,
                    "repeat": repeat,
                    "fold": fold,
                    "subgroup": "overall",
                    "subgroup_value": "all",
                    **overall,
                }
            )
            for subgroup_value, subgroup in fold_frame.groupby(
                "age_group",
                observed=True,
            ):
                if subgroup["y_true"].nunique() < 2:
                    continue
                metrics = classification_metrics(
                    subgroup["y_true"],
                    subgroup["y_prob"],
                    threshold=threshold,
                )
                fold_metric_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "repeat": repeat,
                        "fold": fold,
                        "subgroup": "age_group",
                        "subgroup_value": str(subgroup_value),
                        **metrics,
                    }
                )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    missingness = pd.DataFrame(missingness_rows)
    return predictions, fold_metrics, missingness


def participant_mean_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Average each participant's held-out probability across CV repeats."""
    required = {
        "feature_set",
        UID_COLUMN,
        "age_group",
        "y_true",
        "y_prob",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise KeyError(f"Predictions missing required columns: {missing}")
    grouped = (
        predictions.groupby(
            ["feature_set", UID_COLUMN, "age_group", "y_true"],
            as_index=False,
            observed=True,
        )
        .agg(y_prob=("y_prob", "mean"), repeat_n=("repeat", "nunique"))
    )
    return grouped


def participant_level_metrics(
    participant_predictions: pd.DataFrame,
    *,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Calculate comparable overall and age-group metrics per feature set."""
    rows: list[dict] = []
    for feature_set_name, feature_rows in participant_predictions.groupby(
        "feature_set",
        observed=True,
    ):
        rows.append(
            {
                "feature_set": feature_set_name,
                "subgroup": "overall",
                "subgroup_value": "all",
                **classification_metrics(
                    feature_rows["y_true"],
                    feature_rows["y_prob"],
                    threshold=threshold,
                ),
            }
        )
        for subgroup_value, subgroup in feature_rows.groupby(
            "age_group",
            observed=True,
        ):
            if subgroup["y_true"].nunique() < 2:
                continue
            rows.append(
                {
                    "feature_set": feature_set_name,
                    "subgroup": "age_group",
                    "subgroup_value": str(subgroup_value),
                    **classification_metrics(
                        subgroup["y_true"],
                        subgroup["y_prob"],
                        threshold=threshold,
                    ),
                }
            )
    return pd.DataFrame(rows)


def paired_bootstrap_deltas(
    participant_predictions: pd.DataFrame,
    *,
    baseline: str = "behavior_core",
    n_bootstrap: int = 1000,
    random_state: int = ABLATION_RANDOM_STATE,
) -> pd.DataFrame:
    """Estimate paired participant-bootstrap deltas versus the baseline."""
    wide = participant_predictions.pivot(
        index=[UID_COLUMN, "y_true"],
        columns="feature_set",
        values="y_prob",
    ).reset_index()
    if baseline not in wide.columns:
        raise KeyError(f"Baseline feature set '{baseline}' is missing")

    candidates = [
        column
        for column in wide.columns
        if column not in {UID_COLUMN, "y_true", baseline}
    ]
    rng = np.random.default_rng(random_state)
    rows: list[dict] = []
    y = wide["y_true"].to_numpy(dtype=int)
    baseline_prob = wide[baseline].to_numpy(dtype=float)

    for candidate in candidates:
        candidate_prob = wide[candidate].to_numpy(dtype=float)
        estimates = {
            "roc_auc": (
                roc_auc_score(y, candidate_prob) - roc_auc_score(y, baseline_prob)
            ),
            "pr_auc": (
                average_precision_score(y, candidate_prob)
                - average_precision_score(y, baseline_prob)
            ),
            "brier": (
                brier_score_loss(y, candidate_prob)
                - brier_score_loss(y, baseline_prob)
            ),
        }
        distributions = {metric: [] for metric in estimates}
        for _ in range(n_bootstrap):
            sampled = rng.integers(0, len(wide), len(wide))
            sampled_y = y[sampled]
            if np.unique(sampled_y).size < 2:
                continue
            sampled_baseline = baseline_prob[sampled]
            sampled_candidate = candidate_prob[sampled]
            distributions["roc_auc"].append(
                roc_auc_score(sampled_y, sampled_candidate)
                - roc_auc_score(sampled_y, sampled_baseline)
            )
            distributions["pr_auc"].append(
                average_precision_score(sampled_y, sampled_candidate)
                - average_precision_score(sampled_y, sampled_baseline)
            )
            distributions["brier"].append(
                brier_score_loss(sampled_y, sampled_candidate)
                - brier_score_loss(sampled_y, sampled_baseline)
            )
        for metric, estimate in estimates.items():
            values = np.asarray(distributions[metric], dtype=float)
            rows.append(
                {
                    "baseline": baseline,
                    "candidate": candidate,
                    "metric": metric,
                    "delta": float(estimate),
                    "lower_95": float(np.quantile(values, 0.025)),
                    "upper_95": float(np.quantile(values, 0.975)),
                    "bootstrap_n": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def paired_fold_deltas(
    fold_metrics: pd.DataFrame,
    *,
    baseline: str = "behavior_core",
) -> pd.DataFrame:
    """Summarize paired overall-fold ROC-AUC differences."""
    overall = fold_metrics.loc[fold_metrics["subgroup"].eq("overall")].copy()
    pivot = overall.pivot(
        index=["repeat", "fold"],
        columns="feature_set",
        values="roc_auc",
    )
    if baseline not in pivot.columns:
        raise KeyError(f"Baseline feature set '{baseline}' is missing")
    rows = []
    for candidate in pivot.columns:
        if candidate == baseline:
            continue
        difference = pivot[candidate] - pivot[baseline]
        rows.append(
            {
                "baseline": baseline,
                "candidate": candidate,
                "paired_fold_n": int(difference.notna().sum()),
                "mean_roc_auc_delta": float(difference.mean()),
                "std_roc_auc_delta": float(difference.std(ddof=1)),
                "minimum_roc_auc_delta": float(difference.min()),
                "maximum_roc_auc_delta": float(difference.max()),
                "positive_fold_fraction": float((difference > 0).mean()),
            }
        )
    return pd.DataFrame(rows)
