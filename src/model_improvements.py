"""Leakage-safe candidate-model comparisons for behavior-risk modeling."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_ablation import age_group, classification_metrics
from src.modeling import TARGET_COLUMN, UID_COLUMN, threshold_metrics, select_balanced_threshold


NESTED_RANDOM_STATE = 20260731


@dataclass(frozen=True)
class CandidateSpec:
    estimator: Pipeline
    parameter_candidates: list[dict[str, list]]


def _tree_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def build_candidate_specs(
    *,
    random_state: int = NESTED_RANDOM_STATE,
) -> dict[str, CandidateSpec]:
    """Return compact, predeclared searches for four candidate algorithms."""
    rf = _tree_pipeline(
        RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
        )
    )
    rf_candidates = [
        {"model__max_depth": [10], "model__min_samples_split": [40], "model__min_samples_leaf": [25], "model__max_features": ["sqrt"]},
        {"model__max_depth": [8], "model__min_samples_split": [40], "model__min_samples_leaf": [25], "model__max_features": [0.7]},
        {"model__max_depth": [12], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": ["sqrt"]},
        {"model__max_depth": [12], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": [0.7]},
        {"model__max_depth": [None], "model__min_samples_split": [40], "model__min_samples_leaf": [25], "model__max_features": ["sqrt"]},
        {"model__max_depth": [None], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": [0.7]},
    ]

    extra_trees = _tree_pipeline(
        ExtraTreesClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
        )
    )
    extra_candidates = [
        {"model__max_depth": [8], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": ["sqrt"]},
        {"model__max_depth": [10], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": [0.7]},
        {"model__max_depth": [12], "model__min_samples_split": [40], "model__min_samples_leaf": [20], "model__max_features": ["sqrt"]},
        {"model__max_depth": [12], "model__min_samples_split": [40], "model__min_samples_leaf": [20], "model__max_features": [0.7]},
        {"model__max_depth": [None], "model__min_samples_split": [40], "model__min_samples_leaf": [20], "model__max_features": ["sqrt"]},
        {"model__max_depth": [None], "model__min_samples_split": [20], "model__min_samples_leaf": [10], "model__max_features": [0.7]},
    ]

    hist = _tree_pipeline(
        HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=random_state,
        )
    )
    hist_candidates = [
        {"model__learning_rate": [0.03], "model__max_iter": [200], "model__max_leaf_nodes": [15], "model__min_samples_leaf": [20], "model__l2_regularization": [1.0]},
        {"model__learning_rate": [0.03], "model__max_iter": [300], "model__max_leaf_nodes": [31], "model__min_samples_leaf": [40], "model__l2_regularization": [5.0]},
        {"model__learning_rate": [0.05], "model__max_iter": [200], "model__max_leaf_nodes": [15], "model__min_samples_leaf": [40], "model__l2_regularization": [1.0]},
        {"model__learning_rate": [0.05], "model__max_iter": [300], "model__max_leaf_nodes": [31], "model__min_samples_leaf": [20], "model__l2_regularization": [5.0]},
        {"model__learning_rate": [0.08], "model__max_iter": [150], "model__max_leaf_nodes": [15], "model__min_samples_leaf": [40], "model__l2_regularization": [5.0]},
        {"model__learning_rate": [0.08], "model__max_iter": [200], "model__max_leaf_nodes": [31], "model__min_samples_leaf": [40], "model__l2_regularization": [10.0]},
    ]

    lr = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=4000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )
    lr_candidates = [
        {"model__C": [0.01], "model__class_weight": [None]},
        {"model__C": [0.1], "model__class_weight": [None]},
        {"model__C": [1.0], "model__class_weight": [None]},
        {"model__C": [0.01], "model__class_weight": ["balanced"]},
        {"model__C": [0.1], "model__class_weight": ["balanced"]},
        {"model__C": [1.0], "model__class_weight": ["balanced"]},
    ]

    return {
        "random_forest": CandidateSpec(rf, rf_candidates),
        "extra_trees": CandidateSpec(extra_trees, extra_candidates),
        "hist_gradient_boosting": CandidateSpec(hist, hist_candidates),
        "logistic_regression": CandidateSpec(lr, lr_candidates),
    }


def run_nested_algorithm_comparison(
    train_rows: pd.DataFrame,
    features: Sequence[str],
    *,
    candidate_specs: Mapping[str, CandidateSpec] | None = None,
    outer_splits: int = 5,
    inner_splits: int = 3,
    random_state: int = NESTED_RANDOM_STATE,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare tuned algorithms with inner selection and outer OOF scoring."""
    required = {UID_COLUMN, TARGET_COLUMN, "age", *features}
    missing = sorted(required.difference(train_rows.columns))
    if missing:
        raise KeyError(f"Nested comparison missing columns: {missing}")
    if train_rows[UID_COLUMN].duplicated().any():
        raise ValueError("Training UIDs must be unique")
    if train_rows[TARGET_COLUMN].isna().any():
        raise ValueError("Training target must be observed")

    specs = dict(candidate_specs or build_candidate_specs(random_state=random_state))
    x = train_rows.loc[:, list(features)].reset_index(drop=True)
    y = train_rows[TARGET_COLUMN].astype(int).reset_index(drop=True)
    uids = train_rows[UID_COLUMN].reset_index(drop=True)
    groups = age_group(train_rows["age"].reset_index(drop=True))
    outer = StratifiedKFold(
        n_splits=outer_splits,
        shuffle=True,
        random_state=random_state,
    )

    prediction_frames = []
    fold_metric_rows = []
    selection_rows = []
    for model_index, (model_name, spec) in enumerate(specs.items()):
        for fold, (fit_index, validation_index) in enumerate(outer.split(x, y), start=1):
            inner = StratifiedKFold(
                n_splits=inner_splits,
                shuffle=True,
                random_state=random_state + model_index * 100 + fold,
            )
            search = GridSearchCV(
                spec.estimator,
                spec.parameter_candidates,
                scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                refit="roc_auc",
                cv=inner,
                n_jobs=n_jobs,
                return_train_score=False,
            )
            search.fit(x.iloc[fit_index], y.iloc[fit_index])
            probability = search.best_estimator_.predict_proba(
                x.iloc[validation_index]
            )[:, 1]
            fold_frame = pd.DataFrame(
                {
                    "model": model_name,
                    "outer_fold": fold,
                    UID_COLUMN: uids.iloc[validation_index].to_numpy(),
                    "age_group": groups.iloc[validation_index].to_numpy(),
                    "y_true": y.iloc[validation_index].to_numpy(),
                    "y_prob": probability,
                }
            )
            prediction_frames.append(fold_frame)
            fold_metric_rows.append(
                {
                    "model": model_name,
                    "outer_fold": fold,
                    **classification_metrics(
                        fold_frame["y_true"],
                        fold_frame["y_prob"],
                        threshold=0.50,
                    ),
                }
            )
            selection_rows.append(
                {
                    "model": model_name,
                    "outer_fold": fold,
                    "outer_fit_n": int(len(fit_index)),
                    "outer_validation_n": int(len(validation_index)),
                    "inner_best_roc_auc": float(search.best_score_),
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                }
            )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    selections = pd.DataFrame(selection_rows)
    summary_rows = []
    subgroup_rows = []
    threshold_rows = []
    for model_name, model_rows in predictions.groupby("model", observed=True):
        curve = threshold_metrics(model_rows["y_true"], model_rows["y_prob"])
        threshold, selected = select_balanced_threshold(curve)
        threshold_rows.append({"model": model_name, **selected})
        summary_rows.append(
            {
                "model": model_name,
                "selected_threshold": threshold,
                **classification_metrics(
                    model_rows["y_true"],
                    model_rows["y_prob"],
                    threshold=threshold,
                ),
            }
        )
        for group_name, group_rows in model_rows.groupby("age_group", observed=True):
            if group_rows["y_true"].nunique() < 2:
                continue
            subgroup_rows.append(
                {
                    "model": model_name,
                    "age_group": str(group_name),
                    "selected_threshold": threshold,
                    **classification_metrics(
                        group_rows["y_true"],
                        group_rows["y_prob"],
                        threshold=threshold,
                    ),
                }
            )
    summary = pd.DataFrame(summary_rows).sort_values("roc_auc", ascending=False)
    subgroup_metrics = pd.DataFrame(subgroup_rows)
    thresholds = pd.DataFrame(threshold_rows)
    if not np.allclose(
        summary.set_index("model")["roc_auc"].sort_index(),
        predictions.groupby("model").apply(
            lambda frame: roc_auc_score(frame["y_true"], frame["y_prob"]),
            include_groups=False,
        ).sort_index(),
    ):
        raise AssertionError("OOF summary AUC reconciliation failed")
    return predictions, fold_metrics, selections, summary, subgroup_metrics


def fit_full_training_search(
    train_rows: pd.DataFrame,
    features: Sequence[str],
    model_name: str,
    *,
    candidate_specs: Mapping[str, CandidateSpec] | None = None,
    inner_splits: int = 5,
    random_state: int = NESTED_RANDOM_STATE,
    n_jobs: int = 1,
) -> GridSearchCV:
    """Choose final hyperparameters on training only after nested evaluation."""
    specs = dict(candidate_specs or build_candidate_specs(random_state=random_state))
    if model_name not in specs:
        raise KeyError(f"Unknown candidate model: {model_name}")
    spec = specs[model_name]
    cv = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=random_state,
    )
    search = GridSearchCV(
        spec.estimator,
        spec.parameter_candidates,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="roc_auc",
        cv=cv,
        n_jobs=n_jobs,
        return_train_score=False,
    )
    search.fit(
        train_rows.loc[:, list(features)],
        train_rows[TARGET_COLUMN].astype(int),
    )
    return search
