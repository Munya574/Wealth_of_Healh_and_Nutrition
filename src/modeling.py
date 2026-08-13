"""Leakage-safe training utilities for Random Forest and K-means.

The functions in this module deliberately separate model development from final
test evaluation:

* frozen UID files define who belongs to train and test;
* preprocessing is fitted inside each training fold through sklearn pipelines;
* Random Forest tuning and permutation importance use training-only CV;
* K-means ``k`` selection uses training features only;
* test labels are not needed anywhere in this module.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
UID_COLUMN = "uid"
TARGET_COLUMN = "metabolic_syndrome"

KMEANS_NUMERIC_FEATURES = ["age", "income_poverty_ratio"]
KMEANS_CATEGORICAL_FEATURES = [
    "sex",
    "race_eth",
    "education",
    "food_security_adult",
]

RF_PARAMETER_CANDIDATES = {
    "model__n_estimators": [300, 500],
    "model__max_depth": [6, 10, None],
    "model__min_samples_split": [20, 40, 80],
    "model__min_samples_leaf": [5, 10, 25],
    "model__max_features": ["sqrt", 0.7],
    "model__class_weight": [None, "balanced"],
}

RF_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
}

LR_PARAMETER_CANDIDATES = {
    "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "model__class_weight": [None, "balanced"],
}


def read_uid_file(path: str) -> pd.DataFrame:
    """Read a frozen UID file and reject malformed or duplicate identifiers."""
    uid_df = pd.read_csv(path)
    if UID_COLUMN not in uid_df.columns:
        raise KeyError(f"{path} must contain a '{UID_COLUMN}' column")
    if uid_df[UID_COLUMN].isna().any():
        raise ValueError(f"{path} contains missing UIDs")
    if uid_df[UID_COLUMN].duplicated().any():
        duplicates = uid_df.loc[uid_df[UID_COLUMN].duplicated(), UID_COLUMN].head().tolist()
        raise ValueError(f"{path} contains duplicate UIDs, e.g. {duplicates}")
    return uid_df[[UID_COLUMN]].copy()


def validate_frozen_splits(
    dataset: pd.DataFrame,
    train_uids: pd.DataFrame,
    test_uids: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Validate frozen split integrity without inspecting test outcomes."""
    if UID_COLUMN not in dataset.columns:
        raise KeyError(f"Dataset must contain a '{UID_COLUMN}' column")
    if dataset[UID_COLUMN].isna().any():
        raise ValueError("Dataset contains missing UIDs")
    if dataset[UID_COLUMN].duplicated().any():
        raise ValueError("Dataset must contain exactly one row per UID")

    train_ids = set(train_uids[UID_COLUMN])
    dataset_ids = set(dataset[UID_COLUMN])
    missing_train = sorted(train_ids.difference(dataset_ids))
    if missing_train:
        raise ValueError(f"{len(missing_train)} frozen training UIDs are missing from the dataset")

    counts = {
        "dataset_n": int(len(dataset)),
        "train_n": int(len(train_uids)),
    }
    if test_uids is not None:
        test_ids = set(test_uids[UID_COLUMN])
        overlap = train_ids.intersection(test_ids)
        if overlap:
            raise ValueError(f"Train/test overlap detected for {len(overlap)} UIDs")
        missing_test = sorted(test_ids.difference(dataset_ids))
        if missing_test:
            raise ValueError(f"{len(missing_test)} frozen test UIDs are missing from the dataset")
        counts["test_n"] = int(len(test_uids))
        counts["frozen_total_n"] = int(len(train_uids) + len(test_uids))
    return counts


def select_rows_by_uid(dataset: pd.DataFrame, uids: pd.DataFrame) -> pd.DataFrame:
    """Select dataset rows in the exact order of a frozen UID file."""
    validate_frozen_splits(dataset, uids)
    indexed = dataset.set_index(UID_COLUMN, drop=False)
    selected = indexed.loc[uids[UID_COLUMN]].reset_index(drop=True)
    if selected[UID_COLUMN].tolist() != uids[UID_COLUMN].tolist():
        raise AssertionError("Selected rows do not match frozen UID order")
    return selected


def build_random_forest_pipeline(
    *,
    random_state: int = RANDOM_STATE,
    model_params: dict | None = None,
) -> Pipeline:
    """Create a Random Forest pipeline with fold-fitted median imputation."""
    params = {
        "n_estimators": 300,
        "random_state": random_state,
        "n_jobs": 1,
    }
    if model_params:
        params.update(model_params)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(**params)),
        ]
    )


def make_stratified_cv(
    *,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return deterministic training-only stratified cross-validation folds."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def search_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_iter: int = 16,
    cv_splits: int = 5,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> RandomizedSearchCV:
    """Tune Random Forest hyperparameters entirely inside frozen training data."""
    search = RandomizedSearchCV(
        estimator=build_random_forest_pipeline(random_state=random_state),
        param_distributions=RF_PARAMETER_CANDIDATES,
        n_iter=n_iter,
        scoring=RF_SCORING,
        refit="roc_auc",
        cv=make_stratified_cv(n_splits=cv_splits, random_state=random_state),
        random_state=random_state,
        n_jobs=n_jobs,
        return_train_score=False,
        verbose=1,
    )
    search.fit(x_train, y_train)
    return search


def random_forest_search_results(search: RandomizedSearchCV) -> pd.DataFrame:
    """Return a compact, reviewable table of training-CV search results."""
    results = pd.DataFrame(search.cv_results_)
    columns = [
        "rank_test_roc_auc",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_pr_auc",
        "mean_test_balanced_accuracy",
        "mean_test_f1",
        "params",
    ]
    return results[columns].sort_values("rank_test_roc_auc").reset_index(drop=True)


def build_logistic_regression_pipeline(
    *,
    random_state: int = RANDOM_STATE,
    model_params: dict | None = None,
) -> Pipeline:
    """Create a leakage-safe Logistic Regression pipeline.

    Median imputation and scaling are fitted inside each training fold. The
    final coefficient therefore describes a one-standard-deviation increase in
    the corresponding imputed training feature, holding the others constant.
    """
    params = {
        "C": 1.0,
        "class_weight": None,
        "max_iter": 3000,
        "solver": "liblinear",
        "random_state": random_state,
    }
    if model_params:
        params.update(model_params)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**params)),
        ]
    )


def build_context_logistic_regression_pipeline(
    behavior_features: Sequence[str],
    *,
    random_state: int = RANDOM_STATE,
    model_params: dict | None = None,
) -> Pipeline:
    """Create an age/sex-adjusted Logistic Regression pipeline.

    Behavior fields and age are median-imputed and standardized. Sex is treated
    as a categorical context field, most-frequent imputed, and one-hot encoded.
    The resulting model is a separately named context model; age and sex must
    not be converted into recommendation actions.
    """
    if not behavior_features:
        raise ValueError("At least one behavior feature is required")
    numeric_features = list(behavior_features) + ["age"]
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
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
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("sex", categorical_pipeline, ["sex"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    params = {
        "C": 1.0,
        "class_weight": None,
        "max_iter": 3000,
        "solver": "liblinear",
        "random_state": random_state,
    }
    if model_params:
        params.update(model_params)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(**params)),
        ]
    )


def search_logistic_regression(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    cv_splits: int = 5,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Tune Logistic Regression entirely within the frozen training cohort."""
    search = GridSearchCV(
        estimator=build_logistic_regression_pipeline(random_state=random_state),
        param_grid=LR_PARAMETER_CANDIDATES,
        scoring=RF_SCORING,
        refit="roc_auc",
        cv=make_stratified_cv(n_splits=cv_splits, random_state=random_state),
        n_jobs=n_jobs,
        return_train_score=False,
    )
    search.fit(x_train, y_train)
    return search


def search_context_logistic_regression(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    behavior_features: Sequence[str],
    *,
    cv_splits: int = 5,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Tune the separately named context LR inside frozen training data."""
    search = GridSearchCV(
        estimator=build_context_logistic_regression_pipeline(
            behavior_features,
            random_state=random_state,
        ),
        param_grid=LR_PARAMETER_CANDIDATES,
        scoring=RF_SCORING,
        refit="roc_auc",
        cv=make_stratified_cv(n_splits=cv_splits, random_state=random_state),
        n_jobs=n_jobs,
        return_train_score=False,
    )
    search.fit(x_train, y_train)
    return search


def logistic_regression_search_results(search: GridSearchCV) -> pd.DataFrame:
    """Return the reviewable training-CV results for Logistic Regression."""
    results = pd.DataFrame(search.cv_results_)
    columns = [
        "rank_test_roc_auc",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_pr_auc",
        "mean_test_balanced_accuracy",
        "mean_test_f1",
        "params",
    ]
    return results[columns].sort_values("rank_test_roc_auc").reset_index(drop=True)


def out_of_fold_probabilities(
    estimator,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    cv_splits: int = 5,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Generate one held-out training probability for every participant."""
    probabilities = cross_val_predict(
        clone(estimator),
        x_train,
        y_train,
        cv=make_stratified_cv(n_splits=cv_splits, random_state=random_state),
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    if len(probabilities) != len(x_train):
        raise AssertionError("OOF probability length does not match training cohort")
    return probabilities


def threshold_metrics(
    y_true,
    y_prob,
    *,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Evaluate candidate thresholds without touching final test data."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)

    rows: list[dict] = []
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "predicted_positive_rate": float(y_pred.mean()),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return pd.DataFrame(rows)


def select_f1_threshold(curve: pd.DataFrame) -> tuple[float, dict]:
    """Select the training-OOF F1 optimum with deterministic tie-breaks."""
    required = {"threshold", "f1", "recall"}
    missing = required.difference(curve.columns)
    if missing:
        raise KeyError(f"Threshold curve missing columns: {sorted(missing)}")
    ranked = curve.copy()
    ranked["distance_from_half"] = (ranked["threshold"] - 0.50).abs()
    selected = ranked.sort_values(
        ["f1", "recall", "distance_from_half", "threshold"],
        ascending=[False, False, True, True],
    ).iloc[0]
    return float(selected["threshold"]), selected.drop("distance_from_half").to_dict()


def select_balanced_threshold(curve: pd.DataFrame) -> tuple[float, dict]:
    """Select a non-degenerate operating point from training OOF predictions.

    Balanced accuracy gives sensitivity and specificity equal weight. This is
    preferable to unconstrained F1 here because weak, imbalanced classifiers can
    maximize F1 by predicting almost everyone positive. Ties favor higher F1,
    then recall, then the threshold closest to 0.50.
    """
    required = {"threshold", "balanced_accuracy", "f1", "recall"}
    missing = required.difference(curve.columns)
    if missing:
        raise KeyError(f"Threshold curve missing columns: {sorted(missing)}")
    ranked = curve.copy()
    ranked["distance_from_half"] = (ranked["threshold"] - 0.50).abs()
    selected = ranked.sort_values(
        ["balanced_accuracy", "f1", "recall", "distance_from_half", "threshold"],
        ascending=[False, False, False, True, True],
    ).iloc[0]
    return float(selected["threshold"]), selected.drop("distance_from_half").to_dict()


def training_permutation_stability(
    estimator: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: Sequence[str],
    *,
    cv_splits: int = 5,
    n_repeats: int = 8,
    top_n: int = 5,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Measure feature importance and stability on CV validation folds only.

    Each fold fits a fresh clone on four fifths of the frozen training data.
    Permutation importance is then measured on the held-out fifth. The frozen
    final test set is never passed to this function.
    """
    if list(x_train.columns) != list(feature_names):
        raise ValueError("feature_names must match x_train columns in order")

    fold_importance_rows: list[dict] = []
    fold_metric_rows: list[dict] = []
    cv = make_stratified_cv(n_splits=cv_splits, random_state=random_state)

    for fold, (fit_idx, valid_idx) in enumerate(cv.split(x_train, y_train), start=1):
        fold_model = clone(estimator)
        x_fit = x_train.iloc[fit_idx]
        y_fit = y_train.iloc[fit_idx]
        x_valid = x_train.iloc[valid_idx]
        y_valid = y_train.iloc[valid_idx]
        fold_model.fit(x_fit, y_fit)

        y_prob = fold_model.predict_proba(x_valid)[:, 1]
        y_pred = fold_model.predict(x_valid)
        fold_metric_rows.append(
            {
                "fold": fold,
                "n_fit": int(len(fit_idx)),
                "n_valid": int(len(valid_idx)),
                "roc_auc": float(roc_auc_score(y_valid, y_prob)),
                "pr_auc": float(average_precision_score(y_valid, y_prob)),
                "balanced_accuracy": float(balanced_accuracy_score(y_valid, y_pred)),
                "precision": float(precision_score(y_valid, y_pred, zero_division=0)),
                "recall": float(recall_score(y_valid, y_pred, zero_division=0)),
                "f1": float(f1_score(y_valid, y_pred, zero_division=0)),
            }
        )

        importance = permutation_importance(
            fold_model,
            x_valid,
            y_valid,
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=random_state + fold,
            n_jobs=n_jobs,
        )
        fold_table = pd.DataFrame(
            {
                "fold": fold,
                "feature": list(feature_names),
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        fold_table["rank"] = (
            fold_table["importance_mean"].rank(method="min", ascending=False).astype(int)
        )
        fold_table["in_top_n"] = fold_table["rank"].le(top_n)
        fold_importance_rows.extend(fold_table.to_dict("records"))

    fold_importance = pd.DataFrame(fold_importance_rows)
    summary = (
        fold_importance.groupby("feature", as_index=False)
        .agg(
            importance_mean=("importance_mean", "mean"),
            importance_between_fold_std=("importance_mean", "std"),
            mean_rank=("rank", "mean"),
            top_n_frequency=("in_top_n", "mean"),
            positive_fold_frequency=("importance_mean", lambda values: float((values > 0).mean())),
        )
        .sort_values(["top_n_frequency", "importance_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary["stable_top_feature"] = summary["top_n_frequency"].ge(0.60) & summary[
        "positive_fold_frequency"
    ].ge(0.60)
    return fold_importance, summary, pd.DataFrame(fold_metric_rows)


def build_kmeans_pipeline(
    k: int,
    *,
    random_state: int = RANDOM_STATE,
    numeric_features: Sequence[str] = KMEANS_NUMERIC_FEATURES,
    categorical_features: Sequence[str] = KMEANS_CATEGORICAL_FEATURES,
) -> Pipeline:
    """Create a mixed-type K-means pipeline with training-fitted preprocessing."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                KMeans(
                    n_clusters=k,
                    n_init=20,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_kmeans_candidates(
    x_train: pd.DataFrame,
    *,
    k_values: Iterable[int] = range(2, 7),
    seeds: Sequence[int] = (42, 7, 21, 84, 126),
    silhouette_sample_size: int = 3000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare k=2..6 on training-only fit, separation, size, and stability."""
    run_rows: list[dict] = []
    assignments: dict[tuple[int, int], np.ndarray] = {}

    for k in k_values:
        for seed in seeds:
            pipeline = build_kmeans_pipeline(k, random_state=seed)
            pipeline.fit(x_train)
            transformed = pipeline.named_steps["preprocessor"].transform(x_train)
            labels = pipeline.named_steps["model"].labels_
            sizes = pd.Series(labels).value_counts()
            assignments[(k, seed)] = labels.copy()
            run_rows.append(
                {
                    "k": int(k),
                    "seed": int(seed),
                    "silhouette": float(
                        silhouette_score(
                            transformed,
                            labels,
                            sample_size=min(silhouette_sample_size, len(x_train)),
                            random_state=RANDOM_STATE,
                        )
                    ),
                    "inertia": float(pipeline.named_steps["model"].inertia_),
                    "min_cluster_n": int(sizes.min()),
                    "max_cluster_n": int(sizes.max()),
                    "min_cluster_fraction": float(sizes.min() / len(x_train)),
                    "max_cluster_fraction": float(sizes.max() / len(x_train)),
                }
            )

    runs = pd.DataFrame(run_rows)
    stability_rows = []
    for k in sorted(runs["k"].unique()):
        pair_scores = [
            adjusted_rand_score(assignments[(k, seed_a)], assignments[(k, seed_b)])
            for seed_a, seed_b in combinations(seeds, 2)
        ]
        stability_rows.append(
            {
                "k": int(k),
                "mean_pairwise_ari": float(np.mean(pair_scores)),
                "min_pairwise_ari": float(np.min(pair_scores)),
            }
        )

    summary = (
        runs.groupby("k", as_index=False)
        .agg(
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            inertia_mean=("inertia", "mean"),
            min_cluster_fraction=("min_cluster_fraction", "min"),
            max_cluster_fraction=("max_cluster_fraction", "max"),
        )
        .merge(pd.DataFrame(stability_rows), on="k", validate="one_to_one")
        .sort_values("k")
        .reset_index(drop=True)
    )
    summary["inertia_reduction_from_previous"] = (
        -summary["inertia_mean"].pct_change()
    )
    return runs, summary


def choose_provisional_k(
    comparison: pd.DataFrame,
    *,
    min_cluster_fraction: float = 0.05,
    min_stability_ari: float = 0.80,
) -> tuple[int, str]:
    """Choose a provisional k; human profile review remains mandatory."""
    eligible = comparison[
        comparison["min_cluster_fraction"].ge(min_cluster_fraction)
        & comparison["mean_pairwise_ari"].ge(min_stability_ari)
    ]
    if eligible.empty:
        chosen = comparison.sort_values(
            ["silhouette_mean", "mean_pairwise_ari"],
            ascending=False,
        ).iloc[0]
        reason = (
            "No k met both the minimum cluster-size and stability guardrails; "
            "selected the strongest silhouette/stability compromise for review."
        )
    else:
        chosen = eligible.sort_values(
            ["silhouette_mean", "mean_pairwise_ari"],
            ascending=False,
        ).iloc[0]
        reason = (
            "Selected the highest mean silhouette among candidates meeting the "
            "cluster-size and stability guardrails; profile interpretability must "
            "still be reviewed before finalizing."
        )
    return int(chosen["k"]), reason


def kmeans_profiles(
    train_rows: pd.DataFrame,
    labels: Sequence[int],
    *,
    numeric_features: Sequence[str] = KMEANS_NUMERIC_FEATURES,
    categorical_features: Sequence[str] = KMEANS_CATEGORICAL_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create auditable numeric and categorical descriptions of each cluster."""
    profiled = train_rows.copy()
    profiled["cluster"] = np.asarray(labels).astype(int)

    numeric = (
        profiled.groupby("cluster")[list(numeric_features)]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    numeric.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in numeric.columns
    ]

    categorical_rows: list[dict] = []
    for feature in categorical_features:
        grouped = (
            profiled.groupby(["cluster", feature], dropna=False)
            .size()
            .rename("n")
            .reset_index()
        )
        grouped["cluster_n"] = grouped.groupby("cluster")["n"].transform("sum")
        grouped["proportion"] = grouped["n"] / grouped["cluster_n"]
        grouped["feature"] = feature
        grouped = grouped.rename(columns={feature: "value"})
        categorical_rows.extend(
            grouped[["cluster", "feature", "value", "n", "cluster_n", "proportion"]]
            .to_dict("records")
        )
    return numeric, pd.DataFrame(categorical_rows)
