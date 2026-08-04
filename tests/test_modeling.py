import numpy as np
import pandas as pd
import pytest

from src.modeling import (
    build_context_logistic_regression_pipeline,
    build_kmeans_pipeline,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    choose_provisional_k,
    evaluate_kmeans_candidates,
    out_of_fold_probabilities,
    select_balanced_threshold,
    select_f1_threshold,
    select_rows_by_uid,
    threshold_metrics,
    training_permutation_stability,
    validate_frozen_splits,
)


def test_frozen_split_validation_and_order():
    dataset = pd.DataFrame(
        {
            "uid": ["c", "a", "b", "d"],
            "metabolic_syndrome": [0, 1, 0, 1],
        }
    )
    train_uids = pd.DataFrame({"uid": ["a", "c"]})
    test_uids = pd.DataFrame({"uid": ["b", "d"]})
    counts = validate_frozen_splits(dataset, train_uids, test_uids)
    selected = select_rows_by_uid(dataset, train_uids)

    assert counts == {
        "dataset_n": 4,
        "train_n": 2,
        "test_n": 2,
        "frozen_total_n": 4,
    }
    assert selected["uid"].tolist() == ["a", "c"]


def test_frozen_split_rejects_overlap():
    dataset = pd.DataFrame({"uid": ["a", "b"]})
    train_uids = pd.DataFrame({"uid": ["a"]})
    test_uids = pd.DataFrame({"uid": ["a"]})
    with pytest.raises(ValueError, match="overlap"):
        validate_frozen_splits(dataset, train_uids, test_uids)


def test_random_forest_pipeline_keeps_missing_predictor_rows():
    x = pd.DataFrame(
        {
            "energy_kcal": [1000.0, np.nan, 1800.0, 2200.0, 1600.0, np.nan],
            "fiber_g": [10.0, 15.0, np.nan, 20.0, 13.0, 18.0],
        }
    )
    y = pd.Series([0, 0, 1, 1, 0, 1])
    pipeline = build_random_forest_pipeline(model_params={"n_estimators": 20})
    pipeline.fit(x, y)

    assert len(pipeline.predict_proba(x)) == len(x)
    assert pipeline.named_steps["imputer"].statistics_[0] == 1700.0


def test_permutation_stability_is_training_cv_only_and_has_expected_schema():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "signal": rng.normal(size=90),
            "noise": rng.normal(size=90),
        }
    )
    y = pd.Series((x["signal"] + rng.normal(scale=0.4, size=90) > 0).astype(int))
    pipeline = build_random_forest_pipeline(model_params={"n_estimators": 25})
    pipeline.fit(x, y)
    by_fold, summary, metrics = training_permutation_stability(
        pipeline,
        x,
        y,
        ["signal", "noise"],
        cv_splits=3,
        n_repeats=2,
        n_jobs=1,
    )

    assert set(by_fold["fold"]) == {1, 2, 3}
    assert set(summary["feature"]) == {"signal", "noise"}
    assert set(metrics["fold"]) == {1, 2, 3}
    assert summary.iloc[0]["feature"] == "signal"


def _kmeans_fixture(n=120):
    rng = np.random.default_rng(7)
    group = np.repeat([0, 1], n // 2)
    return pd.DataFrame(
        {
            "age": rng.normal(30 + 30 * group, 3),
            "income_poverty_ratio": rng.normal(1 + 2 * group, 0.2),
            "sex": np.where(group == 0, "F", "M"),
            "race_eth": np.where(group == 0, "A", "B"),
            "education": np.where(group == 0, "HS", "College"),
            "food_security_adult": np.where(group == 0, "low", "full"),
        }
    )


def test_kmeans_pipeline_and_candidate_comparison():
    x = _kmeans_fixture()
    x.loc[0, "age"] = np.nan
    x.loc[1, "education"] = np.nan
    pipeline = build_kmeans_pipeline(2)
    pipeline.fit(x)
    runs, comparison = evaluate_kmeans_candidates(
        x,
        k_values=[2, 3],
        seeds=[42, 7, 21],
        silhouette_sample_size=100,
    )
    chosen, reason = choose_provisional_k(comparison)

    assert len(pipeline.named_steps["model"].labels_) == len(x)
    assert set(runs["k"]) == {2, 3}
    assert set(comparison["k"]) == {2, 3}
    assert chosen in {2, 3}
    assert "interpretability" in reason or "review" in reason


def test_logistic_pipeline_oof_and_threshold_selection():
    rng = np.random.default_rng(5)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=120),
            "b": rng.normal(size=120),
        }
    )
    x.loc[::11, "a"] = np.nan
    y = pd.Series((x["b"] + rng.normal(scale=0.6, size=120) > 0).astype(int))
    model = build_logistic_regression_pipeline()
    probabilities = out_of_fold_probabilities(
        model,
        x,
        y,
        cv_splits=3,
        n_jobs=1,
    )
    assert len(probabilities) == len(x)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    curve = threshold_metrics(y, probabilities, thresholds=[0.3, 0.5, 0.7])
    threshold, selected = select_f1_threshold(curve)
    assert threshold in {0.3, 0.5, 0.7}
    assert selected["f1"] == curve["f1"].max()
    balanced_threshold, balanced_selected = select_balanced_threshold(curve)
    assert balanced_threshold in {0.3, 0.5, 0.7}
    assert balanced_selected["balanced_accuracy"] == curve["balanced_accuracy"].max()


def test_context_logistic_pipeline_treats_sex_as_category():
    x = pd.DataFrame(
        {
            "fiber_g": [10.0, 20.0, np.nan, 15.0, 25.0, 12.0],
            "age": [25, 65, 45, 52, 31, 70],
            "sex": [1, 2, 1, 2, np.nan, 2],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1])
    pipeline = build_context_logistic_regression_pipeline(["fiber_g"])
    pipeline.fit(x, y)

    transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    assert "fiber_g" in transformed_names
    assert "age" in transformed_names
    assert any(name.startswith("sex_") for name in transformed_names)
    assert len(pipeline.predict_proba(x)) == len(x)
