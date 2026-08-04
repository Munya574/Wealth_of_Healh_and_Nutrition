import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model_improvements import CandidateSpec, run_nested_algorithm_comparison


def test_nested_comparison_produces_one_oof_prediction_per_model_and_uid():
    rng = np.random.default_rng(7)
    n = 80
    x1 = rng.normal(size=n)
    y = (x1 + rng.normal(scale=0.8, size=n) > 0).astype(int)
    frame = pd.DataFrame(
        {
            "uid": [f"u{i}" for i in range(n)],
            "age": rng.integers(20, 80, size=n),
            "x1": x1,
            "x2": rng.normal(size=n),
            "metabolic_syndrome": y,
        }
    )
    estimator = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    specs = {
        "small_lr": CandidateSpec(
            estimator,
            [{"model__C": [0.1]}, {"model__C": [1.0]}],
        )
    }
    predictions, folds, selections, summary, subgroups = (
        run_nested_algorithm_comparison(
            frame,
            ["x1", "x2"],
            candidate_specs=specs,
            outer_splits=2,
            inner_splits=2,
            n_jobs=1,
        )
    )
    assert len(predictions) == n
    assert predictions["uid"].nunique() == n
    assert len(folds) == 2
    assert len(selections) == 2
    assert summary.loc[0, "roc_auc"] > 0.5
    assert set(subgroups["age_group"]).issubset({"20-39", "40-59", "60+"})
