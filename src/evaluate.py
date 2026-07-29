"""Model-agnostic validation metrics for the supervised models.

Every model exports the same **predictions table** (one row per held-out test
participant) so Random Forest and Logistic Regression are scored identically:

    uid, y_true, y_prob, y_pred

- ``y_true`` : the actual metabolic-syndrome label (0/1)
- ``y_prob`` : predicted probability of class 1 (from ``predict_proba(...)[:, 1]``)
- ``y_pred`` : predicted class (0/1)

All metrics here describe the **project sample only** — survey weights are excluded,
so nothing here is a U.S.-population estimate. Full validation flow (baseline →
per-model metrics → calibration → subgroups) lives in ``validation/Validation.ipynb``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PREDICTION_COLUMNS = ["uid", "y_true", "y_prob", "y_pred"]


def save_predictions(
    uid: pd.Series,
    y_true,
    y_prob,
    y_pred,
    path: str | Path,
) -> pd.DataFrame:
    """Write a standard predictions table for one model and return it.

    Model owners call this at the end of their notebook so every model produces
    the identical schema (:data:`PREDICTION_COLUMNS`) for validation.
    """
    preds = pd.DataFrame({
        "uid": np.asarray(uid),
        "y_true": np.asarray(y_true).astype(int),
        "y_prob": np.asarray(y_prob, dtype=float),
        "y_pred": np.asarray(y_pred).astype(int),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path, index=False)
    return preds


def load_predictions(path: str | Path) -> pd.DataFrame:
    """Load a predictions table and validate its schema."""
    preds = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in preds.columns]
    if missing:
        raise KeyError(f"Predictions file missing columns: {missing}")
    return preds


def classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Confusion-matrix counts + standard classification metrics.

    ROC-AUC, PR-AUC, and the Brier score are included only when ``y_prob`` is
    given. ``precision``/``recall``/``f1`` use ``zero_division=0``.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        # AUC metrics need both classes present.
        if y_true.min() != y_true.max():
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
        else:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
        metrics["brier"] = float(brier_score_loss(y_true, y_prob))
    return metrics


def no_skill_baseline(
    y_train,
    y_test,
    strategy: str = "most_frequent",
    random_state: int = 42,
) -> dict:
    """Metrics for a trivial baseline the real models must beat.

    Fits a :class:`~sklearn.dummy.DummyClassifier` on the training labels and
    scores it on the test labels. ``strategy="most_frequent"`` always predicts the
    majority class; ``"stratified"`` predicts by class frequency.
    """
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)
    x_train = np.zeros((len(y_train), 1))
    x_test = np.zeros((len(y_test), 1))

    dummy = DummyClassifier(strategy=strategy, random_state=random_state)
    dummy.fit(x_train, y_train)
    y_pred = dummy.predict(x_test)
    y_prob = dummy.predict_proba(x_test)[:, 1]
    return classification_metrics(y_test, y_pred, y_prob)


def compare_models(named_predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One metrics row per model for side-by-side comparison.

    ``named_predictions`` maps a label (e.g. ``"baseline"``, ``"random_forest"``,
    ``"logistic_regression"``) to its predictions table.
    """
    rows = []
    for name, preds in named_predictions.items():
        prob = preds["y_prob"] if "y_prob" in preds else None
        rows.append({"model": name, **classification_metrics(preds["y_true"], preds["y_pred"], prob)})
    return pd.DataFrame(rows).set_index("model")


def calibration_report(y_true, y_prob, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Calibration curve (quantile bins) + Brier score.

    Returns a table of ``mean_predicted`` vs ``fraction_positive`` per bin and the
    Brier score. If ~30% risk is assigned to a bin, ~30% of it should be positive.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    curve = pd.DataFrame({"mean_predicted": mean_pred, "fraction_positive": frac_pos})
    return curve, float(brier_score_loss(y_true, y_prob))


def subgroup_metrics(
    preds: pd.DataFrame,
    group_cols: list[str],
    min_n: int = 30,
) -> pd.DataFrame:
    """Per-subgroup metrics with sample sizes, for fairness checks.

    ``preds`` must contain the prediction columns plus each column in
    ``group_cols`` (merge the clean dataset onto the predictions by ``uid`` first —
    see :func:`attach_columns`). Rows are flagged ``small=True`` when ``n < min_n``,
    so tiny subgroups are read as descriptive rather than conclusive.
    """
    rows = []
    for col in group_cols:
        for value, group in preds.groupby(col, dropna=False, observed=True):
            prob = group["y_prob"] if "y_prob" in group else None
            metrics = classification_metrics(group["y_true"], group["y_pred"], prob)
            rows.append({"group": col, "value": value, "small": metrics["n"] < min_n, **metrics})
    return pd.DataFrame(rows)


def attach_columns(
    preds: pd.DataFrame,
    dataset: pd.DataFrame,
    columns: list[str],
    uid_column: str = "uid",
) -> pd.DataFrame:
    """Merge dataset columns (e.g. sex, age group, race, income) onto predictions by uid."""
    extra = dataset[[uid_column, *columns]]
    return preds.merge(extra, on=uid_column, how="left", validate="one_to_one")
