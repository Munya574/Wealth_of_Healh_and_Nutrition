#!/usr/bin/env python3
"""Run the one-cycle FPED food-pattern ablation on development data only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.behavior_extensions import ENGINEERED_BEHAVIOR_FEATURES
from src.evaluate import classification_metrics
from src.food_patterns import (
    FOOD_PATTERN_FEATURES,
    aggregate_day1_food_patterns,
    food_pattern_feature_decisions,
)
from src.modeling import read_uid_file, select_rows_by_uid
from src.modular_risk import expected_calibration_error
from src.risk_product import build_rules_first_recommendation


FOOD_PATTERN_RANDOM_STATE = 20260803


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixed_rf() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_split=40,
                    min_samples_leaf=25,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=FOOD_PATTERN_RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _oof_predictions(
    cohort: pd.DataFrame,
    features: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_name: str,
) -> pd.DataFrame:
    probability = np.full(len(cohort), np.nan)
    fold_id = np.zeros(len(cohort), dtype=int)
    for fold, (fit_index, valid_index) in enumerate(folds, start=1):
        model = fixed_rf()
        model.fit(
            cohort.iloc[fit_index][features],
            cohort.iloc[fit_index]["metabolic_syndrome"].astype(int),
        )
        probability[valid_index] = model.predict_proba(
            cohort.iloc[valid_index][features]
        )[:, 1]
        fold_id[valid_index] = fold
    if np.isnan(probability).any() or (fold_id == 0).any():
        raise AssertionError("Every participant must receive one held-out prediction")
    return pd.DataFrame(
        {
            "model": model_name,
            "uid": cohort["uid"],
            "fold": fold_id,
            "age": cohort["age"],
            "sex": cohort["sex"],
            "y_true": cohort["metabolic_syndrome"].astype(int),
            "y_prob": probability,
            "y_pred": (probability >= 0.5).astype(int),
        }
    )


def _summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in predictions.groupby("model", sort=True):
        rows.append(
            {
                "model": model,
                **classification_metrics(
                    group["y_true"], group["y_pred"], group["y_prob"]
                ),
                "ece_10bin": expected_calibration_error(
                    group["y_true"], group["y_prob"]
                ),
                "validation_design": "five-fold stratified CV within 2017-2018 frozen training participants",
            }
        )
    return pd.DataFrame(rows)


def _subgroups(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["age_group"] = pd.cut(
        frame["age"], [19, 39, 59, np.inf], labels=["20-39", "40-59", "60+"]
    ).astype("string")
    rows = []
    for dimension in ["age_group", "sex"]:
        for key, group in frame.groupby(["model", dimension], dropna=False, sort=True):
            model, subgroup = key
            metrics = classification_metrics(
                group["y_true"], group["y_pred"], group["y_prob"]
            )
            rows.append(
                {
                    "model": model,
                    "subgroup_dimension": dimension,
                    "subgroup": str(subgroup),
                    **metrics,
                    "ece_10bin": expected_calibration_error(
                        group["y_true"], group["y_prob"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def _paired_bootstrap(
    predictions: pd.DataFrame,
    *,
    replicates: int,
) -> pd.DataFrame:
    baseline = predictions[predictions["model"].eq("behavior_baseline")]
    enhanced = predictions[predictions["model"].eq("behavior_plus_food_patterns")]
    paired = baseline[["uid", "y_true", "y_prob"]].merge(
        enhanced[["uid", "y_true", "y_prob"]],
        on=["uid", "y_true"],
        suffixes=("_baseline", "_enhanced"),
        validate="one_to_one",
    )
    point_auc = roc_auc_score(paired["y_true"], paired["y_prob_enhanced"]) - roc_auc_score(
        paired["y_true"], paired["y_prob_baseline"]
    )
    baseline_brier = np.mean(
        (paired["y_true"].to_numpy() - paired["y_prob_baseline"].to_numpy()) ** 2
    )
    enhanced_brier = np.mean(
        (paired["y_true"].to_numpy() - paired["y_prob_enhanced"].to_numpy()) ** 2
    )
    point_brier = enhanced_brier - baseline_brier
    rng = np.random.default_rng(FOOD_PATTERN_RANDOM_STATE)
    auc_deltas = []
    brier_deltas = []
    for _ in range(replicates):
        sample = paired.iloc[rng.integers(0, len(paired), len(paired))]
        if sample["y_true"].nunique() < 2:
            continue
        auc_deltas.append(
            roc_auc_score(sample["y_true"], sample["y_prob_enhanced"])
            - roc_auc_score(sample["y_true"], sample["y_prob_baseline"])
        )
        brier_deltas.append(
            np.mean((sample["y_true"] - sample["y_prob_enhanced"]) ** 2)
            - np.mean((sample["y_true"] - sample["y_prob_baseline"]) ** 2)
        )
    return pd.DataFrame(
        [
            {
                "metric": "roc_auc_delta_enhanced_minus_baseline",
                "estimate": point_auc,
                "lower_95": np.quantile(auc_deltas, 0.025),
                "upper_95": np.quantile(auc_deltas, 0.975),
                "favors_enhanced_when": "positive",
                "bootstrap_replicates": len(auc_deltas),
            },
            {
                "metric": "brier_delta_enhanced_minus_baseline",
                "estimate": point_brier,
                "lower_95": np.quantile(brier_deltas, 0.025),
                "upper_95": np.quantile(brier_deltas, 0.975),
                "favors_enhanced_when": "negative",
                "bootstrap_replicates": len(brier_deltas),
            },
        ]
    )


def _recommendation_coverage(cohort: pd.DataFrame) -> dict:
    baseline_non_abstained = 0
    enhanced_non_abstained = 0
    food_pattern_primary_or_secondary = 0
    for row in cohort.to_dict(orient="records"):
        baseline_values = {
            key: value for key, value in row.items() if key not in FOOD_PATTERN_FEATURES
        }
        baseline = build_rules_first_recommendation(baseline_values)
        enhanced = build_rules_first_recommendation(row)
        baseline_non_abstained += int(not baseline.abstained)
        enhanced_non_abstained += int(not enhanced.abstained)
        actions = [enhanced.primary_action, enhanced.optional_secondary_action]
        food_pattern_primary_or_secondary += int(
            any(
                action
                and any(word in action.lower() for word in ["grain", "unsweetened"])
                for action in actions
            )
        )
    food_rule_eligible = (
        (cohort["refined_grain_oz_eq_day1"] > cohort["whole_grain_oz_eq_day1"])
        | cohort["added_sugar_tsp_eq_day1"].gt(0)
    )
    return {
        "cohort_n": int(len(cohort)),
        "baseline_recommendation_non_abstained_n": baseline_non_abstained,
        "enhanced_recommendation_non_abstained_n": enhanced_non_abstained,
        "food_pattern_rule_eligible_n": int(food_rule_eligible.sum()),
        "food_pattern_rule_eligible_rate": float(food_rule_eligible.mean()),
        "food_pattern_action_visible_in_top_two_n": food_pattern_primary_or_secondary,
        "interpretation": (
            "Food patterns add a distinct recommendation domain; this measures rule coverage, "
            "not clinical benefit or causal effectiveness."
        ),
    }


def run(
    data_path: Path,
    train_uid_path: Path,
    engineered_path: Path,
    individual_foods_path: Path,
    fped_path: Path,
    output_dir: Path,
    *,
    bootstrap_replicates: int,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(data_path)
    train_uids = read_uid_file(str(train_uid_path))
    training = select_rows_by_uid(clean, train_uids)
    training = training[training["cycle"].eq("2017-2018")].copy()

    extension_only = [
        feature for feature in ENGINEERED_BEHAVIOR_FEATURES if feature not in training.columns
    ]
    engineered = pd.read_csv(engineered_path, usecols=["uid", *extension_only])
    training = training.merge(engineered, on="uid", how="left", validate="one_to_one")

    individual = pd.read_sas(individual_foods_path, format="xport")
    fped = pd.read_excel(fped_path, sheet_name="FPED_1718")
    patterns, mapping_failures, mapping_audit = aggregate_day1_food_patterns(
        individual, fped
    )
    food_decisions = food_pattern_feature_decisions(list(fped.columns))
    cohort = training.merge(
        patterns,
        on=["uid", "SEQN"],
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)
    if cohort["uid"].duplicated().any():
        raise AssertionError("Food-pattern cohort contains duplicate UIDs")
    if cohort["metabolic_syndrome"].isna().any():
        raise ValueError("Food-pattern cohort requires observed primary labels")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=FOOD_PATTERN_RANDOM_STATE,
    )
    folds = list(cv.split(cohort, cohort["metabolic_syndrome"].astype(int)))
    baseline = _oof_predictions(
        cohort,
        list(ENGINEERED_BEHAVIOR_FEATURES),
        folds,
        "behavior_baseline",
    )
    enhanced = _oof_predictions(
        cohort,
        [*ENGINEERED_BEHAVIOR_FEATURES, *FOOD_PATTERN_FEATURES],
        folds,
        "behavior_plus_food_patterns",
    )
    predictions = pd.concat([baseline, enhanced], ignore_index=True)
    summary = _summary(predictions)
    subgroup = _subgroups(predictions)
    delta = _paired_bootstrap(predictions, replicates=bootstrap_replicates)
    recommendation = _recommendation_coverage(cohort)

    patterns.to_csv(output_dir / "food_pattern_participant_features.csv", index=False)
    mapping_failures.to_csv(output_dir / "food_pattern_mapping_failures.csv", index=False)
    food_decisions.to_csv(output_dir / "food_pattern_feature_decisions.csv", index=False)
    predictions.to_csv(output_dir / "food_pattern_oof_predictions.csv", index=False)
    summary.to_csv(output_dir / "food_pattern_metric_summary.csv", index=False)
    subgroup.to_csv(output_dir / "food_pattern_subgroup_metrics.csv", index=False)
    delta.to_csv(output_dir / "food_pattern_incremental_bootstrap.csv", index=False)
    (output_dir / "food_pattern_mapping_audit.json").write_text(
        json.dumps(mapping_audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "food_pattern_recommendation_coverage.json").write_text(
        json.dumps(recommendation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    auc_row = delta[delta["metric"].str.startswith("roc_auc")].iloc[0]
    prediction_improvement = bool(auc_row["lower_95"] > 0)
    recommendation_improvement = bool(recommendation["food_pattern_rule_eligible_n"] > 0)
    if prediction_improvement and recommendation_improvement:
        result_class = "both"
    elif prediction_improvement:
        result_class = "prediction improvement only"
    elif recommendation_improvement:
        result_class = "recommendation coverage improvement only"
    else:
        result_class = "neither"

    manifest = {
        "hypothesis": (
            "Broad FPED food-pattern aggregates add development-only predictive or "
            "recommendation value beyond the existing engineered behavior baseline."
        ),
        "result_classification": result_class,
        "data": {
            "cycle": "2017-2018 only",
            "cohort": "frozen training UIDs with reliable Day 1 Individual Foods mapping",
            "cohort_n": int(len(cohort)),
            "target": "existing metabolic_syndrome; unchanged",
            "legacy_holdout_loaded": False,
        },
        "features": {
            "baseline": list(ENGINEERED_BEHAVIOR_FEATURES),
            "added": FOOD_PATTERN_FEATURES,
            "rejected_feature_decisions": "food_pattern_feature_decisions.csv",
        },
        "validation": {
            "identical_participants": True,
            "identical_folds": True,
            "identical_preprocessing": True,
            "folds": 5,
            "random_seed": FOOD_PATTERN_RANDOM_STATE,
            "bootstrap_replicates": bootstrap_replicates,
            "threshold": 0.5,
        },
        "fixed_random_forest": {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_split": 40,
            "min_samples_leaf": 25,
            "max_features": "sqrt",
            "class_weight": "balanced",
        },
        "mapping_audit": mapping_audit,
        "recommendation_coverage": recommendation,
        "inputs": {
            str(data_path): sha256(data_path),
            str(train_uid_path): sha256(train_uid_path),
            str(engineered_path): sha256(engineered_path),
            str(individual_foods_path): sha256(individual_foods_path),
            str(fped_path): sha256(fped_path),
        },
        "official_sources": {
            "individual_foods": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DR1IFF_J.xpt",
            "fped": "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/FPED_1718.xls",
        },
        "exact_command": (
            "PYTHONPATH=. "
            "python scripts/run_food_pattern_feasibility.py "
            f"--data '{data_path}' --train-uids '{train_uid_path}' "
            f"--engineered '{engineered_path}' --individual-foods '{individual_foods_path}' "
            f"--fped '{fped_path}' --output-dir '{output_dir}' "
            f"--bootstrap-replicates {bootstrap_replicates}"
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xlrd": "2.0.2",
        },
        "limitations": [
            "One 24-hour recall is not usual intake.",
            "Only one NHANES cycle is evaluated, so this is not cycle transport validation.",
            "Recommendation coverage does not prove that an action improves health outcomes.",
            "No feature, threshold, or architecture is selected on the legacy holdout.",
        ],
        "outputs": sorted(path.name for path in output_dir.iterdir()),
    }
    (output_dir / "food_pattern_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "cohort_n": int(len(cohort)),
        "mapping_rate": mapping_audit["food_record_mapping_rate"],
        "result_classification": result_class,
        "auc_delta": float(auc_row["estimate"]),
        "auc_delta_lower_95": float(auc_row["lower_95"]),
        "auc_delta_upper_95": float(auc_row["upper_95"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-uids", type=Path, required=True)
    parser.add_argument("--engineered", type=Path, required=True)
    parser.add_argument("--individual-foods", type=Path, required=True)
    parser.add_argument("--fped", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run(
        args.data,
        args.train_uids,
        args.engineered,
        args.individual_foods,
        args.fped,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
