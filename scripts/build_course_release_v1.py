#!/usr/bin/env python3
"""Build the additive, local-only course_release_v1 canonical package.

This script reads locked historical/v3 artifacts. It does not fit, tune, or
modify any model. It creates course-facing tables, registries, documentation,
portable locked-model copies, and demo configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


RELEASE = "course_release_v1"
MODEL_RUN_TOKEN = "${MODELING_RUN_ROOT}"
REPO_TOKEN = "${REPO_ROOT}"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False))


def rel_source(path: Path, repo: Path, model_run: Path) -> str:
    resolved = path.resolve()
    try:
        return f"{REPO_TOKEN}/{resolved.relative_to(repo.resolve())}"
    except ValueError:
        try:
            return f"{MODEL_RUN_TOKEN}/{resolved.relative_to(model_run.resolve())}"
        except ValueError:
            return str(resolved)


def interval_lookup(path: Path, *, tier_col: str = "tier") -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    out: dict[tuple[str, str], str] = {}
    for row in frame.to_dict(orient="records"):
        tier = str(row.get(tier_col, row.get("model", "")))
        metric = str(row.get("metric", ""))
        low = row.get("lower_95", row.get("lower"))
        high = row.get("upper_95", row.get("upper"))
        if pd.notna(low) and pd.notna(high):
            out[(tier, metric)] = f"{float(low):.6f}–{float(high):.6f}"
    return out


def add_metric(
    rows: list[dict[str, Any]], *, result_id: str, stage: str, model: str,
    tier: str, cohort: str, target: str, feature_version: str,
    model_version: str, split: str, validation_type: str, metric: str,
    value: Any, confidence_interval: str, source: str,
    allowed: str, prohibited: str, status: str,
) -> None:
    rows.append({
        "result_id": result_id,
        "project_stage": stage,
        "model": model,
        "tier": tier,
        "cohort": cohort,
        "target": target,
        "feature_version": feature_version,
        "model_version": model_version,
        "split": split,
        "validation_type": validation_type,
        "metric": metric,
        "value": value,
        "confidence_interval": confidence_interval,
        "source_artifact": source,
        "allowed_interpretation": allowed,
        "prohibited_interpretation": prohibited,
        "current_historical_status": status,
    })


def build_canonical_results(repo: Path, model_run: Path, out: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    standard_target = "project-defined current metabolic-syndrome status"
    no_clinical = "Do not interpret as diagnosis, future disease probability, or clinical validation."

    legacy = pd.read_csv(model_run / "generalized_recovery/validation/metrics_summary.csv")
    legacy_ci = interval_lookup(
        model_run / "generalized_recovery/validation/metric_bootstrap_intervals.csv",
        tier_col="model",
    )
    for item in legacy.query("model in ['random_forest','logistic_regression']").to_dict(orient="records"):
        name = str(item["model"])
        feature_version = "historical_behavior_11" if name == "random_forest" else "historical_rf_selected_5"
        model_version = "legacy_rf_v1" if name == "random_forest" else "legacy_lr_v1"
        for metric in ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "specificity", "f1", "brier", "fp", "fn"]:
            add_metric(
                rows, result_id=f"HIST_{name}_{metric}", stage="Historical baseline",
                model=name.replace("_", " ").title(), tier="historical",
                cohort="frozen legacy test n=2,370", target=standard_target,
                feature_version=feature_version, model_version=model_version,
                split="frozen random holdout", validation_type="historical locked test",
                metric=metric, value=item[metric], confidence_interval=legacy_ci.get((name, metric), ""),
                source=rel_source(model_run / "generalized_recovery/validation/metrics_summary.csv", repo, model_run),
                allowed="Historical held-out performance for the frozen legacy pipeline.",
                prohibited=no_clinical, status="historical",
            )

    v2_summary = json.loads((model_run / "behavior_improvement_v2/locked_validation/locked_test_summary.json").read_text())
    v2_ci = interval_lookup(model_run / "behavior_improvement_v2/locked_validation/behavior_model_test_metric_intervals.csv", tier_col="model")
    for metric in ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "specificity", "f1", "brier", "fp", "fn"]:
        add_metric(
            rows, result_id=f"BEHAV23_TEST_{metric}", stage="Expanded behavior modeling",
            model="Random Forest", tier="behavior only", cohort="frozen legacy test n=2,370",
            target=standard_target, feature_version="engineered_behavior_23",
            model_version="behavior_rf_v2", split="frozen random holdout",
            validation_type="locked-split holdout; not pristine organizational test",
            metric=metric, value=v2_summary[metric], confidence_interval=v2_ci.get(("", metric), ""),
            source=rel_source(model_run / "behavior_improvement_v2/locked_validation/locked_test_summary.json", repo, model_run),
            allowed="The 23-feature behavior model improved on the historical behavior model, but remained moderate.",
            prohibited=no_clinical, status="historical supporting result",
        )

    behavior = pd.read_csv(model_run / "behavior_improvement_v2/rf_feature_set_participant_metrics.csv")
    behavior = behavior[(behavior["feature_set"] == "engineered_behavior_23") & (behavior["subgroup"] == "overall")].iloc[0]
    for metric in ["roc_auc", "pr_auc", "brier", "balanced_accuracy", "recall", "specificity", "f1"]:
        add_metric(
            rows, result_id=f"BEHAV23_DEV_{metric}", stage="Expanded behavior modeling",
            model="Random Forest", tier="behavior only", cohort="development n=9,478",
            target=standard_target, feature_version="engineered_behavior_23",
            model_version="behavior_rf_v2", split="development cycles",
            validation_type="5-fold repeated OOF within frozen training participants",
            metric=metric, value=behavior[metric], confidence_interval="",
            source=rel_source(model_run / "behavior_improvement_v2/rf_feature_set_participant_metrics.csv", repo, model_run),
            allowed="Development-only ranking and operating behavior; used for model evolution.",
            prohibited="Do not call this external validation or recommendation effectiveness.",
            status="historical supporting result",
        )

    food = pd.read_csv(model_run / "risk_product_v1/food_pattern/food_pattern_metric_summary.csv")
    for item in food.to_dict(orient="records"):
        for metric in ["roc_auc", "pr_auc", "brier", "ece_10bin"]:
            add_metric(
                rows, result_id=f"FOOD_{item['model']}_{metric}", stage="Food-pattern prediction ablation",
                model="Random Forest", tier="behavior only", cohort="2017-2018 development subset n=2,995",
                target=standard_target, feature_version=str(item["model"]), model_version="food_ablation_v1",
                split="identical 5-fold development CV", validation_type="paired OOF ablation",
                metric=metric, value=item[metric], confidence_interval="",
                source=rel_source(model_run / "risk_product_v1/food_pattern/food_pattern_metric_summary.csv", repo, model_run),
                allowed="Broad Day-1 FPED patterns did not add predictive discrimination in this experiment.",
                prohibited="Do not conclude food has no health relationship.", status="historical negative result",
            )
    delta = pd.read_csv(model_run / "risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv").iloc[0]
    add_metric(
        rows, result_id="FOOD_AUC_DELTA", stage="Food-pattern prediction ablation", model="Random Forest",
        tier="behavior only", cohort="2017-2018 development subset n=2,995", target=standard_target,
        feature_version="behavior_plus_food minus behavior", model_version="food_ablation_v1",
        split="identical 5-fold development CV", validation_type="paired participant bootstrap",
        metric="roc_auc_delta", value=delta["estimate"],
        confidence_interval=f"{delta['lower_95']:.6f}–{delta['upper_95']:.6f}",
        source=rel_source(model_run / "risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv", repo, model_run),
        allowed="The observed incremental AUC was approximately zero and the interval included zero.",
        prohibited="Do not infer no diet association, no diet importance, or causal null effect.",
        status="historical negative result",
    )

    cal_path = model_run / "risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv"
    cal = pd.read_csv(cal_path)
    selections = json.loads((model_run / "risk_product_v3/risk_engine/calibration/calibrator_selection.json").read_text())
    selected_rows = []
    for tier, spec in selections.items():
        chosen = spec["selected_calibrator"]
        row = cal[(cal["tier"] == tier) & (cal["calibrator_type"] == chosen)].iloc[0].to_dict()
        selected_rows.append(row)
    selected = pd.DataFrame(selected_rows)
    dev_ci = interval_lookup(model_run / "risk_product_v3/risk_engine/calibration/calibration_metric_intervals.csv")
    tier_labels = {
        "A_behavior": "R1", "AB_behavior_context": "R2",
        "ABC_behavior_context_body": "R3", "D1_waist": "R4-D1",
        "D2_waist_hba1c": "R4-D2", "D3_waist_hba1c_lipids": "R4-D3",
    }
    for item in selected.to_dict(orient="records"):
        tier = str(item["tier"])
        for metric in ["roc_auc", "pr_auc", "brier", "log_loss", "ece_10bin", "calibration_slope", "calibration_intercept"]:
            add_metric(
                rows, result_id=f"V3_DEV_{tier}_{metric}", stage="Tiered Risk Engine",
                model="Logistic Regression", tier=tier_labels[tier],
                cohort=f"development n={int(item['n'])}",
                target="generalized recovered current status" if tier.startswith(("A", "AB", "ABC")) else "strict complete-five current status",
                feature_version=tier, model_version="m1_tier_specific_v3",
                split="whole NHANES cycles", validation_type="nested leave-one-cycle-out cross-fitting",
                metric=metric, value=item[metric], confidence_interval=dev_ci.get((tier, metric), ""),
                source=rel_source(cal_path, repo, model_run),
                allowed="Cross-fitted development discrimination/calibration for the selected fixed tier specification.",
                prohibited=no_clinical, status="current development evidence",
            )

    ext_path = model_run / "risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv"
    ext = pd.read_csv(ext_path)
    ext_ci = interval_lookup(model_run / "risk_product_v3/external_validation_2011_2012/results/external_metric_intervals.csv")
    for item in ext.to_dict(orient="records"):
        tier = str(item["tier"])
        for metric in ["roc_auc", "pr_auc", "brier", "log_loss", "ece_10bin", "calibration_slope", "calibration_intercept"]:
            add_metric(
                rows, result_id=f"V3_EXT_{tier}_{metric}", stage="Untouched external-cycle evaluation",
                model="Logistic Regression", tier=tier_labels[tier], cohort=f"2011-2012 n={int(item['n'])}",
                target="locked project-defined current status", feature_version=tier,
                model_version="m1_tier_specific_v3", split="untouched 2011-2012 cycle",
                validation_type="one-shot external-cycle validation; no post-result tuning",
                metric=metric, value=item[metric], confidence_interval=ext_ci.get((tier, metric), ""),
                source=rel_source(ext_path, repo, model_run),
                allowed="Temporal external-cycle transport evidence for the locked current-status model.",
                prohibited="Do not call this clinical, prospective, geographic, or deployment validation.",
                status="current external evidence",
            )

    for phase, base, status in [
        ("DEV", model_run / "risk_product_v3/risk_engine/thresholds", "current development policy evidence"),
        ("EXT", model_run / "risk_product_v3/external_validation_2011_2012/results", "current external policy evidence"),
    ]:
        confusion_file = "policy_confusion_summary.csv" if phase == "DEV" else "external_policy_confusion.csv"
        band_file = "band_assignment_summary.csv" if phase == "DEV" else "external_band_summary.csv"
        conf = pd.read_csv(base / confusion_file)
        bands = pd.read_csv(base / band_file)
        for item in conf.to_dict(orient="records"):
            tier = str(item["tier"])
            cohort = "development cross-fit" if phase == "DEV" else "2011-2012 fixed-policy"
            for metric, column in [
                ("sensitivity", "sensitivity"), ("specificity", "specificity"),
                ("ppv", "ppv"), ("npv_low_band", "npv_low_band"),
                ("high_band_false_positives", "false_positives"),
                ("low_band_false_negatives", "false_negatives"),
                ("conclusive_n", "conclusive_n"), ("inconclusive_n", "inconclusive_n"),
            ]:
                value = item.get(column)
                if pd.isna(value):
                    continue
                add_metric(
                    rows, result_id=f"V3_{phase}_{tier}_{metric}", stage="Threshold policy",
                    model="Fixed qualitative-band policy", tier=tier_labels[tier], cohort=cohort,
                    target="High vs not High or Low-band reassurance among policy-eligible rows",
                    feature_version=tier, model_version="global_bands_subgroup_abstention_v3",
                    split=cohort, validation_type="locked threshold and abstention evaluation",
                    metric=metric, value=value, confidence_interval="",
                    source=rel_source(base / confusion_file, repo, model_run),
                    allowed="Operating behavior of the locked product policy; abstentions are reported separately.",
                    prohibited="Do not apply as a clinical cutoff or ignore abstained participants.", status=status,
                )
        # The policy summary stores two different harm counts: High-band
        # negatives and Low-band positives.  Reconstruct the conventional
        # High-vs-not-High 2x2 counts from the band table so the two operating
        # questions are never mislabeled as one confusion matrix.
        for tier, tier_bands in bands.groupby("tier"):
            lookup = tier_bands.set_index("risk_band")
            high = lookup.loc["HIGH"]
            not_high = lookup.loc[["LOW", "ELEVATED"]].sum(numeric_only=True)
            derived = {
                "high_vs_not_high_tp": high["positives"],
                "high_vs_not_high_fp": high["negatives"],
                "high_vs_not_high_fn": not_high["positives"],
                "high_vs_not_high_tn": not_high["negatives"],
            }
            cohort = "development cross-fit" if phase == "DEV" else "2011-2012 fixed-policy"
            for metric, value in derived.items():
                add_metric(
                    rows, result_id=f"V3_{phase}_{tier}_{metric}", stage="Threshold policy",
                    model="Fixed qualitative-band policy", tier=tier_labels[str(tier)], cohort=cohort,
                    target="High vs not High among conclusive participants",
                    feature_version=str(tier), model_version="global_bands_subgroup_abstention_v3",
                    split=cohort, validation_type="locked threshold and abstention evaluation",
                    metric=metric, value=value, confidence_interval="",
                    source=rel_source(base / band_file, repo, model_run),
                    allowed="Conventional High-vs-not-High confusion count reconstructed from band-level positives/negatives; abstention is separate.",
                    prohibited="Do not confuse this with Low-band reassurance harms or ignore abstained participants.", status=status,
                )
        for item in bands.to_dict(orient="records"):
            tier = str(item["tier"])
            add_metric(
                rows, result_id=f"V3_{phase}_{tier}_band_{item['risk_band']}", stage="Threshold policy",
                model="Fixed qualitative-band policy", tier=tier_labels[tier], cohort=cohort,
                target="qualitative current-status band", feature_version=tier,
                model_version="global_bands_subgroup_abstention_v3", split=cohort,
                validation_type="locked band assignment", metric=f"band_rate_{str(item['risk_band']).lower()}",
                value=item["rate"], confidence_interval="", source=rel_source(base / band_file, repo, model_run),
                allowed="Share assigned to each policy band, including Inconclusive.",
                prohibited="Do not interpret band rate as clinical prevalence.", status=status,
            )

    assoc_path = model_run / "risk_product_v3/diet_association/association_final_evidence_table.csv"
    assoc = pd.read_csv(assoc_path)
    stable = assoc[assoc["evidence_label"] == "directionally stable"].copy()
    all_models = pd.read_csv(model_run / "risk_product_v3/diet_association/association_all_models.csv")
    convergence = all_models[all_models["model"] == "B_expanded_design"][
        ["exposure", "outcome", "converged"]
    ]
    stable = stable.merge(convergence, on=["exposure", "outcome"], how="left")
    for i, item in enumerate(stable.to_dict(orient="records"), start=1):
        add_metric(
            rows, result_id=f"DIET_OR_{i:02d}", stage="Diet-to-component association",
            model="Weighted binomial GLM (design approximation)", tier="separate association analysis",
            cohort=f"analytic complete cases n={int(item['analytic_n'])}", target=str(item["outcome"]),
            feature_version=str(item["exposure"]), model_version="diet_metabolic_association_v3",
            split="pooled 2013-2018 with cycle checks", validation_type="within-outcome FDR + cycle direction + sensitivities",
            metric="odds_ratio_per_sd", value=item["odds_ratio_per_sd"],
            confidence_interval=f"{item['ci_low_95']:.6f}–{item['ci_high_95']:.6f}",
            source=rel_source(assoc_path, repo, model_run),
            allowed=("Exploratory pipeline-labeled association; the saved primary weighted fit has "
                     f"converged={bool(item['converged'])} and requires explicit caveat."),
            prohibited="Do not state causality, treatment effect, or a publication-ready survey estimate.",
            status="current exploratory association; share with major caveat",
        )

    rec_path = model_run / "risk_product_v3/recommendation_engine/recommendation_primary_domain_summary.csv"
    rec = pd.read_csv(rec_path)
    for item in rec.to_dict(orient="records"):
        add_metric(
            rows, result_id=f"REC_{item['behavior_domain']}", stage="Recommendation Engine",
            model="Deterministic guideline-controlled ranking", tier="Recommendation Engine",
            cohort="development audit n=9,478", target="eligible observed behavior gap",
            feature_version=str(item["behavior_domain"]), model_version="hybrid_guideline_rf_v3",
            split="development coverage audit", validation_type="rule and safety coverage",
            metric="primary_action_rate", value=item["participant_pct"], confidence_interval="",
            source=rel_source(rec_path, repo, model_run),
            allowed="Observed recommendation-rule coverage only.",
            prohibited="Do not call coverage recommendation effectiveness, adherence, or health benefit.",
            status="current product evidence",
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "CANONICAL_RESULTS_TABLE.csv", index=False)
    return frame


def build_discrepancies(repo: Path, model_run: Path, out: Path) -> pd.DataFrame:
    rows = [
        {
            "discrepancy_id": "DISC-01",
            "topic": "R3 development AUC",
            "conflicting_values": "0.839334 raw M1 AUC vs 0.838042 selected isotonic calibrated AUC",
            "artifacts_involved": f"{MODEL_RUN_TOKEN}/risk_product_v1/modular_risk/tier_metric_intervals.csv | {MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv",
            "reason_for_discrepancy": "Calibration can introduce ties and slightly change ranking; the raw feasibility result and selected calibrated v3 result answer different questions.",
            "authoritative_value": "0.838042 for selected calibrated v3; 0.839334 only for historical raw feasibility.",
            "decision_rationale": "Use the selected v3 calibrator when describing the current Risk Engine and preserve raw AUC as project evolution.",
        },
        {
            "discrepancy_id": "DISC-02",
            "topic": "R2 development AUC",
            "conflicting_values": "0.720850 raw M1 AUC vs 0.720329 selected sigmoid AUC",
            "artifacts_involved": f"{MODEL_RUN_TOKEN}/risk_product_v1/modular_risk/tier_metric_intervals.csv | {MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv",
            "reason_for_discrepancy": "Raw and calibrated outputs are different locked result stages.",
            "authoritative_value": "0.720329 for selected calibrated v3.",
            "decision_rationale": "Current reporting follows the final selected-calibrator artifact.",
        },
        {
            "discrepancy_id": "DISC-03",
            "topic": "Recommendation-engine reproduction path",
            "conflicting_values": "reproduction_guide_v3.md names behavior_extension_stability_summary.csv; successful ledger names selected_model_permutation_stability.csv",
            "artifacts_involved": f"{REPO_TOKEN}/reports/risk_product/reproduction_guide_v3.md | {MODEL_RUN_TOKEN}/risk_product_v3/commands.jsonl",
            "reason_for_discrepancy": "Documentation filename drift.",
            "authoritative_value": f"{MODEL_RUN_TOKEN}/behavior_improvement_v2/selected_model_permutation_stability.csv",
            "decision_rationale": "The successful recorded command and existing hashed file are authoritative.",
        },
        {
            "discrepancy_id": "DISC-04",
            "topic": "Diet evidence label versus convergence",
            "conflicting_values": "18 rows labeled directionally stable; all 18 saved B_expanded_design fits have converged=False",
            "artifacts_involved": f"{MODEL_RUN_TOKEN}/risk_product_v3/diet_association/association_final_evidence_table.csv | {MODEL_RUN_TOKEN}/risk_product_v3/diet_association/association_all_models.csv",
            "reason_for_discrepancy": "The evidence-label function used q-value, confidence interval, and cycle direction but did not gate on the optimizer convergence flag.",
            "authoritative_value": "Effect estimates remain traceable, but evidence status is exploratory and not publication-ready until convergence/full survey estimation is resolved.",
            "decision_rationale": "Downgrade public wording and retain the issue visibly; do not silently relabel the locked v3 result.",
        },
        {
            "discrepancy_id": "DISC-05",
            "topic": "Threshold-policy false-negative semantics",
            "conflicting_values": "policy_confusion false_negatives counts positives assigned Low; a High-vs-not-High matrix requires positives assigned both Low and Elevated",
            "artifacts_involved": f"{MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/thresholds/policy_confusion_summary.csv | {MODEL_RUN_TOKEN}/risk_product_v3/external_validation_2011_2012/results/external_policy_confusion.csv | band summary files",
            "reason_for_discrepancy": "The source column is a Low-band reassurance harm count, not the conventional false-negative count for the separate High-vs-not-High decision.",
            "authoritative_value": "Use low_band_false_negatives for Low reassurance; reconstruct High-vs-not-High TP/FP/FN/TN from LOW + ELEVATED + HIGH band counts and disclose Inconclusive separately.",
            "decision_rationale": "Preserve both operating questions with explicit names; do not alter any locked threshold or prediction.",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "METRIC_DISCREPANCIES.csv", index=False)
    return frame


def build_project_evolution(repo: Path, model_run: Path, out: Path) -> pd.DataFrame:
    rows = [
        [1, "Can 11 behavior variables identify current status?", "Weak holdout discrimination", "A nonlinear behavior model may identify useful signals", "Frozen train/test Random Forest", "Random Forest", "11 diet/activity fields", "score and feature importance", "frozen test", "AUC 0.572", "Near-random ranking and high false-positive rate", "Keep as historical baseline", 2, f"{MODEL_RUN_TOKEN}/generalized_recovery/validation/metrics_summary.csv"],
        [2, "Can stable RF features produce an interpretable score?", "Interpretability did not fix weak ranking", "Five stable modifiable fields might transfer to LR", "Training-only RF selection then locked LR", "Logistic Regression", "moderate activity, energy, potassium, sedentary time, fiber", "current-status score", "frozen test", "AUC 0.538", "Five features discarded information", "Preserve as provenance, not product default", 3, f"{MODEL_RUN_TOKEN}/generalized_recovery/validation/metrics_summary.csv"],
        [3, "Does richer behavior engineering help?", "Original fields were coarse and mostly Day 1", "Two-day density, sleep, activity, alcohol and smoking features may help", "23-feature fixed RF; repeated OOF then locked split", "Random Forest", "23 behavior features", "behavior-only score", "5-fold ×3 OOF plus locked split", "OOF AUC 0.676; locked split AUC 0.654", "Still moderate and subgroup-variable", "Use for behavior signal/recommendation priority, not strong assessment", 4, f"{MODEL_RUN_TOKEN}/behavior_improvement_v2/rf_feature_set_participant_metrics.csv"],
        [4, "Do broad food patterns add prediction?", "Nutrient totals may miss food form", "FPED domains could add incremental information", "Identical-fold paired ablation", "Random Forest", "23 behavior + 8 FPED domains", "incremental score", "2017-2018 five-fold OOF + bootstrap", "AUC delta -0.0013 (95% CI -0.0066 to 0.0038)", "One-day/single-cycle exposure and broad aggregation", "Retain food patterns for interpretability/gaps, not prediction", 5, f"{MODEL_RUN_TOKEN}/risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv"],
        [5, "Does the composite label hide heterogeneous biology?", "Different 3-of-5 combinations share one label", "Component analysis may reveal more interpretable associations", "Separate component outcomes and diet GLMs", "Weighted binomial GLM approximation", "18 standardized diet exposures", "OR per SD for six outcomes", "FDR, cycle direction, sensitivity analyses", "18 pipeline-labeled stable rows", "Primary weighted fits have convergence=false; association only", "Treat as exploratory and visibly caveat", 6, f"{MODEL_RUN_TOKEN}/risk_product_v3/diet_association/association_final_evidence_table.csv"],
        [6, "How much does added information improve assessment?", "Actionable-only data were insufficient for risk estimation", "Context/body/measurements increase current-status discrimination", "Tier-specific fixed LR architecture", "Logistic Regression", "R1–R4 data blocks", "calibrated current-status score", "nested cycle cross-fitting", "Dev AUC R1 0.648 → R3 0.838 → D3 0.888", "More informative tiers use outcome-adjacent inputs", "Separate risk from recommendations", 7, f"{MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv"],
        [7, "Can scores support qualitative bands safely?", "A 0.50 cutoff was arbitrary and subgroups failed gates", "Predeclared NPV/specificity/PPV gates plus abstention reduce overclaiming", "Locked global thresholds with subgroup restrictions", "Policy layer", "selected calibrated scores", "Low/Elevated/High/Inconclusive", "development only selection + post-abstention gate", "R3/D1/D2/D3 supported; R1/R2 unsupported", "High abstention, especially D3", "Keep negative results and no 0.50 fallback", 8, f"{MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/thresholds/threshold_policies.json"],
        [8, "Does the locked design transport to an untouched cycle?", "Development evidence may not generalize across time", "2011-2012 can test temporal transport", "Freeze eligibility, open outcomes once, no tuning", "Locked R1–R5", "official NHANES 2011-2012 files", "external metrics/bands", "one-shot external-cycle evaluation", "R3 AUC 0.850; D3 AUC 0.896", "Not prospective/site/clinical validation", "Freeze final scientific scope", 9, f"{MODEL_RUN_TOKEN}/risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv"],
        [9, "How should findings become user actions?", "Risk variables are not necessarily actions", "Observed gaps + model support + official guidance + safety can prioritize actions", "Separate deterministic Recommendation Engine", "Rule engine", "observed modifiable fields", "≤2 actions", "unit/safety tests + coverage audit", "99.84% development coverage", "Coverage is not effectiveness", "Use only guideline-linked observed gaps", 10, f"{MODEL_RUN_TOKEN}/risk_product_v3/recommendation_engine/recommendation_run_manifest.json"],
        [10, "How can results be shown responsibly?", "Exact percentages and forced outputs overstate certainty", "Qualitative bands, Data Support, Inconclusive and visible limitations are safer", "Risk-first prototype and local Streamlit MVP", "Product translation", "synthetic/de-identified/user-entered modes", "educational screen + actions", "local UI tests; no deployment", "Course-ready local demonstration", "No real-world outcome validation or persistence", "Keep research-first framing and future monitoring as concept", "—", f"{REPO_TOKEN}/app/streamlit_app.py"],
    ]
    columns = ["stage_number", "original_question", "problem_encountered", "hypothesis", "method_used", "model_used", "inputs", "output", "validation_design", "result", "limitation", "decision", "next_stage", "supporting_artifact"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(out / "PROJECT_EVOLUTION_TABLE.csv", index=False)
    return frame


def build_claims(out: Path) -> pd.DataFrame:
    rows = [
        ["C01", "Behavior-only prediction was limited in this project.", "all", f"{MODEL_RUN_TOKEN}/generalized_recovery/validation/metrics_summary.csv; {MODEL_RUN_TOKEN}/behavior_improvement_v2/locked_validation/locked_test_summary.json", "historical holdout + development", "Results depend on project target, cohorts, recalls, and models.", "Behavior cannot identify metabolic status.", "yes", "yes", "yes"],
        ["C02", "Richer context, body, and measurement information improved discrimination for current project-defined status.", "technical/course", f"{MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv", "nested cycle development + external-cycle", "Inputs are increasingly outcome-adjacent and are not actions.", "The model predicts future disease or diagnoses metabolic syndrome.", "yes", "yes", "yes"],
        ["C03", "The locked v3 tier specification was evaluated once on an untouched 2011–2012 NHANES cycle without post-result tuning.", "all", f"{MODEL_RUN_TOKEN}/risk_product_v3/external_validation_2011_2012/results/external_validation_manifest.json", "external-cycle", "Temporal transport only; not prospective or clinical-site validation.", "Clinically validated or generalizes to every population.", "yes", "yes", "yes"],
        ["C04", "R3 achieved external-cycle ROC-AUC 0.850 and D3 achieved 0.896 for contemporaneous project-defined status.", "technical/course", f"{MODEL_RUN_TOKEN}/risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv", "external-cycle", "AUC is ranking, not calibration or individual truth; fixed abstention policy applies.", "85% or 90% accurate for an individual.", "yes", "yes", "technical details only"],
        ["C05", "R1 and R2 do not support public Low/Elevated/High bands under the locked policy and return Inconclusive.", "all", f"{MODEL_RUN_TOKEN}/risk_product_v3/risk_engine/thresholds/threshold_policies.json", "development threshold policy + external confirmation", "Negative result is policy-specific.", "Behavior alone gives a reliable personal risk band.", "yes", "yes", "yes"],
        ["C06", "Adding broad Day-1 FPED food-pattern domains did not improve AUC in the paired prediction ablation.", "all", f"{MODEL_RUN_TOKEN}/risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv", "development ablation", "Single cycle, one recall, broad aggregates.", "Food has no relationship to health.", "yes", "yes", "yes"],
        ["C07", "The diet pipeline identified 18 directionally consistent/FDR-supported rows, but these remain exploratory because the saved primary weighted fits did not converge and the survey estimator was approximate.", "technical/course", f"{MODEL_RUN_TOKEN}/risk_product_v3/diet_association/association_all_models.csv; {MODEL_RUN_TOKEN}/risk_product_v3/diet_association/association_final_evidence_table.csv", "exploratory association with major caveat", "No causal inference; convergence/full-survey estimation unresolved.", "Stable causal nutritional effects were proven.", "yes with caveat", "yes with caveat", "no direct user claim"],
        ["C08", "The Recommendation Engine produces one primary and at most one secondary guideline-linked action from observed eligible gaps.", "all", f"{REPO_TOKEN}/src/recommendation_engine_v3.py", "deterministic logic + unit tests", "Does not estimate treatment effect.", "The model proves the recommendation will improve health.", "yes", "yes", "yes"],
        ["C09", "A primary action was available for 9,463 of 9,478 development participants.", "technical/course", f"{MODEL_RUN_TOKEN}/risk_product_v3/recommendation_engine/recommendation_run_manifest.json", "coverage audit", "Coverage is not effectiveness, acceptance, equity, or safety in real use.", "Recommendations are 99.8% effective.", "yes", "yes", "technical details only"],
        ["C10", "The local app is an educational current-status screening prototype with qualitative bands and explicit Inconclusive states.", "all", f"{REPO_TOKEN}/app/streamlit_app.py", "local product QA", "Not deployed and no prospective outcomes.", "Clinical diagnostic tool, treatment system, or deployed app.", "yes", "yes", "yes"],
        ["C11", "R5 directly applies the project 3-of-5 rule when all five components are observed.", "all", f"{REPO_TOKEN}/src/risk_engine_v3.py", "deterministic rule", "It is the label definition, so accuracy against itself is tautological.", "R5 is a fitted model with independently validated accuracy.", "yes", "yes", "yes"],
        ["C12", "External-cycle validation supports temporal transport of the locked specification, not clinical validation.", "all", f"{MODEL_RUN_TOKEN}/risk_product_v3/external_validation_2011_2012/results/external_validation_manifest.json", "external-cycle", "Same survey program and cross-sectional design.", "External clinical validation.", "yes", "yes", "yes"],
    ]
    columns = ["claim_id", "supported_wording", "audience", "evidence_artifact", "validation_level", "limitation", "prohibited_wording", "presentation_eligibility", "github_eligibility", "product_eligibility"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(out / "CLAIMS_REGISTRY.csv", index=False)
    return frame


def build_guideline_exports(repo: Path, out: Path) -> pd.DataFrame:
    source = repo / "config/guideline_registry_v3.json"
    registry = json.loads(source.read_text(encoding="utf-8"))
    rows = []
    for rule in registry["rules"]:
        rows.append({
            "guideline_id": rule["guideline_id"],
            "domain": rule["behavior_domain"],
            "issuing_organization": rule["issuing_organization"],
            "official_title": rule["title"],
            "publication_update_date": rule["publication_or_update_date"],
            "source_url": rule["source_url"],
            "date_accessed": rule["date_accessed"],
            "population": rule["applicable_population"],
            "input_required": {
                "physical_activity": "directly observed weekly moderate/vigorous activity",
                "sedentary_time": "directly observed average sedentary minutes/day",
                "sleep_duration": "directly reported usual sleep hours/night",
                "sodium": "directly observed mg/day dietary estimate",
                "fiber": "directly observed g/day dietary estimate",
                "whole_grains": "directly observed Day-1 whole/refined grain oz-equivalents",
                "fruit": "directly observed Day-1 cup-equivalents",
                "vegetables": "directly observed Day-1 cup-equivalents",
                "added_sugar": "directly observed Day-1 teaspoon-equivalents",
                "smoking": "directly reported current smoking",
                "alcohol_safety": "directly reported weekly drinks, abstinence, and sex code",
            }[rule["behavior_domain"]],
            "gap_threshold": rule["recommended_range_or_unit"],
            "recommended_direction": rule["recommended_direction"],
            "target_range": rule["recommended_range_or_unit"],
            "contraindications": rule["contraindications"],
            "safety_notes": rule["limitations"],
            "recommendation_wording": rule["product_wording"],
            "current_implementation_status": "implemented in v3 registry and allowed in local demo",
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "guideline_registry.csv", index=False)
    lines = [
        "# Guideline Registry",
        "",
        f"Registry version: `{registry['registry_version']}`. Source registry access date: {registry['date_accessed']}. This consolidation used the locked local registry and made no live web or remote changes.",
        "",
        "These official rules control direction, ranges, safety wording, and contraindications. Project RF importance only helps prioritize an already observed eligible gap; it never supplies causal direction.",
        "",
        "| Domain | Guideline | Issuer | Input and trigger | Direction/range | Safety/limitation | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        safe = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {safe(row['domain'])} | [{safe(row['guideline_id'])}]({row['source_url']}) | {safe(row['issuing_organization'])} | {safe(row['input_required'])} | {safe(row['target_range'])} | {safe(row['contraindications'])} {safe(row['safety_notes'])} | {safe(row['current_implementation_status'])} |"
        )
    lines.extend([
        "",
        "## Implementation boundary",
        "",
        "A rule is live only when the required input was directly observed, the matching official source exists, the rule finds a real gap, and all safety/user-constraint gates pass. Missing or imputed inputs cannot create an action. The engine never recommends starting alcohol, medication, or changing age, sex, race/ethnicity, income, or BMI.",
        "",
        "## Evidence status",
        "",
        "All 11 rules have a precise official HTTPS source in the locked registry. Their implementation status is supported for this educational demo. This does not establish recommendation effectiveness, adherence, equity, or improvement in metabolic outcomes.",
    ])
    write_text(out / "GUIDELINE_REGISTRY.md", "\n".join(lines))
    return frame


def mapping_record(
    field_id: str, question: str, recall: str, unit: str, allowed: Any,
    trained_feature: str | None, transformation: str, quality: str,
    risk: str, recommendation: str, missing: str, guideline: str | None,
    limitation: str, mode: str,
) -> dict[str, Any]:
    return {
        "field_id": field_id,
        "displayed_question": question,
        "recall_period": recall,
        "unit": unit,
        "allowed_values": allowed,
        "trained_model_feature": trained_feature,
        "transformation": transformation,
        "data_quality_label": quality,
        "risk_eligibility": risk,
        "recommendation_eligibility": recommendation,
        "missing_value_treatment": missing,
        "guideline_linkage": guideline,
        "limitation": limitation,
        "app_mode": mode,
    }


def build_input_mapping(repo: Path, out: Path) -> dict[str, Any]:
    records = [
        mapping_record("simple_activity_min", "In a typical week, about how many moderate-equivalent activity minutes do you complete?", "typical week", "minutes/week", [0, 3000], None, "none; recommendation-only observation", "Typical-week self-report", "not eligible for trained 23-feature risk score", "eligible for physical-activity gap rule", "remain missing; never impute into recommendation", "HHS_PA_ADULT_AEROBIC_2018", "A simple total cannot reconstruct the six activity features used by the risk model.", "Simple"),
        mapping_record("simple_sedentary_hours", "Over the past seven days, about how many hours per day were you sitting or reclining while awake?", "past seven days", "hours/day", [0, 24], None, "multiply by 60 only for the recommendation engine's sedentary_min input", "Seven-day self-report", "not eligible for trained risk score", "eligible for sedentary gap rule", "remain missing", "HHS_PA_MOVE_MORE_SIT_LESS_2018", "The 480-minute project trigger is not an official cutoff.", "Simple"),
        mapping_record("simple_sleep_hours", "Over the past seven days, how many hours did you usually sleep per night?", "past seven days", "hours/night", [0, 24], None, "identity for recommendation engine", "Seven-day self-report", "not eligible for trained risk score", "eligible for sleep gap rule", "remain missing", "CDC_SLEEP_ADULT_7H_2024", "Duration does not measure quality or diagnose a sleep disorder.", "Simple"),
        mapping_record("simple_current_smoker", "Do you currently smoke cigarettes?", "current", "category", ["No", "Yes", "Prefer not to answer"], None, "Yes→1, No→0 for recommendation only", "Current self-report", "not eligible for trained risk score", "eligible for smoking-support rule when Yes", "Prefer not to answer remains missing", "CDC_TOBACCO_QUIT_SUPPORT", "Does not measure dependence or readiness.", "Simple"),
        mapping_record("simple_drinks_week", "Over the past seven days, about how many standard drinks did you have?", "past seven days", "drinks/week", [0, 200], None, "identity for recommendation only", "Seven-day self-report", "not eligible for trained risk score", "eligible only with observed sex and non-abstinence", "remain missing", "NIAAA_ALCOHOL_SAFETY_CURRENT", "Does not capture binge pattern, dependence, interactions, or pregnancy.", "Simple"),
        mapping_record("simple_never_start_alcohol", "If you do not drink, the app will never recommend starting alcohol.", "current", "boolean", [True], None, "safety gate only", "Direct safety acknowledgement", "not eligible", "suppresses alcohol action", "not applicable", "NIAAA_ALCOHOL_SAFETY_CURRENT", "No alcohol-start advice is permitted.", "Simple"),
    ]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    risk_models = joblib.load(repo / "course_release_v1/locked_models/A_behavior_risk_bundle.joblib")
    for field in risk_models["features"]:
        unit = {
            "energy_kcal_two_day_mean": "kcal/day", "protein_pct_energy": "% energy",
            "carb_pct_energy": "% energy", "fat_pct_energy": "% energy",
            "sat_fat_pct_energy": "% energy", "sugar_g_per_1000kcal": "g/1000 kcal",
            "fiber_g_per_1000kcal": "g/1000 kcal", "sodium_mg_per_1000kcal": "mg/1000 kcal",
            "potassium_mg_per_1000kcal": "mg/1000 kcal", "sodium_potassium_ratio": "ratio",
            "vigorous_work_min_week": "min/week", "moderate_work_min_week": "min/week",
            "transport_min_week": "min/week", "vigorous_rec_min_week": "min/week",
            "moderate_rec_min_week": "min/week", "total_moderate_equivalent_min_week": "min/week",
            "sedentary_min": "min/day", "active_sedentary_ratio": "ratio",
            "sleep_hours": "hours/night", "sleep_distance_from_7_to_9": "hours",
            "estimated_drinks_per_week": "drinks/week", "alcohol_abstinent_past_year": "0/1",
            "current_smoker": "0/1",
        }[field]
        recall = "two reliable dietary recalls" if any(k in field for k in ("energy", "protein", "carb", "fat", "sugar", "fiber", "sodium", "potassium")) else "NHANES-compatible exact variable/derived value"
        records.append(mapping_record(
            field, f"Advanced exact input: {field}", recall, unit, "finite numeric value in documented unit",
            field, "identity; no questionnaire approximation", "Advanced exact model-compatible input",
            "eligible for R1/R2/R3 only when all required conditions are met; scoring pipeline may impute missing predictors but observed-count and routing rules remain",
            "eligible only when the Recommendation Engine has a direct observed counterpart and official rule",
            "pipeline imputation is prediction-only; never creates observed routing/recommendation status",
            None, "Ordinary users may not know this value; use Advanced or a predefined synthetic profile.", "Advanced",
        ))
    for field, question, unit, risk, limitation in [
        ("age", "Age", "years", "R2/R3 context and subgroup checks", "Non-actionable context."),
        ("sex", "Sex code used by the locked NHANES model", "NHANES code 1/2", "R2/R3 and subgroup checks", "Required by the locked model; non-actionable and limited representation."),
        ("height_cm", "Measured height", "cm", "may derive observed BMI with observed weight", "No advice generated from height."),
        ("weight_kg", "Measured weight", "kg", "may derive observed BMI with observed height", "No direct BMI/weight action."),
        ("bmi", "Observed BMI", "kg/m²", "R3", "Outcome-adjacent; not causal or an action."),
        ("waist_cm", "Measured waist circumference", "cm", "R4-D1/D2/D3", "Outcome-adjacent measurement."),
        ("hba1c", "Measured HbA1c", "%", "R4-D2/D3", "Project proxy component; not fasting glucose."),
        ("hdl", "Measured HDL cholesterol", "mg/dL", "R4-D3", "Sex-specific component rule only in R5 flags."),
        ("triglycerides", "Measured fasting triglycerides", "mg/dL", "R4-D3", "Fasting context matters."),
    ]:
        records.append(mapping_record(field, question, "current measured value", unit, "finite numeric value in unit", field if field not in {"height_cm", "weight_kg"} else None, "identity; BMI may be derived as kg/m²", "Measured or directly supplied", risk, "never a direct action", "remain missing; no observed status from imputation", None, limitation, "Advanced"))
    for flag in ["waist_flag", "bp_flag", "triglycerides_flag", "hdl_flag", "hba1c_flag"]:
        records.append(mapping_record(flag, f"Technical demo only: observed {flag}", "current observed component", "0/1", [0, 1], flag, "identity; must be derived outside the app from the locked project threshold", "Technical precomputed component", "R5 only when all five are observed", "not eligible", "remain missing", None, "The app does not infer unresolved blood-pressure logic; Guided R5 uses predefined flags.", "Advanced"))
    payload = {
        "version": "user_input_mapping_v1",
        "decision_ids": ["D1", "D3", "D8", "D9", "D10", "D14"],
        "simple_mode_policy": "Recommendation and data-quality feedback only; never fabricate the trained 23-feature vector.",
        "advanced_mode_policy": "Exact trained-model-compatible fields and units only.",
        "recall_quality_policy": {
            "yesterday": "single-day snapshot; weak proxy for usual behavior",
            "one_day_recall": "snapshot; retain Day-1 label and never call usual intake",
            "two_day_average": "better short-term estimate but still not usual intake",
            "past_seven_days": "user-friendly recent self-report; recommendation-only unless identical to a trained feature",
            "typical_week": "self-report for recommendation gap detection; not a reconstruction of NHANES feature engineering",
            "wearable_weekly_average": "future concept; not connected",
            "measured_clinical_value": "stronger data support when units and observability are confirmed",
        },
        "fields": records,
    }
    write_json(repo / "config/user_input_mapping_v1.json", payload)
    return payload


def build_input_method(repo: Path, out: Path, mapping: dict[str, Any]) -> None:
    lines = [
        "# Input Questionnaire Method",
        "",
        "## Answer first",
        "",
        "The app separates a simple behavior questionnaire from exact model scoring. Simple answers support observed-gap recommendations and data-quality feedback; they do **not** reconstruct the 23-feature NHANES vector. Advanced mode accepts exact trained features and units. Guided mode uses synthetic profiles.",
        "",
        "## Recall-quality policy",
        "",
        "| Input window | Meaning in this project | Allowed use |",
        "|---|---|---|",
    ]
    for key, value in mapping["recall_quality_policy"].items():
        lines.append(f"| {key.replace('_',' ')} | {value} | Display the quality label; never silently upgrade to long-term truth. |")
    lines.extend([
        "",
        "## Mode rules",
        "",
        "- **Guided:** synthetic/de-identified demonstration profiles; no participant IDs.",
        "- **Simple:** recent or typical-week questions for behavior profile, observed gaps, recommendations, and missing-data feedback. No live risk scoring from fabricated features.",
        "- **Advanced:** exact model-compatible fields, original units, explicit validation, and locked R1–R5 routing.",
        "",
        "## Field-level contract",
        "",
        "The complete machine-readable table is `config/user_input_mapping_v1.json`. Core simple fields are summarized below.",
        "",
        "| Field | Question | Recall/unit | Risk use | Recommendation use | Limitation |",
        "|---|---|---|---|---|---|",
    ])
    for row in mapping["fields"]:
        if row["app_mode"] != "Simple":
            continue
        clean = lambda v: str(v).replace("|", "\\|")
        lines.append(f"| `{row['field_id']}` | {clean(row['displayed_question'])} | {clean(row['recall_period'])}; {clean(row['unit'])} | {clean(row['risk_eligibility'])} | {clean(row['recommendation_eligibility'])} | {clean(row['limitation'])} |")
    lines.extend([
        "",
        "## Missingness and safety",
        "",
        "Prediction-pipeline imputation can make a numeric model matrix complete, but it never turns a missing value into an observed value for routing, subgroup checks, BMI derivation, or recommendations. Missing simple answers remain missing. No medication advice, demographic action, BMI action, or alcohol-start recommendation is permitted.",
    ])
    write_text(out / "INPUT_QUESTIONNAIRE_METHOD.md", "\n".join(lines))


def build_threshold_explainer(model_run: Path, out: Path) -> None:
    policies = json.loads((model_run / "risk_product_v3/risk_engine/thresholds/threshold_policies.json").read_text())
    lines = [
        "# Threshold Policy Explainer",
        "",
        "## Why 0.50 was not used",
        "",
        "A model score is not automatically a clinical probability, and 0.50 has no special safety meaning. The project selected qualitative-band boundaries only from cross-fitted development predictions, then locked them before external evaluation.",
        "",
        "## Overall selection standards",
        "",
        "- Low: highest eligible cutoff with pooled NPV ≥0.90, no more than 15% of all positives placed in Low, and cycle-level NPV floor 0.85.",
        "- High: lowest eligible cutoff with specificity ≥0.85, PPV at least 0.05 above tier prevalence, sufficient band size, and cycle-level specificity floor 0.80.",
        "- Middle: Elevated.",
        "- Unsupported tier: Inconclusive; there is no automatic 0.50 fallback.",
        "",
        "## Subgroup restriction floors",
        "",
        "The overall standards choose a single global policy. The subgroup floors (Low NPV 0.85 and High specificity 0.80) are guardrails used to decide when not to apply that global policy to an age/sex subgroup. They are intentionally lower than the pooled goals because they are minimum safety restrictions, not separate optimized subgroup thresholds. D6 prohibits post-hoc age-specific thresholds; failing subgroups abstain instead.",
        "",
        "| Tier | Low | High | Supported | Restrictions | External behavior |",
        "|---|---:|---:|---|---|---|",
    ]
    ext = pd.read_csv(model_run / "risk_product_v3/external_validation_2011_2012/results/external_band_summary.csv")
    for tier, policy in policies.items():
        inconclusive = float(ext[(ext["tier"] == tier) & (ext["risk_band"] == "INCONCLUSIVE")]["rate"].iloc[0])
        restrictions = "; ".join(f"{r['dimension']}={r['value']} → Inconclusive ({r['reason']})" for r in policy.get("subgroup_restrictions", [])) or "none"
        low = "—" if policy["low_threshold"] is None else f"{policy['low_threshold']:.4f}"
        high = "—" if policy["high_threshold"] is None else f"{policy['high_threshold']:.4f}"
        lines.append(f"| {tier} | {low} | {high} | {policy['global_policy_supported']} | {restrictions} | {inconclusive:.1%} Inconclusive in 2011–2012 |")
    lines.extend([
        "",
        "## Approval and interpretation",
        "",
        "D4–D8 approved limited R1 support, screening-harm priorities, one global policy first, qualitative bands, and no public numeric percentage. These are versioned **product-policy thresholds**, not medical standards. The 2011–2012 result tested the fixed policy and did not change it.",
    ])
    write_text(out / "THRESHOLD_POLICY_EXPLAINER.md", "\n".join(lines))


def build_monitoring(out: Path) -> None:
    write_text(out / "MONITORING_AND_GOVERNANCE_PLAN.md", """
# Monitoring and Governance Plan

## Current status

No live deployment, data collection, monitoring service, automated retraining, or ground-truth follow-up currently exists. This is a local educational prototype. The items below are a predeployment plan and the app monitoring page uses explicitly synthetic data.

## Monitoring matrix

| Domain | Measure | Suggested trigger | Action | Owner/review | Limitation |
|---|---|---|---|---|---|
| Input distribution | PSI/standardized mean shifts for each trained feature, by tier and cycle | PSI >0.20 or >0.5 SD sustained | Investigate units, source, survey mode, and cohort before scoring | Data/model owner monthly in any future pilot | No baseline for real app users yet |
| Missingness | observed and missing rate by field, mode, tier, subgroup | +10 percentage points or route collapse | Check questionnaire, units, and source; do not impute into observability | Product/data owner weekly | Consent/nonresponse may be informative |
| Calibration | Brier, log loss, ECE, slope/intercept when outcomes become available | ECE >0.05, slope outside 0.8–1.2, or material CI shift | Suspend exact internal score interpretation; audit before recalibration | Model reviewer quarterly/after labels | Current app has no outcome follow-up |
| Threshold performance | sensitivity, specificity, PPV, Low-band NPV, FP/FN | Low NPV <0.90 pooled or subgroup floor <0.85; High specificity <0.85 pooled or <0.80 subgroup | Increase abstention or pause affected tier; do not tune on the test event | Clinical-method reviewer | Requires unbiased ground truth |
| Subgroups | AUC/PR-AUC/calibration/policy metrics by age, sex and other governed groups | CI-supported material gap or floor failure | Investigate data/process; restrict rather than silently alter definitions | Fairness review | NHANES categories are limited and sample sizes vary |
| Abstention | Inconclusive rate and reason mix | +10 points, >70% in a supported tier, or new dominant reason | Check missingness, subgroup shift, artifact/version mismatch | Product/model owner | High abstention can be safer than forced labels |
| Recommendation distribution | primary domain share and abstain rate | >20-point domain shift or sudden zero domain | Verify units, guideline version, support file and rules | Recommendation owner | Distribution does not measure benefit |
| Safety events | alcohol-start, medication, imputed-input, demographic/BMI actions | any event | Disable affected rule, preserve incident, review code/data | Safety owner immediately | User-reported harms need a reporting channel |
| Versioning | model, calibration, threshold, guideline, data-source versions | any unapproved mismatch | Fail closed and display missing-artifact/version error | Release owner every run | Current control is local files/hashes |
| Privacy | persistence/logging of entered health data | any user-level disk/network persistence without explicit design and consent | Stop collection, delete under approved retention process, incident review | Privacy owner | Current app uses session state only |

## Retraining and review criteria

Retraining is not automatic. It requires a new preregistered question, a versioned cohort and target, fold-safe development, a new untouched validation source, updated model cards, subgroup review, threshold reapproval, and full audit. External results may trigger a new future study but cannot be fed back into this locked v3 release. Guideline changes follow a separate versioned review: official source, population, wording, units, contraindications, tests, and owner sign-off.

## Incident handling

Fail closed to Inconclusive when artifacts, units, restrictions, or eligibility cannot be verified. Preserve the affected version, input schema (without identifiable health data), timestamp, error, and corrective action. Do not provide diagnosis or medication advice. Escalate suspected harm or privacy events to the named course/project owner before any new release.

## User feedback and retention

A future pilot should collect opt-in usability/safety feedback separately from health values. Default retention for prototype entries is none beyond the browser session. Any future storage requires consent, access control, encryption, a retention schedule, deletion rights, and an institutional review of research/privacy obligations.
""")


def build_course_coverage(out: Path) -> None:
    rows = [
        ("Week 8", "Performance metrics", "complete", "VALIDATION_REPORT.md; CANONICAL_RESULTS_TABLE.csv", "Current-status/external-cycle, not clinical", "yes"),
        ("Week 8", "Confusion matrices", "complete", "figures/technical/validation/r3_confusion_matrix.png; d3_confusion_matrix.png", "High-vs-not-High on conclusive rows; abstention displayed", "yes"),
        ("Week 8", "k-fold/cycle validation", "complete", "notebooks/Model_Validation_Walkthrough.ipynb", "Cycle-based rather than ordinary random k-fold for final tiers", "yes"),
        ("Week 8", "Model interpretation", "complete", "TECHNICAL_REPORT.md; feature_stability.png", "Importance/coefficients are associations, not causes", "yes"),
        ("Week 8", "Auditing and fairness", "complete", "VALIDATION_REPORT.md; subgroup_metric_heatmap.png", "Limited categories/sample sizes", "yes"),
        ("Week 8", "Model-improvement plan", "complete", "PROJECT_EVOLUTION_TABLE.csv", "No new tuning after external validation", "yes"),
        ("Week 9", "Selected model", "complete", "reports/risk_product/model_cards_v3.md", "Tier-specific LR plus deterministic R5", "yes"),
        ("Week 9", "Local Streamlit app and interactive UI", "complete", "app/streamlit_app.py", "Not deployed", "yes"),
        ("Week 9", "Application testing", "complete", "tests/test_course_release_v1.py; course_release_v1/test_results", "Local/browser QA only", "yes"),
        ("Week 9", "Reproducible environment", "complete", "RUN_ME.md; app/requirements.txt", "Live Colab not directly tested", "yes"),
        ("Week 9", "Deployment readiness", "partial", "app/README.md", "No deployment, auth, database, PHI storage, or operational SLA", "no"),
        ("Week 9", "Monitoring and governance", "plan complete", "MONITORING_AND_GOVERNANCE_PLAN.md", "Concept only; no ground-truth stream", "yes"),
        ("Week 10", "Technical result synthesis", "complete", "TECHNICAL_REPORT.md", "Diet inference requires major caveat", "yes"),
        ("Week 10", "Professional documentation and findings", "complete", "PROJECT_WALKTHROUGH.md; README.md", "Research-first course scope", "yes"),
        ("Week 10", "Lessons, limitations, stakeholder communication", "complete", "TECHNICAL_REPORT.md; CLAIMS_REGISTRY.csv", "No clinical claims", "yes"),
        ("Week 10", "Reproducibility", "complete", "notebooks; RUN_ME.md; course_release_v1", "Full retraining intentionally optional and external one-shot not rerun", "yes"),
        ("Week 11", "Project story and beginner explanation", "complete", "Final_Project_Walkthrough.ipynb", "Long-form; slides deferred", "yes"),
        ("Week 11", "Technical explanation and visualizations", "complete", "VISUALIZATION_GALLERY.md; figures", "Static figures plus app screenshots", "yes"),
        ("Week 11", "Product translation", "complete", "app/; figures/product", "Educational prototype only", "yes"),
        ("Final", "Project description and evolution", "complete", "PROJECT_EVOLUTION_TABLE.csv", "—", "yes"),
        ("Final", "Challenge and solution", "complete", "PROJECT_WALKTHROUGH.md", "—", "yes"),
        ("Final", "Model demo", "complete", "app/streamlit_app.py", "Local-only", "yes"),
        ("Final", "Model evaluation", "complete", "VALIDATION_REPORT.md", "No clinical validation", "yes"),
        ("Final", "At least three effective visuals", "complete", "figures/story; figures/technical", "Slides not yet assembled", "yes"),
        ("Final", "Algorithm name/type/input/output", "complete", "TECHNICAL_REPORT.md", "—", "yes"),
        ("Final", "Positive/negative impact and bias essential question", "complete", "PROJECT_WALKTHROUGH.md Chapter 17", "Prospective impact not measured", "yes"),
        ("Final", "GitHub-ready documentation", "complete locally", "README.md; REPOSITORY_MAP.md", "Not committed/pushed", "yes"),
        ("Final", "Citations", "complete", "GUIDELINE_REGISTRY.md; TECHNICAL_REPORT.md", "Official registry frozen at 2026-08-03 access", "yes"),
        ("Final", "Measurable next steps", "complete", "MONITORING_AND_GOVERNANCE_PLAN.md", "Future work only", "yes"),
    ]
    lines = [
        "# Course Requirements Coverage",
        "",
        "| Course area | Requirement | Status | Evidence | Remaining limitation | Presentation-ready |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    write_text(out / "COURSE_REQUIREMENTS_COVERAGE.md", "\n".join(lines))


def build_release_config(repo: Path, model_run: Path) -> None:
    config = {
        "release_version": RELEASE,
        "created_date": str(date.today()),
        "repository_root": REPO_TOKEN,
        "modeling_run_root": MODEL_RUN_TOKEN,
        "start_git": {"branch": "modeling-training-fixes", "commit_sha": "69e47291b1adf1d3db96fde200b21247f7794700"},
        "scientific_scope_frozen": True,
        "external_cycle": "2011-2012",
        "external_result_locked": True,
        "post_external_tuning": False,
        "current_model_artifacts": f"{REPO_TOKEN}/course_release_v1/locked_models",
        "current_threshold_artifact": f"{REPO_TOKEN}/course_release_v1/locked_artifacts/threshold_policies.json",
        "current_guideline_registry": f"{REPO_TOKEN}/config/guideline_registry_v3.json",
        "canonical_reports": f"{REPO_TOKEN}/reports/final_project",
        "canonical_notebooks": [
            f"{REPO_TOKEN}/notebooks/Final_Project_Walkthrough.ipynb",
            f"{REPO_TOKEN}/notebooks/Model_Validation_Walkthrough.ipynb",
        ],
        "product": {"type": "local Streamlit MVP", "deployment": "none", "persistence": "session-only"},
        "claim_boundary": "Educational contemporaneous screening; not diagnosis, future risk, treatment, or clinical validation.",
    }
    write_json(repo / "config/course_release_v1.json", config)


def copy_locked_artifacts(repo: Path, model_run: Path) -> None:
    model_src = model_run / "risk_product_v3/risk_engine/models"
    model_dst = repo / "course_release_v1/locked_models"
    model_dst.mkdir(parents=True, exist_ok=True)
    for source in sorted(model_src.glob("*_risk_bundle.joblib")):
        shutil.copy2(source, model_dst / source.name)
    artifacts = repo / "course_release_v1/locked_artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    copies = {
        model_run / "risk_product_v3/risk_engine/thresholds/threshold_policies.json": "threshold_policies.json",
        model_run / "behavior_improvement_v2/selected_model_permutation_stability.csv": "selected_model_permutation_stability.csv",
        model_run / "risk_product_v3/recommendation_engine/recommendation_primary_domain_summary.csv": "recommendation_primary_domain_summary.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_calibration_metrics.csv": "external_calibration_metrics.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_metric_intervals.csv": "external_metric_intervals.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_predictions.csv": "external_predictions.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_band_summary.csv": "external_band_summary.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_policy_confusion.csv": "external_policy_confusion.csv",
        model_run / "risk_product_v3/external_validation_2011_2012/results/external_subgroup_metrics.csv": "external_subgroup_metrics.csv",
        model_run / "risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv": "development_calibrator_metric_summary.csv",
        model_run / "risk_product_v3/risk_engine/calibration/calibration_bins.csv": "development_calibration_bins.csv",
        model_run / "risk_product_v3/risk_engine/thresholds/band_assignment_summary.csv": "development_band_summary.csv",
        model_run / "risk_product_v3/risk_engine/thresholds/policy_confusion_summary.csv": "development_policy_confusion.csv",
        model_run / "risk_product_v3/risk_engine/thresholds/subgroup_threshold_metrics.csv": "development_subgroup_threshold_metrics.csv",
        model_run / "risk_product_v3/risk_engine/thresholds/threshold_candidate_audit.csv": "development_threshold_candidate_audit.csv",
        model_run / "risk_product_v3/diet_association/association_final_evidence_table.csv": "diet_association_final_evidence_table.csv",
        model_run / "risk_product_v3/diet_association/association_all_models.csv": "diet_association_all_models.csv",
        model_run / "risk_product_v1/food_pattern/food_pattern_metric_summary.csv": "food_pattern_metric_summary.csv",
        model_run / "risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv": "food_pattern_incremental_bootstrap.csv",
        model_run / "behavior_improvement_v2/locked_validation/locked_test_summary.json": "expanded_behavior_locked_test_summary.json",
    }
    for source, name in copies.items():
        shutil.copy2(source, artifacts / name)


def build_archive_manifest(repo: Path, model_run: Path) -> pd.DataFrame:
    rows = []
    final_paths = {"reports/final_project", "figures/story", "figures/technical", "figures/product", "app", "course_release_v1"}
    roots: list[tuple[str, Path]] = [(REPO_TOKEN, repo), (MODEL_RUN_TOKEN, model_run)]
    for token, root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(root))
            if token == REPO_TOKEN and (rel.startswith(".git/") or rel.startswith("course_release_v1/")):
                continue
            version = "v3" if "v3" in rel.lower() else "v2" if "v2" in rel.lower() else "v1" if "v1" in rel.lower() else "legacy/unversioned"
            current = any(rel == prefix or rel.startswith(prefix + "/") for prefix in final_paths)
            if token == REPO_TOKEN and rel in {"README.md", "CURRENT_VERSION.md", "RUN_ME.md", "config/course_release_v1.json", "config/user_input_mapping_v1.json"}:
                current = True
            purpose = "current canonical course release" if current else "historical research, source, test, or supporting artifact"
            rows.append({
                "current_path": f"{token}/{rel}",
                "version": version,
                "purpose": purpose,
                "date_version": "2026-08-04 course release" if current else "pre-course-release retained",
                "historical_current_status": "current" if current else "historical/supporting",
                "superseded_by": "—" if current else f"{REPO_TOKEN}/CURRENT_VERSION.md",
                "dependency_status": "retained; no dependency-breaking move",
                "used_in_final_walkthrough": "yes" if any(key in rel for key in ("risk_product_v3", "behavior_improvement", "generalized_recovery", "food_pattern")) else "indexed",
                "used_in_technical_report": "yes" if any(key in rel for key in ("risk_product_v3", "behavior_improvement", "generalized_recovery", "food_pattern")) else "indexed",
                "required_for_reproduction": "yes" if path.suffix in {".py", ".json", ".csv", ".joblib", ".xpt", ".ipynb"} else "no/optional",
                "archive_recommendation": "retain in place; navigate through canonical entry points",
                "action_taken": "retained in place; no move, rename, or delete",
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(repo / "archive/legacy_manifest.csv", index=False)
    write_text(repo / "archive/README.md", """
# Archive and Historical Work

No research history was deleted, moved, renamed, reset, or cleaned during course_release_v1. Historical notebooks, reports, v1/v2/v3 audit roots, legacy Random Forest/Logistic Regression/K-means work, failed attempts, and prior prototypes remain in their original paths because moving them would risk imports, links, and reproducibility.

Use `legacy_manifest.csv` to distinguish current course-release entry points from supporting or superseded work. `README_pre_course_release_2026-08-04.md` preserves the exact root README present before canonicalization. The current release is indexed by `../CURRENT_VERSION.md` and `../RUN_ME.md`.
""")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    model_run = args.model_run.resolve()
    out = repo / "reports/final_project"
    out.mkdir(parents=True, exist_ok=True)
    for directory in [repo / "figures/story", repo / "figures/technical/validation", repo / "figures/product", repo / "app/assets", repo / "app/pages"]:
        directory.mkdir(parents=True, exist_ok=True)

    copy_locked_artifacts(repo, model_run)
    build_release_config(repo, model_run)
    canonical = build_canonical_results(repo, model_run, out)
    discrepancies = build_discrepancies(repo, model_run, out)
    evolution = build_project_evolution(repo, model_run, out)
    claims = build_claims(out)
    guidelines = build_guideline_exports(repo, out)
    mapping = build_input_mapping(repo, out)
    build_input_method(repo, out, mapping)
    build_threshold_explainer(model_run, out)
    build_monitoring(out)
    build_course_coverage(out)
    archive = build_archive_manifest(repo, model_run)
    print(json.dumps({
        "release": RELEASE,
        "canonical_result_rows": len(canonical),
        "discrepancy_rows": len(discrepancies),
        "evolution_rows": len(evolution),
        "claim_rows": len(claims),
        "guideline_rows": len(guidelines),
        "input_mapping_rows": len(mapping["fields"]),
        "archive_rows": len(archive),
        "locked_model_files": len(list((repo / 'course_release_v1/locked_models').glob('*.joblib'))),
    }, indent=2))


if __name__ == "__main__":
    main()
