#!/usr/bin/env python3
"""Build the bounded MCP report artifact for the modular risk decision report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


def _source(
    source_id: str,
    label: str,
    path: str,
    description: str,
    files: list[str],
    definitions: list[str],
    sql: str,
) -> dict[str, object]:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "DuckDB",
            "language": "sql",
            "sql": sql,
            "description": description,
            "tables_used": files,
            "filters": [
                "Frozen training UIDs only",
                "Legacy random holdout not loaded",
                "Development-only or cycle-aware validation",
            ],
            "metric_definitions": definitions,
            "executed_at": "2026-08-03",
        },
    }


def build(artifact_root: Path) -> dict[str, object]:
    modular_dir = artifact_root / "modular_risk"
    food_dir = artifact_root / "food_pattern"

    summary = pd.read_csv(modular_dir / "tier_metric_summary.csv")
    intervals = pd.read_csv(modular_dir / "tier_metric_intervals.csv")
    subgroups = pd.read_csv(modular_dir / "tier_subgroup_metrics.csv")
    deltas = pd.read_csv(modular_dir / "tier_incremental_auc_deltas.csv")
    food_metrics = pd.read_csv(food_dir / "food_pattern_metric_summary.csv")
    food_delta = pd.read_csv(food_dir / "food_pattern_incremental_bootstrap.csv")

    tier_labels = {
        "A_behavior": "R1 Behavior",
        "AB_behavior_context": "R2 + age/sex",
        "ABC_behavior_context_body": "R3 + BMI",
        "D1_waist": "R4-D1 Waist",
        "D2_waist_hba1c": "R4-D2 + HbA1c",
        "D3_waist_hba1c_lipids": "R4-D3 + lipids",
    }
    architecture_labels = {
        "M1_tier_specific": "M1 tier-specific",
        "M2_missingness_aware": "M2 missing-aware",
        "M3_fixed_late_fusion": "M3 late fusion",
    }

    m1 = summary.loc[summary["architecture"].eq("M1_tier_specific")].copy()
    auc_intervals = intervals.loc[
        intervals["architecture"].eq("M1_tier_specific")
        & intervals["metric"].eq("roc_auc"),
        ["tier", "lower_95", "upper_95"],
    ]
    tier_evidence = m1.merge(auc_intervals, on="tier", validate="one_to_one")
    tier_evidence["tier_label"] = tier_evidence["tier"].map(tier_labels)
    tier_evidence["prevalence_pct"] = tier_evidence["prevalence"] * 100
    tier_evidence = tier_evidence[
        [
            "tier_label",
            "task",
            "n",
            "positives",
            "prevalence",
            "prevalence_pct",
            "roc_auc",
            "lower_95",
            "upper_95",
            "pr_auc",
            "brier",
            "ece_10bin",
            "recall",
            "specificity",
            "false_positive_rate",
            "false_negative_rate",
            "f1",
        ]
    ]

    architecture = summary.loc[
        summary["tier"].isin(list(tier_labels)[:3]),
        ["tier", "architecture", "n", "prevalence", "roc_auc", "pr_auc", "brier", "ece_10bin"],
    ].copy()
    architecture["tier_label"] = architecture["tier"].map(tier_labels)
    architecture["architecture_label"] = architecture["architecture"].map(architecture_labels)

    age = subgroups.loc[
        subgroups["architecture"].eq("M1_tier_specific")
        & subgroups["subgroup_dimension"].eq("age_group")
        & subgroups["tier"].isin(list(tier_labels)[:3]),
        ["tier", "subgroup", "n", "positives", "prevalence", "roc_auc", "pr_auc", "recall", "specificity", "brier", "ece_10bin"],
    ].copy()
    age["tier_label"] = age["tier"].map(tier_labels)
    age = age.rename(columns={"subgroup": "age_group"})

    increment = deltas.loc[deltas["architecture"].eq("M1_tier_specific")].copy()
    increment["comparison"] = increment.apply(
        lambda row: f"{tier_labels[row['baseline_tier']]} → {tier_labels[row['enhanced_tier']]}", axis=1
    )

    food = food_metrics.copy()
    food["model_label"] = food["model"].map(
        {
            "behavior_baseline": "Behavior baseline",
            "behavior_plus_food_patterns": "+ eight FPED food patterns",
        }
    )
    food_delta_auc = food_delta.loc[
        food_delta["metric"].eq("roc_auc_delta_enhanced_minus_baseline")
    ].iloc[0]

    headline = pd.DataFrame(
        [
            {
                "r1_auc": float(m1.loc[m1["tier"].eq("A_behavior"), "roc_auc"].iloc[0]),
                "r2_auc": float(m1.loc[m1["tier"].eq("AB_behavior_context"), "roc_auc"].iloc[0]),
                "r2_delta": float(increment.loc[increment["enhanced_tier"].eq("AB_behavior_context"), "auc_delta"].iloc[0]),
                "r3_auc": float(m1.loc[m1["tier"].eq("ABC_behavior_context_body"), "roc_auc"].iloc[0]),
                "r3_delta": float(increment.loc[increment["enhanced_tier"].eq("ABC_behavior_context_body"), "auc_delta"].iloc[0]),
                "r4_d3_auc": float(m1.loc[m1["tier"].eq("D3_waist_hba1c_lipids"), "roc_auc"].iloc[0]),
                "food_auc_delta": float(food_delta_auc["estimate"]),
            }
        ]
    )

    decisions = pd.DataFrame(
        [
            {"decision": "Architecture", "recommendation": "M1 tier-specific", "status": "Recommend for prototype review"},
            {"decision": "R1 behavior-only output", "recommendation": "Return INCONCLUSIVE", "status": "Required by evidence"},
            {"decision": "R2 age/sex", "recommendation": "Context only; never an action", "status": "Needs team approval"},
            {"decision": "R3 BMI", "recommendation": "Separate body-information tier", "status": "Needs team approval"},
            {"decision": "R4", "recommendation": "Measurement-completion support wording", "status": "Needs team approval"},
            {"decision": "Food patterns", "recommendation": "Recommendation coverage only", "status": "No predictive gain"},
            {"decision": "Product threshold", "recommendation": "Do not select on legacy holdout", "status": "Blocked pending new evaluation"},
        ]
    )

    modular_source = _source(
        "modular_validation",
        "Cycle-aware modular risk validation",
        "risk_product_v1/modular_risk/",
        "Fixed development-only feasibility models evaluated by leaving one NHANES cycle out at a time.",
        [
            "tier_metric_summary.csv",
            "tier_metric_intervals.csv",
            "tier_subgroup_metrics.csv",
            "tier_incremental_auc_deltas.csv",
        ],
        [
            "ROC-AUC is the probability that a randomly selected positive ranks above a randomly selected negative.",
            "PR-AUC summarizes the precision-recall curve and is sensitive to positive prevalence.",
            "Brier is mean squared error of the score against the binary label; lower is better.",
            "ECE is the weighted absolute gap between mean score and observed positive fraction across ten bins.",
            "Confidence intervals use 500 participant bootstrap replicates.",
        ],
        "SELECT * FROM read_csv_auto('risk_product_v1/modular_risk/tier_metric_summary.csv');",
    )
    food_source = _source(
        "food_validation",
        "Official one-cycle food-pattern feasibility",
        "risk_product_v1/food_pattern/",
        "Paired fixed-Random-Forest comparison on identical 2017–2018 frozen training participants.",
        ["food_pattern_metric_summary.csv", "food_pattern_incremental_bootstrap.csv"],
        [
            "Food-pattern AUC delta equals enhanced-model ROC-AUC minus behavior-baseline ROC-AUC on paired OOF predictions.",
            "Confidence intervals use 500 paired participant bootstrap replicates.",
        ],
        "SELECT * FROM read_csv_auto('risk_product_v1/food_pattern/food_pattern_metric_summary.csv');",
    )
    inventory_source = _source(
        "block_inventory",
        "Feature-block and leakage inventory",
        "risk_product_v1/feature_to_block_leakage_inventory.csv",
        "Feature-level audit of optional data blocks, availability, missingness, modifiability, target proximity, and connected-source feasibility.",
        ["feature_to_block_leakage_inventory.csv", "data_block_summary.csv", "cohort_summary.json"],
        ["Missing rate equals missing values divided by the 9,478 frozen training participants."],
        "SELECT * FROM read_csv_auto('risk_product_v1/feature_to_block_leakage_inventory.csv');",
    )
    sources = [modular_source, food_source, inventory_source]

    cards = [
        {
            "id": "r1_card",
            "dataset": "headline",
            "sourceId": "modular_validation",
            "description": "Behavior-only development ranking; current user-facing result must abstain.",
            "metrics": [{"label": "R1 ROC-AUC", "field": "r1_auc", "format": "number"}],
        },
        {
            "id": "r2_card",
            "dataset": "headline",
            "sourceId": "modular_validation",
            "description": "Behavior plus age and sex; threshold policy remains unresolved.",
            "metrics": [
                {"label": "R2 ROC-AUC", "field": "r2_auc", "format": "number"},
                {"label": "vs R1", "field": "r2_delta", "format": "number", "signed": True},
            ],
        },
        {
            "id": "r3_card",
            "dataset": "headline",
            "sourceId": "modular_validation",
            "description": "BMI is useful but outcome-adjacent and remains a separate audited tier.",
            "metrics": [
                {"label": "R3 ROC-AUC", "field": "r3_auc", "format": "number"},
                {"label": "vs R2", "field": "r3_delta", "format": "number", "signed": True},
            ],
        },
        {
            "id": "food_card",
            "dataset": "headline",
            "sourceId": "food_validation",
            "description": "Eight broad food patterns improved recommendation coverage, not predictive ranking.",
            "metrics": [
                {"label": "Food AUC delta", "field": "food_auc_delta", "format": "number", "signed": True}
            ],
        },
    ]

    charts = [
        {
            "id": "tier_auc_chart",
            "title": "M1 ROC-AUC by supported information tier",
            "subtitle": "R4 is a separate complete-measurement task and cohort.",
            "type": "bar",
            "intent": "comparison",
            "question": "How does development discrimination differ by available information tier?",
            "rationale": "Bars provide a compact comparison across six discrete model tasks.",
            "dataset": "tier_evidence",
            "sourceId": "modular_validation",
            "encodings": {
                "x": {"field": "tier_label", "type": "ordinal", "label": "Information tier"},
                "y": {"field": "roc_auc", "type": "quantitative", "label": "ROC-AUC", "format": "number"},
                "tooltip": [
                    {"field": "n", "type": "quantitative", "label": "Participants"},
                    {"field": "prevalence", "type": "quantitative", "label": "Positive prevalence", "format": "percent"},
                    {"field": "lower_95", "type": "quantitative", "label": "95% lower"},
                    {"field": "upper_95", "type": "quantitative", "label": "95% upper"},
                    {"field": "brier", "type": "quantitative", "label": "Brier"},
                ],
            },
            "layout": "full",
        },
        {
            "id": "architecture_chart",
            "title": "ROC-AUC by architecture and ordinary risk tier",
            "subtitle": "M1 was strongest at R1, R2, and R3.",
            "type": "bar",
            "intent": "comparison",
            "question": "Do missing-aware or late-fusion designs outperform tier-specific models?",
            "rationale": "Grouped bars compare three architectures within each of three aligned tiers.",
            "combinationRationale": "Color identifies architecture, a second categorical dimension beyond tier.",
            "dataset": "architecture",
            "sourceId": "modular_validation",
            "encodings": {
                "x": {"field": "tier_label", "type": "ordinal", "label": "Risk tier"},
                "y": {"field": "roc_auc", "type": "quantitative", "label": "ROC-AUC"},
                "color": {"field": "architecture_label", "type": "nominal", "label": "Architecture"},
                "tooltip": [
                    {"field": "n", "type": "quantitative", "label": "Participants"},
                    {"field": "pr_auc", "type": "quantitative", "label": "PR-AUC"},
                    {"field": "brier", "type": "quantitative", "label": "Brier"},
                ],
            },
            "layout": "full",
        },
        {
            "id": "age_chart",
            "title": "M1 ROC-AUC by age group and information tier",
            "subtitle": "Ranking improves with BMI, but operating thresholds still require separate review.",
            "type": "bar",
            "intent": "comparison",
            "question": "Do aggregate tier gains persist across predefined age groups?",
            "rationale": "Grouped bars expose age-specific ranking differences within each information tier.",
            "combinationRationale": "Color identifies risk tier within each age-group category.",
            "dataset": "age_subgroups",
            "sourceId": "modular_validation",
            "encodings": {
                "x": {"field": "age_group", "type": "ordinal", "label": "Age group"},
                "y": {"field": "roc_auc", "type": "quantitative", "label": "ROC-AUC"},
                "color": {"field": "tier_label", "type": "nominal", "label": "Risk tier"},
                "tooltip": [
                    {"field": "n", "type": "quantitative", "label": "Participants"},
                    {"field": "prevalence", "type": "quantitative", "label": "Positive prevalence", "format": "percent"},
                    {"field": "recall", "type": "quantitative", "label": "Recall at 0.50"},
                    {"field": "specificity", "type": "quantitative", "label": "Specificity at 0.50"},
                ],
            },
            "layout": "full",
        },
        {
            "id": "food_chart",
            "title": "Food-pattern feasibility ROC-AUC",
            "subtitle": "The paired 95% interval for improvement includes zero.",
            "type": "bar",
            "intent": "comparison",
            "question": "Do eight broad FPED food-pattern fields improve prediction over behavior alone?",
            "rationale": "Two bars directly compare the fixed baseline and enhanced models.",
            "dataset": "food_metrics",
            "sourceId": "food_validation",
            "encodings": {
                "x": {"field": "model_label", "type": "ordinal", "label": "Feature set"},
                "y": {"field": "roc_auc", "type": "quantitative", "label": "ROC-AUC"},
                "tooltip": [
                    {"field": "n", "type": "quantitative", "label": "Participants"},
                    {"field": "pr_auc", "type": "quantitative", "label": "PR-AUC"},
                    {"field": "brier", "type": "quantitative", "label": "Brier"},
                    {"field": "ece_10bin", "type": "quantitative", "label": "ECE"},
                ],
            },
            "layout": "full",
        },
    ]

    tables = [
        {
            "id": "tier_table",
            "title": "Exact M1 development metrics",
            "subtitle": "Frozen training participants; leave-one-cycle-out predictions.",
            "dataset": "tier_evidence",
            "sourceId": "modular_validation",
            "defaultSort": {"field": "roc_auc", "direction": "desc"},
            "density": "spacious",
            "layout": "full",
            "columns": [
                {"field": "tier_label", "label": "Tier", "type": "text"},
                {"field": "n", "label": "n", "format": "number"},
                {"field": "prevalence", "label": "Positive %", "format": "percent"},
                {"field": "roc_auc", "label": "ROC-AUC", "format": "number"},
                {"field": "pr_auc", "label": "PR-AUC", "format": "number"},
                {"field": "brier", "label": "Brier", "format": "number"},
                {"field": "recall", "label": "Recall @ 0.50", "format": "percent"},
                {"field": "specificity", "label": "Specificity @ 0.50", "format": "percent"},
            ],
        },
        {
            "id": "decision_table",
            "title": "Implementation decisions and approval state",
            "subtitle": "Items that determine the next product iteration.",
            "dataset": "decisions",
            "sourceId": "block_inventory",
            "defaultSort": {"field": "decision", "direction": "asc"},
            "density": "spacious",
            "layout": "full",
            "columns": [
                {"field": "decision", "label": "Decision", "type": "text"},
                {"field": "recommendation", "label": "Recommendation", "type": "text"},
                {"field": "status", "label": "Status", "type": "text"},
            ],
        },
    ]

    blocks = [
        {"id": "title", "type": "markdown", "body": "# Modular Metabolic Risk Product"},
        {
            "id": "technical_summary",
            "type": "markdown",
            "body": "## Technical Summary\n\nUse **M1 tier-specific models** for the course prototype. R1 behavior-only remains **INCONCLUSIVE**. R2 adds useful ranking from age/sex, and R3 adds substantial ranking from separately audited BMI. R4 is a different measurement-completion task, and R5 stays rule-based. No exact disease probability or product threshold is supported. The official one-cycle food experiment improved recommendation coverage but not prediction.",
        },
        {"id": "headline_metrics", "type": "metric-strip", "cardIds": ["r1_card", "r2_card", "r3_card", "food_card"]},
        {
            "id": "definitions",
            "type": "markdown",
            "body": "## What Was Compared\n\nThe development cohort contains 9,478 frozen training participants across three NHANES cycles. R1–R3 use the unchanged generalized project label. R4 uses 5,048 participants with all five components observed and asks whether partial measurements can support completion of that status. R5 applies the transparent 3-of-5 rule. All new design comparisons exclude the legacy holdout.",
            "sourceId": "block_inventory",
        },
        {
            "id": "tier_finding",
            "type": "markdown",
            "body": "## More Information Helps, but Tier Meaning Matters\n\nR1 ranks only modestly and misses most positives at the descriptive 0.50 threshold. R2 and R3 improve ranking, but age/sex and BMI cannot become behavior advice. R4 uses direct target components and must be described as measurement-supported screening rather than future-risk prediction.",
        },
        {"id": "tier_chart_block", "type": "chart", "chartId": "tier_auc_chart", "layout": "full"},
        {"id": "tier_table_block", "type": "table", "tableId": "tier_table", "layout": "full"},
        {
            "id": "architecture_finding",
            "type": "markdown",
            "body": "## M1 Is the Smallest Defensible Architecture\n\nMissing-aware M2 did not improve performance enough to justify missingness-artifact risk. Fixed late-fusion M3 was weaker and adds calibration and maintenance complexity. Under the predeclared clarity rule, M1 wins because it is within 0.01 of the best result at every ordinary tier—and was actually best at all three.",
            "sourceId": "modular_validation",
        },
        {"id": "architecture_chart_block", "type": "chart", "chartId": "architecture_chart", "layout": "full"},
        {
            "id": "subgroup_finding",
            "type": "markdown",
            "body": "## Ranking and Threshold Behavior Are Different\n\nAge-group AUC improves at R3, but the fixed 0.50 threshold behaves unevenly. At R2 it classified no positives among ages 20–39 while recall was 0.700 among ages 60+. This is evidence that a product threshold and fairness policy remain unresolved, not permission to tune against the legacy holdout.",
            "sourceId": "modular_validation",
        },
        {"id": "age_chart_block", "type": "chart", "chartId": "age_chart", "layout": "full"},
        {
            "id": "food_finding",
            "type": "markdown",
            "body": "## Food Patterns Add Explanation Coverage, Not Predictive Gain\n\nOn 2,995 frozen 2017–2018 training participants, ROC-AUC changed from 0.658 to 0.657. The paired difference was −0.001 with 95% interval −0.007 to +0.004. Food rules were available for 99.4% of this cohort, which is useful for observed recommendation content but does not prove causal or health-outcome benefit.",
            "sourceId": "food_validation",
        },
        {"id": "food_chart_block", "type": "chart", "chartId": "food_chart", "layout": "full"},
        {
            "id": "product_guardrails",
            "type": "markdown",
            "body": "## Product Guardrails\n\nThe result screen presents **Risk**, **Why**, and **What to do** together, while code keeps their evidence responsibilities separate. Recommendations use observed gaps and approved rules only. The system never recommends starting alcohol, changing medication, acting on imputed values, or treating protected/context factors as actions. Simulated layout states are labeled as simulated; R1 visibly abstains.",
        },
        {
            "id": "block_boundaries",
            "type": "markdown",
            "body": "## Leakage and Scope Boundaries\n\nBehavior is Block A; age/sex are context-only Block B; BMI is a reviewed outcome-adjacent Block C tier; waist, HbA1c, HDL, and triglycerides are restricted Block D measurements. Blood pressure, medication-aware labels, exact probability calibration, objective PAX, live HealthKit, broad model searches, and repeated legacy-test tuning remain paused.",
            "sourceId": "block_inventory",
        },
        {
            "id": "next_step",
            "type": "markdown",
            "body": "## Recommended Next Step\n\nApprove or revise the tier contracts, then freeze an M1 prototype specification. Predefine abstention, threshold, calibration, and subgroup requirements before examining any new outcome data. Evaluate the locked specification once on a genuinely new cohort or predeclared future NHANES cycle. Until then, show qualitative experimental screening language rather than an exact personal probability.",
        },
        {"id": "decision_table_block", "type": "table", "tableId": "decision_table", "layout": "full"},
        {
            "id": "confidence",
            "type": "markdown",
            "body": "## Confidence and Limitations\n\nConfidence is high that the current runs avoided the legacy holdout, that direct target fields remain separated, that M1 is the clearest tested architecture, and that food patterns did not add one-cycle discrimination. Confidence is moderate for development tier gains. Confidence is low for deployment thresholds, exact probabilities, causal recommendations, clinical safety, and future-user fairness.",
        },
    ]

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "version": 1,
        "surface": "report",
        "title": "Modular Metabolic Risk Product",
        "description": "Development-only feasibility evidence, product boundaries, and implementation decision for the Wealth of Health and Nutrition course project.",
        "generatedAt": generated_at,
        "sources": sources,
        "cards": cards,
        "charts": charts,
        "tables": tables,
        "blocks": blocks,
    }
    snapshot = {
        "version": 1,
        "generatedAt": generated_at,
        "status": "ready",
        "datasets": {
            "headline": _records(headline),
            "tier_evidence": _records(tier_evidence),
            "architecture": _records(architecture),
            "age_subgroups": _records(age),
            "tier_increments": _records(increment),
            "food_metrics": _records(food),
            "decisions": _records(decisions),
        },
    }
    return {"surface": "report", "manifest": manifest, "snapshot": snapshot, "sources": sources}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build(args.artifact_root), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
