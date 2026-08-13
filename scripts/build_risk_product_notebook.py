#!/usr/bin/env python3
"""Build the reproducible review notebook for modular risk-product feasibility."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


def markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    nb["cells"] = [
        markdown(
            """
# Modular Metabolic Risk Product — Reproducible Feasibility Review

This notebook is the runnable companion to `reports/risk_product/risk_product_decision_report_v1.md`.

It does **not** retune a model or open the legacy holdout. It reads the versioned development artifacts produced by the audited scripts and recreates the key evidence used for the product decision.

**Current recommendation:** use the clear M1 tier-specific architecture for a course prototype; keep R1 behavior-only `INCONCLUSIVE`; treat R4 as measurement-completion support; keep exact probability and product thresholds blocked.
            """
        ),
        markdown(
            """
## 1. Configuration and artifact contract

Set `RISK_PRODUCT_ARTIFACT_ROOT` when the versioned outputs are stored elsewhere. In Colab, mount Drive first and point this variable to the copied `risk_product_v1` folder. The notebook fails loudly when a required evidence file is missing.
            """
        ),
        code(
            """
from pathlib import Path
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

ARTIFACT_ROOT = Path(os.environ.get(
    "RISK_PRODUCT_ARTIFACT_ROOT",
    "local_artifacts/risk_product_v1",
))
MODULAR_DIR = ARTIFACT_ROOT / "modular_risk"
FOOD_DIR = ARTIFACT_ROOT / "food_pattern"

required = [
    ARTIFACT_ROOT / "cohort_summary.json",
    ARTIFACT_ROOT / "feature_to_block_leakage_inventory.csv",
    MODULAR_DIR / "tier_metric_summary.csv",
    MODULAR_DIR / "tier_metric_intervals.csv",
    MODULAR_DIR / "tier_incremental_auc_deltas.csv",
    MODULAR_DIR / "tier_subgroup_metrics.csv",
    MODULAR_DIR / "modular_risk_run_manifest.json",
    FOOD_DIR / "food_pattern_metric_summary.csv",
    FOOD_DIR / "food_pattern_incremental_bootstrap.csv",
    FOOD_DIR / "food_pattern_run_manifest.json",
]
missing = [str(path) for path in required if not path.exists()]
assert not missing, "Missing required risk-product artifacts:" + chr(10) + chr(10).join(missing)

print(f"Artifact root: {ARTIFACT_ROOT}")
print(f"Required files present: {len(required)} / {len(required)}")
            """
        ),
        markdown(
            """
## 2. Cohort and leakage boundaries

The source clean table is larger than the modeling cohort. Every result below is restricted to the pre-existing frozen training UIDs. Direct target components are not mixed into R1–R3; BMI is retained only as a separately audited R3 body-information tier.
            """
        ),
        code(
            """
cohort = json.loads((ARTIFACT_ROOT / "cohort_summary.json").read_text())
cohort_table = pd.DataFrame({
    "Item": [
        "Frozen training participants",
        "Generalized positives",
        "Generalized prevalence",
        "BMI observed",
        "Complete five-component cases",
        "Strict complete-case positives",
    ],
    "Value": [
        cohort["training_n"],
        cohort["training_positive_n"],
        cohort["training_positive_prevalence"],
        cohort["bmi_observed_n"],
        cohort["complete_five_component_n"],
        cohort["complete_five_component_positive_n"],
    ],
})
display(cohort_table)

inventory = pd.read_csv(ARTIFACT_ROOT / "feature_to_block_leakage_inventory.csv")
block_summary = (
    inventory.groupby(["data_block", "leakage_classification", "candidate_product_tier"], dropna=False)
    .agg(feature_n=("feature_name", "size"), mean_missing_rate=("missing_rate", "mean"))
    .reset_index()
)
display(block_summary)
            """
        ),
        markdown(
            """
## 3. R1–R5 and M1–M3 definitions

- **R1:** behavior-only screening signal.
- **R2:** behavior plus age/sex context; context cannot become an action.
- **R3:** R2 plus reviewed BMI; separate body tier.
- **R4:** partial clinical measurement-completion support among complete-five-component cases.
- **R5:** transparent 3-of-5 rule when all measurements are supplied.

M1 fits a separate pipeline for each tier. M2 is missingness-aware. M3 combines separately estimated module scores with a fixed late-fusion rule. All feasibility models use fold-fitted preprocessing and leave one NHANES cycle out at a time.
            """
        ),
        code(
            """
manifest = json.loads((MODULAR_DIR / "modular_risk_run_manifest.json").read_text())
display(pd.DataFrame({
    "Contract": ["Target", "Validation", "Legacy holdout loaded", "Algorithm", "C", "Threshold"],
    "Value": [
        manifest["target"]["R1_R3"],
        manifest["validation"]["design"],
        manifest["validation"]["legacy_holdout_loaded"],
        manifest["model"]["algorithm"],
        manifest["model"]["C"],
        manifest["validation"]["threshold"],
    ],
}))
            """
        ),
        markdown(
            """
## 4. Tier evidence and uncertainty

ROC-AUC measures ranking across all thresholds. PR-AUC is more sensitive to the positive-case rate. Brier and ECE describe score calibration. Recall and specificity below use a fixed 0.50 threshold only for diagnosis of operating behavior; this is **not** an approved product threshold.
            """
        ),
        code(
            """
summary = pd.read_csv(MODULAR_DIR / "tier_metric_summary.csv")
intervals = pd.read_csv(MODULAR_DIR / "tier_metric_intervals.csv")
tier_labels = {
    "A_behavior": "R1 Behavior",
    "AB_behavior_context": "R2 + age/sex",
    "ABC_behavior_context_body": "R3 + BMI",
    "D1_waist": "R4-D1 Waist",
    "D2_waist_hba1c": "R4-D2 + HbA1c",
    "D3_waist_hba1c_lipids": "R4-D3 + lipids",
}

m1 = summary[summary["architecture"].eq("M1_tier_specific")].copy()
auc_ci = intervals[
    intervals["architecture"].eq("M1_tier_specific")
    & intervals["metric"].eq("roc_auc")
][["tier", "lower_95", "upper_95"]]
m1 = m1.merge(auc_ci, on="tier", validate="one_to_one")
m1["tier_label"] = m1["tier"].map(tier_labels)

display(m1[[
    "tier_label", "n", "positives", "prevalence", "roc_auc", "lower_95", "upper_95",
    "pr_auc", "brier", "ece_10bin", "recall", "specificity", "f1",
]].round(3))

x = np.arange(len(m1))
y = m1["roc_auc"].to_numpy()
errors = np.vstack([y - m1["lower_95"], m1["upper_95"] - y])
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x, y - 0.5, bottom=0.5, color=["#667085", "#3C78A8", "#2A9D8F", "#E9C46A", "#E9C46A", "#E9C46A"])
ax.errorbar(x, y, yerr=errors, fmt="none", ecolor="#17324D", capsize=4)
ax.axhline(0.5, color="#667085", linestyle="--")
ax.set_ylim(0.5, 0.93)
ax.set_xticks(x, m1["tier_label"], rotation=20, ha="right")
ax.set_ylabel("Cycle-aware development ROC-AUC")
ax.set_title("M1 tier evidence with participant-bootstrap 95% intervals")
ax.grid(axis="y", alpha=0.2)
plt.show()
            """
        ),
        markdown(
            """
### Interpretation

R2 adds information beyond behavior, and R3 adds substantial information beyond R2. R4 values cannot be read as the next steps in one continuous model because R4 changes both the cohort and the task. R1 must abstain rather than force a user-facing risk category.
            """
        ),
        markdown(
            """
## 5. Architecture comparison

Scientific clarity is the decision criterion for the course prototype. A more complex architecture must materially improve the same tier before it can justify added missingness, explanation, calibration, and maintenance risk.
            """
        ),
        code(
            """
ordinary = summary[summary["tier"].isin(list(tier_labels)[:3])].copy()
ordinary["tier_label"] = ordinary["tier"].map(tier_labels)
ordinary["architecture_label"] = ordinary["architecture"].map({
    "M1_tier_specific": "M1 tier-specific",
    "M2_missingness_aware": "M2 missing-aware",
    "M3_fixed_late_fusion": "M3 late fusion",
})
pivot = ordinary.pivot(index="tier_label", columns="architecture_label", values="roc_auc")
display(pivot.round(3))

ax = pivot.loc[["R1 Behavior", "R2 + age/sex", "R3 + BMI"]].plot(
    kind="bar", figsize=(10, 5), color=["#17324D", "#3C78A8", "#E9C46A"]
)
ax.set_ylim(0.5, 0.88)
ax.set_ylabel("Cycle-aware development ROC-AUC")
ax.set_xlabel("")
ax.set_title("Alternative architectures did not beat M1")
ax.axhline(0.5, color="#667085", linestyle="--")
ax.grid(axis="y", alpha=0.2)
plt.xticks(rotation=0)
plt.show()
            """
        ),
        markdown(
            """
## 6. Age-group evidence and threshold warning

AUC evaluates ranking, while recall and specificity describe one threshold. The R2 age result is the clearest warning: age improves aggregate ranking, but 0.50 classifies no positives among ages 20–39 and many more among ages 60+. No subgroup threshold is tuned here.
            """
        ),
        code(
            """
subgroups = pd.read_csv(MODULAR_DIR / "tier_subgroup_metrics.csv")
age = subgroups[
    subgroups["architecture"].eq("M1_tier_specific")
    & subgroups["subgroup_dimension"].eq("age_group")
    & subgroups["tier"].isin(list(tier_labels)[:3])
].copy()
age["tier_label"] = age["tier"].map(tier_labels)
display(age[["tier_label", "subgroup", "n", "prevalence", "roc_auc", "recall", "specificity", "brier", "ece_10bin"]].round(3))

pivot_age = age.pivot(index="subgroup", columns="tier_label", values="roc_auc")
ax = pivot_age.loc[["20-39", "40-59", "60+"]][["R1 Behavior", "R2 + age/sex", "R3 + BMI"]].plot(
    kind="bar", figsize=(10, 5), color=["#667085", "#3C78A8", "#2A9D8F"]
)
ax.set_ylim(0.5, 0.91)
ax.set_ylabel("Development ROC-AUC")
ax.set_xlabel("Age group")
ax.set_title("M1 ranking by age group and tier")
ax.axhline(0.5, color="#667085", linestyle="--")
ax.grid(axis="y", alpha=0.2)
plt.xticks(rotation=0)
plt.show()
            """
        ),
        markdown(
            """
## 7. Official one-cycle food-pattern feasibility

Official CDC Day 1 Individual Foods records were mapped to USDA FPED components. The paired comparison used identical participants, folds, preprocessing, and fixed Random Forest settings. It tests incremental predictive information, not whether a food recommendation improves health.
            """
        ),
        code(
            """
food_metrics = pd.read_csv(FOOD_DIR / "food_pattern_metric_summary.csv")
food_delta = pd.read_csv(FOOD_DIR / "food_pattern_incremental_bootstrap.csv")
display(food_metrics[["model", "n", "prevalence", "roc_auc", "pr_auc", "brier", "ece_10bin", "recall", "specificity"]].round(3))
display(food_delta.round(4))

mapping = json.loads((FOOD_DIR / "food_pattern_mapping_audit.json").read_text())
coverage = json.loads((FOOD_DIR / "food_pattern_recommendation_coverage.json").read_text())
display(pd.DataFrame({
    "Audit": ["Reliable food records", "Mapping rate", "Model cohort", "Food-rule eligible", "Top-two food action"],
    "Value": [
        mapping["reliable_food_record_n"],
        mapping["food_record_mapping_rate"],
        coverage["cohort_n"],
        coverage["food_pattern_rule_eligible_n"],
        coverage["food_pattern_action_visible_in_top_two_n"],
    ],
}))
            """
        ),
        markdown(
            """
### Food decision

ROC-AUC changed from 0.658 to 0.657, and the paired 95% interval includes zero. The correct classification is **recommendation coverage improvement only**. Broad food patterns may supply understandable observed gaps, but they did not improve one-cycle risk ranking and do not prove causal benefit.
            """
        ),
        markdown(
            """
## 8. Product decision and safeguards

The selected product concept presents `Risk`, `Why`, and `What to do` together, while keeping their code paths separate.

- Risk: M1 tier-specific experimental screening; R1 abstains.
- Why: no more than two observed or model-associated reasons, with modifiability and provenance labels.
- What to do: observed behavior gap + approved rule + safety policy + optional priority support.
- Never: alcohol-start advice, medication advice, imputed-value actions, protected-context actions, or causal claims from feature importance.
- Full measurements: use the transparent R5 rule.
- Connected health: schema/interface only; no current integration claim.
            """
        ),
        markdown(
            """
## 9. Reproduction commands

Run these from the repository root after replacing the input paths. Each script writes a versioned output directory and preserves a run manifest.

```bash
PYTHONPATH=. python scripts/audit_risk_data_blocks.py --data /path/nhanes_clean.csv --train-uids /path/train_uids.csv --engineered /path/training_behavior_extensions.csv --output-dir /path/risk_product_v1

PYTHONPATH=. python scripts/run_modular_risk_feasibility.py --data /path/nhanes_clean.csv --train-uids /path/train_uids.csv --engineered /path/training_behavior_extensions.csv --output-dir /path/risk_product_v1/modular_risk --bootstrap-replicates 500

PYTHONPATH=.:/path/python_deps python scripts/run_food_pattern_feasibility.py --data /path/nhanes_clean.csv --train-uids /path/train_uids.csv --engineered /path/training_behavior_extensions.csv --individual-foods /path/DR1IFF_J.xpt --fped /path/FPED_1718.xls --output-dir /path/risk_product_v1/food_pattern --bootstrap-replicates 500
```
            """
        ),
        markdown(
            """
## 10. What remains blocked

No product threshold, exact personal probability, or calibration policy has been approved. Blood-pressure and medication decisions remain unresolved. The next defensible modeling step is to freeze the M1 tier contracts and predeclare evaluation requirements before using a genuinely new cohort or future cycle.
            """
        ),
    ]
    return nb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), args.output)


if __name__ == "__main__":
    main()
