"""Build the reader-facing feature-ablation audit notebook with nbformat."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}

    cells = [
        nbf.v4.new_markdown_cell(
            "# Training-Only Random Forest Feature Ablation\n\n"
            "## tl;dr\n\n"
            "- The four-feature behavior extension increased participant-level "
            "training-only OOF ROC-AUC from **0.593 to 0.646**.\n"
            "- The paired AUC gain was **0.053** (participant-bootstrap 95% "
            "interval **0.045–0.062**) and appeared in all 15 paired folds.\n"
            "- Vigorous recreational activity produced most of the incremental "
            "behavior signal; alcohol added a smaller improvement.\n"
            "- Adding age/sex raised overall AUC to **0.724**, but the selected "
            "global threshold created a **0.922 age recall gap**.\n"
            "- Adding BMI raised AUC to **0.843**, but this is a proxy/ceiling "
            "analysis because BMI is closely related to the waist component.\n"
            "- Recommendation: keep the already-tested RF unchanged, and build "
            "the behavior-extended set as a separately versioned candidate for "
            "evaluation on new untouched data."
        ),
        nbf.v4.new_markdown_cell(
            "## Context & Methods\n\n"
            "### Key Assumptions\n\n"
            "This experiment uses only the 9,478 frozen training participants. "
            "The frozen test UID file and test metrics are not loaded. Every "
            "feature set uses the same 5-fold × 3-repeat stratified folds, the "
            "same median-imputation pipeline, and the same previously selected "
            "Random Forest parameters. The primary comparison is paired "
            "training-only ROC-AUC; threshold-specific metrics are secondary."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import os\n"
            "import json\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "RUN_ROOT = Path(os.environ.get('WOHN_MODELING_RUN', 'local_artifacts')) / 'feature_ablation'\n"
            "DRIVER_ROOT = RUN_ROOT / 'drivers'\n"
            "LEAN_ROOT = RUN_ROOT / 'lean'\n"
            "assert RUN_ROOT.exists(), RUN_ROOT\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "COLORS = {'Behavior core': '#506784', 'Behavior extended': '#247BA0', "
            "'Context + age/sex': '#F2A541', 'BMI proxy': '#9B5DE5'}"
        ),
        nbf.v4.new_markdown_cell(
            "## Data\n\n"
            "The cohort is identical for every comparison: 9,478 adults, "
            "including 3,250 positive metabolic-syndrome labels (34.3%). "
            "Averaging each participant's three held-out predictions produces "
            "one comparable OOF score per participant and feature set."
        ),
        nbf.v4.new_code_cell(
            "summary = pd.read_csv(RUN_ROOT / 'feature_ablation_summary.csv')\n"
            "metrics = pd.read_csv(RUN_ROOT / 'participant_metrics.csv')\n"
            "deltas = pd.read_csv(RUN_ROOT / 'paired_bootstrap_deltas.csv')\n"
            "fold_deltas = pd.read_csv(RUN_ROOT / 'paired_fold_deltas.csv')\n"
            "thresholds = pd.read_csv(RUN_ROOT / 'selected_oof_thresholds.csv')\n"
            "age_threshold = pd.read_csv(RUN_ROOT / 'thresholded_age_metrics.csv')\n"
            "strict_metrics = pd.read_csv(RUN_ROOT / 'strict_cohort_metrics.csv')\n"
            "driver_summary = pd.read_csv(DRIVER_ROOT / 'driver_summary.csv')\n"
            "decision = json.loads((RUN_ROOT / 'decision_summary.json').read_text())\n"
            "pd.DataFrame({\n"
            "    'training_n': [decision.get('training_n', 9478)],\n"
            "    'frozen_test_status': [decision['frozen_test_status']],\n"
            "})"
        ),
        nbf.v4.new_markdown_cell(
            "## Results\n\n"
            "### Behavior-only extension improves ranking without BMI or "
            "demographic predictors\n\n"
            "The chart compares participant-level OOF discrimination and "
            "precision-recall performance. Age/sex and BMI results are shown "
            "as separate model definitions, not as interchangeable upgrades."
        ),
        nbf.v4.new_code_cell(
            "label_map = {\n"
            "    'behavior_core': 'Behavior core',\n"
            "    'behavior_extended': 'Behavior extended',\n"
            "    'behavior_extended_age_sex': 'Context + age/sex',\n"
            "    'behavior_extended_age_sex_bmi_proxy': 'BMI proxy',\n"
            "}\n"
            "overall = metrics[(metrics.subgroup == 'overall') & "
            "(metrics.feature_set.isin(label_map))].copy()\n"
            "overall['model'] = overall.feature_set.map(label_map)\n"
            "plot = overall.set_index('model')[['roc_auc', 'pr_auc']].loc["
            "list(label_map.values())]\n"
            "ax = plot.plot(kind='bar', figsize=(10, 5), color=['#247BA0', '#F2A541'])\n"
            "ax.set_ylim(0, 0.9)\n"
            "ax.set_ylabel('Training-only OOF score')\n"
            "ax.set_xlabel('')\n"
            "ax.set_title('Training-only ROC-AUC and PR-AUC by feature set')\n"
            "ax.legend(['ROC-AUC', 'PR-AUC'], frameon=False)\n"
            "ax.tick_params(axis='x', rotation=0)\n"
            "for container in ax.containers:\n"
            "    ax.bar_label(container, fmt='%.3f', padding=3)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "overall[['model','roc_auc','pr_auc','brier','balanced_accuracy',"
            "'precision','recall','specificity','f1']]"
        ),
        nbf.v4.new_markdown_cell(
            "### The behavior extension's gain is consistent across paired folds\n\n"
            "The interval below comes from paired participant bootstrap samples. "
            "It measures the candidate-minus-core difference using the same "
            "participants, not two unrelated CV runs."
        ),
        nbf.v4.new_code_cell(
            "auc_delta = deltas[(deltas.candidate == 'behavior_extended') & "
            "(deltas.metric == 'roc_auc')].copy()\n"
            "x = auc_delta.delta.to_numpy()\n"
            "err = np.vstack([x - auc_delta.lower_95.to_numpy(), "
            "auc_delta.upper_95.to_numpy() - x])\n"
            "fig, ax = plt.subplots(figsize=(8, 2.8))\n"
            "ax.errorbar(x, [0], xerr=err, fmt='o', color='#247BA0', "
            "ecolor='#506784', capsize=6)\n"
            "ax.axvline(0, color='#333333', linewidth=1)\n"
            "ax.set_yticks([0], ['Behavior extended − core'])\n"
            "ax.set_xlabel('Paired ROC-AUC difference')\n"
            "ax.set_title('Behavior-extension ROC-AUC gain with 95% bootstrap interval')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "fold_deltas[fold_deltas.candidate == 'behavior_extended']"
        ),
        nbf.v4.new_markdown_cell(
            "### Vigorous activity is the main added behavior driver\n\n"
            "Each row adds one variable to the same 11-feature core. The full "
            "extended set is also shown. This is an incremental predictive "
            "comparison, not a causal claim about changing behavior."
        ),
        nbf.v4.new_code_cell(
            "driver_order = [\n"
            "    'behavior_core', 'core_plus_sleep', 'core_plus_smoking',\n"
            "    'core_plus_alcohol', 'core_plus_vigorous', 'behavior_extended'\n"
            "]\n"
            "driver_labels = {\n"
            "    'behavior_core':'Core', 'core_plus_sleep':'+ Sleep',\n"
            "    'core_plus_smoking':'+ Smoking history',\n"
            "    'core_plus_alcohol':'+ Alcohol',\n"
            "    'core_plus_vigorous':'+ Vigorous activity',\n"
            "    'behavior_extended':'All four added behaviors',\n"
            "}\n"
            "driver = driver_summary.set_index('feature_set').loc[driver_order].copy()\n"
            "driver['label'] = [driver_labels[x] for x in driver.index]\n"
            "driver = driver.sort_values('roc_auc_mean')\n"
            "fig, ax = plt.subplots(figsize=(9, 5))\n"
            "bars = ax.barh(driver.label, driver.roc_auc_mean, color='#247BA0')\n"
            "ax.set_xlim(0.55, 0.67)\n"
            "ax.set_xlabel('Mean repeated-CV ROC-AUC (focused axis)')\n"
            "ax.set_title('Incremental behavior-feature comparison')\n"
            "ax.bar_label(bars, fmt='%.3f', padding=3)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "driver[['label','roc_auc_mean','pr_auc_mean','brier_mean']]"
        ),
        nbf.v4.new_markdown_cell(
            "### Age/sex improves overall ranking but creates an unsafe global "
            "threshold pattern\n\n"
            "Within-age ROC-AUC improves, but the model also learns the large "
            "prevalence difference across ages. At its globally selected OOF "
            "threshold, the context model recalls almost none of the youngest "
            "positive group and almost all of the oldest group. This blocks it "
            "from silently replacing the behavior-only model."
        ),
        nbf.v4.new_code_cell(
            "age_names = ['behavior_core','behavior_extended',"
            "'behavior_extended_age_sex']\n"
            "age_auc = metrics[(metrics.subgroup == 'age_group') & "
            "(metrics.feature_set.isin(age_names))].copy()\n"
            "age_auc['model'] = age_auc.feature_set.map({\n"
            " 'behavior_core':'Behavior core',\n"
            " 'behavior_extended':'Behavior extended',\n"
            " 'behavior_extended_age_sex':'Context + age/sex'})\n"
            "pivot = age_auc.pivot(index='subgroup_value', columns='model', "
            "values='roc_auc').loc[['20-39','40-59','60+']]\n"
            "ax = pivot.plot(kind='bar', figsize=(10, 5), "
            "color=['#506784','#247BA0','#F2A541'])\n"
            "ax.set_ylim(0.45, 0.72)\n"
            "ax.set_ylabel('Within-age OOF ROC-AUC (focused axis)')\n"
            "ax.set_xlabel('Age group')\n"
            "ax.set_title('Within-age training-only ROC-AUC')\n"
            "ax.tick_params(axis='x', rotation=0)\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "recall = age_threshold[age_threshold.feature_set.isin("
            "['behavior_extended','behavior_extended_age_sex'])].pivot("
            "index='subgroup_value',columns='feature_set',values='recall').loc["
            "['20-39','40-59','60+']]\n"
            "recall.columns = ['Behavior extended','Context + age/sex']\n"
            "recall"
        ),
        nbf.v4.new_markdown_cell(
            "### Strict-label sensitivity preserves the same ordering\n\n"
            "On training participants with all five target components observed, "
            "the behavior extension still improves OOF AUC. This reduces—but "
            "does not eliminate—the concern that the gain exists only because "
            "of recovered-label cohort composition."
        ),
        nbf.v4.new_code_cell(
            "strict_metrics[['feature_set','n','positive_n','roc_auc','pr_auc',"
            "'brier']].sort_values('roc_auc',ascending=False)"
        ),
        nbf.v4.new_markdown_cell(
            "## Takeaways\n\n"
            "1. **Advance, do not overwrite:** the behavior-extended RF is a "
            "credible next candidate because its paired training-only gain is "
            "material and present across age groups and all paired folds.\n"
            "2. **Keep the current tested model official:** the frozen test was "
            "already opened before this post-hoc feature experiment. A new "
            "untouched cycle or cohort is required for a clean replacement "
            "claim.\n"
            "3. **Do not promote the BMI result:** it measures the ceiling from "
            "a close proxy for one target component, not a fair improvement to "
            "the lifestyle-only task.\n"
            "4. **Keep age/sex separate:** the context model has stronger overall "
            "ranking but unacceptable age-dependent behavior under one global "
            "threshold.\n"
            "5. **For the demo:** use the behavior-extended model only as a "
            "research signal and keep recommendations transparent and rules-first."
        ),
    ]
    notebook["cells"] = cells
    nbf.write(notebook, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
