#!/usr/bin/env python3
"""Build the local course-release visualization package from locked artifacts.

This script is deliberately read-only with respect to all v1/v2/v3 analysis
artifacts.  It writes only final-project figures and their manifest/gallery.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve


REPO = Path(__file__).resolve().parents[1]
RUN_ROOT = Path(
    os.environ.get(
        "WOHN_MODELING_RUN",
        "local_artifacts",
    )
)
V3 = RUN_ROOT / "risk_product_v3"
STORY = REPO / "figures" / "story"
TECH = REPO / "figures" / "technical" / "validation"
PRODUCT = REPO / "figures" / "product"
REPORT = REPO / "reports" / "final_project"
for folder in (STORY, TECH, PRODUCT, REPORT):
    folder.mkdir(parents=True, exist_ok=True)

BLUE = "#176B87"
GOLD = "#E5A823"
ORANGE = "#D96C2F"
OLIVE = "#778A35"
PINK = "#B4557A"
DARK = "#24313A"
MUTED = "#66727C"
LIGHT = "#EEF3F5"
WHITE = "#FFFFFF"
PALETTE = [BLUE, GOLD, ORANGE, OLIVE, PINK]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 15,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "axes.edgecolor": "#C9D3D9",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

manifest: list[dict[str, str]] = []


def save(
    fig: plt.Figure,
    path: Path,
    *,
    figure_id: str,
    title: str,
    question: str,
    audience: str,
    source: str,
    cohort: str,
    tier: str,
    validation: str,
    metric: str,
    chart_type: str,
    interpretation: str,
    limitation: str,
    walkthrough: str,
    github: str,
    slide: str,
) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    manifest.append(
        {
            "figure_id": figure_id,
            "title": title,
            "question_answered": question,
            "audience": audience,
            "source_artifact": source,
            "data_cohort": cohort,
            "model_tier": tier,
            "validation_type": validation,
            "metric": metric,
            "chart_type": chart_type,
            "key_interpretation": interpretation,
            "limitation": limitation,
            "walkthrough_section": walkthrough,
            "github_section": github,
            "later_presentation_slide_candidate": slide,
            "generation_script": "scripts/build_course_release_figures.py",
            "output_path": str(path.relative_to(REPO)),
        }
    )


def title(ax, headline: str, subtitle: str) -> None:
    ax.set_title(headline, loc="left", fontweight="bold", color=DARK, pad=18)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")


def box(ax, x, y, w, h, text, color=BLUE, fc=WHITE, size=10, weight="normal"):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.7, edgecolor=color, facecolor=fc
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=DARK, fontweight=weight, wrap=True)
    return p


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.5, color=color))


def diagram_canvas(figsize=(12, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# 1. Project evolution timeline
fig, ax = diagram_canvas((14, 5.8))
stages = [
    ("Original\nRF → LR", "Behavior-only\nAUC 0.572 / 0.538"),
    ("Expanded\nbehavior RF", "23 features\nlocked test AUC 0.654"),
    ("Food-pattern\nablation", "ΔAUC −0.001\n95% CI crosses 0"),
    ("Outcome\ndecomposition", "5 metabolic\ncomponents"),
    ("Tiered Risk\nEngine", "R1–R5 by\ndata support"),
    ("External-cycle\nvalidation", "Untouched\n2011–2012"),
    ("Product\ntranslation", "Risk separate from\nrecommendations"),
]
xs = np.linspace(0.07, 0.93, len(stages))
ax.plot([xs[0], xs[-1]], [0.47, 0.47], color="#B8C5CB", lw=3, zorder=0)
for i, (head, note) in enumerate(stages):
    ax.scatter(xs[i], 0.47, s=300, color=PALETTE[i % len(PALETTE)], edgecolor=WHITE, lw=2, zorder=3)
    ax.text(xs[i], 0.65 if i % 2 == 0 else 0.24, head, ha="center", va="center",
            fontsize=11, fontweight="bold", color=DARK)
    ax.text(xs[i], 0.82 if i % 2 == 0 else 0.08, note, ha="center", va="center",
            fontsize=8.5, color=MUTED)
ax.text(0.02, 0.96, "How the project question evolved", fontsize=16, fontweight="bold", color=DARK, va="top")
ax.text(0.02, 0.90, "Each result changed the next question; no later stage erases the earlier negative findings.", fontsize=9, color=MUTED, va="top")
save(fig, STORY / "project_evolution_timeline.png", figure_id="S01", title="Project evolution timeline",
     question="How did the research move from behavior prediction to a responsible product?", audience="general",
     source="reports/final_project/PROJECT_EVOLUTION_TABLE.csv", cohort="multiple documented cohorts", tier="all",
     validation="historical, development, external-cycle", metric="ROC-AUC and design decisions", chart_type="annotated timeline",
     interpretation="Limited behavior-only prediction led to information tiers, external validation, and separate recommendations.",
     limitation="Stages use different cohorts and are not a single head-to-head experiment.", walkthrough="Chapters 3–16", github="Project evolution", slide="yes")

# 2. Data block architecture
fig, ax = diagram_canvas((13, 6))
blocks = [
    (0.03, "Behavior", "activity • diet • sleep\nsmoking • alcohol", OLIVE, "actionable / self-report"),
    (0.23, "Context", "age • recorded sex\ncycle context", BLUE, "not an action"),
    (0.43, "Body", "BMI • waist", GOLD, "outcome-adjacent"),
    (0.63, "Clinical", "HbA1c • HDL • TG\nBP components", ORANGE, "direct target evidence"),
    (0.83, "Future tracking", "weekly behavior\nmeasurements", PINK, "not validated"),
]
for x, head, body, color, tag in blocks:
    box(ax, x, 0.37, 0.15, 0.30, f"{head}\n\n{body}\n\n{tag}", color=color, fc=WHITE, size=9.5, weight="normal")
    if x < 0.8:
        arrow(ax, x + 0.15, 0.52, x + 0.19, 0.52)
ax.text(0.03, 0.92, "What information enters each project layer?", fontsize=16, fontweight="bold", color=DARK)
ax.text(0.03, 0.84, "More information can strengthen assessment, but actionability and predictive value are different properties.", fontsize=9, color=MUTED)
save(fig, STORY / "data_block_architecture.png", figure_id="S02", title="Data-block architecture",
     question="Which inputs are actionable, contextual, outcome-adjacent, or direct target evidence?", audience="general and technical",
     source="reports/final_project/INPUT_QUESTIONNAIRE_METHOD.md", cohort="NHANES development and external cycles", tier="R1–R5",
     validation="design diagram", metric="not applicable", chart_type="architecture diagram",
     interpretation="Risk assessment may use richer information; recommendations use only observed actionable gaps.",
     limitation="Future longitudinal inputs are a concept and are not scored by the locked model.", walkthrough="Chapters 2, 9, 10", github="Data and target", slide="yes")

# 3. Target components
fig, ax = diagram_canvas((12, 6))
components = [("Waist", 0.12, 0.68), ("Blood pressure", 0.39, 0.78), ("HDL", 0.68, 0.68),
              ("Triglycerides", 0.20, 0.26), ("HbA1c proxy", 0.62, 0.26)]
for i, (lab, x, y) in enumerate(components):
    box(ax, x, y, 0.20, 0.14, lab, color=PALETTE[i], fc=WHITE, size=11, weight="bold")
    arrow(ax, x + 0.10, y - 0.01 if y > .5 else y + .15, 0.50, 0.53 if y > .5 else 0.47)
box(ax, 0.39, 0.42, 0.22, 0.16, "Project-defined status\n≥ 3 of 5 components", color=DARK, fc=LIGHT, size=11, weight="bold")
ax.text(0.03, 0.94, "How the project-defined target is constructed", fontsize=16, fontweight="bold", color=DARK)
ax.text(0.03, 0.87, "HbA1c is a pragmatic proxy for the glycemic component; this is not a clinical diagnosis.", fontsize=9, color=MUTED)
save(fig, STORY / "target_components.png", figure_id="S03", title="Target-component diagram",
     question="What does the project label represent?", audience="general", source="src/target.py; reports/risk_product/modeling_methodology_v3.md",
     cohort="eligible NHANES adults", tier="target", validation="definition audit", metric="three-of-five rule", chart_type="component diagram",
     interpretation="A participant is positive when at least three observable components are positive.",
     limitation="HbA1c proxy and missing-component recovery differ from a complete clinical workup.", walkthrough="Chapter 2", github="Data and target", slide="yes")

# 4. Cohort and missingness
fig, ax = plt.subplots(figsize=(12, 6.5))
labels = ["Clean adult table", "Supervised label", "Development", "R3 BMI-supported", "Complete 5-component", "Day 2 diet available"]
values = [17057, 11848, 9478, 9425, 5048, 8240]
colors = [BLUE, BLUE, GOLD, GOLD, ORANGE, OLIVE]
y = np.arange(len(labels))
ax.barh(y, values, color=colors, alpha=.9)
for i, v in enumerate(values):
    ax.text(v + 180, i, f"{v:,}", va="center", color=DARK, fontweight="bold")
ax.set_yticks(y, labels)
ax.invert_yaxis(); ax.set_xlim(0, 18500); ax.set_xlabel("Participants")
ax.grid(axis="x", alpha=.2)
title(ax, "Cohort availability is feature-dependent", "Development cycles: 2013–2018. Day 2 diet count is within the 9,478-person development cohort.")
ax.text(0.99, -0.18, "External 2011–2012: adults 5,560; R1/R2 4,123; R3 4,089; R4/R5 2,253",
        transform=ax.transAxes, ha="right", color=MUTED, fontsize=9)
save(fig, STORY / "cohort_missingness.png", figure_id="S04", title="Cohort and missingness",
     question="How many participants support each analysis tier?", audience="general and technical",
     source="reports/risk_product/risk_product_decision_report_v3.md; external cohort manifest", cohort="2013–2018 and external 2011–2012",
     tier="R1–R5", validation="cohort audit", metric="participant count", chart_type="horizontal cohort bars",
     interpretation="The cleaned table is not the same as the eligible cohort for every model.",
     limitation="Counts are not all nested because eligibility depends on required variables.", walkthrough="Chapter 2", github="Data and target", slide="yes")

# 5. Model evolution slope
canon = pd.read_csv(REPORT / "CANONICAL_RESULTS_TABLE.csv")
points = [
    ("Historical RF\n11 behavior", 0.572088, "legacy test"),
    ("Historical LR\n5 selected", 0.538143, "legacy test"),
    ("Expanded RF\n23 behavior", 0.654032, "legacy test"),
    ("R1 behavior", 0.649611, "external"),
    ("R2 +context", 0.714340, "external"),
    ("R3 +body", 0.850312, "external"),
    ("R4-D3\n+measurements", 0.895833, "external"),
]
fig, ax = plt.subplots(figsize=(13, 6.5))
x = np.arange(len(points)); vals = [p[1] for p in points]
ax.plot(x, vals, color=BLUE, lw=2.5, marker="o", ms=9)
for i, (_, v, split) in enumerate(points):
    ax.text(i, v + .018, f"{v:.3f}\n{split}", ha="center", fontsize=8.5, color=DARK)
ax.axhline(.5, color=MUTED, ls="--", lw=1, label="Random ranking reference")
ax.set_xticks(x, [p[0] for p in points]); ax.set_ylim(.45, .95); ax.set_ylabel("ROC-AUC")
ax.grid(axis="y", alpha=.2); ax.legend(frameon=False, loc="lower right")
title(ax, "Discrimination rose as information became richer", "These points span different cohorts and validation designs; the line is a project-evolution narrative, not a causal comparison.")
save(fig, STORY / "model_evolution_slope.png", figure_id="S05", title="Historical-to-current model evolution",
     question="How did headline discrimination change across project stages?", audience="general",
     source="reports/final_project/CANONICAL_RESULTS_TABLE.csv", cohort="legacy test and external 2011–2012", tier="historical, R1–R4",
     validation="mixed; labeled on chart", metric="ROC-AUC", chart_type="annotated slope/timeline",
     interpretation="Behavior-only ranking was limited; context, body, and measurements added useful information.",
     limitation="Metrics are not directly comparable across all stages because cohorts and validation designs differ.", walkthrough="Chapters 4, 5, 10, 13", github="Key findings", slide="yes")

# 6. Information tier staircase
fig, ax = diagram_canvas((13, 6.5))
tiers = [("R1", "Behavior", "Inconclusive", .08, .18), ("R2", "+ age/sex", "Inconclusive", .25, .30),
         ("R3", "+ BMI", "Body-supported", .42, .42), ("R4", "+ partial measures", "Measurement-supported", .59, .54),
         ("R5", "Complete 5 components", "Deterministic rule", .76, .66)]
for i, (t, inp, out, x0, y0) in enumerate(tiers):
    box(ax, x0, y0, .17, .20, f"{t}\n{inp}\n\n{out}", color=PALETTE[i], fc=WHITE, size=9.5, weight="bold")
    if i < len(tiers)-1: arrow(ax, x0 + .17, y0 + .10, tiers[i+1][3]-.01, tiers[i+1][4]+.10)
ax.text(.05, .95, "Information tiers change what the system is allowed to say", fontsize=16, fontweight="bold", color=DARK)
ax.text(.05, .88, "R1/R2 are retained as research results but abstain in the product; R5 is a rule, not a probabilistic model.", fontsize=9, color=MUTED)
save(fig, STORY / "information_tier_staircase.png", figure_id="S06", title="Information-tier staircase",
     question="How does the risk output change with available information?", audience="general",
     source="course_release_v1/locked_artifacts/threshold_policies.json", cohort="tier-eligible participants", tier="R1–R5",
     validation="locked policy design", metric="data support and output eligibility", chart_type="stair-step diagram",
     interpretation="More informative tiers support stronger qualitative assessment; unsupported tiers abstain.",
     limitation="A higher tier does not guarantee correctness for an individual.", walkthrough="Chapter 10", github="Product translation", slide="yes")

# 7. Food ablation
food = pd.read_csv(RUN_ROOT / "risk_product_v1" / "food_pattern" / "food_pattern_metric_summary.csv")
boot = pd.read_csv(RUN_ROOT / "risk_product_v1" / "food_pattern" / "food_pattern_incremental_bootstrap.csv")
fig, ax = plt.subplots(figsize=(9, 6))
names = ["Behavior baseline", "Behavior + food patterns"]
vals = food["roc_auc"].to_numpy()
ax.bar(names, vals, color=[BLUE, GOLD], width=.55)
for i, v in enumerate(vals): ax.text(i, v+.006, f"{v:.3f}", ha="center", fontweight="bold")
ax.set_ylim(.60, .69); ax.set_ylabel("Cross-validated ROC-AUC"); ax.grid(axis="y", alpha=.2)
delta = boot.loc[boot.metric.str.contains("roc_auc"), :].iloc[0]
ax.text(.5, .615, f"ΔAUC = {delta.estimate:+.3f}\n95% bootstrap CI {delta.lower_95:+.3f} to {delta.upper_95:+.3f}",
        ha="center", bbox=dict(boxstyle="round,pad=.5", fc=LIGHT, ec="#C9D3D9"), color=DARK)
title(ax, "Food-pattern features did not add predictive discrimination", "Same 2,995 participants and identical folds; 2017–2018 development subset.")
save(fig, STORY / "food_pattern_negative_result.png", figure_id="S07", title="Food-pattern negative result",
     question="Did mapped food patterns improve behavior-model ROC-AUC?", audience="general and technical",
     source=str((RUN_ROOT / 'risk_product_v1/food_pattern/food_pattern_metric_summary.csv')),
     cohort="2017–2018 development subset n=2,995", tier="behavior RF", validation="identical-fold 5-fold CV",
     metric="ROC-AUC and bootstrap delta", chart_type="comparison bars with interval annotation",
     interpretation="The mapped food domains added no detectable ranking gain in this experiment.",
     limitation="This does not mean diet lacks health relationships or recommendation value.", walkthrough="Chapter 6", github="Diet research", slide="yes")

# 8. Diet-component heatmap: OR centered at 1, supported status marked
assoc = pd.read_csv(V3 / "diet_association" / "association_final_evidence_table.csv")
outcomes = ["overall_metabolic_syndrome", "waist_component", "hba1c_component", "hdl_component", "triglyceride_component", "blood_pressure_component"]
stable = assoc[assoc["evidence_label"].eq("directionally stable")].copy()
top_exposures = (stable.assign(dev=(np.log(stable.odds_ratio_per_sd)).abs())
                 .groupby("exposure")["dev"].max().nlargest(9).index.tolist())
pivot = assoc[assoc.exposure.isin(top_exposures)].pivot(index="exposure", columns="outcome", values="odds_ratio_per_sd").reindex(index=top_exposures, columns=outcomes)
fig, ax = plt.subplots(figsize=(12, 7.5))
im = ax.imshow(np.log(pivot), cmap="PiYG_r", vmin=-.35, vmax=.35, aspect="auto")
for i, exp in enumerate(pivot.index):
    for j, out in enumerate(pivot.columns):
        row = assoc[(assoc.exposure==exp)&(assoc.outcome==out)]
        if row.empty or pd.isna(pivot.iloc[i,j]): continue
        mark = "●" if row.iloc[0].evidence_label == "directionally stable" else ("×" if row.iloc[0].evidence_label == "inconsistent" else "·")
        ax.text(j, i, f"{pivot.iloc[i,j]:.2f}\n{mark}", ha="center", va="center", fontsize=8, color=DARK)
ax.set_xticks(range(len(outcomes)), [o.replace("_component","").replace("overall_metabolic_syndrome","overall").replace("_"," ") for o in outcomes], rotation=25, ha="right")
ax.set_yticks(range(len(pivot.index)), [e.replace("_"," ") for e in pivot.index])
cbar=fig.colorbar(im, ax=ax, shrink=.8); cbar.set_label("log odds ratio per 1 SD (green < 1; pink > 1)")
title(ax, "Diet associations vary by metabolic component", "Cell: odds ratio per 1 SD. ● final table label 'directionally stable'; · other; × inconsistent.")
save(fig, STORY / "diet_component_heatmap.png", figure_id="S08", title="Diet-component association heatmap",
     question="Which dietary exposures show component-specific observational associations?", audience="general and technical",
     source=str(V3 / 'diet_association/association_final_evidence_table.csv'), cohort="complete-case analytic samples by outcome, 2013–2018",
     tier="association study", validation="weighted GLM, FDR, cycle-direction and sensitivity filters",
     metric="odds ratio per exposure SD", chart_type="diverging heatmap with evidence markers",
     interpretation="The overall label can hide different component-specific association patterns.",
     limitation="All 18 stable-labeled rows came from final Model B fits recorded as nonconverged; treat them as exploratory until refit/verified.", walkthrough="Chapters 7–8", github="Diet research", slide="yes with caveat")

# 9 Recommendation logic
fig, ax = diagram_canvas((13, 5.8))
nodes = [("Observed user gap", .03, OLIVE), ("Stable project\nRF signal", .23, BLUE), ("Official\nguideline", .43, GOLD),
         ("Safety + user\nconstraint", .63, ORANGE), ("1 primary + ≤1\nsecondary action", .83, PINK)]
for i,(lab,x0,c) in enumerate(nodes):
    box(ax,x0,.42,.15,.20,lab,color=c,fc=WHITE,size=10,weight="bold")
    if i<len(nodes)-1: arrow(ax,x0+.15,.52,nodes[i+1][1]-.01,.52)
ax.text(.03,.91,"How a recommendation becomes eligible",fontsize=16,fontweight="bold",color=DARK)
ax.text(.03,.83,"Risk estimation and action generation are separate: recommendations require an observed gap and a supported safety-controlled rule.",fontsize=9,color=MUTED)
save(fig, STORY / "recommendation_logic.png", figure_id="S09", title="Recommendation logic",
     question="What evidence and gates produce an action?", audience="general",
     source="src/recommendation_engine_v3.py; reports/final_project/guideline_registry.csv", cohort="development recommendation audit n=9,478",
     tier="Recommendation Engine", validation="coverage and safety-rule tests", metric="eligibility logic", chart_type="decision flow",
     interpretation="No action is produced from an imputed or unobserved user gap.", limitation="Coverage is not proof that an action changes health outcomes.",
     walkthrough="Chapter 14", github="Product translation", slide="yes")

# 10 User journey
fig, ax = diagram_canvas((13, 5.8))
journey=[("Choose mode",.03),("Answer inputs",.22),("Check data\nsupport",.41),("Risk band or\nInconclusive",.60),("Safe actions",.79)]
for i,(lab,x0) in enumerate(journey):
    box(ax,x0,.42,.16,.20,lab,color=PALETTE[i],fc=WHITE,size=10,weight="bold")
    ax.text(x0+.08,.31,str(i+1),ha="center",fontsize=20,color=PALETTE[i],fontweight="bold")
    if i<len(journey)-1: arrow(ax,x0+.16,.52,journey[i+1][1]-.01,.52)
ax.text(.03,.91,"A user journey designed around data support",fontsize=16,fontweight="bold",color=DARK)
ax.text(.03,.83,"The interface may ask for optional body or measurement data, but it can abstain instead of fabricating precision.",fontsize=9,color=MUTED)
save(fig, STORY / "user_journey.png", figure_id="S10", title="User journey",
     question="What happens from first interaction to a responsible result?", audience="product and general",
     source="app/streamlit_app.py; reports/final_project/INPUT_QUESTIONNAIRE_METHOD.md", cohort="synthetic/de-identified/user-entered profiles",
     tier="R1–R5 and Recommendation Engine", validation="product logic", metric="not applicable", chart_type="user-journey flow",
     interpretation="Data support determines the allowed output before recommendation logic runs.", limitation="The local MVP is educational and not deployed.",
     walkthrough="Chapter 15", github="Product translation", slide="yes")

# 11 Research conclusion
fig, ax = diagram_canvas((12, 6.2))
box(ax,.06,.50,.32,.25,"Behavior data\n\nUseful for finding observed gaps\nand prioritizing actions",color=OLIVE,fc=WHITE,size=11,weight="bold")
box(ax,.62,.50,.32,.25,"Richer information\n\nContext + body + measurements\nstrengthen current-status assessment",color=BLUE,fc=WHITE,size=11,weight="bold")
arrow(ax,.39,.625,.60,.625)
box(ax,.34,.17,.32,.17,"Responsible product\nseparates Risk from Recommendation",color=ORANGE,fc=LIGHT,size=11,weight="bold")
arrow(ax,.22,.49,.42,.35); arrow(ax,.78,.49,.58,.35)
ax.text(.05,.94,"The project’s central conclusion",fontsize=16,fontweight="bold",color=DARK)
ax.text(.05,.87,"Predictive strength and actionability are complementary—not interchangeable—design goals.",fontsize=9,color=MUTED)
save(fig, STORY / "research_conclusion.png", figure_id="S12", title="Research conclusion",
     question="What did the full research program teach us?", audience="all",
     source="reports/final_project/CLAIMS_REGISTRY.csv", cohort="multiple documented cohorts", tier="all",
     validation="synthesis", metric="supported claim", chart_type="conclusion architecture",
     interpretation="Behavior supports action; richer information supports assessment; the product keeps these engines separate.",
     limitation="The system is educational current-status screening, not diagnosis or future-risk prediction.", walkthrough="Chapter 17", github="Key findings", slide="yes")

# Supporting concept diagrams referenced in walkthrough
for fid, fname, head, sub, labels in [
    ("S13","original_pipeline.png","The original pipeline","A plausible starting design that did not deliver strong discrimination.",
     ["11 behavior\nfeatures","Random\nForest","5 stable\nfeatures","Logistic\nRegression","Risk +\nactions"]),
    ("S14","calibration_concept.png","Calibration changes score meaning, not ranking","Conceptual illustration: group-average observed frequency should match the score.",
     ["Raw score","Calibration map","Group-aligned\nscore"]),
    ("S15","threshold_abstention.png","Thresholds translate a score into a product policy","Low and High require support; the middle or restricted subgroup can remain Inconclusive.",
     ["LOW","ELEVATED","HIGH","INCONCLUSIVE\nwhen restricted"]),
]:
    fig,ax=diagram_canvas((12,5.2)); xs=np.linspace(.07,.82,len(labels))
    for i,(x0,lab) in enumerate(zip(xs,labels)):
        box(ax,x0,.41,.14,.20,lab,color=PALETTE[i%5],fc=WHITE,size=10,weight="bold")
        if i<len(labels)-1: arrow(ax,x0+.14,.51,xs[i+1]-.01,.51)
    ax.text(.05,.91,head,fontsize=16,fontweight="bold",color=DARK); ax.text(.05,.83,sub,fontsize=9,color=MUTED)
    save(fig, STORY/fname, figure_id=fid, title=head, question=head, audience="beginner",
         source="reports/final_project/PROJECT_WALKTHROUGH.md", cohort="conceptual", tier="conceptual",
         validation="explanatory", metric="not applicable", chart_type="concept diagram", interpretation=sub,
         limitation="Conceptual graphic; real results are shown in technical figures.", walkthrough="Chapters 3, 11, 12", github="Methods", slide="possible")

# Technical source data
external_pred = pd.read_csv(V3 / "external_validation_2011_2012" / "results" / "external_predictions.csv")
external_metrics = pd.read_csv(V3 / "external_validation_2011_2012" / "results" / "external_calibration_metrics.csv")
dev_pred = pd.read_csv(V3 / "risk_engine" / "calibration" / "selected_calibrated_oof_predictions.csv")
cal_bins = pd.read_csv(V3 / "risk_engine" / "calibration" / "calibration_bins.csv")
band_ext = pd.read_csv(V3 / "external_validation_2011_2012" / "results" / "external_band_summary.csv")
sub_ext = pd.read_csv(V3 / "external_validation_2011_2012" / "results" / "external_subgroup_metrics.csv")
tier_map = {"A_behavior":"R1", "AB_behavior_context":"R2", "ABC_behavior_context_body":"R3",
            "D1_waist":"R4-D1", "D2_waist_hba1c":"R4-D2", "D3_waist_hba1c_lipids":"R4-D3"}
eligible = ["ABC_behavior_context_body","D1_waist","D2_waist_hba1c","D3_waist_hba1c_lipids"]

# ROC and PR curves
for kind in ("roc", "pr"):
    fig, ax = plt.subplots(figsize=(8.2, 7))
    for i,t in enumerate(eligible):
        d=external_pred[external_pred.tier.eq(t)].dropna(subset=["y_true","calibrated_score"])
        if kind=="roc":
            xx,yy,_=roc_curve(d.y_true,d.calibrated_score); label=f"{tier_map[t]} (AUC {external_metrics.loc[external_metrics.tier.eq(t),'roc_auc'].iloc[0]:.3f})"
            ax.plot(xx,yy,lw=2,color=PALETTE[i],label=label)
        else:
            yy,xx,_=precision_recall_curve(d.y_true,d.calibrated_score); label=f"{tier_map[t]} (PR-AUC {external_metrics.loc[external_metrics.tier.eq(t),'pr_auc'].iloc[0]:.3f})"
            ax.plot(xx,yy,lw=2,color=PALETTE[i],label=label)
    if kind=="roc":
        ax.plot([0,1],[0,1],ls="--",color=MUTED,lw=1); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        head="External-cycle ROC curves"; q="How well do eligible tiers rank positive above negative participants?"; metric="ROC-AUC"
    else:
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); head="External-cycle precision–recall curves"; q="How does precision change as more positive cases are captured?"; metric="PR-AUC"
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.grid(alpha=.2); ax.legend(frameon=False)
    title(ax,head,"Untouched 2011–2012 cycle; scores from locked v3 bundles; no post-result tuning.")
    save(fig,TECH/f"external_{kind}_curves.png",figure_id=f"T0{1 if kind=='roc' else 2}",title=head,question=q,audience="technical",
         source=str(V3/'external_validation_2011_2012/results/external_predictions.csv'),cohort="external 2011–2012, tier-specific eligibility",tier="R3 and R4-D1/D2/D3",
         validation="untouched external-cycle",metric=metric,chart_type=f"{kind.upper()} curves",interpretation="Measurement-supported tiers rank outcomes better than body-supported R3.",
         limitation="This is temporal/cycle validation, not clinical or prospective validation.",walkthrough="Chapter 13",github="Validation",slide="yes")

# Reliability curves (real bins, selected calibrator)
fig, ax = plt.subplots(figsize=(8.5,7))
for i,t in enumerate(eligible):
    d=cal_bins[cal_bins.tier.eq(t)].sort_values("mean_predicted")
    ax.plot(d.mean_predicted,d.fraction_positive,marker="o",lw=2,color=PALETTE[i],label=tier_map[t])
ax.plot([0,1],[0,1],ls="--",color=MUTED,lw=1,label="Ideal group calibration")
ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean calibrated score",ylabel="Observed positive fraction")
ax.grid(alpha=.2); ax.legend(frameon=False)
title(ax,"Development reliability curves","Nested out-of-fold predictions from 2013–2018; selected calibrator per locked tier.")
save(fig,TECH/"development_reliability_curves.png",figure_id="T03",title="Development reliability curves",question="Do score groups align with observed group frequencies?",audience="technical",
     source=str(V3/'risk_engine/calibration/calibration_bins.csv'),cohort="development 2013–2018",tier="R3 and R4-D1/D2/D3",validation="nested out-of-fold calibration",
     metric="mean predicted vs observed fraction",chart_type="reliability diagram",interpretation="Selected calibration reduces group-level score mismatch; curves still vary at sparse extremes.",
     limitation="Calibration describes groups and is not an exact individual probability guarantee.",walkthrough="Chapter 11",github="Validation",slide="yes")

# Confusion matrices recalculated from band summary
def confusion_from_bands(tier: str):
    d=band_ext[band_ext.tier.eq(tier)].set_index("risk_band")
    high=d.loc["HIGH"]
    non=d.loc[["LOW","ELEVATED"]].sum(numeric_only=True)
    abst=d.loc["INCONCLUSIVE"]
    return np.array([[int(non.negatives),int(high.negatives)],[int(non.positives),int(high.positives)]]), int(abst.n)

for i,t in enumerate(["ABC_behavior_context_body","D3_waist_hba1c_lipids"]):
    cm,abst=confusion_from_bands(t)
    fig,ax=plt.subplots(figsize=(6.8,6.2)); im=ax.imshow(cm,cmap="Blues")
    for r in range(2):
        for c in range(2): ax.text(c,r,f"{cm[r,c]:,}",ha="center",va="center",fontsize=20,fontweight="bold",color=DARK)
    ax.set_xticks([0,1],["Not High","High"]); ax.set_yticks([0,1],["Observed negative","Observed positive"])
    ax.set_xlabel("Policy output among conclusive participants"); ax.set_ylabel("Observed project label")
    title(ax,f"{tier_map[t]}: High vs not High",f"External 2011–2012; Inconclusive participants shown separately: n={abst:,}.")
    save(fig,TECH/f"{tier_map[t].lower().replace('-','_')}_high_confusion_matrix.png",figure_id=f"T0{4+i}",title=f"{tier_map[t]} High-vs-not-High confusion matrix",
         question="Among conclusive participants, how often did the High policy align with the observed label?",audience="technical",
         source=str(V3/'external_validation_2011_2012/results/external_band_summary.csv'),cohort="external 2011–2012 conclusive participants",tier=tier_map[t],validation="external-cycle locked policy",
         metric="TP/FP/FN/TN, High vs not High",chart_type="confusion matrix",interpretation="Counts are reconstructed directly from band-level positives and negatives.",
         limitation=f"Abstained n={abst:,} are excluded from this 2×2 matrix but disclosed; this is not the Low-band reassurance question.",walkthrough="Chapters 12–13",github="Validation",slide="yes")

# Risk-band distributions
fig, axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
for ax,(i,t) in zip(axes.flat,enumerate(eligible)):
    d=band_ext[band_ext.tier.eq(t)].set_index("risk_band").reindex(["LOW","ELEVATED","HIGH","INCONCLUSIVE"])
    ax.bar(d.index,d.rate,color=[OLIVE,GOLD,ORANGE,MUTED]); ax.set_ylim(0,.75); ax.tick_params(axis='x',rotation=25)
    for j,v in enumerate(d.rate): ax.text(j,v+.012,f"{v:.1%}",ha="center",fontsize=8)
    ax.set_title(tier_map[t],fontweight="bold",loc="left")
axes[0,0].set_ylabel("Share of tier-eligible cohort"); axes[1,0].set_ylabel("Share of tier-eligible cohort")
fig.suptitle("External risk-band assignment, including abstention",x=.08,ha="left",fontsize=15,fontweight="bold",color=DARK)
fig.text(.08,.925,"Untouched 2011–2012; the high Inconclusive share for R4-D3 reflects locked subgroup restrictions.",color=MUTED,fontsize=9)
save(fig,TECH/"external_risk_band_distribution.png",figure_id="T06",title="External risk-band distribution",question="How often does each tier assign Low, Elevated, High, or Inconclusive?",audience="technical and product",
     source=str(V3/'external_validation_2011_2012/results/external_band_summary.csv'),cohort="external 2011–2012",tier="R3 and R4-D1/D2/D3",validation="external-cycle locked policy",metric="band assignment rate",
     chart_type="small-multiple bars",interpretation="Abstention is a visible product output, not a hidden missing case.",limitation="Band prevalence depends on cohort eligibility and locked subgroup restrictions.",walkthrough="Chapters 12–13",github="Validation",slide="yes")

# Threshold decision plots for R3 low/high candidates
audit=pd.read_csv(V3/'risk_engine/thresholds/threshold_candidate_audit.csv')
r3=audit[audit.tier.eq('ABC_behavior_context_body')]
fig,axes=plt.subplots(1,2,figsize=(13,5.8))
low=r3[r3.candidate_role.eq('low')].sort_values('cutoff'); high=r3[r3.candidate_role.eq('high')].sort_values('cutoff')
axes[0].plot(low.cutoff,low.npv,color=OLIVE,label='NPV'); axes[0].plot(low.cutoff,low.cycle_npv_min,color=BLUE,ls='--',label='Minimum cycle NPV'); axes[0].axhline(.90,color=MUTED,ls=':'); axes[0].set(xlabel='Candidate low cutoff',ylabel='Metric',ylim=(.5,1.01)); axes[0].legend(frameon=False); axes[0].grid(alpha=.2)
axes[1].plot(high.cutoff,high.specificity,color=ORANGE,label='Specificity'); axes[1].plot(high.cutoff,high.cycle_specificity_min,color=BLUE,ls='--',label='Minimum cycle specificity'); axes[1].plot(high.cutoff,high.ppv,color=PINK,label='PPV'); axes[1].axhline(.80,color=MUTED,ls=':'); axes[1].set(xlabel='Candidate high cutoff',ylabel='Metric',ylim=(.3,1.01)); axes[1].legend(frameon=False); axes[1].grid(alpha=.2)
fig.suptitle("R3 threshold candidates were selected on development data",x=.08,ha="left",fontsize=15,fontweight="bold",color=DARK)
fig.text(.08,.91,"Low focuses on reassurance (NPV); High focuses on specificity/PPV. Final subgroup restrictions are a separate safety layer.",fontsize=9,color=MUTED)
save(fig,TECH/"r3_threshold_decision_plots.png",figure_id="T07",title="R3 threshold decision plots",question="Why were the low and high cutoffs not automatically 0.50?",audience="technical",
     source=str(V3/'risk_engine/thresholds/threshold_candidate_audit.csv'),cohort="development 2013–2018",tier="R3",validation="development-only threshold policy",metric="NPV, specificity, PPV, cycle minima",
     chart_type="paired threshold curves",interpretation="Low and High answer different operating questions and were chosen before external evaluation.",limitation="Cutoffs are product-policy choices, not clinical standards.",walkthrough="Chapter 12",github="Validation",slide="possible")

# Subgroup heatmap external AUC/ECE
sub=sub_ext[(sub_ext.tier.isin(eligible)) & (sub_ext.dimension.isin(['age_group','sex']))].copy()
sub['label']=sub.dimension+': '+sub.value.astype(str)
labels=sorted(sub.label.unique()); mat=np.full((len(eligible),len(labels)),np.nan)
for i,t in enumerate(eligible):
    for j,l in enumerate(labels):
        z=sub[(sub.tier.eq(t))&(sub.label.eq(l))]
        if len(z): mat[i,j]=z.roc_auc.iloc[0]
fig,ax=plt.subplots(figsize=(11,5.8)); im=ax.imshow(mat,cmap='YlGnBu',vmin=.5,vmax=.95,aspect='auto')
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if np.isfinite(mat[i,j]): ax.text(j,i,f"{mat[i,j]:.3f}",ha='center',va='center',fontsize=8,color=DARK)
ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right'); ax.set_yticks(range(len(eligible)),[tier_map[t] for t in eligible]); fig.colorbar(im,ax=ax,label='ROC-AUC')
title(ax,"External subgroup discrimination audit","Age and recorded-sex subgroups; cells are descriptive and may have different sample sizes.")
save(fig,TECH/"external_subgroup_auc_heatmap.png",figure_id="T08",title="External subgroup ROC-AUC heatmap",question="Does ranking performance differ across age and recorded-sex subgroups?",audience="technical",
     source=str(V3/'external_validation_2011_2012/results/external_subgroup_metrics.csv'),cohort="external 2011–2012 subgroups",tier="R3 and R4-D1/D2/D3",validation="external subgroup audit",metric="ROC-AUC",
     chart_type="heatmap",interpretation="Subgroup performance is heterogeneous and supports abstention/monitoring rather than a universal claim.",limitation="Subgroup estimates are descriptive; uncertainty and sample size must be read with the source table.",walkthrough="Chapters 13,17",github="Bias and limitations",slide="yes")

# Cycle comparison
stab=pd.read_csv(V3/'risk_engine/calibration/calibrator_stability_metrics.csv')
stab=stab[(stab.tier.isin(eligible))&(stab.subgroup_dimension.eq('cycle'))]
fig,ax=plt.subplots(figsize=(10,6.5))
for i,t in enumerate(eligible):
    d=stab[stab.tier.eq(t)].sort_values('cycle'); ax.plot(d.cycle,d.roc_auc,marker='o',lw=2,color=PALETTE[i],label=tier_map[t])
ax.set_ylim(.65,.96); ax.set_ylabel('Nested OOF ROC-AUC'); ax.grid(alpha=.2); ax.legend(frameon=False)
title(ax,"Development cycle stability","Each point is a held-out development cycle from nested leave-one-cycle-out calibration.")
save(fig,TECH/"development_cycle_auc.png",figure_id="T09",title="Development cycle-by-cycle ROC-AUC",question="Did discrimination remain similar across development cycles?",audience="technical",
     source=str(V3/'risk_engine/calibration/calibrator_stability_metrics.csv'),cohort="2013–2014, 2015–2016, 2017–2018",tier="R3 and R4-D1/D2/D3",validation="leave-one-cycle-out nested OOF",metric="ROC-AUC",
     chart_type="multi-line cycle comparison",interpretation="Cycle variation is visible and informs stability claims.",limitation="Three development cycles provide limited temporal heterogeneity.",walkthrough="Chapters 10,13",github="Validation",slide="possible")

# Development vs external
devsum=pd.read_csv(V3/'risk_engine/calibration/calibrator_metric_summary.csv')
fig,ax=plt.subplots(figsize=(11,6.5)); width=.36; x=np.arange(len(eligible))
dvals=[devsum.loc[devsum.tier.eq(t),'roc_auc'].iloc[0] for t in eligible]
evals=[external_metrics.loc[external_metrics.tier.eq(t),'roc_auc'].iloc[0] for t in eligible]
ax.bar(x-width/2,dvals,width,color=BLUE,label='Development nested OOF'); ax.bar(x+width/2,evals,width,color=GOLD,label='External 2011–2012')
for i,v in enumerate(dvals): ax.text(i-width/2,v+.007,f'{v:.3f}',ha='center',fontsize=8)
for i,v in enumerate(evals): ax.text(i+width/2,v+.007,f'{v:.3f}',ha='center',fontsize=8)
ax.set_xticks(x,[tier_map[t] for t in eligible]); ax.set_ylim(.7,.94); ax.set_ylabel('ROC-AUC'); ax.grid(axis='y',alpha=.2); ax.legend(frameon=False)
title(ax,"Development and external-cycle discrimination","The locked external run was not used for retuning.")
save(fig,TECH/"development_vs_external_auc.png",figure_id="T10",title="Development versus external ROC-AUC",question="Did the locked models retain ranking performance in an earlier untouched cycle?",audience="technical",
     source="risk_engine/calibration/calibrator_metric_summary.csv; external_calibration_metrics.csv",cohort="2013–2018 development and 2011–2012 external",tier="R3 and R4-D1/D2/D3",validation="nested OOF vs untouched external-cycle",metric="ROC-AUC",
     chart_type="paired bars",interpretation="Eligible tiers retained or improved ranking on the external cycle, without post-result tuning.",limitation="One external NHANES cycle is not clinical or geographic validation.",walkthrough="Chapter 13",github="Validation",slide="yes")

# Feature stability
feat=pd.read_csv(RUN_ROOT/'behavior_improvement_v2/selected_model_permutation_stability.csv').head(12).sort_values('importance_mean')
fig,ax=plt.subplots(figsize=(10,7)); ax.errorbar(feat.importance_mean,range(len(feat)),xerr=feat.importance_between_fold_std,fmt='o',color=BLUE,ecolor='#9AB9C5',capsize=3)
ax.set_yticks(range(len(feat)),[s.replace('_',' ') for s in feat.feature]); ax.axvline(0,color=MUTED,lw=1); ax.set_xlabel('Mean permutation importance ± between-fold SD'); ax.grid(axis='x',alpha=.2)
title(ax,"Expanded behavior RF feature stability","Held-out-fold permutation importance; top 12 by the source table order.")
save(fig,TECH/"behavior_rf_feature_stability.png",figure_id="T11",title="Behavior RF feature stability",question="Which behavior features repeatedly contributed to held-out ranking?",audience="technical",
     source=str(RUN_ROOT/'behavior_improvement_v2/selected_model_permutation_stability.csv'),cohort="development 2013–2018",tier="expanded 23-feature RF",validation="held-out-fold permutation importance",metric="mean importance and between-fold SD",
     chart_type="dot-and-whisker",interpretation="A small set of behavior features ranked consistently, but importance is predictive association, not causation.",limitation="Correlated features can split or distort permutation importance.",walkthrough="Chapters 5,14",github="Methods",slide="possible")

# Association forest plot, explicitly caveated
forest=stable.assign(distance=(np.log(stable.odds_ratio_per_sd)).abs()).nlargest(14,'distance').sort_values('odds_ratio_per_sd')
fig,ax=plt.subplots(figsize=(11,8)); y=np.arange(len(forest)); err=np.vstack([forest.odds_ratio_per_sd-forest.ci_low_95,forest.ci_high_95-forest.odds_ratio_per_sd])
ax.errorbar(forest.odds_ratio_per_sd,y,xerr=err,fmt='o',color=PINK,ecolor='#D9A8BA',capsize=3)
labs=[f"{r.exposure.replace('_',' ')} → {r.outcome.replace('_component','').replace('_',' ')}" for _,r in forest.iterrows()]
ax.set_yticks(y,labs); ax.axvline(1,color=MUTED,ls='--'); ax.set_xscale('log'); ax.set_xlabel('Odds ratio per 1 SD (log scale)'); ax.grid(axis='x',alpha=.2)
title(ax,"Exploratory diet–component associations","Final evidence table labels; all displayed Model B rows require convergence verification before publication-style use.")
save(fig,TECH/"diet_association_forest_exploratory.png",figure_id="T12",title="Exploratory diet association forest plot",question="What were the largest stable-labeled diet–component associations?",audience="technical",
     source=str(V3/'diet_association/association_final_evidence_table.csv')+'; association_all_models.csv',cohort="outcome-specific complete-case samples, 2013–2018",tier="association analysis",validation="weighted GLM + FDR + cycle/sensitivity filters",
     metric="odds ratio per exposure SD with 95% CI",chart_type="forest plot",interpretation="Directions are hypothesis-generating only.",limitation="All 18 final stable-labeled Model B rows have converged=False in association_all_models.csv; do not treat this as publication-ready evidence.",walkthrough="Chapter 8",github="Diet research",slide="only with caveat")

# Calibration metric comparison
fig,axes=plt.subplots(1,2,figsize=(12,5.8)); labels_t=[tier_map[t] for t in eligible]
for ax0,metric,head in [(axes[0],'brier','Brier score (lower is better)'),(axes[1],'ece_10bin','ECE (lower is better)')]:
    dv=[devsum.loc[devsum.tier.eq(t),metric].iloc[0] for t in eligible]; ev=[external_metrics.loc[external_metrics.tier.eq(t),metric].iloc[0] for t in eligible]
    xx=np.arange(len(eligible)); ax0.plot(xx,dv,marker='o',color=BLUE,label='Development'); ax0.plot(xx,ev,marker='s',color=GOLD,ls='--',label='External')
    ax0.set_xticks(xx,labels_t); ax0.set_title(head,loc='left',fontsize=11,fontweight='bold'); ax0.grid(alpha=.2); ax0.legend(frameon=False)
fig.suptitle("Calibration metrics across development and external evaluation",x=.08,ha='left',fontsize=15,fontweight='bold',color=DARK)
fig.text(.08,.91,"Scores summarize group-level probability error; they do not establish individual clinical probability.",fontsize=9,color=MUTED)
save(fig,TECH/"calibration_metric_comparison.png",figure_id="T13",title="Calibration metric comparison",question="How did overall probability error behave across cohorts?",audience="technical",
     source="calibrator_metric_summary.csv; external_calibration_metrics.csv",cohort="development 2013–2018 and external 2011–2012",tier="R3 and R4-D1/D2/D3",validation="nested OOF and external-cycle",metric="Brier and ECE",
     chart_type="paired line small multiples",interpretation="Calibration error remained measurable and should be monitored even when ROC-AUC is strong.",limitation="ECE depends on binning and all probability metrics are group-level summaries.",walkthrough="Chapters 11,13",github="Validation",slide="possible")

# Placeholder product concepts; real browser screenshots are appended later.
for fid,fname,head,body in [
    ("P04","progress_tracking_concept.png","Future longitudinal tracking concept","Session-only weekly trends and adherence patterns; not a validated outcome model."),
    ("P05","monitoring_governance_concept.png","Future monitoring and governance","Track missingness, drift, calibration, subgroups, abstention, safety events, and versions."),
]:
    fig,ax=plt.subplots(figsize=(11,5.8)); weeks=np.arange(1,9)
    if fid=='P04':
        vals=np.array([72,76,75,82,86,88,91,94]); ax.plot(weeks,vals,marker='o',color=OLIVE,lw=2); ax.axhline(vals[:2].mean(),ls='--',color=MUTED,label='Early-session baseline'); ax.set(xlabel='Session week',ylabel='Illustrative activity minutes'); ax.legend(frameon=False)
    else:
        labels_m=['Missingness','Input drift','ECE','Abstention','Safety events']; vals=np.array([.18,.10,.04,.27,.00]); ax.bar(labels_m,vals,color=PALETTE); ax.set_ylabel('Illustrative monitoring value'); ax.tick_params(axis='x',rotation=20)
    ax.grid(axis='y',alpha=.2); title(ax,head,body)
    save(fig,PRODUCT/fname,figure_id=fid,title=head,question=head,audience='product',source='synthetic concept data generated by script',cohort='synthetic',tier='future concept',validation='not validated',metric='illustrative only',chart_type='line' if fid=='P04' else 'bar',interpretation=body,limitation='Synthetic concept; not connected to the locked risk model or real monitoring.',walkthrough='Chapter 16',github='Product translation',slide='possible')

# Write manifest and gallery.
for fid, filename, title_text, question_text, interpretation_text in [
    ("P01", "welcome_input_page.png", "Local MVP welcome/input page", "Does the first screen state purpose, privacy, modes, and claim limits?", "The first interaction sets research purpose, local privacy, and the educational-screening boundary."),
    ("P02", "results_page.png", "Local MVP body-supported results page", "Does the result separate qualitative risk, data support, reasons, and actions?", "The result shows a qualitative R3 band and Data Support without exposing an exact personal percentage."),
]:
    screenshot_path = PRODUCT / filename
    if screenshot_path.exists():
        manifest.append({
            "figure_id": fid, "title": title_text, "question_answered": question_text,
            "audience": "product and general", "source_artifact": "app/streamlit_app.py + browser smoke test",
            "data_cohort": "synthetic guided demonstration", "model_tier": "local Streamlit MVP",
            "validation_type": "local UI smoke test", "metric": "not applicable", "chart_type": "product screenshot",
            "key_interpretation": interpretation_text,
            "limitation": "Local course prototype; not deployed, clinically validated, or connected to persistent storage.",
            "walkthrough_section": "Chapter 16", "github_section": "Demo instructions",
            "later_presentation_slide_candidate": "yes", "generation_script": "local browser screenshot workflow",
            "output_path": str(screenshot_path.relative_to(REPO)),
        })
mf=pd.DataFrame(manifest).sort_values('figure_id')
mf.to_csv(REPORT/'visualization_manifest.csv',index=False)
gallery=["# Visualization Gallery","","Every figure below is generated from the source named in the manifest. Product UI screenshots are added after the local app smoke test.",""]
for row in mf.itertuples(index=False):
    gallery.extend([f"## {row.figure_id} — {row.title}","",f"**Question:** {row.question_answered}","",f"![{row.title}](../../{row.output_path})","",f"**Interpretation:** {row.key_interpretation}","",f"**Limitation:** {row.limitation}",""])
(REPORT/'VISUALIZATION_GALLERY.md').write_text('\n'.join(gallery),encoding='utf-8')
print(f"figures={len(mf)}")
print(mf[['figure_id','output_path']].to_string(index=False))
