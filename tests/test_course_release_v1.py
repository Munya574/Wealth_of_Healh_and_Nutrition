"""Course-release QA without refitting or changing locked scientific artifacts."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

from app.artifact_loader import REPO_ROOT, load_locked_artifacts
from app.logic import behavior_profile, demo_profiles, run_assessment, validate_units


REPORT = REPO_ROOT / "reports" / "final_project"
ART = REPO_ROOT / "course_release_v1" / "locked_artifacts"


def test_required_course_release_files_exist():
    required = [
        "notebooks/Final_Project_Walkthrough.ipynb",
        "notebooks/Model_Validation_Walkthrough.ipynb",
        "reports/final_project/PROJECT_WALKTHROUGH.md",
        "reports/final_project/TECHNICAL_REPORT.md",
        "reports/final_project/VALIDATION_REPORT.md",
        "reports/final_project/CANONICAL_RESULTS_TABLE.csv",
        "reports/final_project/PROJECT_EVOLUTION_TABLE.csv",
        "reports/final_project/CLAIMS_REGISTRY.csv",
        "reports/final_project/visualization_manifest.csv",
        "reports/final_project/VISUALIZATION_GALLERY.md",
        "app/streamlit_app.py", "app/README.md", "CURRENT_VERSION.md", "RUN_ME.md",
        "archive/README.md", "archive/legacy_manifest.csv",
    ]
    missing = [path for path in required if not (REPO_ROOT / path).exists()]
    assert not missing


@pytest.mark.parametrize("name", ["Final_Project_Walkthrough.ipynb", "Model_Validation_Walkthrough.ipynb"])
def test_notebook_structure_syntax_and_portability(name):
    path = REPO_ROOT / "notebooks" / name
    notebook = nbformat.read(path, as_version=4)
    assert notebook.cells
    raw = path.read_text(encoding="utf-8")
    assert ("/" + "Users/") not in raw
    assert "WOHN_PROJECT_ROOT" in raw
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)


def test_walkthrough_has_all_chapters_and_glossary():
    text = (REPORT / "PROJECT_WALKTHROUGH.md").read_text(encoding="utf-8")
    assert "## Glossary" in text
    for number in range(1, 18):
        assert f"## Chapter {number} " in text
    for label in ["Question", "Why this mattered", "Method", "Validation", "Result", "Limitation", "Decision", "Next step"]:
        assert label in text


def test_canonical_metrics_and_claims_are_governed():
    canonical = pd.read_csv(REPORT / "CANONICAL_RESULTS_TABLE.csv")
    claims = pd.read_csv(REPORT / "CLAIMS_REGISTRY.csv")
    assert canonical.result_id.is_unique
    assert canonical.source_artifact.fillna("").str.len().gt(0).all()
    assert canonical.allowed_interpretation.fillna("").str.len().gt(0).all()
    assert canonical.prohibited_interpretation.fillna("").str.len().gt(0).all()
    assert claims.evidence_artifact.fillna("").str.len().gt(0).all()
    assert claims.limitation.fillna("").str.len().gt(0).all()


def test_figures_exist_and_manifest_ids_are_unique():
    manifest = pd.read_csv(REPORT / "visualization_manifest.csv")
    assert len(manifest) >= 30
    assert manifest.figure_id.is_unique
    missing = [path for path in manifest.output_path if not (REPO_ROOT / path).exists()]
    assert not missing
    chart_types = set(manifest.chart_type)
    assert {"heatmap", "confusion matrix", "ROC curves", "product screenshot"}.issubset(chart_types)
    assert any("flow" in value for value in chart_types)


def test_relative_markdown_links_resolve():
    files = [REPO_ROOT / "README.md", REPO_ROOT / "CURRENT_VERSION.md", REPO_ROOT / "RUN_ME.md"] + list(REPORT.glob("*.md"))
    broken = []
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for source in files:
        for target in pattern.findall(source.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = target.split("#", 1)[0]
            if clean and not (source.parent / clean).resolve().exists():
                broken.append((str(source.relative_to(REPO_ROOT)), target))
    assert not broken


def test_locked_external_metrics_recompute_exactly():
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    pred = pd.read_csv(ART / "external_predictions.csv")
    saved = pd.read_csv(ART / "external_calibration_metrics.csv").set_index("tier")
    for tier, frame in pred.groupby("tier"):
        y, p = frame.y_true, frame.calibrated_score
        assert roc_auc_score(y, p) == pytest.approx(saved.loc[tier, "roc_auc"], abs=1e-12)
        assert average_precision_score(y, p) == pytest.approx(saved.loc[tier, "pr_auc"], abs=1e-12)
        assert brier_score_loss(y, p) == pytest.approx(saved.loc[tier, "brier"], abs=1e-12)
        assert log_loss(y, p) == pytest.approx(saved.loc[tier, "log_loss"], abs=1e-12)


def test_threshold_policies_have_no_half_cutoff_fallback_and_match_bundles():
    policies = json.loads((ART / "threshold_policies.json").read_text(encoding="utf-8"))
    bundles = load_locked_artifacts()["bundles"]
    for tier, policy in policies.items():
        if policy["global_policy_supported"]:
            assert policy["low_threshold"] != 0.5
            assert policy["high_threshold"] != 0.5
        assert bundles[tier]["threshold_policy"] == policy
    assert not policies["A_behavior"]["global_policy_supported"]
    assert not policies["AB_behavior_context"]["global_policy_supported"]


def test_high_confusion_counts_reconcile_and_abstention_is_visible():
    bands = pd.read_csv(ART / "external_band_summary.csv")
    expected = {
        "ABC_behavior_context_body": (2093, 107, 428, 252, 1209),
        "D3_waist_hba1c_lipids": (557, 39, 56, 122, 1479),
    }
    for tier, values in expected.items():
        d = bands[bands.tier.eq(tier)].set_index("risk_band")
        high = d.loc["HIGH"]
        not_high = d.loc[["LOW", "ELEVATED"]].sum(numeric_only=True)
        got = (int(not_high.negatives), int(high.negatives), int(not_high.positives), int(high.positives), int(d.loc["INCONCLUSIVE", "n"]))
        assert got == values


def test_diet_convergence_caveat_is_not_hidden():
    final = pd.read_csv(ART / "diet_association_final_evidence_table.csv")
    all_models = pd.read_csv(ART / "diet_association_all_models.csv")
    stable = final[final.evidence_label.eq("directionally stable")][["exposure", "outcome"]]
    primary = all_models[all_models.model.eq("B_expanded_design")][["exposure", "outcome", "converged"]]
    merged = stable.merge(primary, on=["exposure", "outcome"], how="left")
    assert len(merged) == 18
    assert (~merged.converged.astype(bool)).all()
    for path in [REPORT / "PROJECT_WALKTHROUGH.md", REPORT / "TECHNICAL_REPORT.md", REPORT / "VALIDATION_REPORT.md"]:
        text = path.read_text(encoding="utf-8").lower()
        assert "converg" in text and "explor" in text


def test_app_unit_validation_and_missing_fields_fail_safely():
    assert validate_units({"waist_cm": 900})
    artifacts = load_locked_artifacts()
    result = run_assessment({}, artifacts, profile_type="synthetic test")
    assert result["risk"]["risk_result"] == "INCONCLUSIVE"


def test_simple_questionnaire_does_not_fabricate_advanced_features():
    artifacts = load_locked_artifacts()
    result = behavior_profile({"sleep_hours": 6.0, "sedentary_min": 600.0}, artifacts)
    assert result["risk"]["model_version"] == "not_run"
    assert result["risk"]["risk_result"] == "INCONCLUSIVE"
    assert "fabricated" in result["risk"]["limitations"][0]


def test_guided_routes_cover_r1_r2_r3_r4_r5():
    artifacts = load_locked_artifacts()
    results = {name: run_assessment(values, artifacts, profile_type="synthetic") for name, values in demo_profiles().items()}
    assert results["R1 — behavior only (must abstain)"]["risk"]["risk_result"] == "INCONCLUSIVE"
    assert results["R2 — behavior + context (must abstain)"]["risk"]["risk_result"] == "INCONCLUSIVE"
    assert results["R3 — body-supported example"]["risk"]["assessment_tier"] == "ABC_behavior_context_body"
    assert results["R4-D3 — partial measurements"]["risk"]["assessment_tier"] == "D3_waist_hba1c_lipids"
    assert results["R5 — complete rule example"]["risk"]["assessment_tier"] == "R5_complete_rule"


def test_recommendation_safety_contract_and_observed_only_behavior():
    artifacts = load_locked_artifacts()
    absent = behavior_profile({}, artifacts)["recommendation"]
    assert absent["primary_action"] is None
    alcohol = behavior_profile({"alcohol_abstinent_past_year": 1.0, "estimated_drinks_per_week": 0.0, "sex": 2.0}, artifacts)["recommendation"]
    assert alcohol["behavior_domain"] != "alcohol_safety"
    app_text = "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "app").rglob("*.py")).lower()
    assert "start drinking" not in app_text
    assert "medication advice" not in app_text
    assert "save to disk" not in app_text
    assert "st.write(\"probability" not in app_text


def test_streamlit_app_smoke_and_page_routing():
    streamlit_test = pytest.importorskip("streamlit.testing.v1")
    app = streamlit_test.AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
    app.run()
    assert not app.exception
    assert len(app.radio) == 1
    app.radio[0].set_value("Guided demo").run()
    assert not app.exception
    assert any("Guided demonstration" in item.value for item in app.title)


def test_app_has_no_persistent_health_data_code():
    text = "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "app").rglob("*.py")).lower()
    prohibited = ["sqlite", "to_csv(", "to_parquet(", "pickle.dump", "requests.post", "httpx.post"]
    assert not [token for token in prohibited if token in text]
    assert "future longitudinal tracking concept — not validated as an outcome model" in text


def test_archive_manifest_indexes_historical_version_roots():
    archive = pd.read_csv(REPO_ROOT / "archive" / "legacy_manifest.csv")
    paths = "\n".join(archive.current_path.astype(str))
    for root in ["risk_product_v1", "risk_product_v2", "risk_product_v3", "behavior_improvement_v2"]:
        assert root in paths
    assert set(archive.historical_current_status) >= {"current", "historical/supporting"}
