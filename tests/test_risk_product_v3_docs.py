import json
from pathlib import Path


REQUIRED_REPORTS = {
    "approved_decisions_v3.md",
    "artifact_map_v3.md",
    "data_block_inventory_v3.md",
    "decision_log_v3.md",
    "model_cards_v3.md",
    "modeling_methodology_v3.md",
    "presentation_technical_summary_v3.md",
    "qa_record_v3.md",
    "recommendation_methodology_v3.md",
    "reproduction_guide_v3.md",
    "risk_product_decision_report_v3.md",
    "status_summary_v3.md",
}


def test_v3_documentation_set_is_complete_and_versioned():
    root = Path("reports/risk_product")
    assert REQUIRED_REPORTS.issubset({path.name for path in root.glob("*_v3.md")})
    for name in REQUIRED_REPORTS:
        text = (root / name).read_text(encoding="utf-8")
        assert len(text) > 200


def test_machine_specific_execution_log_is_not_in_public_release():
    assert not Path("reports/risk_product/local_execution_record_v3.md").exists()


def test_default_docs_separate_current_architecture_from_historical_baseline():
    readme = Path("README.md").read_text(encoding="utf-8")
    tasks = Path("TASKS.md").read_text(encoding="utf-8")
    assert "Current local product architecture (v3)" in readme
    assert "historical baseline" in readme
    assert "Current local v3 status" in tasks
    assert "historical Phase 1–4 provenance" in tasks


def test_version_registry_and_guidelines_reference_approved_decisions():
    versions = json.loads(Path("config/risk_product_versions_v3.json").read_text())
    guidelines = json.loads(Path("config/guideline_registry_v3.json").read_text())
    assert versions["numeric_probability_display"] is False
    assert versions["decision_ids"] == [f"D{i}" for i in range(1, 15)]
    assert guidelines["decision_ids"] == ["D3", "D10", "D11", "D14"]
    assert all(rule["source_url"].startswith("https://") for rule in guidelines["rules"])
