import json
from pathlib import Path


def test_registry_has_exact_d1_d14_and_required_status_fields():
    path = Path("config/approved_decisions_v3.json")
    registry = json.loads(path.read_text())
    decisions = registry["decisions"]
    assert [d["decision_id"] for d in decisions] == [f"D{i}" for i in range(1, 15)]
    required = {
        "decision_id", "exact_decision_text", "date_recorded", "status", "rationale",
        "evidence_that_motivated_it", "affected_code_modules", "affected_model_tiers",
        "affected_product_behavior", "validation_required", "safety_implications",
        "implementation_status", "artifacts_produced", "evidence_artifact",
        "code_artifact", "test_artifact", "remaining_limitation", "final_status",
        "exact_reason_for_any_revision", "history",
    }
    assert all(required.issubset(d) for d in decisions)
    assert all(d["status"] == "approved" for d in decisions)
    assert all(d["exact_decision_text"].strip() for d in decisions)
    allowed = {"implemented", "implemented with restriction", "rejected by evidence", "blocked", "paused", "requires approval", "superseded"}
    assert all(d["final_status"] in allowed for d in decisions)


def test_markdown_has_final_status_table_and_full_history():
    path = Path("reports/risk_product/approved_decisions_v3.md")
    text = path.read_text()
    for field in ["decision_id", "implementation_status", "evidence_artifact", "code_artifact", "test_artifact", "remaining_limitation", "final_status"]:
        assert field in text
    for i in range(1, 15):
        assert f"### D{i} —" in text
    assert "No approved decision was silently revised" in text
