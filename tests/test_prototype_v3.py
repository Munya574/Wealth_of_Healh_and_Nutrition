from pathlib import Path


ROOT = Path(__file__).parents[1] / "prototype" / "risk-first-v3"


def test_v3_prototype_contract_and_no_probability_display():
    html = (ROOT / "index.html").read_text()
    app = (ROOT / "app.js").read_text()
    assert all((ROOT / name).exists() for name in ["index.html", "app.js", "styles.css", "README.md"])
    for label in ["RISK", "DATA SUPPORT", "Why", "What you can do"]:
        assert label in html
    assert "numeric probability" not in html.lower()
    assert "calibrated_score" not in app
    assert "no exact percentage displayed" in app
    assert "INCONCLUSIVE" in app and "LOW" in app and "ELEVATED" in app and "HIGH" in app


def test_v3_prototype_has_required_expandable_details():
    html = (ROOT / "index.html").read_text()
    app = (ROOT / "app.js").read_text()
    for value in ["Calibration", "Threshold policy", "Validation performance", "Subgroup restrictions", "Example provenance"]:
        assert value in app
    for value in ["Data used", "Data missing", "Limitations", "Recommendation evidence"]:
        assert value in html
