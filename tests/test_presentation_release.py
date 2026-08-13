"""Final Showcase packaging checks; these do not train or tune models."""

from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "presentation_package"


def test_required_handoff_files_and_visuals_exist():
    required = {
        "README_FIRST.md",
        "10_MINUTE_STORYBOARD.md",
        "RUBRIC_COVERAGE.md",
        "TEAM_REVIEW_CHECKLIST.md",
        "DEMO_RUNBOOK.md",
        "Q_AND_A_CHEATSHEET.md",
        "VISUAL_ASSET_MANIFEST.csv",
        "RELEASE_SELECTION.csv",
    }
    assert required.issubset({path.name for path in PACKAGE.iterdir()})
    assert len(list((PACKAGE / "main_deck_figures").glob("*.png"))) == 6
    assert len(list((PACKAGE / "appendix_figures").glob("*.png"))) >= 10
    actual = PACKAGE / "demo_backup" / "02b_results_and_recommendation_actual.png"
    assert actual.stat().st_size > 20_000


def test_visual_manifest_has_audience_classification_and_main_order():
    with (PACKAGE / "VISUAL_ASSET_MANIFEST.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    classes = {row["classification"] for row in rows}
    assert {"MAIN_DECK", "APPENDIX", "GITHUB_ONLY", "TECHNICAL_ONLY"}.issubset(classes)
    main = [row for row in rows if row["classification"] == "MAIN_DECK"]
    assert len(main) == 6
    assert all(row["presentation_candidate_order"] for row in main)


def test_public_markdown_links_resolve():
    sources = [ROOT / "README.md", ROOT / "CURRENT_VERSION.md", ROOT / "RUN_ME.md"]
    sources += list(PACKAGE.glob("*.md"))
    sources += list((ROOT / "reports" / "final_project").glob("*.md"))
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    broken = []
    for source in sources:
        for target in pattern.findall(source.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = target.split("#", 1)[0]
            if clean and not (source.parent / clean).resolve().exists():
                broken.append((str(source.relative_to(ROOT)), target))
    assert not broken


def test_public_text_has_no_machine_specific_absolute_path():
    prohibited = ["/" + "Users/", "/opt/" + "anaconda", "coco" + "yang"]
    extensions = {".md", ".csv", ".json", ".py", ".txt"}
    hits = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions and ".git" not in path.parts:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if any(token in text for token in prohibited):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits


def test_release_explicitly_excludes_final_slide_deck():
    selection = (PACKAGE / "RELEASE_SELECTION.csv").read_text(encoding="utf-8")
    assert "Final PowerPoint or Google Slides" in selection
    assert not list(ROOT.glob("*.pptx"))
