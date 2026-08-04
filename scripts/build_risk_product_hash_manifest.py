#!/usr/bin/env python3
"""Write SHA-256 hashes for the risk-product evidence and deliverable files."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REPOSITORY_PATHS = [
    "config/risk_product_versions_v1.json",
    "src/risk_product.py",
    "src/modular_risk.py",
    "src/food_patterns.py",
    "scripts/audit_risk_data_blocks.py",
    "scripts/run_modular_risk_feasibility.py",
    "scripts/run_food_pattern_feasibility.py",
    "scripts/build_risk_product_figures.py",
    "scripts/build_risk_product_report_artifact.py",
    "scripts/build_risk_product_notebook.py",
    "scripts/build_risk_product_hash_manifest.py",
    "tests/test_risk_product.py",
    "tests/test_modular_risk.py",
    "tests/test_food_patterns.py",
    "notebooks/Risk_Product_Feasibility_v1.ipynb",
    "prototype/risk-first/index.html",
    "prototype/risk-first/styles.css",
    "prototype/risk-first/app.js",
    "schemas/connected_health_event_v1.schema.json",
    "requirements-product-feasibility.txt",
    "reports/risk_product/connector_data_contract.md",
    "reports/risk_product/risk_product_decision_report_v1.md",
    "reports/risk_product/decision_log_v1.md",
    "reports/risk_product/chart_contracts_v1.md",
    "reports/risk_product/qa_record_v1.md",
    "reports/risk_product/status_summary_v1.md",
    "reports/risk_product/risk_product_report_artifact_v1.json",
    "reports/risk_product/figures/architecture_auc_comparison.png",
    "reports/risk_product/figures/architecture_auc_comparison.svg",
    "reports/risk_product/figures/food_pattern_increment.png",
    "reports/risk_product/figures/food_pattern_increment.svg",
    "reports/risk_product/figures/m1_age_group_auc.png",
    "reports/risk_product/figures/m1_age_group_auc.svg",
    "reports/risk_product/figures/m1_tier_calibration.png",
    "reports/risk_product/figures/m1_tier_calibration.svg",
    "reports/risk_product/figures/tier_auc_with_uncertainty.png",
    "reports/risk_product/figures/tier_auc_with_uncertainty.svg",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entry(root: Path, path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def build(repo_root: Path, artifact_root: Path) -> dict[str, object]:
    repository_files = [repo_root / relative for relative in REPOSITORY_PATHS]
    missing = [str(path) for path in repository_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing repository deliverables:\n" + "\n".join(missing))

    evidence_files = sorted(path for path in artifact_root.rglob("*") if path.is_file())
    return {
        "version": "risk_product_hash_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_file_count": len(repository_files),
        "evidence_file_count": len(evidence_files),
        "repository_files": [entry(repo_root, path) for path in repository_files],
        "evidence_files": [entry(artifact_root, path) for path in evidence_files],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build(args.repo_root.resolve(), args.artifact_root.resolve())
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
