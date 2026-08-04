#!/usr/bin/env python3
"""Freeze external 2011–2012 cohort before inspecting outcome values (D13)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.external_cycle_v3 import build_external_features, freeze_eligibility


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    # add_outcomes=False is a deliberate temporal guard. The code loads the
    # component files to establish field availability but does not construct,
    # summarize, or inspect any target values before the cohort is frozen.
    features = build_external_features(args.source_dir, add_outcomes=False)
    frozen = freeze_eligibility(features)
    frozen.to_csv(args.output_dir / "frozen_external_cohort_eligibility.csv", index=False)
    hashes = {path.name: sha256(path) for path in sorted(args.source_dir.glob("*.xpt"))}
    manifest = {
        "version": "external_cycle_freeze_v3",
        "decision_ids": ["D13", "D14"],
        "cycle": "2011-2012",
        "freeze_rule": "age >=20; tier eligibility based only on required-field observability; no outcome label was constructed or summarized",
        "outcomes_inspected_before_freeze": False,
        "adult_n": len(frozen),
        "eligibility_counts": {column: int(frozen[column].sum()) for column in frozen if column.endswith("eligible")},
        "source_hashes": hashes,
    }
    path = args.output_dir / "external_cohort_freeze_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
