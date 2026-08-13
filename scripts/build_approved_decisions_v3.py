#!/usr/bin/env python3
"""Build the exact D1–D14 registry and decision-status report (item 19)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


RECORDED_DATE = "2026-08-03"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_exact_decisions(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^### (D\d+) — (.+?)\n\n(.*?)(?=^### D\d+ — |^## Mandatory decision archive)",
        re.MULTILINE | re.DOTALL,
    )
    parsed = {
        match.group(1): {
            "title": match.group(2).strip(),
            "exact_decision_text": match.group(3).strip(),
        }
        for match in pattern.finditer(text)
    }
    expected = {f"D{i}" for i in range(1, 15)}
    if set(parsed) != expected:
        raise ValueError(f"Decision parse mismatch: missing={sorted(expected-set(parsed))}, extra={sorted(set(parsed)-expected)}")
    return parsed


def metadata() -> dict[str, dict]:
    return {
        "D1": {
            "rationale": "Tier-specific models match the information actually available and avoid pretending behavior-only, body-supported, partial-measurement, and complete-rule outputs are the same task.",
            "evidence": "v1 M1 feasibility was clearest; v3 cross-fitted development AUCs ranged from 0.648 (R1) to 0.888 (D3), and untouched 2011-2012 preserved the tier ordering.",
            "modules": ["src/calibration_v3.py", "src/risk_engine_v3.py", "src/external_cycle_v3.py"],
            "tiers": ["R1", "R2", "R3", "R4-D1", "R4-D2", "R4-D3", "R5"],
            "behavior": "One router selects an explicit tier and returns the common risk contract.",
            "validation": "Nested outer-cycle calibration development plus one untouched 2011-2012 evaluation.",
            "safety": "Prevents cross-tier overclaiming and preserves deterministic R5 wording.",
            "status": "complete",
            "artifacts": ["risk_engine/calibration/calibrator_metric_summary.csv", "external_validation_2011_2012/results/external_calibration_metrics.csv"],
            "final": "implemented",
            "restriction": "R1/R2 route correctly but abstain; R5 is deterministic, not a learned prediction.",
        },
        "D2": {
            "rationale": "The historical pipeline is useful provenance but behavior-only prediction remained too weak to remain the default product.",
            "evidence": "Historical RF/LR artifacts remain; R1 development AUC 0.648 and external AUC 0.650 did not support a user-facing band.",
            "modules": ["README.md", "reports/risk_product/modeling_methodology_v3.md"],
            "tiers": ["historical baseline", "R1"],
            "behavior": "Documentation labels the old RF-to-five-features-to-LR flow historical, not default.",
            "validation": "Trace historical metrics separately from v3 calibration and external validation.",
            "safety": "Avoids presenting a weak behavior-only probability as personal disease risk.",
            "status": "complete",
            "artifacts": ["reports/actionable_model_redesign_report.md", "reports/risk_product/modeling_methodology_v3.md"],
            "final": "implemented",
            "restriction": "Historical files are preserved and not rewritten.",
        },
        "D3": {
            "rationale": "Risk estimation and action selection answer different questions and require different evidence.",
            "evidence": "Food patterns did not improve prediction; observed-gap guideline logic still achieved recommendation coverage without entering the risk models.",
            "modules": ["src/risk_engine_v3.py", "src/recommendation_engine_v3.py"],
            "tiers": ["R1-R5", "Recommendation Engine"],
            "behavior": "Risk output and recommendation output are separate objects with separate versions and evidence.",
            "validation": "Independent Risk Engine and Recommendation Engine contract tests.",
            "safety": "Recommendations cannot inherit nonmodifiable risk inputs or imputed values.",
            "status": "complete",
            "artifacts": ["recommendation_engine/recommendation_outputs_development.csv"],
            "final": "implemented",
            "restriction": "Recommendation coverage is not recommendation-outcome effectiveness.",
        },
        "D4": {
            "rationale": "Behavior-only discrimination and calibration were insufficient for a defensible qualitative risk class.",
            "evidence": "R1 development AUC 0.648 and untouched external AUC 0.650; no fitted calibrator was promoted.",
            "modules": ["src/thresholds_v3.py", "src/risk_engine_v3.py"],
            "tiers": ["R1"],
            "behavior": "R1 always returns INCONCLUSIVE with LIMITED SUPPORT.",
            "validation": "Development and untouched-cycle abstention tests.",
            "safety": "Prevents false reassurance or false alarm from weak behavior-only ranking.",
            "status": "complete",
            "artifacts": ["risk_engine/thresholds/threshold_policies.json", "external_validation_2011_2012/results/external_band_summary.csv"],
            "final": "implemented",
            "restriction": "No user-facing R1 Low/Elevated/High.",
        },
        "D5": {
            "rationale": "For educational screening, missed current positive status is more harmful than a moderate alert burden.",
            "evidence": "Low-band selection explicitly constrained false-negative capture and NPV; High retained a specificity floor.",
            "modules": ["src/thresholds_v3.py"],
            "tiers": ["R1-R4"],
            "behavior": "Low requires NPV and false-negative gates; High requires specificity/PPV gates.",
            "validation": "Fixed policy confusion metrics and 500-bootstrap intervals.",
            "safety": "Low is withheld when false-negative behavior is unacceptable.",
            "status": "complete",
            "artifacts": ["risk_engine/thresholds/policy_confusion_summary.csv", "external_validation_2011_2012/results/external_policy_confusion.csv"],
            "final": "implemented",
            "restriction": "Sensitivity is not maximized without bound; High specificity remains protected.",
        },
        "D6": {
            "rationale": "Observed subgroup gaps must not trigger post-hoc age-specific threshold tuning.",
            "evidence": "Development subgroup review identified inadequate bands in age 60+ and one D3 sex subgroup.",
            "modules": ["src/thresholds_v3.py", "src/risk_engine_v3.py"],
            "tiers": ["R3", "R4-D1", "R4-D2", "R4-D3"],
            "behavior": "One global policy is applied, then specified subgroups return INCONCLUSIVE.",
            "validation": "Age and sex subgroup calibration and band metrics in development and external cycle.",
            "safety": "Avoids silently giving protected groups a different risk definition.",
            "status": "complete",
            "artifacts": ["risk_engine/thresholds/subgroup_threshold_metrics.csv", "external_validation_2011_2012/results/external_subgroup_metrics.csv"],
            "final": "implemented",
            "restriction": "Restrictions remain conservative even where external subgroup AUC improved; no post-external policy change.",
        },
        "D7": {
            "rationale": "Qualitative bands need predeclared operating meaning, not equal-width bins or 0.50.",
            "evidence": "R3 and D1-D3 met the development gates after subgroup abstention; R1 and R2 did not.",
            "modules": ["src/thresholds_v3.py"],
            "tiers": ["R1-R4"],
            "behavior": "R3/D1/D2/D3 can emit validated bands; R1/R2 emit INCONCLUSIVE.",
            "validation": "Development band audit, post-abstention utility gate, and untouched fixed-policy evaluation.",
            "safety": "Unsupported bands are preserved as negative results.",
            "status": "complete with evidence-driven fallback",
            "artifacts": ["risk_engine/thresholds/threshold_policies.json", "risk_engine/thresholds_attempt1_pre_post_abstention_gate/threshold_policies.json"],
            "final": "implemented with restriction",
            "restriction": "R1 and R2 have no Low/High cutoffs; several supported-tier subgroups abstain.",
        },
        "D8": {
            "rationale": "An exact percentage implies precision and transportability beyond the current educational evidence.",
            "evidence": "Tier calibrators were fit and externally assessed, but this remains cross-sectional current-status screening rather than prospective clinical risk.",
            "modules": ["src/risk_engine_v3.py", "prototype/risk-first-v3/app.js"],
            "tiers": ["R1-R4"],
            "behavior": "Internal scores are retained; public contract always sets numeric display allowed to false.",
            "validation": "Router and prototype tests verify no percentage display.",
            "safety": "Reduces false precision and clinical misinterpretation.",
            "status": "complete",
            "artifacts": ["risk_engine/models", "prototype/risk-first-v3"],
            "final": "implemented",
            "restriction": "External validation did not trigger reconsideration because no post-result scope change is allowed and the task explicitly retains the course display policy.",
        },
        "D9": {
            "rationale": "BMI improves current-status ranking but is outcome-adjacent and not a short-term behavior.",
            "evidence": "R3 development/external AUC 0.838/0.850, with preserved tier labeling and noncausal wording.",
            "modules": ["src/risk_engine_v3.py", "prototype/risk-first-v3/app.js"],
            "tiers": ["R3"],
            "behavior": "BMI selects Body-supported R3 only when observed or derived from observed height/weight; never creates an action.",
            "validation": "Observed-vs-imputed BMI routing tests and prototype content test.",
            "safety": "Avoids weight stigma, causal claims, and advice based on imputed body data.",
            "status": "complete",
            "artifacts": ["test_results/pytest_risk_engine_router.txt", "external_validation_2011_2012/results/external_calibration_metrics.csv"],
            "final": "implemented",
            "restriction": "R3 remains current-status screening, not future risk or causal explanation.",
        },
        "D10": {
            "rationale": "Project evidence should prioritize actions while official guidance controls direction, wording, and safety.",
            "evidence": "Stable RF support was found for activity, alcohol, sodium, and sedentary domains; guideline-linked rules cover additional observed gaps.",
            "modules": ["src/recommendation_engine_v3.py", "config/guideline_registry_v3.json"],
            "tiers": ["Recommendation Engine"],
            "behavior": "Returns one primary and at most one secondary action after observability, safety, gap, guideline, model-support, severity, and preference gates.",
            "validation": "Seven unit tests plus 9,478-participant development coverage audit.",
            "safety": "No alcohol-start, medication, imputed-input, demographic, BMI, or unsupported action.",
            "status": "complete",
            "artifacts": ["recommendation_engine/recommendation_run_manifest.json", "recommendation_engine/recommendation_primary_domain_summary.csv"],
            "final": "implemented",
            "restriction": "RF importance is unsigned; guideline-only domains rank below stable model-supported gaps.",
        },
        "D11": {
            "rationale": "Food patterns can improve recommendation relevance even when they do not improve predictive AUC.",
            "evidence": "Paired food-pattern prediction delta was approximately -0.001; separate association analysis found one-cycle food signals but no cross-cycle FPED replication.",
            "modules": ["src/recommendation_engine_v3.py", "src/diet_association_v3.py"],
            "tiers": ["Recommendation Engine", "association analysis"],
            "behavior": "Food gaps can trigger approved rules; no food variable is claimed to improve Risk Engine prediction.",
            "validation": "Food rule eligibility tests, missingness audit, FDR, unweighted/BMI sensitivities.",
            "safety": "Separates predictive, association, guideline, coverage, and outcome evidence.",
            "status": "complete with evidence limitation",
            "artifacts": ["diet_association/association_final_evidence_table.csv", "risk_product_v1/food_pattern/food_pattern_incremental_bootstrap.csv"],
            "final": "implemented with restriction",
            "restriction": "FPED food patterns exist only for 2017-2018 and are labeled uncertain for cycle consistency.",
        },
        "D12": {
            "rationale": "Prediction validation and population association inference have different contracts.",
            "evidence": "Diet analysis linked 16,327 adults to WTDRD1, SDMVSTRA, and SDMVPSU; a full Taylor-series survey package was unavailable locally.",
            "modules": ["src/diet_association_v3.py", "scripts/run_diet_association_v3.py"],
            "tiers": ["association analysis only"],
            "behavior": "Risk models remain unweighted participant prediction; diet associations use design-aware weighted inference plus unweighted sensitivity.",
            "validation": "FDR, cycle consistency, unweighted sensitivity, and BMI sensitivity.",
            "safety": "Prevents unweighted results from being described as population representative.",
            "status": "complete with technical restriction",
            "artifacts": ["diet_association/association_run_manifest.json", "diet_association/association_all_models.csv"],
            "final": "implemented with restriction",
            "restriction": "Weighted GLM with stratum fixed effects and PSU-clustered covariance is a design-aware approximation, not a full NHANES Taylor estimator.",
        },
        "D13": {
            "rationale": "A genuinely untouched cycle is needed to test transport across time without recycling the legacy holdout.",
            "evidence": "Official 2011-2012 component schemas were compatible; 5,560 adults were frozen before outcome construction and 2,253 had all five measurements.",
            "modules": ["src/external_cycle_v3.py", "scripts/freeze_external_cycle_v3.py", "scripts/evaluate_external_cycle_v3.py"],
            "tiers": ["R1-R5"],
            "behavior": "One final 2011-2012 evaluation used locked models, calibrators, thresholds, and subgroup restrictions.",
            "validation": "500-bootstrap calibration/policy intervals; age/sex subgroup metrics; no post-result tuning.",
            "safety": "Prevents adaptive overfitting to the external cycle.",
            "status": "complete",
            "artifacts": ["external_validation_2011_2012/external_cohort_freeze_manifest.json", "external_validation_2011_2012/results/external_validation_manifest.json"],
            "final": "implemented",
            "restriction": "Temporal NHANES validation is not prospective clinical or geographic external validation.",
        },
        "D14": {
            "rationale": "The user explicitly limited this task to reversible local work.",
            "evidence": "Start/final Git snapshots and the append-only command ledger record local execution; no remote-write tool or Git mutation was used.",
            "modules": ["scripts/risk_product_v3_audit.py", "reports/risk_product/local_execution_record_v3.md"],
            "tiers": ["all"],
            "behavior": "All v3 additions remain in the working tree and local artifact root.",
            "validation": "Final Git status, patch, hashes, command ledger, and explicit local-only confirmation.",
            "safety": "Preserves user/team ownership of merge, Drive, deployment, and communication decisions.",
            "status": "complete",
            "artifacts": ["git_status_start.txt", "commands.jsonl", "git_status_final.txt", "local_changes.patch"],
            "final": "implemented",
            "restriction": "Final snapshots, patch, manifests, and hashes are local artifacts; no remote or shared write was performed.",
        },
    }


def format_md(registry: dict) -> str:
    rows = []
    for item in registry["decisions"]:
        rows.append(
            f'| {item["decision_id"]} | {item["decision_title"]} | {item["implementation_status"]} | '
            f'`{item["evidence_artifact"][0]}` | `{"; ".join(item["code_artifact"])}` | '
            f'`{item["test_artifact"][0]}` | {item["remaining_limitation"]} | **{item["final_status"]}** |'
        )
    out = [
        "# Approved Decision Registry and Decision-Status Table v3",
        "",
        f'**Date recorded:** {registry["date_recorded"]}  ',
        "**Approval state:** approved  ",
        f'**Canonical source SHA-256:** `{registry["canonical_source_sha256"]}`  ',
        "**Decision rule:** Original approved text is preserved verbatim below. No decision was silently changed.",
        "",
        "## Decision-status table",
        "",
        "| decision_id | decision | implementation_status | evidence_artifact | code_artifact | test_artifact | remaining_limitation | final_status |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "## Full registry",
        "",
    ]
    for item in registry["decisions"]:
        out.extend([
            f'### {item["decision_id"]} — {item["decision_title"]}', "",
            "**Exact approved decision text**", "",
            *[f"> {line}" if line else ">" for line in item["exact_decision_text"].splitlines()], "",
            f'**Status:** approved  ',
            f'**Rationale:** {item["rationale"]}  ',
            f'**Motivating evidence:** {item["evidence_that_motivated_it"]}  ',
            f'**Affected modules:** {", ".join(item["affected_code_modules"])}  ',
            f'**Affected tiers:** {", ".join(item["affected_model_tiers"])}  ',
            f'**Product behavior:** {item["affected_product_behavior"]}  ',
            f'**Validation required/result:** {item["validation_required"]}  ',
            f'**Safety implications:** {item["safety_implications"]}  ',
            f'**Implementation status:** {item["implementation_status"]}  ',
            f'**Artifacts:** {", ".join(item["artifacts_produced"])}  ',
            f'**Remaining limitation:** {item["remaining_limitation"]}  ',
            f'**Final status:** {item["final_status"]}  ',
            f'**Reason for revision:** {item["exact_reason_for_any_revision"]}', "",
        ])
    out.extend([
        "## Revisions and unsuccessful alternatives", "",
        "No approved decision was silently revised or superseded. Evidence-driven fallbacks explicitly authorized by the decisions were used:", "",
        "- D7 fallback: R1/R2 bands were rejected and preserved as INCONCLUSIVE.",
        "- D7 debugging history: the first R2 threshold appeared supported before subgroup abstention, but only three High cases remained and none were positive; the attempt is preserved and a post-abstention utility gate was added.",
        "- D12 restriction: a full Taylor-series survey estimator was unavailable; the result is a design-aware approximation plus unweighted sensitivity, not a population claim.",
        "- D13 fallback was not needed: 2011-2012 was compatible and was evaluated exactly once after cohort freeze.",
        "", "## Decision traceability contract", "",
        "Generated code, metrics, thresholds, calibrators, recommendation rules, prototype states, tests, and report claims reference their governing D IDs in source docstrings, manifests, or artifact metadata.", "",
    ])
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--md-output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for output in (args.json_output, args.md_output):
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite registry: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse_exact_decisions(args.source)
    meta = metadata()
    decisions = []
    for i in range(1, 15):
        decision_id = f"D{i}"
        source = parsed[decision_id]
        item = meta[decision_id]
        decisions.append({
            "decision_id": decision_id,
            "decision_title": source["title"],
            "exact_decision_text": source["exact_decision_text"],
            "date_recorded": RECORDED_DATE,
            "status": "approved",
            "rationale": item["rationale"],
            "evidence_that_motivated_it": item["evidence"],
            "affected_code_modules": item["modules"],
            "affected_model_tiers": item["tiers"],
            "affected_product_behavior": item["behavior"],
            "validation_required": item["validation"],
            "safety_implications": item["safety"],
            "implementation_status": item["status"],
            "artifacts_produced": item["artifacts"],
            "evidence_artifact": item["artifacts"],
            "code_artifact": item["modules"],
            "test_artifact": [
                "test_results/pytest_full_v3_final.txt",
                "test_results/pytest_calibration_threshold_after_optimization.txt",
                "test_results/pytest_risk_engine_router.txt",
                "test_results/pytest_recommendation_engine_v3_after_fix.txt",
                "test_results/pytest_external_cycle_v3.txt",
                "test_results/pytest_prototype_v3.txt",
            ],
            "remaining_limitation": item["restriction"],
            "decision_outcome": "retained",
            "final_status": item["final"],
            "exact_reason_for_any_revision": "No revision. Evidence-driven restrictions/fallbacks were applied only where the approved text explicitly allowed them.",
            "history": [
                {"date": RECORDED_DATE, "event": "approved", "status": "approved"},
                {"date": RECORDED_DATE, "event": "local implementation evaluated", "status": item["final"]},
            ],
        })
    registry = {
        "registry_version": "approved_decisions_v3",
        "date_recorded": RECORDED_DATE,
        "canonical_source": str(args.source),
        "canonical_source_sha256": sha256(args.source),
        "no_silent_deviation": True,
        "decision_count": len(decisions),
        "decisions": decisions,
    }
    args.json_output.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.md_output.write_text(format_md(registry), encoding="utf-8")
    print(json.dumps({
        "decision_count": len(decisions),
        "final_status_counts": {status: sum(d["final_status"] == status for d in decisions) for status in sorted({d["final_status"] for d in decisions})},
        "json_output": str(args.json_output), "md_output": str(args.md_output),
    }, indent=2))


if __name__ == "__main__":
    main()
