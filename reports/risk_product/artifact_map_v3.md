# Artifact Map v3

| Question | Primary artifact | Supporting code/report |
|---|---|---|
| What was approved? | `risk_product_v3/approved_decisions.json` | `approved_decisions_v3.md` |
| What ran during development? | `risk_product_v3/commands.jsonl` (internal artifact root) | `qa_record_v3.md` summarizes public QA evidence |
| What calibrator was selected? | `risk_product_v3/risk_engine/calibration/calibrator_selection.json` | `src/calibration_v3.py` |
| What are calibration metrics? | `risk_product_v3/risk_engine/calibration/calibrator_metric_summary.csv` | `modeling_methodology_v3.md` |
| What thresholds/restrictions are locked? | `risk_product_v3/risk_engine/thresholds/threshold_policies.json` | `src/thresholds_v3.py` |
| What are development band results? | `risk_product_v3/risk_engine/thresholds/band_assignment_summary.csv` | `risk_product_decision_report_v3.md` |
| What models are serialized? | `risk_product_v3/risk_engine/models/` | `src/risk_engine_v3.py` |
| Was the external cohort frozen first? | `risk_product_v3/external_validation_2011_2012/external_cohort_freeze_manifest.json` | `src/external_cycle_v3.py` |
| What happened externally? | `risk_product_v3/external_validation_2011_2012/results/external_validation_manifest.json` | `model_cards_v3.md` |
| Which recommendations were produced? | `risk_product_v3/recommendation_engine/recommendation_outputs_development.csv` | `src/recommendation_engine_v3.py` |
| Which guideline controlled wording? | `config/guideline_registry_v3.json` | `recommendation_methodology_v3.md` |
| What diet associations survived checks? | `risk_product_v3/diet_association/association_final_evidence_table.csv` | `src/diet_association_v3.py` |
| What failed? | `risk_product_v3/commands.jsonl`, `risk_product_v3/diet_association/association_failures.csv` | `decision_log_v3.md` |
| What passed? | `risk_product_v3/test_results/pytest_full_v3_final.txt` | `qa_record_v3.md` |
| What does the user see? | `prototype/risk-first-v3/` | `prototype/risk-first-v3/README.md` |
| What changed locally? | machine-specific manifests and patches retained internally | public release selection is documented in `presentation_package/RELEASE_SELECTION.csv` |

Paths beginning with `risk_product_v3/` resolve under the local artifact root supplied as `WOHN_MODELING_RUN`. Source/report paths resolve under this repository. Machine-specific command logs are intentionally not part of the public release.
