# Reproduction Guide v3

Run commands from the repository root with an activated Python environment. Set `WOHN_MODELING_RUN` to a writable local artifact directory that contains the development inputs. Do not use the already-opened 2011–2012 external cycle as a tuning loop.

```bash
export WOHN_MODELING_RUN=/path/to/modeling_run
python -m pytest -q
```

## Development calibration and threshold policy

Use a fresh output directory so locked artifacts are not overwritten.

```bash
PYTHONPATH=. python scripts/run_calibration_threshold_v3.py \
  --data "$WOHN_MODELING_RUN/generalized_recovery/nhanes_clean.csv" \
  --train-uids "$WOHN_MODELING_RUN/generalized_recovery/splits/train_uids.csv" \
  --engineered "$WOHN_MODELING_RUN/behavior_improvement_v2/training_behavior_extensions.csv" \
  --output-dir "$WOHN_MODELING_RUN/reproduction/risk_engine" \
  --bootstrap-replicates 500

PYTHONPATH=. python scripts/rebuild_threshold_policies_v3.py \
  --root "$WOHN_MODELING_RUN/reproduction/risk_engine" \
  --bootstrap-replicates 500
```

## Recommendation coverage

```bash
PYTHONPATH=. python scripts/run_recommendation_engine_v3.py \
  --behavior "$WOHN_MODELING_RUN/behavior_improvement_v2/training_behavior_extensions.csv" \
  --food "$WOHN_MODELING_RUN/risk_product_v1/food_pattern/food_pattern_participant_features.csv" \
  --rf-support "$WOHN_MODELING_RUN/behavior_improvement_v2/behavior_extension_stability_summary.csv" \
  --guidelines config/guideline_registry_v3.json \
  --output-dir "$WOHN_MODELING_RUN/reproduction/recommendation_engine"
```

## Diet association and external validation

The successful diet-association command and its input hashes remain in the internal artifact root. The cohort-freeze code is `scripts/freeze_external_cycle_v3.py`; the one-shot evaluation code is `scripts/evaluate_external_cycle_v3.py`. Those files document the method, but the released external result is locked and must not be rerun to revise model, calibration, thresholds, or claims.

## Public demo

```bash
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

The public GitHub release excludes machine-specific command logs, patches, environment freezes, the prior local audit-report generator, and local paths. Canonical small derived artifacts required by the demo are under `course_release_v1/`; the selected public reports are locked documentation rather than an invitation to rewrite the historical audit record.
