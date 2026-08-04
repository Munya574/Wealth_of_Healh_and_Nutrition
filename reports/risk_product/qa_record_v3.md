# QA Record v3

## Automated result

- Pre-v3 baseline: 49 tests passed.
- Final complete suite: **77 passed**, one non-failing joblib physical-core detection warning, 2.84 seconds.
- Component coverage includes fold-safe calibration, absence of legacy-holdout loading, serialization, probability bounds, threshold boundaries, no 0.50 fallback, R1–R5 routing, observed/imputed rules, R5, subgroup abstention, Recommendation Engine safety/linkage, diet FDR labels, external cohort freezing, prototype contract, and all legacy tests.

Evidence: `risk_product_v3/test_results/pytest_baseline.txt` and `risk_product_v3/test_results/pytest_full_v3_final.txt`.

## Browser QA

The local static prototype was checked at desktop and 390×844 mobile sizes. It had no horizontal overflow, showed R1 as Inconclusive/Limited, showed R5 as complete-rule status, displayed no percentages, limited WHY/actions to two, and produced no browser console errors. Evidence is the `local_browser_qa` event in `risk_product_v3/commands.jsonl` plus `tests/test_prototype_v3.py`.

## Scientific QA

- Development and external evidence are labeled separately.
- Calibration and discrimination metrics are not conflated.
- R5 accuracy is not reported against the rule that defines R5.
- Band performance is reported with abstention counts.
- Diet results use FDR/cycle/sensitivity labels and no causal wording.
- Recommendation coverage is not called effectiveness.
- No post-external tuning occurred.

## Known warnings/failures

One joblib warning could not detect physical core count and fell back to logical cores; it does not change correctness. The diet BMI-sensitivity fit for potassium density × HbA1c had numerical overflow and is preserved in `risk_product_v3/diet_association/association_failures.csv`; the main, cycle, and unweighted results remain available and the missing BMI sensitivity is not imputed.
