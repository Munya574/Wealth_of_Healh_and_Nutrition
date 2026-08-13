# Data-Block Inventory v3

| Tier/block | Model inputs | Observability rule | Output |
|---|---|---|---|
| R1 behavior only | energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R2 behavior + age/sex | energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker, age, sex | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R3 body-supported | energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker, age, sex, bmi | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R4-D1 waist | waist_cm | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R4-D2 waist + HbA1c | waist_cm, hba1c | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R4-D3 waist + HbA1c + lipids | waist_cm, hba1c, hdl, triglycerides | Observed eligibility fields are tier-specific; pipeline imputation is prediction-only | qualitative band or Inconclusive |
| R5 complete-rule | waist_flag, bp_flag, triglycerides_flag, hdl_flag, hba1c_flag | all five observed | deterministic Low/High status |

## Cross-cutting rules

- `uid`, cycle, survey weights, strata/PSU, label fields, and derived component flags are never behavior-model predictors.
- Pipeline imputation supports scoring but never converts a field into an observed input for tier routing, recommendation, BMI derivation, or subgroup checks.
- R3 BMI is used only when directly observed or derived from directly observed height and weight.
- R4 routes in descending information order D3 → D2 → D1 before R3/R2/R1.
- R5 is checked first when all five component flags are observed.

Source of truth: serialized feature lists in `risk_product_v3/risk_engine/models/` and router constants in `src/risk_engine_v3.py`.
