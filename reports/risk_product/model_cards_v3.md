# Model Cards v3

All cards govern an educational current-status screen. None supports diagnosis, treatment, future-risk prediction, or exact user-facing percentages.

## R1 behavior only

- **Role:** INCONCLUSIVE fallback; all user results Inconclusive.
- **Inputs:** energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker.
- **Development:** n=9,478, prevalence=0.343, selected uncalibrated, AUC=0.648, PR-AUC=0.465, Brier=0.212, ECE=0.018.
- **External 2011–2012:** n=4,123, prevalence=0.305, AUC=0.650, PR-AUC=0.435, Brier=0.202, ECE=0.035.
- **Thresholds:** Low=—, High=—; no 0.50 fallback.
- **Restrictions:** none.
- **Known limitation:** D4 requires R1 LIMITED SUPPORT/INCONCLUSIVE; development ROC-AUC 0.648 < 0.70; no fitted calibrator passed the calibration selection policy
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R2 behavior + age/sex

- **Role:** INCONCLUSIVE fallback; all user results Inconclusive.
- **Inputs:** energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker, age, sex.
- **Development:** n=9,478, prevalence=0.343, selected sigmoid, AUC=0.720, PR-AUC=0.539, Brier=0.196, ECE=0.022.
- **External 2011–2012:** n=4,123, prevalence=0.305, AUC=0.714, PR-AUC=0.482, Brier=0.188, ECE=0.025.
- **Thresholds:** Low=—, High=—; no 0.50 fallback.
- **Restrictions:** age_group=40-59 → Inconclusive; age_group=60+ → Inconclusive.
- **Known limitation:** High band failed PPV or minimum-size gate after subgroup abstention
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R3 body-supported

- **Role:** INCONCLUSIVE fallback; validated qualitative bands.
- **Inputs:** energy_kcal_two_day_mean, protein_pct_energy, carb_pct_energy, fat_pct_energy, sat_fat_pct_energy, sugar_g_per_1000kcal, fiber_g_per_1000kcal, sodium_mg_per_1000kcal, potassium_mg_per_1000kcal, sodium_potassium_ratio, vigorous_work_min_week, moderate_work_min_week, transport_min_week, vigorous_rec_min_week, moderate_rec_min_week, total_moderate_equivalent_min_week, sedentary_min, active_sedentary_ratio, sleep_hours, sleep_distance_from_7_to_9, estimated_drinks_per_week, alcohol_abstinent_past_year, current_smoker, age, sex, bmi.
- **Development:** n=9,425, prevalence=0.343, selected isotonic, AUC=0.838, PR-AUC=0.676, Brier=0.154, ECE=0.009.
- **External 2011–2012:** n=4,089, prevalence=0.305, AUC=0.850, PR-AUC=0.665, Brier=0.143, ECE=0.012.
- **Thresholds:** Low=0.2766, High=0.5598; no 0.50 fallback.
- **Restrictions:** age_group=60+ → Inconclusive.
- **Known limitation:** Conservative subgroup abstention and cross-sectional outcome.
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R4-D1 waist

- **Role:** INCONCLUSIVE fallback; validated qualitative bands.
- **Inputs:** waist_cm.
- **Development:** n=5,048, prevalence=0.313, selected isotonic, AUC=0.770, PR-AUC=0.542, Brier=0.174, ECE=0.018.
- **External 2011–2012:** n=2,253, prevalence=0.283, AUC=0.799, PR-AUC=0.549, Brier=0.157, ECE=0.014.
- **Thresholds:** Low=0.2143, High=0.5192; no 0.50 fallback.
- **Restrictions:** age_group=60+ → Inconclusive.
- **Known limitation:** Conservative subgroup abstention and cross-sectional outcome.
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R4-D2 waist + HbA1c

- **Role:** INCONCLUSIVE fallback; validated qualitative bands.
- **Inputs:** waist_cm, hba1c.
- **Development:** n=5,048, prevalence=0.313, selected isotonic, AUC=0.827, PR-AUC=0.642, Brier=0.154, ECE=0.016.
- **External 2011–2012:** n=2,253, prevalence=0.283, AUC=0.857, PR-AUC=0.649, Brier=0.136, ECE=0.016.
- **Thresholds:** Low=0.2500, High=0.5197; no 0.50 fallback.
- **Restrictions:** age_group=60+ → Inconclusive.
- **Known limitation:** Conservative subgroup abstention and cross-sectional outcome.
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R4-D3 waist + HbA1c + lipids

- **Role:** INCONCLUSIVE fallback; validated qualitative bands.
- **Inputs:** waist_cm, hba1c, hdl, triglycerides.
- **Development:** n=5,048, prevalence=0.313, selected sigmoid, AUC=0.888, PR-AUC=0.766, Brier=0.126, ECE=0.033.
- **External 2011–2012:** n=2,253, prevalence=0.283, AUC=0.896, PR-AUC=0.768, Brier=0.116, ECE=0.035.
- **Thresholds:** Low=0.2490, High=0.3648; no 0.50 fallback.
- **Restrictions:** age_group=60+ → Inconclusive; sex=1.0 → Inconclusive.
- **Known limitation:** Conservative subgroup abstention and cross-sectional outcome.
- **Governing decisions:** D4, D5, D6, D7, D8, D1, D9, D13–D14.

## R5 deterministic complete-rule status

- **Role:** reports High when at least 3 of 5 observed project components are positive, otherwise Low.
- **Calibration:** not applicable; this is the label rule, so evaluating it against itself would be tautological.
- **User wording:** complete-rule current measurement status, not predicted future risk.
- **Governing decisions:** D1, D3, D7–D8, D13–D14.
