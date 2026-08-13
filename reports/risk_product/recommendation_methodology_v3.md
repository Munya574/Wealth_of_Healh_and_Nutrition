# Recommendation Methodology v3

## Purpose

The Recommendation Engine is separate from the Risk Engine (D3). It converts directly observed modifiable gaps into at most two safe, guideline-linked actions. It does not estimate treatment effect.

## Deterministic sequence

1. Exclude missing or imputed behaviors.
2. Apply safety and contraindication gates.
3. Identify a genuine observed gap.
4. Require a matching versioned official rule.
5. Rank first by stable project RF support, then gap severity, then explicit user preference/feasibility.
6. Return one primary and at most one secondary action.
7. Keep observed gap, project association support, and guideline basis separate in the output.

Stable RF support was available for: physical_activity=0.0416, alcohol_safety=0.0279, sodium=0.0026, sedentary_time=0.0025. This support is unsigned prioritization evidence; it never decides causal direction. Official guidance controls direction, range, wording, and safety (D10).

## Safety rules

- Never advise a non-drinker to begin alcohol.
- No medication selection or advice.
- No action from an imputed value.
- Age, sex, race, income, and BMI cannot be direct actions.
- No causal claim from RF importance or diet association.
- Abstain when there is no observed guideline-linked eligible gap.

## Implemented official rules

| Domain | Guideline ID | Issuer | Range/direction | Source |
|---|---|---|---|---|
| physical_activity | HHS_PA_ADULT_AEROBIC_2018 | U.S. Department of Health and Human Services, Office of Disease Prevention and Health Promotion | 150–300 minutes/week moderate intensity, 75–150 minutes/week vigorous intensity, or an equivalent combination; muscle strengthening at least 2 days/week. | https://odphp.health.gov/our-work/nutrition-physical-activity/physical-activity-guidelines/current-guidelines/top-10-things-know |
| sedentary_time | HHS_PA_MOVE_MORE_SIT_LESS_2018 | U.S. Department of Health and Human Services, Office of Disease Prevention and Health Promotion | No single official daily sedentary-minute cutoff or required break interval. | https://odphp.health.gov/our-work/nutrition-physical-activity/physical-activity-guidelines/about-physical-activity-guidelines/questions-answers |
| sleep_duration | CDC_SLEEP_ADULT_7H_2024 | U.S. Centers for Disease Control and Prevention | At least 7 hours per night for most adults. | https://www.cdc.gov/heart-disease/about/sleep-and-heart-health.html |
| sodium | FDA_SODIUM_DV_2300 | U.S. Food and Drug Administration | Less than 2,300 mg/day Daily Value. | https://www.fda.gov/food/nutrition-education-resources-materials/sodium-your-diet |
| fiber | FDA_FIBER_DV_28G | U.S. Food and Drug Administration | 28 g/day Daily Value on a 2,000 calorie reference diet. | https://www.fda.gov/food/nutrition-facts-label/daily-value-nutrition-and-supplement-facts-labels |
| whole_grains | USDA_MYPLATE_WHOLE_GRAINS | U.S. Department of Agriculture, MyPlate | Make at least half of grain choices whole grain. | https://www.myplate.gov/sites/default/files/2024-06/TipSheet-4-Make-Half-Your-Grains.pdf |
| fruit | USDA_MYPLATE_FRUIT | U.S. Department of Agriculture, MyPlate | Use the individualized MyPlate Plan; the prototype only flags an observed Day 1 intake below 1 cup as a clear gap. | https://www.myplate.gov/eat-healthy/fruits |
| vegetables | USDA_MYPLATE_VEGETABLES | U.S. Department of Agriculture, MyPlate | Use the individualized MyPlate Plan; the prototype only flags an observed Day 1 intake below 1 cup as a clear gap. | https://www.myplate.gov/web/web/eat-healthy/vegetables |
| added_sugar | FDA_ADDED_SUGAR_DV_50G | U.S. Food and Drug Administration | 50 g/day Daily Value on a 2,000 calorie reference diet. | https://www.fda.gov/food/nutrition-facts-label/added-sugars-nutrition-facts-label |
| smoking | CDC_TOBACCO_QUIT_SUPPORT | U.S. Centers for Disease Control and Prevention | Call 1-800-QUIT-NOW or use a qualified professional support resource. | https://www.cdc.gov/tobacco/about/how-to-quit.html |
| alcohol_safety | NIAAA_ALCOHOL_SAFETY_CURRENT | National Institute on Alcohol Abuse and Alcoholism | Heavy drinking: 8 or more drinks/week for women or 15 or more/week for men; less is better for health. | https://www.niaaa.nih.gov/health-professionals-communities/core-resource-on-alcohol/basics-defining-how-much-alcohol-too-much |

## Coverage audit

| Primary domain | Participants | Share of 9,478 |
|---|---|---|
| sodium | 4248 | 44.82% |
| physical_activity | 3648 | 38.49% |
| alcohol_safety | 398 | 4.20% |
| fiber | 376 | 3.97% |
| sedentary_time | 314 | 3.31% |
| whole_grains | 127 | 1.34% |
| smoking | 109 | 1.15% |
| fruit | 105 | 1.11% |
| sleep_duration | 72 | 0.76% |
| vegetables | 57 | 0.60% |
| ABSTAIN | 15 | 0.16% |
| added_sugar | 9 | 0.09% |

Cycle-level primary action rates were 2013-2014: 99.82%, 2015-2016: 99.75%, 2017-2018: 99.97%. These values mean that the rule system found an eligible action, not that the action is effective, accepted, equitable, or clinically indicated.

## Diet evidence role

Food-pattern variables were retained for gap identification, interpretability, coverage, and separate association analysis (D11). They were not added to the Risk Engine and are not described as improving prediction.
