# Input Questionnaire Method

## Answer first

The app separates a simple behavior questionnaire from exact model scoring. Simple answers support observed-gap recommendations and data-quality feedback; they do **not** reconstruct the 23-feature NHANES vector. Advanced mode accepts exact trained features and units. Guided mode uses synthetic profiles.

## Recall-quality policy

| Input window | Meaning in this project | Allowed use |
|---|---|---|
| yesterday | single-day snapshot; weak proxy for usual behavior | Display the quality label; never silently upgrade to long-term truth. |
| one day recall | snapshot; retain Day-1 label and never call usual intake | Display the quality label; never silently upgrade to long-term truth. |
| two day average | better short-term estimate but still not usual intake | Display the quality label; never silently upgrade to long-term truth. |
| past seven days | user-friendly recent self-report; recommendation-only unless identical to a trained feature | Display the quality label; never silently upgrade to long-term truth. |
| typical week | self-report for recommendation gap detection; not a reconstruction of NHANES feature engineering | Display the quality label; never silently upgrade to long-term truth. |
| wearable weekly average | future concept; not connected | Display the quality label; never silently upgrade to long-term truth. |
| measured clinical value | stronger data support when units and observability are confirmed | Display the quality label; never silently upgrade to long-term truth. |

## Mode rules

- **Guided:** synthetic/de-identified demonstration profiles; no participant IDs.
- **Simple:** recent or typical-week questions for behavior profile, observed gaps, recommendations, and missing-data feedback. No live risk scoring from fabricated features.
- **Advanced:** exact model-compatible fields, original units, explicit validation, and locked R1–R5 routing.

## Field-level contract

The complete machine-readable table is `config/user_input_mapping_v1.json`. Core simple fields are summarized below.

| Field | Question | Recall/unit | Risk use | Recommendation use | Limitation |
|---|---|---|---|---|---|
| `simple_activity_min` | In a typical week, about how many moderate-equivalent activity minutes do you complete? | typical week; minutes/week | not eligible for trained 23-feature risk score | eligible for physical-activity gap rule | A simple total cannot reconstruct the six activity features used by the risk model. |
| `simple_sedentary_hours` | Over the past seven days, about how many hours per day were you sitting or reclining while awake? | past seven days; hours/day | not eligible for trained risk score | eligible for sedentary gap rule | The 480-minute project trigger is not an official cutoff. |
| `simple_sleep_hours` | Over the past seven days, how many hours did you usually sleep per night? | past seven days; hours/night | not eligible for trained risk score | eligible for sleep gap rule | Duration does not measure quality or diagnose a sleep disorder. |
| `simple_current_smoker` | Do you currently smoke cigarettes? | current; category | not eligible for trained risk score | eligible for smoking-support rule when Yes | Does not measure dependence or readiness. |
| `simple_drinks_week` | Over the past seven days, about how many standard drinks did you have? | past seven days; drinks/week | not eligible for trained risk score | eligible only with observed sex and non-abstinence | Does not capture binge pattern, dependence, interactions, or pregnancy. |
| `simple_never_start_alcohol` | If you do not drink, the app will never recommend starting alcohol. | current; boolean | not eligible | suppresses alcohol action | No alcohol-start advice is permitted. |

## Missingness and safety

Prediction-pipeline imputation can make a numeric model matrix complete, but it never turns a missing value into an observed value for routing, subgroup checks, BMI derivation, or recommendations. Missing simple answers remain missing. No medication advice, demographic action, BMI action, or alcohol-start recommendation is permitted.
