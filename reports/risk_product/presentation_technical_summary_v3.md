# Presentation Technical Summary v3

## One-slide message

We learned that one behavior-only probability was not defensible for every user. The revised product first asks what information is actually observed, routes to R1–R5, shows a qualitative band only when a locked policy is supported, and separately gives one or two guideline-linked actions.

## Results to present

| Tier | Development AUC | External AUC | Public result |
|---|---|---|---|
| R1 behavior only | 0.648 | 0.650 | Inconclusive |
| R2 behavior + age/sex | 0.720 | 0.714 | Inconclusive |
| R3 body-supported | 0.838 | 0.850 | Bands with restrictions |
| R4-D1 waist | 0.770 | 0.799 | Bands with restrictions |
| R4-D2 waist + HbA1c | 0.827 | 0.857 | Bands with restrictions |
| R4-D3 waist + HbA1c + lipids | 0.888 | 0.896 | Bands with restrictions |

- R3 and R4 provide the strongest screening signal; R1/R2 honestly abstain.
- External 2011–2012 was untouched until cohort and artifacts were frozen; no post-result tuning occurred.
- The Recommendation Engine acts only on observed gaps and official guidance; development action coverage was 99.84%.
- Diet results are associations, not proof that advice changes outcomes; 18 associations were directionally stable after FDR/cycle checks.
- The prototype hides exact probabilities and labels data support and limitations.

## What not to say

Do not say “diagnoses metabolic syndrome,” “predicts your future risk,” “clinically validated,” “the recommendation will lower risk,” or “representative causal effect.” Say “educational current-status screening,” “untouched temporal NHANES validation,” “project association,” and “guideline-linked action.”

## Demo sequence

1. Show R1: Inconclusive/Limited Support.
2. Add age/sex: R2 remains Inconclusive because the post-abstention High band failed.
3. Add observed body data: R3 can show a validated qualitative band, except restricted subgroups.
4. Add partial measurements: R4 selects D1/D2/D3.
5. Add all five flags: R5 shows deterministic complete-rule status.
6. Show one primary and one secondary observed-gap action; open details for evidence and limitations.
