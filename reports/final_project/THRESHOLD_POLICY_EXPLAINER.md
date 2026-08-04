# Threshold Policy Explainer

## Why 0.50 was not used

A model score is not automatically a clinical probability, and 0.50 has no special safety meaning. The project selected qualitative-band boundaries only from cross-fitted development predictions, then locked them before external evaluation.

## Overall selection standards

- Low: highest eligible cutoff with pooled NPV ≥0.90, no more than 15% of all positives placed in Low, and cycle-level NPV floor 0.85.
- High: lowest eligible cutoff with specificity ≥0.85, PPV at least 0.05 above tier prevalence, sufficient band size, and cycle-level specificity floor 0.80.
- Middle: Elevated.
- Unsupported tier: Inconclusive; there is no automatic 0.50 fallback.

## Subgroup restriction floors

The overall standards choose a single global policy. The subgroup floors (Low NPV 0.85 and High specificity 0.80) are guardrails used to decide when not to apply that global policy to an age/sex subgroup. They are intentionally lower than the pooled goals because they are minimum safety restrictions, not separate optimized subgroup thresholds. D6 prohibits post-hoc age-specific thresholds; failing subgroups abstain instead.

| Tier | Low | High | Supported | Restrictions | External behavior |
|---|---:|---:|---|---|---|
| ABC_behavior_context_body | 0.2766 | 0.5598 | True | age_group=60+ → Inconclusive (High-band specificity 0.647 < 0.80) | 29.6% Inconclusive in 2011–2012 |
| AB_behavior_context | — | — | False | age_group=40-59 → Inconclusive (Low-band NPV 0.803 < 0.85); age_group=60+ → Inconclusive (Low-band NPV 0.783 < 0.85; High-band specificity 0.453 < 0.80) | 100.0% Inconclusive in 2011–2012 |
| A_behavior | — | — | False | none | 100.0% Inconclusive in 2011–2012 |
| D1_waist | 0.2143 | 0.5192 | True | age_group=60+ → Inconclusive (Low-band NPV 0.815 < 0.85) | 31.0% Inconclusive in 2011–2012 |
| D2_waist_hba1c | 0.2500 | 0.5197 | True | age_group=60+ → Inconclusive (Low-band NPV 0.845 < 0.85) | 31.0% Inconclusive in 2011–2012 |
| D3_waist_hba1c_lipids | 0.2490 | 0.3648 | True | age_group=60+ → Inconclusive (Low-band NPV 0.842 < 0.85); sex=1.0 → Inconclusive (High-band specificity 0.789 < 0.80) | 65.6% Inconclusive in 2011–2012 |

## Approval and interpretation

D4–D8 approved limited R1 support, screening-harm priorities, one global policy first, qualitative bands, and no public numeric percentage. These are versioned **product-policy thresholds**, not medical standards. The 2011–2012 result tested the fixed policy and did not change it.
