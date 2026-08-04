"""Deterministic, evidence-linked Recommendation Engine (D3, D10, D11, D14).

The model ranks eligible observed gaps; official guidance supplies direction,
wording, and safety.  The engine never converts association into causation and
never generates an action from imputed values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


RECOMMENDATION_VERSION = "hybrid_guideline_rf_v3"
DECISION_IDS = ("D3", "D10", "D11", "D14")


@dataclass(frozen=True)
class RecommendationResultV3:
    primary_action: str | None
    secondary_action: str | None
    behavior_domain: str | None
    observed_gap: str | None
    gap_severity: str | None
    project_model_support: str | None
    guideline_id: str | None
    guideline_source: str | None
    user_constraint_used: str | None
    difficulty_or_effort: str | None
    short_rationale: str | None
    safety_notes: tuple[str, ...]
    follow_up_measure: str | None
    abstention_reason: str | None
    recommendation_version: str = RECOMMENDATION_VERSION
    decision_ids: tuple[str, ...] = DECISION_IDS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_guideline_registry(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rules = payload.get("rules", [])
    required = {
        "guideline_id", "issuing_organization", "title", "source_url",
        "behavior_domain", "product_wording", "evidence_version",
    }
    for rule in rules:
        missing = required.difference(rule)
        if missing:
            raise ValueError(f"Guideline rule missing fields: {sorted(missing)}")
        if not str(rule["source_url"]).startswith("https://"):
            raise ValueError("Only HTTPS official-source rules are permitted")
    if len({rule["guideline_id"] for rule in rules}) != len(rules):
        raise ValueError("Guideline IDs must be unique")
    return payload


def load_project_support(path: str | Path) -> dict[str, float]:
    """Map behavior domains to stable RF support without inferring direction."""
    frame = pd.read_csv(path)
    importance_col = next(
        (name for name in ("permutation_importance_mean", "importance_mean", "mean_importance") if name in frame),
        None,
    )
    feature_col = next((name for name in ("feature", "feature_name") if name in frame), None)
    if importance_col is None or feature_col is None:
        raise KeyError("RF stability artifact lacks feature and importance columns")
    mapping = {
        "vigorous_rec_min_week": "physical_activity",
        "moderate_rec_min_week": "physical_activity",
        "total_moderate_equivalent_min_week": "physical_activity",
        "active_sedentary_ratio": "sedentary_time",
        "sedentary_min": "sedentary_time",
        "sleep_hours": "sleep_duration",
        "sleep_distance_from_7_to_9": "sleep_duration",
        "sodium_mg_per_1000kcal": "sodium",
        "sodium_mg_two_day_mean": "sodium",
        "fiber_g_per_1000kcal": "fiber",
        "fiber_g_two_day_mean": "fiber",
        "estimated_drinks_per_week": "alcohol_safety",
        "alcohol_abstinent_past_year": "alcohol_safety",
        "current_smoker": "smoking",
    }
    support: dict[str, float] = {}
    for row in frame.to_dict(orient="records"):
        if "stable_top_feature" in frame and not bool(row["stable_top_feature"]):
            continue
        domain = mapping.get(str(row[feature_col]))
        if domain:
            value = max(0.0, float(row[importance_col]))
            support[domain] = max(support.get(domain, 0.0), value)
    return support


def _number(values: Mapping[str, Any], field: str, imputed: set[str]) -> float | None:
    if field in imputed or field not in values or values[field] is None:
        return None
    try:
        value = float(values[field])
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def _first_number(values: Mapping[str, Any], fields: Iterable[str], imputed: set[str]) -> tuple[float | None, str | None]:
    for field in fields:
        value = _number(values, field, imputed)
        if value is not None:
            return value, field
    return None, None


def _rule_map(registry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(rule["behavior_domain"]): dict(rule) for rule in registry["rules"]}


def _candidate(
    *, domain: str, rule: Mapping[str, Any], observed_gap: str,
    severity: float, severity_label: str, effort: str, follow_up: str,
    safety: Iterable[str], support: Mapping[str, float], constraint: str,
) -> dict[str, Any]:
    score = float(support.get(domain, 0.0))
    return {
        "domain": domain,
        "action": str(rule["product_wording"]),
        "observed_gap": observed_gap,
        "severity": max(0.0, min(1.0, float(severity))),
        "severity_label": severity_label,
        "effort": effort,
        "follow_up": follow_up,
        "safety": tuple(safety),
        "support": score,
        "constraint": constraint,
        "rule": dict(rule),
    }


def recommend_actions(
    observed_values: Mapping[str, Any],
    guideline_registry: Mapping[str, Any],
    *,
    project_support: Mapping[str, float] | None = None,
    imputed_fields: Iterable[str] = (),
    constraints: Mapping[str, Any] | None = None,
) -> RecommendationResultV3:
    """Return one primary and at most one secondary observed-gap action."""
    imputed = set(imputed_fields)
    support = dict(project_support or {})
    constraints = dict(constraints or {})
    blocked = set(constraints.get("blocked_domains", ()))
    preferred = set(constraints.get("preferred_domains", ()))
    rules = _rule_map(guideline_registry)
    candidates: list[dict[str, Any]] = []

    def allowed(domain: str) -> bool:
        return domain in rules and domain not in blocked

    activity = _number(observed_values, "total_moderate_equivalent_min_week", imputed)
    if activity is None:
        moderate = _number(observed_values, "moderate_rec_min_week", imputed)
        vigorous = _number(observed_values, "vigorous_rec_min_week", imputed)
        if moderate is not None or vigorous is not None:
            activity = (moderate or 0.0) + 2.0 * (vigorous or 0.0)
    if activity is not None and activity < 150 and allowed("physical_activity"):
        candidates.append(_candidate(
            domain="physical_activity", rule=rules["physical_activity"],
            observed_gap=f"Observed {activity:.0f} moderate-equivalent min/week versus the 150 min/week lower guideline bound.",
            severity=(150 - activity) / 150, severity_label="large" if activity < 75 else "moderate",
            effort="Two short sessions; adapt pace and duration to current ability.",
            follow_up="Directly observed moderate-equivalent activity minutes next week.",
            safety=(rules["physical_activity"]["contraindications"],), support=support,
            constraint="preferred domain" if "physical_activity" in preferred else "none",
        ))

    sedentary = _number(observed_values, "sedentary_min", imputed)
    if sedentary is not None and sedentary >= 480 and allowed("sedentary_time"):
        candidates.append(_candidate(
            domain="sedentary_time", rule=rules["sedentary_time"],
            observed_gap=f"Observed sedentary time was {sedentary:.0f} min/day; 480 min is a project review trigger, not an official cutoff.",
            severity=min((sedentary - 360) / 480, 1), severity_label="large" if sedentary >= 600 else "moderate",
            effort="One brief break in a routine sitting period.",
            follow_up="Directly observed sedentary minutes and completed movement breaks.",
            safety=(rules["sedentary_time"]["contraindications"],), support=support,
            constraint="preferred domain" if "sedentary_time" in preferred else "none",
        ))

    sleep = _number(observed_values, "sleep_hours", imputed)
    if sleep is not None and sleep < 7 and allowed("sleep_duration"):
        candidates.append(_candidate(
            domain="sleep_duration", rule=rules["sleep_duration"],
            observed_gap=f"Observed usual sleep was {sleep:.1f} hours/night, below 7 hours.",
            severity=min((7 - sleep) / 3, 1), severity_label="large" if sleep < 5.5 else "moderate",
            effort="One consistent sleep/wake schedule change.",
            follow_up="Directly reported sleep duration and daytime sleepiness.",
            safety=(rules["sleep_duration"]["contraindications"],), support=support,
            constraint="preferred domain" if "sleep_duration" in preferred else "none",
        ))

    sodium, _ = _first_number(observed_values, ("sodium_mg_two_day_mean", "sodium_mg"), imputed)
    if sodium is not None and sodium > 2300 and allowed("sodium"):
        candidates.append(_candidate(
            domain="sodium", rule=rules["sodium"],
            observed_gap=f"Observed dietary estimate was {sodium:.0f} mg/day versus the 2,300 mg Daily Value.",
            severity=min((sodium - 2300) / 2300, 1), severity_label="large" if sodium >= 3450 else "moderate",
            effort="One label comparison and one lower-sodium substitution.",
            follow_up="Observed sodium estimate on the next reliable recall.",
            safety=(rules["sodium"]["contraindications"], rules["sodium"]["limitations"]), support=support,
            constraint="preferred domain" if "sodium" in preferred else "none",
        ))

    fiber, _ = _first_number(observed_values, ("fiber_g_two_day_mean", "fiber_g"), imputed)
    if fiber is not None and fiber < 28 and allowed("fiber"):
        candidates.append(_candidate(
            domain="fiber", rule=rules["fiber"],
            observed_gap=f"Observed dietary estimate was {fiber:.1f} g/day versus the 28 g Daily Value reference.",
            severity=(28 - fiber) / 28, severity_label="large" if fiber < 14 else "moderate",
            effort="Add one tolerated fiber-rich food and increase gradually.",
            follow_up="Observed fiber estimate on the next reliable recall.",
            safety=(rules["fiber"]["contraindications"], rules["fiber"]["limitations"]), support=support,
            constraint="preferred domain" if "fiber" in preferred else "none",
        ))

    whole = _number(observed_values, "whole_grain_oz_eq_day1", imputed)
    refined = _number(observed_values, "refined_grain_oz_eq_day1", imputed)
    if whole is not None and refined is not None and whole < refined and allowed("whole_grains"):
        total = max(whole + refined, 1e-9)
        candidates.append(_candidate(
            domain="whole_grains", rule=rules["whole_grains"],
            observed_gap=f"Observed Day 1 grains were {whole:.1f} whole versus {refined:.1f} refined oz-equivalents.",
            severity=min((refined - whole) / total, 1), severity_label="large" if whole / total < .25 else "moderate",
            effort="One grain substitution.", follow_up="Whole-to-total grain share on another reliable recall.",
            safety=(rules["whole_grains"]["contraindications"], rules["whole_grains"]["limitations"]), support=support,
            constraint="preferred domain" if "whole_grains" in preferred else "none",
        ))

    fruit = _number(observed_values, "fruit_cup_eq_day1", imputed)
    if fruit is not None and fruit < 1 and allowed("fruit"):
        candidates.append(_candidate(
            domain="fruit", rule=rules["fruit"],
            observed_gap=f"Observed Day 1 fruit was {fruit:.1f} cup-equivalents; below the conservative 1-cup prototype screen.",
            severity=1 - fruit, severity_label="large" if fruit < .5 else "moderate",
            effort="One whole-fruit serving.", follow_up="Fruit cup-equivalents on another reliable recall.",
            safety=(rules["fruit"]["contraindications"], rules["fruit"]["limitations"]), support=support,
            constraint="preferred domain" if "fruit" in preferred else "none",
        ))

    vegetables = _number(observed_values, "vegetable_cup_eq_day1", imputed)
    if vegetables is not None and vegetables < 1 and allowed("vegetables"):
        candidates.append(_candidate(
            domain="vegetables", rule=rules["vegetables"],
            observed_gap=f"Observed Day 1 vegetables were {vegetables:.1f} cup-equivalents; below the conservative 1-cup prototype screen.",
            severity=1 - vegetables, severity_label="large" if vegetables < .5 else "moderate",
            effort="One vegetable serving.", follow_up="Vegetable cup-equivalents on another reliable recall.",
            safety=(rules["vegetables"]["contraindications"], rules["vegetables"]["limitations"]), support=support,
            constraint="preferred domain" if "vegetables" in preferred else "none",
        ))

    sugar_tsp = _number(observed_values, "added_sugar_tsp_eq_day1", imputed)
    if sugar_tsp is not None and sugar_tsp * 4 > 50 and allowed("added_sugar"):
        sugar_g = sugar_tsp * 4
        candidates.append(_candidate(
            domain="added_sugar", rule=rules["added_sugar"],
            observed_gap=f"Observed Day 1 added sugar was about {sugar_g:.0f} g ({sugar_tsp:.1f} tsp-equivalents), above the 50 g Daily Value.",
            severity=min((sugar_g - 50) / 50, 1), severity_label="large" if sugar_g >= 75 else "moderate",
            effort="One lower-added-sugar substitution.", follow_up="Added-sugar estimate on another reliable recall.",
            safety=(rules["added_sugar"]["contraindications"], rules["added_sugar"]["limitations"]), support=support,
            constraint="preferred domain" if "added_sugar" in preferred else "none",
        ))

    smoker = _number(observed_values, "current_smoker", imputed)
    if smoker == 1 and allowed("smoking"):
        candidates.append(_candidate(
            domain="smoking", rule=rules["smoking"], observed_gap="Current smoking was directly reported.",
            severity=1.0, severity_label="high-priority safety gap", effort="One support contact; readiness-dependent.",
            follow_up="Self-reported support contact or quit attempt; no medication tracking by this product.",
            safety=(rules["smoking"]["contraindications"],), support=support,
            constraint="preferred domain" if "smoking" in preferred else "none",
        ))

    abstinent = _number(observed_values, "alcohol_abstinent_past_year", imputed)
    drinks = _number(observed_values, "estimated_drinks_per_week", imputed)
    sex = _number(observed_values, "sex", imputed)
    # Abstinence explicitly suppresses alcohol action. Missing sex prevents a
    # threshold-based action rather than guessing a sex-specific limit.
    if abstinent != 1 and drinks is not None and sex in {1, 2} and allowed("alcohol_safety"):
        heavy_limit = 15 if sex == 1 else 8
        if drinks >= heavy_limit:
            candidates.append(_candidate(
                domain="alcohol_safety", rule=rules["alcohol_safety"],
                observed_gap=f"Observed estimate was {drinks:.1f} drinks/week, at or above the NIAAA heavy-use threshold used for this screen.",
                severity=min(drinks / heavy_limit - 1, 1), severity_label="high-priority safety gap",
                effort="One reduction/support step; professional guidance if dependence is possible.",
                follow_up="Directly reported weekly drinks and screening/support use.",
                safety=(rules["alcohol_safety"]["contraindications"], rules["alcohol_safety"]["limitations"]), support=support,
                constraint="preferred domain" if "alcohol_safety" in preferred else "none",
            ))

    if not candidates:
        blocked_note = (
            f" Blocked by user constraints: {', '.join(sorted(blocked))}."
            if blocked
            else ""
        )
        return RecommendationResultV3(
            None, None, None, None, None, None, None, None,
            ", ".join(sorted(blocked)) if blocked else None, None, None, (), None,
            "No eligible directly observed behavior gap had an approved guideline and passed all safety/constraint gates."
            + blocked_note,
        )

    # Stable RF support is the first ranking axis, as approved in D10. It is
    # unsigned association evidence only. Severity and preference break ties.
    candidates.sort(
        key=lambda c: (
            c["support"], c["severity"], int(c["domain"] in preferred), -len(c["action"])
        ),
        reverse=True,
    )
    primary = candidates[0]
    secondary = candidates[1] if len(candidates) > 1 else None
    source = f'{primary["rule"]["issuing_organization"]}: {primary["rule"]["title"]} ({primary["rule"]["source_url"]})'
    model_support = (
        f'Ranked with stable project RF permutation support {primary["support"]:.4f}; '
        "importance is unsigned association evidence, not a causal effect."
        if primary["support"] > 0
        else "No stable project RF support for this domain; eligible guideline-linked gap retained below model-supported gaps."
    )
    rationale = (
        f'{primary["observed_gap"]} {model_support} Direction and safety come from guideline '
        f'{primary["rule"]["guideline_id"]}, not from the model.'
    )
    return RecommendationResultV3(
        primary_action=primary["action"],
        secondary_action=secondary["action"] if secondary else None,
        behavior_domain=primary["domain"],
        observed_gap=primary["observed_gap"],
        gap_severity=primary["severity_label"],
        project_model_support=model_support,
        guideline_id=primary["rule"]["guideline_id"],
        guideline_source=source,
        user_constraint_used=primary["constraint"],
        difficulty_or_effort=primary["effort"],
        short_rationale=rationale,
        safety_notes=primary["safety"],
        follow_up_measure=primary["follow_up"],
        abstention_reason=None,
    )
