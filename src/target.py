"""Metabolic-syndrome component scoring and target construction."""

from __future__ import annotations

import pandas as pd


FLAG_COLUMNS = [
    "waist_flag", "bp_flag", "triglycerides_flag", "hdl_flag", "hba1c_flag",
]


def _nullable_flag(known: pd.Series, positive: pd.Series) -> pd.Series:
    """Return a nullable Int8 flag: 1/0 when known and NA otherwise."""
    result = pd.Series(pd.NA, index=known.index, dtype="Int8")
    result.loc[known] = positive.loc[known].astype("int8")
    return result


def score_metabolic_components(df: pd.DataFrame) -> pd.DataFrame:
    """Create five nullable metabolic-component flags.

    Sex uses NHANES coding (1=male, 2=female).  A negative blood-pressure
    component requires both systolic and diastolic means to be observed; one
    high observed value is sufficient for a positive component.
    """
    required = {
        "sex", "waist_cm", "bp_systolic_mean", "bp_diastolic_mean",
        "triglycerides", "hdl", "hba1c",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"Missing target-construction columns: {missing}")

    out = pd.DataFrame(index=df.index)
    male = df["sex"].eq(1)
    female = df["sex"].eq(2)
    valid_sex = male | female

    out["waist_flag"] = _nullable_flag(
        valid_sex & df["waist_cm"].notna(),
        (male & df["waist_cm"].ge(102)) | (female & df["waist_cm"].ge(88)),
    )

    bp_positive = df["bp_systolic_mean"].ge(130) | df["bp_diastolic_mean"].ge(85)
    bp_known = bp_positive | df[["bp_systolic_mean", "bp_diastolic_mean"]].notna().all(axis=1)
    out["bp_flag"] = _nullable_flag(bp_known, bp_positive)

    out["triglycerides_flag"] = _nullable_flag(
        df["triglycerides"].notna(), df["triglycerides"].ge(150)
    )
    out["hdl_flag"] = _nullable_flag(
        valid_sex & df["hdl"].notna(),
        (male & df["hdl"].lt(40)) | (female & df["hdl"].lt(50)),
    )
    out["hba1c_flag"] = _nullable_flag(df["hba1c"].notna(), df["hba1c"].ge(5.7))
    return out


def build_metabolic_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Return component flags, strict label, and deterministic primary label.

    The strict label requires all five components. The primary label applies a
    generalized deterministic rule for any missing component pattern:

    - positive when at least three observed components are already positive;
    - negative when even treating every missing component as positive cannot
      reach three;
    - unresolved otherwise.

    No marker is imputed or guessed. A label is recovered only when every possible
    value of the missing component(s) leads to the same final class.
    """
    out = score_metabolic_components(df)
    out["metabolic_component_count_known"] = out[FLAG_COLUMNS].sum(
        axis=1, min_count=1
    ).astype("Int8")
    out["metabolic_component_known_n"] = out[FLAG_COLUMNS].notna().sum(axis=1).astype("Int8")

    all_five = out[FLAG_COLUMNS].notna().all(axis=1)
    out["metabolic_syndrome_strict"] = _nullable_flag(
        all_five, out[FLAG_COLUMNS].sum(axis=1).ge(3)
    )

    known_positive = out["metabolic_component_count_known"]
    missing_n = len(FLAG_COLUMNS) - out["metabolic_component_known_n"]
    definitely_positive = known_positive.ge(3).fillna(False)
    definitely_negative = known_positive.add(missing_n).lt(3).fillna(False)
    determinable = definitely_positive | definitely_negative

    out["metabolic_syndrome"] = _nullable_flag(
        determinable,
        definitely_positive,
    )

    out["label_basis"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[all_five, "label_basis"] = "all_5_observed"
    out.loc[~all_five & definitely_positive, "label_basis"] = (
        "missing_components_but_definitely_positive"
    )
    out.loc[~all_five & definitely_negative, "label_basis"] = (
        "missing_components_but_definitely_negative"
    )
    out.loc[~determinable & ~all_five, "label_basis"] = (
        "missing_components_unresolved"
    )
    return out


def add_metabolic_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with all target fields appended."""
    return df.join(build_metabolic_targets(df))
