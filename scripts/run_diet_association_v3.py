#!/usr/bin/env python3
"""Run weighted and unweighted diet–metabolic associations (D11–D12)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.behavior_extensions import build_behavior_extension_dataset
from src.diet_association_v3 import (
    FOOD_PATTERN_EXPOSURES, NUTRIENT_EXPOSURES, OUTCOMES,
    benjamini_hochberg, evidence_label, fit_association,
)


CYCLES = {"2013-2014": "H", "2015-2016": "I", "2017-2018": "J"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_design(raw_dir: Path, demo_paths: dict[str, Path]) -> pd.DataFrame:
    frames = []
    for cycle, suffix in CYCLES.items():
        demo = pd.read_sas(demo_paths[cycle], format="xport")[[
            "SEQN", "SDMVSTRA", "SDMVPSU",
        ]]
        diet_path = raw_dir / f"DR1TOT_{suffix}.xpt"
        diet = pd.read_sas(diet_path, format="xport")[["SEQN", "WTDRD1"]]
        frame = demo.merge(diet, on="SEQN", how="inner", validate="one_to_one")
        frame["SEQN"] = frame["SEQN"].astype("int64")
        frame["uid"] = cycle + "_" + frame["SEQN"].astype(str)
        frame["stratum_id"] = cycle + "_" + frame["SDMVSTRA"].astype("int64").astype(str)
        frame["psu_id"] = frame["stratum_id"] + "_" + frame["SDMVPSU"].astype("int64").astype(str)
        # NHANES pooled-cycle guidance: scale 2-year weights by number of
        # comparable cycles. Constant scaling does not change coefficients.
        frame["WTDRD1"] = frame["WTDRD1"] / len(CYCLES)
        frames.append(frame[["uid", "WTDRD1", "stratum_id", "psu_id"]])
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--demo-h", type=Path, required=True)
    parser.add_argument("--demo-i", type=Path, required=True)
    parser.add_argument("--demo-j", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.clean, args.food, args.demo_h, args.demo_i, args.demo_j]
    inputs += [args.raw_dir / f"DR1TOT_{suffix}.xpt" for suffix in CYCLES.values()]
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite v3 diet association output: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    clean = pd.read_csv(args.clean)
    extended = build_behavior_extension_dataset(clean, args.raw_dir)
    food = pd.read_csv(args.food).drop(columns=["SEQN"], errors="ignore")
    design = load_design(
        args.raw_dir,
        {"2013-2014": args.demo_h, "2015-2016": args.demo_i, "2017-2018": args.demo_j},
    )
    cohort = extended.merge(food, on="uid", how="left", validate="one_to_one")
    cohort = cohort.merge(design, on="uid", how="inner", validate="one_to_one")

    exposures = NUTRIENT_EXPOSURES + FOOD_PATTERN_EXPOSURES
    rows: list[dict] = []
    failures: list[dict] = []
    specs = [
        ("A_minimal_design", True, False, False),
        ("B_expanded_design", True, True, False),
        ("B_expanded_unweighted_sensitivity", False, True, False),
        ("B_expanded_plus_bmi_sensitivity", True, True, True),
    ]
    for exposure in exposures:
        for outcome_label, outcome in OUTCOMES.items():
            for model_name, weighted, expanded, include_bmi in specs:
                try:
                    result = fit_association(
                        cohort, outcome=outcome, exposure=exposure,
                        model_name=model_name, weighted_design=weighted,
                        expanded=expanded, include_bmi=include_bmi,
                    )
                    rows.append({
                        "exposure": exposure, "outcome": outcome_label,
                        "outcome_column": outcome, **result,
                    })
                except Exception as exc:
                    failures.append({
                        "exposure": exposure, "outcome": outcome_label,
                        "model": model_name, "exception_type": type(exc).__name__,
                        "message": str(exc), "traceback": traceback.format_exc(),
                    })
        print(f"completed pooled models for {exposure}", flush=True)

    results = pd.DataFrame(rows)
    failures_frame = pd.DataFrame(failures)
    main_mask = results["model"].eq("B_expanded_design")
    results["q_value_fdr_within_outcome"] = np.nan
    for outcome, index in results.loc[main_mask].groupby("outcome").groups.items():
        results.loc[index, "q_value_fdr_within_outcome"] = benjamini_hochberg(
            results.loc[index, "p_value"]
        )

    # Cycle consistency uses minimally adjusted, design-aware estimates. Food
    # exposures are intentionally single-cycle and therefore cannot establish
    # cross-cycle consistency.
    cycle_rows = []
    for exposure in exposures:
        for outcome_label, outcome in OUTCOMES.items():
            for cycle, group in cohort.groupby("cycle", sort=True):
                if group[exposure].notna().sum() < 150:
                    continue
                try:
                    row = fit_association(
                        group, outcome=outcome, exposure=exposure,
                        model_name="A_minimal_design_cycle", weighted_design=True,
                        expanded=False,
                    )
                    cycle_rows.append({
                        "exposure": exposure, "outcome": outcome_label,
                        "cycle": cycle, **row,
                    })
                except Exception as exc:
                    failures.append({
                        "exposure": exposure, "outcome": outcome_label,
                        "model": f"A_minimal_design_cycle_{cycle}",
                        "exception_type": type(exc).__name__, "message": str(exc),
                        "traceback": traceback.format_exc(),
                    })
            print(f"completed cycle checks for {exposure} × {outcome_label}", flush=True)
    cycles = pd.DataFrame(cycle_rows)

    final_rows = []
    for row in results.loc[main_mask].to_dict(orient="records"):
        subset = cycles[
            cycles["exposure"].eq(row["exposure"]) & cycles["outcome"].eq(row["outcome"])
        ]
        signs = np.sign(subset["log_odds_beta_per_sd"].to_numpy()) if len(subset) else np.array([])
        pooled_sign = np.sign(row["log_odds_beta_per_sd"])
        concordance = float(np.mean(signs == pooled_sign)) if len(signs) else np.nan
        sensitivity = results[
            results["exposure"].eq(row["exposure"])
            & results["outcome"].eq(row["outcome"])
            & results["model"].eq("B_expanded_unweighted_sensitivity")
        ]
        bmi = results[
            results["exposure"].eq(row["exposure"])
            & results["outcome"].eq(row["outcome"])
            & results["model"].eq("B_expanded_plus_bmi_sensitivity")
        ]
        unweighted_or = float(sensitivity.iloc[0]["odds_ratio_per_sd"]) if len(sensitivity) else np.nan
        bmi_or = float(bmi.iloc[0]["odds_ratio_per_sd"]) if len(bmi) else np.nan
        q_value = float(row["q_value_fdr_within_outcome"])
        final_rows.append({
            "exposure": row["exposure"], "outcome": row["outcome"],
            "analytic_n": row["n"], "event_n": row["event_n"],
            "odds_ratio_per_sd": row["odds_ratio_per_sd"],
            "ci_low_95": row["ci_low_95"], "ci_high_95": row["ci_high_95"],
            "p_value": row["p_value"], "q_value_fdr_within_outcome": q_value,
            "exposure_mean": row["exposure_mean"], "exposure_sd": row["exposure_sd"],
            "cycle_n": len(subset), "cycle_direction_concordance": concordance,
            "cycle_estimates": " | ".join(
                f'{item.cycle}:OR={item.odds_ratio_per_sd:.3f}' for item in subset.itertuples()
            ),
            "unweighted_sensitivity_or": unweighted_or,
            "weighted_unweighted_direction_agrees": (
                bool(np.sign(np.log(unweighted_or)) == pooled_sign) if np.isfinite(unweighted_or) else False
            ),
            "bmi_sensitivity_or": bmi_or,
            "evidence_label": evidence_label(
                q_value=q_value, ci_low=row["ci_low_95"], ci_high=row["ci_high_95"],
                cycle_concordance=concordance if np.isfinite(concordance) else None,
                cycle_n=len(subset),
            ),
            "interpretation_limit": "Association only; no causal or treatment-effect claim (D11-D12).",
        })
    final = pd.DataFrame(final_rows).sort_values(
        ["evidence_label", "q_value_fdr_within_outcome", "outcome", "exposure"]
    )

    # Missingness is reported independently of model complete-case filtering.
    missingness = pd.DataFrame({
        "field": exposures + list(OUTCOMES.values()),
        "observed_n": [int(cohort[x].notna().sum()) for x in exposures + list(OUTCOMES.values())],
        "missing_n": [int(cohort[x].isna().sum()) for x in exposures + list(OUTCOMES.values())],
        "missing_rate": [float(cohort[x].isna().mean()) for x in exposures + list(OUTCOMES.values())],
    })

    results.to_csv(args.output_dir / "association_all_models.csv", index=False)
    final.to_csv(args.output_dir / "association_final_evidence_table.csv", index=False)
    cycles.to_csv(args.output_dir / "association_cycle_consistency.csv", index=False)
    pd.DataFrame(failures).to_csv(args.output_dir / "association_failures.csv", index=False)
    missingness.to_csv(args.output_dir / "association_missingness.csv", index=False)

    plot = final.sort_values("q_value_fdr_within_outcome").head(20).copy()
    if len(plot):
        labels = plot["exposure"] + " × " + plot["outcome"]
        y = np.arange(len(plot))
        estimate = np.log(plot["odds_ratio_per_sd"])
        low = np.log(plot["ci_low_95"])
        high = np.log(plot["ci_high_95"])
        fig, ax = plt.subplots(figsize=(10, max(6, .36 * len(plot))))
        ax.errorbar(estimate, y, xerr=[estimate - low, high - estimate], fmt="o", color="#176B87")
        ax.axvline(0, color="black", linewidth=1, linestyle="--")
        ax.set_yticks(y, labels)
        ax.set_xlabel("Log odds ratio per 1 SD exposure (95% CI)")
        ax.set_title("Top FDR-ranked diet–metabolic associations (design-aware approximation)")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(args.output_dir / "association_forest_top20.png", dpi=180)
        fig.savefig(args.output_dir / "association_forest_top20.svg")
        plt.close(fig)

    json.dump(
        {
            "version": "diet_metabolic_association_v3",
            "decision_ids": ["D11", "D12", "D14"],
            "analysis_scope": "Full cleaned adult cohort for separate association analysis; never used to fit or tune Risk Engine calibration/thresholds.",
            "cohort_n_after_design_merge": len(cohort),
            "survey_design": {
                "diet_weight": "WTDRD1 divided by 3 comparable two-year cycles",
                "strata": "SDMVSTRA nested within cycle",
                "psu": "SDMVPSU nested within cycle and stratum",
                "estimator": "weighted binomial GLM with stratum fixed effects and PSU-clustered covariance",
                "restriction": "approximation, not full Taylor-series survey estimation; unweighted sensitivity reported",
            },
            "main_models": {
                "A": "age + sex + cycle",
                "B": "A + total energy (except energy exposure) + smoking + total activity + sleep + income-poverty ratio + education",
                "BMI_sensitivity": "B + BMI; not the main adjustment set",
            },
            "recall_limitation": "Nutrients use one/two-day recall summaries; food patterns use one reliable Day 1 recall and exist only for 2017-2018.",
            "fdr": "Benjamini-Hochberg within each outcome across all tested exposures.",
            "failure_n": len(failures),
            "input_hashes": {str(path): sha256(path) for path in inputs},
        },
        (args.output_dir / "association_run_manifest.json").open("w", encoding="utf-8"),
        indent=2,
    )


if __name__ == "__main__":
    main()
