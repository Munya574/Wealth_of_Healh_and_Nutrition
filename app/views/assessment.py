from __future__ import annotations

import json

import streamlit as st

from app.logic import BASE_BEHAVIOR, demo_profiles, run_assessment


def _show_result(payload) -> None:
    if not payload:
        st.info("Run a guided, simple, or advanced assessment first.")
        return
    if payload.get("errors"):
        for error in payload["errors"]: st.error(error)
        return
    risk, rec = payload["risk"], payload["recommendation"]
    c1, c2 = st.columns(2)
    c1.metric("RISK", risk["risk_result"])
    c2.metric("DATA SUPPORT", risk["data_support_label"])
    st.caption(f"Profile: {payload['profile_type']}. Exact personal percentages are intentionally not displayed.")
    st.subheader("Why")
    reasons = list(risk.get("top_observed_reasons", ()))[:2] or list(risk.get("abstention_flags", ()))[:2]
    for reason in reasons: st.write(f"• {reason}")
    st.subheader("What you can do")
    if rec.get("primary_action"):
        st.success(rec["primary_action"])
        if rec.get("secondary_action"): st.write("Optional second action:", rec["secondary_action"])
    else:
        st.info(rec.get("abstention_reason") or "No eligible action was generated.")
    with st.expander("Technical details"):
        st.write("Tier:", risk["assessment_tier"])
        st.write("Data used:", ", ".join(risk.get("data_blocks_used", ())))
        st.write("Missing blocks:", ", ".join(risk.get("data_blocks_missing", ())) or "None")
        st.write("Model version:", risk.get("model_version"))
        st.write("Calibration:", risk.get("calibration_version"))
        st.write("Threshold policy:", risk.get("threshold_policy_version"))
        st.write("Subgroup restrictions:", "; ".join(risk.get("subgroup_restrictions", ())) or "None")
        st.write("Abstention:", "; ".join(risk.get("abstention_flags", ())) or "None")
        if rec.get("guideline_source"): st.write("Recommendation evidence:", rec["guideline_source"])
        if rec.get("safety_notes"): st.write("Safety:", " ".join(rec["safety_notes"]))
        st.write("Limitations:", " ".join(risk.get("limitations", ())))


def guided(artifacts) -> None:
    st.title("Guided demonstration")
    st.caption("Synthetic profiles contain no participant IDs and are used only to demonstrate the locked routing contract.")
    profiles = demo_profiles()
    label = st.selectbox("Choose a synthetic profile", list(profiles))
    if st.button("Run guided profile", type="primary"):
        st.session_state["latest_result"] = run_assessment(profiles[label], artifacts, profile_type="synthetic guided demonstration")
        st.session_state["latest_input"] = profiles[label]
    _show_result(st.session_state.get("latest_result"))


def advanced(artifacts) -> None:
    st.title("Advanced model input")
    st.caption("Technical demonstration with exact trained-model feature names and units. Missing values are allowed but can force Inconclusive.")
    default = {**BASE_BEHAVIOR, "age": 44.0, "sex": 2.0, "bmi": 30.0}
    text = st.text_area("JSON input", json.dumps(default, indent=2), height=420)
    st.info("Body: BMI kg/m² (or height_cm + weight_kg). Measurements: waist_cm, hba1c %, HDL mg/dL, triglycerides mg/dL. R5 uses five observed 0/1 component flags.")
    if st.button("Run locked model", type="primary"):
        try:
            values = json.loads(text)
            if not isinstance(values, dict): raise ValueError("JSON must be an object")
            st.session_state["latest_result"] = run_assessment(values, artifacts, profile_type="user-entered advanced input")
            st.session_state["latest_input"] = values
        except Exception as exc:
            st.error(f"Input could not be read: {exc}")
    _show_result(st.session_state.get("latest_result"))


def results() -> None:
    st.title("Results")
    _show_result(st.session_state.get("latest_result"))
