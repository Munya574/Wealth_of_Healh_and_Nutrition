from __future__ import annotations

import streamlit as st

from app.logic import behavior_profile


def render(artifacts) -> None:
    st.title("Simple behavior questionnaire")
    st.caption("Typical-week inputs for gap detection and recommendations. This page does not run the 23-feature risk model.")
    with st.form("simple_behavior"):
        activity = st.number_input("In a typical week, moderate-equivalent activity minutes", 0.0, 10080.0, 120.0, 10.0)
        sedentary_hours = st.number_input("Average sedentary hours per day", 0.0, 24.0, 8.5, 0.5)
        sleep = st.number_input("Usual sleep hours per night", 0.0, 24.0, 6.5, 0.5)
        sodium = st.number_input("Advanced dietary estimate: average sodium (mg/day)", 0.0, 20000.0, 2600.0, 100.0)
        fiber = st.number_input("Advanced dietary estimate: average fiber (g/day)", 0.0, 150.0, 18.0, 1.0)
        smoker = st.checkbox("I currently smoke")
        abstinent = st.checkbox("No alcohol in the past year", value=True)
        drinks = st.number_input("If applicable, estimated alcoholic drinks per week", 0.0, 200.0, 0.0, 1.0, disabled=abstinent)
        sex_label = st.selectbox("Recorded sex code used only for the alcohol safety threshold", ["Prefer not to provide", "1", "2"])
        submitted = st.form_submit_button("Review observed gaps")
    st.info("Data quality: typical-week activity/sleep are self-report; sodium and fiber require a dietary estimate and should not be treated as a precise long-term profile.")
    if submitted:
        values = {
            "total_moderate_equivalent_min_week": activity, "sedentary_min": sedentary_hours * 60,
            "sleep_hours": sleep, "sodium_mg_two_day_mean": sodium, "fiber_g_two_day_mean": fiber,
            "current_smoker": float(smoker), "alcohol_abstinent_past_year": float(abstinent),
            "estimated_drinks_per_week": 0.0 if abstinent else drinks,
        }
        if sex_label != "Prefer not to provide": values["sex"] = float(sex_label)
        st.session_state["latest_result"] = behavior_profile(values, artifacts)
        st.session_state["latest_input"] = values
        st.success("Observed fields reviewed. Open Results to see the safe output contract.")
