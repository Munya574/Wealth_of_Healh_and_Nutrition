from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st


def render() -> None:
    st.title("Future longitudinal tracking concept — not validated as an outcome model")
    st.warning("Trends stay in session memory and are not fed into the locked risk model. Improvement in a chart does not prove metabolic improvement.")
    if "weekly_entries" not in st.session_state:
        st.session_state["weekly_entries"] = []
    with st.form("weekly_entry"):
        c1,c2,c3=st.columns(3)
        week=c1.date_input("Week",date.today()); activity=c2.number_input("Activity min/week",0.0,10080.0,150.0,10.0); sleep=c3.number_input("Sleep hours/night",0.0,24.0,7.0,.5)
        c4,c5,c6=st.columns(3)
        sedentary=c4.number_input("Sedentary hours/day",0.0,24.0,8.0,.5); weight=c5.number_input("Weight kg (optional)",0.0,350.0,0.0,.5); adherence=c6.slider("Selected action adherence",0,7,3)
        if st.form_submit_button("Add session-only entry"):
            st.session_state["weekly_entries"].append({"week":str(week),"activity":activity,"sleep":sleep,"sedentary":sedentary,"weight":weight or None,"adherence_days":adherence})
    if st.button("Reset session tracking"):
        st.session_state["weekly_entries"]=[]; st.rerun()
    rows=st.session_state["weekly_entries"]
    if rows:
        d=pd.DataFrame(rows).set_index("week"); st.subheader("Weekly trends"); st.line_chart(d[["activity","sleep","sedentary"]])
        st.subheader("Baseline versus current"); numeric=d.select_dtypes("number"); st.dataframe(pd.DataFrame({"baseline":numeric.iloc[0],"current":numeric.iloc[-1],"change":numeric.iloc[-1]-numeric.iloc[0]}),use_container_width=True)
        st.subheader("Adherence calendar"); st.bar_chart(d[["adherence_days"]])
    else:
        st.info("Add a weekly entry to explore the session-only tracking concept.")
