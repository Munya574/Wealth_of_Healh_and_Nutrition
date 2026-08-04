from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.title("Monitoring and governance concept")
    st.caption("Synthetic illustration only. No live monitoring, retraining, or deployment currently exists.")
    d=pd.DataFrame({"check":["Input drift","Missingness drift","Calibration ECE","Abstention rate","Unsafe recommendation events"],"illustrative value":[.10,.18,.04,.27,0.0],"review trigger":[.15,.20,.05,.35,0.0]})
    st.dataframe(d,use_container_width=True,hide_index=True)
    st.bar_chart(d.set_index("check")[["illustrative value","review trigger"]])
    st.markdown("""
    **Future review loop**

    1. Check input and missingness distributions by model tier.
    2. Re-estimate calibration and threshold utility when new labeled follow-up exists.
    3. Audit age/recorded-sex subgroups, abstention, and unsafe recommendation events.
    4. Freeze versions and require review before any retraining or guideline update.
    5. Escalate a safety event immediately; monitoring without ground truth cannot prove safety.
    """)
