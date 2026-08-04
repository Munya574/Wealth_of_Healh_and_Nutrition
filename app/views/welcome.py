from __future__ import annotations

import streamlit as st


def render() -> None:
    st.title("Metabolic Health Research Explorer")
    st.caption("A local, educational current-status screening prototype built from NHANES research")
    st.markdown(
        """
        This project asks how much **modifiable behavior data** can tell us about a
        project-defined metabolic-syndrome status, and how assessment changes when
        context, body, or measurement data are added.

        **This is not diagnosis, treatment, future-disease prediction, or clinical validation.**
        Results are qualitative research outputs. Concerning measurements or symptoms
        should be discussed with a qualified health professional.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.info("**Guided demo**\n\nSynthetic profiles show R1–R5 behavior safely.")
    c2.info("**Simple questionnaire**\n\nObserved gaps and guideline-linked actions; no fabricated risk inputs.")
    c3.info("**Advanced input**\n\nExact units for a technical demonstration of locked v3 models.")
    st.subheader("Privacy")
    st.write("Entries remain in this browser session. The app does not write health inputs to disk, a database, or a remote service.")
    st.subheader("Why optional information matters")
    st.write("Behavior-only models had limited discrimination. Age/sex context, observed body information, and partial measurements supported stronger—but still non-clinical—assessment tiers.")
