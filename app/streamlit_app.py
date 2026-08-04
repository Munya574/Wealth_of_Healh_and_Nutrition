from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.artifact_loader import ArtifactError, load_locked_artifacts
from app.views import assessment, monitoring, progress, questionnaire, welcome


st.set_page_config(page_title="Metabolic Health Research Explorer", page_icon="◉", layout="wide")
st.markdown("""<style>
.block-container{max-width:1180px;padding-top:2.2rem}.stMetric{background:#f4f7f8;border:1px solid #d8e1e5;border-radius:14px;padding:16px}
h1,h2,h3{color:#24313A}.stAlert{border-radius:12px}
</style>""",unsafe_allow_html=True)

try:
    ARTIFACTS = load_locked_artifacts()
except ArtifactError as exc:
    st.error(str(exc)); st.stop()

page = st.sidebar.radio("Navigate", ["Welcome","Guided demo","Simple questionnaire","Advanced input","Results","Progress concept","Monitoring & governance"])
st.sidebar.divider()
st.sidebar.caption("Local-only MVP · locked v3 artifacts · no health data persistence")
if st.sidebar.button("Reset assessment session"):
    for key in ("latest_result","latest_input","weekly_entries"):
        st.session_state.pop(key,None)
    st.rerun()

if page=="Welcome": welcome.render()
elif page=="Guided demo": assessment.guided(ARTIFACTS)
elif page=="Simple questionnaire": questionnaire.render(ARTIFACTS)
elif page=="Advanced input": assessment.advanced(ARTIFACTS)
elif page=="Results": assessment.results()
elif page=="Progress concept": progress.render()
else: monitoring.render()
