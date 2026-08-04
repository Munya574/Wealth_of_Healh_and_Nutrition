
# Repository Map

| Entry | Role | Current status |
|---|---|---|
| `README.md` | public course overview | canonical |
| `CURRENT_VERSION.md` | exact current release pointer | canonical |
| `RUN_ME.md` | local execution commands | canonical |
| `notebooks/Final_Project_Walkthrough.ipynb` | first-time-reader executable narrative | canonical |
| `notebooks/Model_Validation_Walkthrough.ipynb` | reproducible validation checks | canonical |
| `reports/final_project/` | walkthrough, technical/validation reports, registries, manifests | canonical |
| `figures/story/` | narrative figures | canonical |
| `figures/technical/` | evaluation figures | canonical |
| `figures/product/` | local app screenshots/concepts | canonical |
| `app/` | local session-only Streamlit MVP | canonical product demo |
| `src/` | model/feature/calibration/threshold/recommendation implementations | active source |
| `tests/` | historical, v3, and course-release QA | active QA |
| `course_release_v1/` | portable locked model and derived validation artifacts required by the app/tests | canonical runtime artifacts; machine-specific audit logs excluded from public release |
| `reports/risk_product/` | selected current v3 scientific reports and decisions | supporting source-of-truth documentation; machine-specific execution history excluded |
| `prototype/risk-first-v3/` | preserved static v3 prototype | historical/current supporting prototype |
| `archive/legacy_manifest.csv` | inventory of retained history | canonical archive index |

The original mixed local worktree was left untouched. This release branch selectively publishes the canonical files above; use the archive manifest before treating an unversioned notebook/report as current.
