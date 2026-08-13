
# Run Me — Final Showcase release candidate

Run from the repository root. No command below performs a remote write.

## 1. Create a local environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Verify the release

```bash
PYTHONPATH=. python -m pytest -q
python -m compileall -q src app scripts tests
git diff --check
```

## 3. Execute the final notebooks in fast artifact-reading mode

```bash
PYTHONPATH=. COURSE_RELEASE_FAST_MODE=1 python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 notebooks/Final_Project_Walkthrough.ipynb
PYTHONPATH=. COURSE_RELEASE_FAST_MODE=1 python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 notebooks/Model_Validation_Walkthrough.ipynb
```

Fast mode reads locked tables/predictions and recomputes displayed checks. Optional full-reproduction cells only print documented commands; they do not rerun the already-opened external cycle or overwrite v1/v2/v3.

## 4. Run the local Streamlit MVP

```bash
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open the local URL shown by Streamlit. The app makes no normal-use remote calls and keeps entries only in session state.

## 5. Optional: rebuild consolidation artifacts

```bash
PYTHONPATH=. python scripts/build_course_release_v1.py --repo . --model-run /path/to/modeling_run
PYTHONPATH=. python scripts/build_course_release_reports.py --repo . --model-run /path/to/modeling_run
WOHN_MODELING_RUN=/path/to/modeling_run PYTHONPATH=. python scripts/build_course_release_figures.py
PYTHONPATH=. python scripts/build_final_notebooks_and_validation.py
```

Use a path to the local modeling-run artifact root. Never use the untouched 2011–2012 result as a tuning loop.
