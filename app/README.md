# Local Streamlit MVP

This app is a local educational current-status screening prototype. It loads the exact locked v3 risk bundles copied into `course_release_v1/locked_models/`; it does not retrain, tune, deploy, save health information, or call a remote service.

## Run

From the repository root:

```bash
python -m pip install -r app/requirements.txt
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

If using another environment:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

## Modes

- Guided demonstration: synthetic R1–R5 profiles with no participant identifiers.
- Simple questionnaire: observed-gap recommendations only; it intentionally does not fabricate the full 23-feature risk input.
- Advanced model input: exact trained-feature names and units for a technical local demonstration.

The Results page never displays an exact personal percentage. Progress and monitoring pages are explicitly labeled as unvalidated future concepts.
