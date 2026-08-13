# Local demo runbook

## Canonical demo

The canonical demo is the local Streamlit app under `app/`. The older static HTML prototype remains supporting history and is not the default demo.

## Environment and exact command

From the repository root:

```bash
python -m pip install -r app/requirements.txt
PYTHONPATH=. python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open the localhost URL printed by Streamlit. The app does not require an internet connection after dependencies are installed.

## Recommended 75-second presentation route

1. Start on **Welcome**. Point out the educational-screening disclaimer and session-only privacy statement.
2. Select **Guided demo** in the sidebar.
3. Choose **R3 — body-supported example**.
4. Click **Run guided profile**.
5. Show:
   - qualitative `RISK` output;
   - `DATA SUPPORT: Body-supported`;
   - up to two observed reasons;
   - one primary guideline-linked action;
   - the sentence that exact personal percentages are intentionally not displayed.
6. Optionally open **Technical details** and point to tier, calibration version, threshold policy, subgroup restrictions, and limitations.

## Expected routes

| Profile | Expected behavior |
|---|---|
| R1 behavior only | Inconclusive |
| R2 behavior + context | Inconclusive |
| R3 body-supported | R3 tier and qualitative policy band, subject to locked restrictions |
| R4-D3 partial measurements | D3 measurement-supported tier and qualitative policy band, subject to locked restrictions |
| R5 complete rule | Deterministic project-defined 3-of-5 status |

## Reset

Click **Reset assessment session** in the sidebar. This clears the latest assessment and session-only progress entries.

## Known limitations

- It is not diagnosis, treatment, future-disease prediction, or clinical validation.
- The app never displays an exact personal percentage.
- Simple questionnaire mode detects observed gaps and recommendations but does not fabricate the full 23-feature model input.
- Progress and monitoring pages are future concepts and do not update the current risk model.
- No user-entered health data are written to disk, a database, or a remote service by default.

## Offline/failure fallback

1. Keep Streamlit running before screen sharing.
2. If the app does not load, show `demo_backup/01_welcome.png`, `demo_backup/02a_results_page.png`, and the browser-verified `demo_backup/02b_results_and_recommendation_actual.png`.
3. If the audience asks about tracking or governance, show the two files labeled `CONCEPT` in `demo_backup/`.
4. Narrate the same click sequence above; do not claim the screenshots show a deployed service.

## Pre-presentation rehearsal

- Run the demo once from a fresh terminal.
- Confirm the R3 and R4-D3 profiles load.
- Confirm no participant ID or exact personal probability appears.
- Confirm backup images are available without internet.
- Keep the demo to 60–90 seconds.
