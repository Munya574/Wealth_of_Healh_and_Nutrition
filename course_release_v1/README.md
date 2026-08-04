# Locked course-release artifacts

This public release contains only the small, versioned artifacts needed to run the local prototype and reproduce the displayed validation checks:

- `locked_models/`: six locked v3 risk bundles;
- `locked_artifacts/`: derived predictions, aggregate metrics, threshold policies, subgroup summaries, recommendation summaries, and exploratory diet tables.

These files are frozen inputs to the release candidate. Do not tune models or thresholds against the untouched 2011–2012 external-cycle results. Machine-specific command logs, Git-status dumps, patches, environment freezes, and local audit files are intentionally excluded from GitHub.
