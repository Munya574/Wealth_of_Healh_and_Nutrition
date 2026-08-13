# Decision Log v3

The exact approved registry is `approved_decisions_v3.md`; this file records implementation-level choices and rejected alternatives. No D1–D14 decision was silently revised.

| Decision | Evidence | Action | Status |
|---|---|---|---|
| Keep M1 tiers, retire old default | R1 weak; stronger signal with body/measurement blocks | Preserve old RF→LR flow as historical; route R1–R5 | Implemented (D1–D3) |
| Calibrator choice | Cross-fitted Brier/log loss/ECE/slope/AUC guard | R1 raw; R2 sigmoid; R3 isotonic; D1/D2 isotonic; D3 sigmoid | Implemented (D4–D8) |
| R1 bands | Development AUC 0.648; no fitted calibration promotion | Reject bands; Inconclusive/Limited | Evidence fallback (D4, D7) |
| R2 bands | Initial post-abstention High n=3, PPV=0 | Preserve failed attempt; reject whole policy | Evidence fallback (D7) |
| Global thresholds | Development subgroup failures | Keep one global cutoff; abstain rather than age-specific thresholds | Implemented (D6) |
| Probability display | Cross-sectional educational evidence | Store score internally; hide exact percentage | Implemented (D8) |
| BMI | Improves R3 ranking but is outcome-adjacent | Use only observed/derived BMI for R3; never direct action | Implemented (D9) |
| Recommendation direction | RF importance unsigned | RF ranks only; official guideline controls direction/safety | Implemented (D10) |
| Food patterns | Prediction delta did not improve; one-cycle FPED | Use for gaps/coverage/association only | Restricted (D11) |
| Survey estimator | Full Taylor survey library unavailable locally | Design-aware weighted GLM + PSU-cluster covariance + unweighted sensitivity | Restricted, explicit (D12) |
| External cycle | 2011–2012 compatible | Freeze cohort, evaluate once, prohibit tuning | Implemented (D13) |
| Remote work | User prohibited it | Local working tree and audit root only | Implemented (D14) |

## Unsuccessful alternatives retained

The interrupted calibration output, the superseded threshold/model bundles, DNS failure logs, failed test/run attempts, and one diet BMI-sensitivity numerical failure are retained. They are not used as final evidence.
