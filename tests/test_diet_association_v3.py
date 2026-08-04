import numpy as np

from src.diet_association_v3 import benjamini_hochberg, evidence_label


def test_bh_is_monotonic_in_rank_and_bounded():
    q = benjamini_hochberg([.001, .04, .02, np.nan])
    assert q[0] <= q[2] <= q[1]
    assert np.isnan(q[3])
    assert np.nanmin(q) >= 0 and np.nanmax(q) <= 1


def test_evidence_label_requires_cross_cycle_consistency():
    assert evidence_label(q_value=.01, ci_low=1.05, ci_high=1.30, cycle_concordance=1.0, cycle_n=3) == "directionally stable"
    assert evidence_label(q_value=.01, ci_low=1.05, ci_high=1.30, cycle_concordance=.33, cycle_n=3) == "inconsistent"
    assert evidence_label(q_value=.01, ci_low=1.05, ci_high=1.30, cycle_concordance=None, cycle_n=1) == "uncertain"
    assert evidence_label(q_value=.8, ci_low=.8, ci_high=1.2, cycle_concordance=1.0, cycle_n=3) == "unsupported"
