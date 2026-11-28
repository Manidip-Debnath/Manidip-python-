"""Statistical procedures: exact unit cases plus Monte Carlo checks that they have their claimed properties
(confidence-interval coverage, family-wise error control, power formula, curve-fit recovery, calibration error)."""
import numpy as np
import pytest

from src.analyze import exact_signflip_p, first_reach, holm, min_detectable, paired_power, seeds_needed, t_ci
from src.deep import _ece, _fit, _pl


@pytest.mark.unit
def test_holm_known_example():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.isnan(holm([np.nan, 0.01])[0]) and holm([np.nan, 0.01])[1] == pytest.approx(0.01)


@pytest.mark.unit
def test_signflip_minimum_p_and_symmetry():
    for n in (3, 5, 6):
        assert exact_signflip_p(np.ones(n)) == pytest.approx(2 / 2 ** n)
    v = np.array([0.3, -0.1, 0.2, 0.5])
    assert exact_signflip_p(v) == exact_signflip_p(-v)
    assert np.isnan(exact_signflip_p(np.zeros(4)))


@pytest.mark.unit
def test_first_reach_interpolates_on_log_axis():
    ns, acc = np.array([10, 100]), np.array([0.5, 0.7])
    assert first_reach(ns, acc, 0.6) == pytest.approx(10 ** 1.5)
    assert first_reach(ns, acc, 0.4) == 10
    assert np.isnan(first_reach(ns, acc, 0.8))


@pytest.mark.statistical
def test_t_interval_coverage():
    rng = np.random.default_rng(0)
    hits = sum(lo <= 0.3 <= hi for lo, hi in (t_ci(rng.normal(0.3, 1, 6)) for _ in range(4000)))
    assert abs(hits / 4000 - 0.95) < 0.015


@pytest.mark.statistical
def test_holm_controls_family_wise_error_where_raw_tests_do_not():
    from scipy import stats
    rng = np.random.default_rng(1)
    raw_any = holm_any = 0
    R = 3000
    for _ in range(R):
        p = [stats.ttest_1samp(rng.normal(0, 1, 6), 0).pvalue for _ in range(10)]   # 10 strategies, no true effect
        raw_any += min(p) < 0.05
        holm_any += (holm(p) < 0.05).any()
    assert holm_any / R <= 0.05 + 0.012
    assert raw_any / R > 0.3, "without correction a false 'win' is likely"


@pytest.mark.statistical
def test_power_formula_matches_simulation():
    from scipy import stats
    rng = np.random.default_rng(2)
    d, n = 1.0, 8
    sim = np.mean([stats.ttest_1samp(rng.normal(d, 1, n), 0).pvalue < 0.05 for _ in range(4000)])
    assert abs(paired_power(d, n, 0.05) - sim) < 0.03


@pytest.mark.unit
def test_seeds_needed_and_minimum_detectable_are_consistent():
    assert seeds_needed(1.0, 0.05) < seeds_needed(0.5, 0.05) < seeds_needed(0.5, 0.005)
    sd, n = 0.01, 8
    m = min_detectable(sd, n, 0.05)
    assert paired_power(m / sd, n, 0.05) == pytest.approx(0.8, abs=0.01)


@pytest.mark.whitebox
def test_power_law_fit_recovers_planted_curve():
    ns = np.array([20, 40, 80, 160, 320, 640], float)
    pr = _fit(ns, _pl(ns, 0.85, 2.0, 0.6))
    assert pr is not None and abs(pr[0] - 0.85) < 0.01 and abs(pr[2] - 0.6) < 0.05


@pytest.mark.statistical
def test_ece_small_when_calibrated_large_when_overconfident():
    rng = np.random.default_rng(3)
    conf = rng.uniform(0.3, 1, 20000)
    calibrated = (rng.random(20000) < conf).astype(float)
    over = (rng.random(20000) < conf - 0.25).astype(float)
    assert _ece(conf, calibrated)[0] < 0.02
    assert _ece(conf, over)[0] > 0.2
