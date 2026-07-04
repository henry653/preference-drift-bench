import math

from preference_drift.stats import cohen_kappa, mcnemar_exact_p, wilson_ci


def test_wilson_ci_basic():
    low, high = wilson_ci(13, 20)
    assert 0 < low < 0.65 < high < 1
    assert wilson_ci(0, 0) == (0.0, 0.0)
    low0, high0 = wilson_ci(0, 20)
    assert low0 == 0.0 and high0 > 0  # zero successes still has an upper bound


def test_wilson_ci_narrows_with_n():
    lo_small, hi_small = wilson_ci(10, 20)
    lo_big, hi_big = wilson_ci(100, 200)
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_mcnemar_no_discordance():
    assert mcnemar_exact_p(0, 0) == 1.0


def test_mcnemar_symmetric_is_insignificant():
    assert mcnemar_exact_p(5, 5) > 0.5


def test_mcnemar_one_sided_dominance():
    # 0 vs 10 discordant pairs: p = 2 * (1/2^10)
    assert math.isclose(mcnemar_exact_p(0, 10), 2 / 1024)
    assert mcnemar_exact_p(0, 10) < 0.05


def test_mcnemar_symmetry():
    assert mcnemar_exact_p(2, 9) == mcnemar_exact_p(9, 2)


def test_cohen_kappa_perfect_and_chance():
    assert cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    # Independent raters with 50/50 labels -> kappa near 0
    pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
    assert abs(cohen_kappa(pairs)) < 1e-9
    assert cohen_kappa([]) == 0.0
