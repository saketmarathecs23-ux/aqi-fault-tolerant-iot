"""The paired-test statistics (src/paired_test.py) match hand calculations."""
import numpy as np
import pytest

from src.filter_comparison import methods
from src.paired_test import COMPARISONS, SCENARIOS, holm, needed_methods, paired_stats


def test_paired_stats_on_a_known_example():
    b = np.array([10.0, 11, 12, 13, 14])
    a = b - np.array([1.0, 2, 1, 2, 1])               # a is better by 1.4 on average, in every seed
    r = paired_stats(a, b)
    assert r["mean diff"] == pytest.approx(-1.4)
    # sd of the differences = sqrt(0.3) (0.5477); half-width = t(0.975, 4) * sd / sqrt(5) = 2.7764 * 0.2449
    assert r["CI low"] == pytest.approx(-1.4 - 0.6801, abs=1e-3) and r["CI high"] == pytest.approx(-1.4 + 0.6801, abs=1e-3)
    assert r["a better in seeds"] == 5 and r["p (paired t)"] < 0.01 and r["p (Wilcoxon)"] == pytest.approx(0.0625)


def test_identical_results_give_no_difference_and_p_equal_one():
    x = [10.0, 11.0, 12.0, 9.5]
    r = paired_stats(x, x)
    assert r["mean diff"] == 0 and r["p (paired t)"] == 1.0 and r["p (Wilcoxon)"] == 1.0 and r["a better in seeds"] == 0


def test_pairing_matters_when_seeds_differ_a_lot_but_the_gap_is_constant():
    seed_level = np.array([10.0, 20, 30, 40, 50, 60])  # huge seed-to-seed spread
    r = paired_stats(seed_level - 0.5 + np.array([0.01, -0.01, 0.02, -0.02, 0.0, 0.01]), seed_level)
    assert r["p (paired t)"] < 0.001                   # an unpaired test would see nothing in this noise


def test_holm_correction_worked_example():
    # sorted p: 0.01 -> 3*0.01 = 0.03 ; 0.03 -> 2*0.03 = 0.06 ; 0.04 -> max(0.06, 0.04) = 0.06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # 0.5 -> 2*0.5 = 1.0 ; 0.9 -> max(1.0, 1*0.9) = 1.0 (the adjusted values never go down along the sorted list)
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([0.001, 0.2]) == pytest.approx([0.002, 0.2])


def test_every_compared_method_exists_and_belongs_to_a_defined_scenario():
    available = set(methods({}))
    assert set(needed_methods()) <= available
    assert {s for s, _, _ in COMPARISONS} <= set(SCENARIOS)
