"""QoS loss model: pure logic tests (no broker needed)."""
import random

from src.qos_experiment import MAX_RETRIES, transmit


def totals(qos, loss, n=20000, seed=1):
    rng = random.Random(seed)
    results = [transmit(rng, qos, loss) for _ in range(n)]
    attempts = sum(a for a, _ in results)
    lost = sum(1 for _, d in results if d == 0)
    dups = sum(d - 1 for _, d in results if d > 1)
    return attempts / n, lost / n, dups / n


def test_no_loss_means_one_clean_delivery():
    for qos in (0, 1):
        assert totals(qos, 0.0) == (1.0, 0.0, 0.0)


def test_qos0_loses_about_loss_rate_and_never_retries():
    attempts, lost, dups = totals(0, 0.2)
    assert attempts == 1.0 and dups == 0.0
    assert 0.18 < lost < 0.22


def test_qos1_retries_lose_far_fewer_but_cost_more_and_duplicate():
    a0, lost0, _ = totals(0, 0.2)
    a1, lost1, dups1 = totals(1, 0.2)
    assert lost1 < 0.01 < lost0               # roughly 0.2^(retries+1)
    assert a1 > a0 and dups1 > 0              # the price: extra transmissions and duplicates
    assert lost1 < 0.2 ** (MAX_RETRIES + 1) * 3
