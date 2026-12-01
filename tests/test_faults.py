"""Fault injector behaviour: reproducible, rate-controlled, and each fault does what it says."""
import pytest

from src.fault_injector import KINDS, FaultInjector
from src.mqtt_publisher import SensorReplay, bengaluru_rows


@pytest.fixture(scope="module")
def rows():
    return bengaluru_rows("2019-01-01").head(300)


def run(rows, rate, seed=1, kinds=KINDS):
    inj = FaultInjector(rate, seed, kinds)
    return list(SensorReplay(rows, inj).messages()), inj


def test_zero_rate_changes_nothing(rows):
    out, inj = run(rows, 0.0)
    assert out == list(SensorReplay(rows).messages()) and not inj.stats


def test_same_seed_same_faults_different_seed_differs(rows):
    a, _ = run(rows, 0.2, seed=5)
    b, _ = run(rows, 0.2, seed=5)
    c, _ = run(rows, 0.2, seed=6)
    assert a == b and a != c


def test_fault_event_share_is_close_to_rate(rows):
    _, inj = run(rows, 0.2, seed=3)
    events = sum(inj.stats[k] for k in KINDS)
    assert 0.12 < events / len(rows) < 0.28


def test_dropout_removes_messages(rows):
    out, inj = run(rows, 0.2, kinds=["dropout"])
    assert len(out) == len(rows) - inj.stats["dropout"] > 0


def test_duplicate_adds_messages(rows):
    out, inj = run(rows, 0.2, kinds=["duplicate"])
    assert len(out) == len(rows) + inj.stats["duplicate"]
    dates = [m["date"] for m in out]
    assert len(dates) > len(set(dates))


def test_spike_multiplies_aqi_by_3_to_8(rows):
    out, _ = run(rows, 0.2, kinds=["spike"])
    clean = {m["date"]: m["AQI"] for m in SensorReplay(rows).messages()}
    ratios = [m["AQI"] / clean[m["date"]] for m in out if m["AQI"] != clean[m["date"]]]
    assert ratios and all(3.0 <= r <= 8.0 for r in ratios)


def test_spike_settings_choose_field_and_size_and_are_logged(rows):
    inj = FaultInjector(0.2, 1, ["spike"], spike_range=(1.2, 1.5), spike_fields=["PM2.5"])
    out = list(SensorReplay(rows, inj).messages())
    clean = {m["date"]: m for m in SensorReplay(rows).messages()}
    changed = [m for m in out if m["PM2.5"] != clean[m["date"]]["PM2.5"]]
    assert changed and all(m["AQI"] == clean[m["date"]]["AQI"] for m in out)          # AQI untouched
    assert all(1.2 <= m["PM2.5"] / clean[m["date"]]["PM2.5"] <= 1.5 for m in changed)
    assert {m["date"] for m in changed} == {d for d, kind, f in inj.log if kind == "spike" and f == "PM2.5"}


def test_stuck_length_is_a_setting(rows):
    inj = FaultInjector(0.05, 2, ["stuck"], stuck_len=7)
    list(SensorReplay(rows, inj).messages())
    assert inj.stats["stuck_messages"] == 6 * inj.stats["stuck"] > 0       # 7 frozen readings per event


def test_stuck_repeats_previous_values_for_three_messages(rows):
    out, _ = run(rows, 0.1, kinds=["stuck"])
    clean = list(SensorReplay(rows).messages())
    changed = [i for i, (o, c) in enumerate(zip(out, clean)) if o["AQI"] != c["AQI"]]
    assert changed
    i = changed[0]
    assert out[i]["AQI"] == out[i + 1]["AQI"] == out[i + 2]["AQI"] == clean[i - 1]["AQI"]


def test_delay_reorders_but_loses_nothing(rows):
    out, inj = run(rows, 0.2, kinds=["delay"])
    dates = [m["date"] for m in out]
    assert sorted(dates) == [m["date"] for m in SensorReplay(rows).messages()]   # same set, nothing lost
    assert dates != sorted(dates) and inj.stats["delay"] > 0                       # but out of order


def test_noise_and_drift_are_opt_in():
    assert "noise" not in KINDS and "drift" not in KINDS               # the default fault mix is unchanged


def test_noise_episode_lasts_noise_len_readings_and_perturbs_only_the_chosen_field(rows):
    inj = FaultInjector(0.03, 4, ["noise"], noise_sd=0.3, noise_len=5, noise_fields=["PM2.5"])
    out = list(SensorReplay(rows, inj).messages())
    clean = {m["date"]: m for m in SensorReplay(rows).messages()}
    hit = {d for d, k, f in inj.log if k == "noise"}
    assert hit and all(f == "PM2.5" for _, k, f in inj.log if k == "noise")
    assert len(hit) <= 5 * inj.stats["noise"] and len(hit) >= 4 * inj.stats["noise"] - 5   # about 5 readings per event
    assert all(m["AQI"] == clean[m["date"]]["AQI"] for m in out)                        # AQI untouched
    ratios = [m["PM2.5"] / clean[m["date"]]["PM2.5"] for m in out if m["date"] in hit and clean[m["date"]]["PM2.5"]]
    assert max(ratios) - min(ratios) > 0.3                                              # a real spread, not a constant factor


def test_drift_bias_grows_every_reading_of_the_episode(rows):
    inj = FaultInjector(0.02, 6, ["drift"], drift_rate=0.1, drift_len=6, drift_fields=["AQI"])
    out = list(SensorReplay(rows, inj).messages())
    clean = {m["date"]: m for m in SensorReplay(rows).messages()}
    factors = {}
    for m in out:
        if m["AQI"] != clean[m["date"]]["AQI"]:
            factors[m["date"]] = m["AQI"] / clean[m["date"]]["AQI"]
    assert factors
    assert all(1.0999 <= f <= 1.6001 for f in factors.values())                         # 1 + 0.1 * (1..6)
    assert {1.1, 1.2, 1.3, 1.4, 1.5, 1.6} <= {round(f, 1) for f in factors.values()}     # the full ramp occurs
