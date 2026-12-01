"""Edge node + cloud predictor tests (no broker needed): streaming == training features,
and the repair logic handles each fault type."""
import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src.cloud_predictor import Predictor
from src.data_prep import build_features, load_clean
from src.edge_node import FIELDS, EdgeProcessor
from src.features import FEATURE_BASE
from src.mqtt_publisher import SensorReplay, bengaluru_rows
from src.train_model import TARGET

FEATURE_COLS = FIELDS + FEATURE_BASE[1:]


@pytest.fixture(scope="module")
def blr_clean():
    return bengaluru_rows()


@pytest.fixture(scope="module")
def blr_training():
    d = build_features(load_clean())
    return d[d["City"] == config.CITY].set_index("Date")


def stream(proc, rows):
    out = []
    for msg in SensorReplay(rows).messages():
        out += proc.process(msg)
    return out


def test_streaming_features_equal_training_features_repair_off(blr_clean, blr_training):
    """The edge's feature path is the training feature path: every column matches for every day."""
    out = stream(EdgeProcessor(repair=False), blr_clean)
    # Training drops the last day and the few days before a data gap (no next-day label); the
    # stream still computes features for them. Every training day must appear in the stream.
    streamed = [m for m in out if pd.Timestamp(m["date"]) in blr_training.index]
    assert len(streamed) == len(blr_training)
    for m in streamed:
        expected = blr_training.loc[pd.Timestamp(m["date"])]
        for c in FEATURE_COLS:
            got = m["features"][c]
            if got is None:
                assert pd.isna(expected[c]), (m["date"], c)
            else:
                assert got == pytest.approx(expected[c]), (m["date"], c)


def test_repair_on_clean_data_matches_training_except_near_flags(blr_clean, blr_training):
    """On clean data, repair mostly leaves values alone. A rare genuine jump gets called a spike
    and replaced. That changes the row itself, and an AQI repair also changes the next 6 rows
    (lags and the 7-day mean). Every other row must match training exactly."""
    proc = EdgeProcessor(repair=True)
    out = stream(proc, blr_clean)
    flagged_dates = [pd.Timestamp(m["date"]) for m in out if any(f.startswith(("spike", "invalid", "mismatch")) for f in m["flags"])]
    all_dates = list(blr_clean["Date"])
    shadow = set()
    for m in out:
        d = pd.Timestamp(m["date"])
        aqi_flag = any(f in ("spike_AQI", "invalid_AQI") for f in m["flags"])
        if d in flagged_dates:
            i = all_dates.index(d)
            shadow.update(all_dates[i:i + (7 if aqi_flag else 1)])
    compared = 0
    for m in out:
        d = pd.Timestamp(m["date"])
        if d in shadow or d not in blr_training.index:
            continue
        expected = blr_training.loc[d]
        for c in FEATURE_COLS:
            got = m["features"][c]
            assert (pd.isna(expected[c]) if got is None else got == pytest.approx(expected[c])), (d, c)
        compared += 1
    # Each of the 10 fields may falsely flag up to ~1% of clean readings (src/calibrate_edge.py),
    # so about 7% of the whole series carries at least one flag (most of it in 2015-2017). 8% leaves little room: loosen it
    # only if you can explain why more clean readings are flagged.
    assert len(flagged_dates) / len(out) < 0.08, "repair should rarely touch clean data"
    assert compared > 0.9 * len(out)


def make_rows(values, start="2020-01-01"):
    """Small synthetic stream of AQI readings around 100 (pollutants null)."""
    dates = pd.date_range(start, periods=len(values))
    return [{"seq": i, "city": config.CITY, "date": str(d.date()), "AQI": v, **{p: None for p in config.POLLUTANTS}}
            for i, (d, v) in enumerate(zip(dates, values))]


def run(proc, msgs):
    out = []
    for m in msgs:
        out += proc.process(m)
    return out


BASE = [100, 102, 98, 101, 99, 103, 97, 100]     # 8 readings: warm-up done at the 7th


def test_spike_is_repaired_when_on_and_passes_through_when_off():
    msgs = make_rows(BASE + [400, 101])
    on = run(EdgeProcessor(repair=True), msgs)
    off = run(EdgeProcessor(repair=False), msgs)
    spike_on = next(m for m in on if m["date"] == "2020-01-09")
    spike_off = next(m for m in off if m["date"] == "2020-01-09")
    assert "spike_AQI" in spike_on["flags"] and spike_on["features"]["AQI"] == 100   # replaced by last valid
    assert spike_off["features"]["AQI"] == 400


def test_invalid_values_are_repaired():
    for bad in (None, "abc", -5, 9999):
        out = run(EdgeProcessor(repair=True), make_rows(BASE + [bad]))
        last = out[-1]
        assert "invalid_AQI" in last["flags"] and last["features"]["AQI"] == 100, bad


def test_duplicate_is_dropped_when_on_and_kept_when_off():
    msgs = make_rows(BASE)
    msgs = msgs[:7] + [dict(msgs[6])] + msgs[7:]       # day 7 sent twice
    on, off = EdgeProcessor(repair=True), EdgeProcessor(repair=False)
    n_on, n_off = len(run(on, msgs)), len(run(off, msgs))
    assert on.stats["duplicate"] == 1
    assert n_off == n_on + 1


def test_out_of_order_arrival_is_reordered_when_on():
    msgs = make_rows(BASE + [105, 110])
    shuffled = msgs[:8] + [msgs[9], msgs[8]]           # day 10 arrives before day 9
    on = run(EdgeProcessor(repair=True), shuffled)
    day10 = next(m for m in on if m["date"] == "2020-01-10")
    # lag1 of day 10 must be day 9's value (105) even though day 9 arrived after it
    assert on[-1]["date"] == "2020-01-09"              # late message still produces its own features
    clean = run(EdgeProcessor(repair=True), msgs)
    day9_clean = next(m for m in clean if m["date"] == "2020-01-09")
    day9 = next(m for m in on if m["date"] == "2020-01-09")
    assert day9["features"] == day9_clean["features"]  # the late day's own features are correct
    assert day10["features"]["AQI_lag1"] == 100        # day 10 was computed before day 9 arrived (like a dropout)
    assert day9["late"] and not day10["late"]          # the stale prediction is marked, the on-time one is not
    assert not any(m["late"] for m in clean)


def test_stuck_sensor_is_flagged():
    out = run(EdgeProcessor(repair=True), make_rows(BASE + [100, 100, 100]))
    assert any("stuck_AQI" in m["flags"] for m in out)


def test_warmup_emits_nothing_until_7_readings():
    out = run(EdgeProcessor(repair=True), make_rows(BASE))
    assert len(out) == 2 and out[0]["date"] == "2020-01-07"


def test_predictor_matches_model_on_training_rows(blr_clean, blr_training):
    """Stream -> edge -> cloud predictor gives the same number as calling the model on the training row."""
    out = stream(EdgeProcessor(repair=False), blr_clean.head(40))
    pred = Predictor()
    for m in out[-5:]:
        p = pred.predict(m)
        row = blr_training.loc[[pd.Timestamp(m["date"])]]
        expected = pred.model.predict(row[pred.cols])[0]
        assert p["pred"] == pytest.approx(expected, abs=0.01)
        assert p["lo"] <= p["pred"] <= p["hi"] and p["category"]


def make_rows_pm25(pm25_values, aqi=100):
    """Like make_rows, but with a PM2.5 column too (AQI constant, so only PM2.5 can look wrong)."""
    rows = make_rows([aqi] * len(pm25_values))
    for r, v in zip(rows, pm25_values):
        r["PM2.5"] = v
    return rows


def test_pm25_subindex_follows_cpcb_breakpoints():
    from src.edge_node import pm25_subindex
    assert pm25_subindex(0) == 0 and pm25_subindex(30) == 50 and pm25_subindex(60) == 100
    assert pm25_subindex(90) == 200 and pm25_subindex(250) == 400 and pm25_subindex(1000) == 500
    assert pm25_subindex(45) == pytest.approx(75)       # halfway through the 30-60 band


def test_pm25_aqi_crosscheck_catches_a_spike_the_ratio_rule_misses():
    """PM2.5 of 45 with AQI 100 is consistent (sub-index 75). A jump to 150 is only 3.3x the median,
    below the 5x ratio limit, but its sub-index (about 323) is far above the AQI, which is impossible."""
    msgs = make_rows_pm25([45, 46, 44, 45, 47, 45, 46, 150, 45])
    on = {m["date"]: m for m in run(EdgeProcessor(repair=True), msgs)}
    spike = on["2020-01-08"]
    assert "mismatch_PM2.5" in spike["flags"] and "spike_PM2.5" not in spike["flags"]
    assert spike["features"]["PM2.5"] == 46             # replaced by the last good value
    assert not any("PM2.5" in f for f in on["2020-01-07"]["flags"] + on["2020-01-09"]["flags"])
    off = {m["date"]: m for m in run(EdgeProcessor(repair=False), msgs)}
    assert off["2020-01-08"]["features"]["PM2.5"] == 150


def test_pm25_crosscheck_leaves_a_consistent_high_reading_alone():
    """PM2.5 of 150 is fine when the AQI really is high (sub-index 323 against AQI 330)."""
    msgs = make_rows_pm25([150, 152, 148, 150, 151, 149, 150, 153], aqi=330)
    out = run(EdgeProcessor(repair=True), msgs)
    assert out and not any("mismatch_PM2.5" in m["flags"] for m in out)
