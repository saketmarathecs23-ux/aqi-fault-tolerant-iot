"""Stuck-sensor and drift handling in the edge node (src/stuck_drift.py), and the CPCB formula behind it."""
import math

import pandas as pd
import pytest

from src import config
from src.cpcb import aqi_from_pollutants, subindex
from src.edge_node import EdgeProcessor, RECON_OFFSET, RECON_TOL, STUCK_WEIGHTS, pm25_subindex


def rows(readings, start="2020-01-01"):
    """Synthetic stream: each reading is a dict of the fields it has; the other pollutants are missing."""
    dates = pd.date_range(start, periods=len(readings))
    out = []
    for i, (d, r) in enumerate(zip(dates, readings)):
        msg = {"seq": i, "city": config.CITY, "date": str(d.date()), **{p: None for p in config.POLLUTANTS}}
        msg.update(r)
        out.append(msg)
    return out


def run(proc, msgs):
    out = []
    for m in msgs:
        out += proc.process(m)
    return out


def reading(aqi, pm25, pm10, no2):
    return {"AQI": aqi, "PM2.5": pm25, "PM10": pm10, "NO2": no2}


# 7 consistent readings (AQI a little above the AQI rebuilt from the pollutants, as in real data), then a high one
CALM = [reading(100 + a, 50 + a, 90 + a, 30 + a) for a in (0, 2, -2, 1, -1, 3, -3)]
HIGH = reading(160, 100, 150, 60)


def test_cpcb_subindex_and_rebuilt_aqi():
    assert subindex("PM2.5", 45) == pm25_subindex(45) == pytest.approx(75)
    assert subindex("PM10", 80) == pytest.approx(80)
    assert subindex("CO", 12) == pytest.approx(200 + 2 * 100 / 7)       # inside the 10-17 band
    assert subindex("NO2", 1000) == 500 and math.isnan(subindex("NO2", None))
    # highest sub-index wins: PM2.5 45 -> 75, PM10 80 -> 80, NO2 20 -> 25
    assert aqi_from_pollutants({"PM2.5": 45, "PM10": 80, "NO2": 20}) == pytest.approx(80)


def test_rebuilt_aqi_needs_three_pollutants_and_a_particulate():
    assert math.isnan(aqi_from_pollutants({"PM2.5": 45, "PM10": 80}))                 # only two
    assert math.isnan(aqi_from_pollutants({"NO2": 20, "SO2": 10, "CO": 1}))           # no particulate
    assert not math.isnan(aqi_from_pollutants({"PM10": 80, "NO2": 20, "SO2": 10}))


def test_frozen_reading_is_replaced_by_a_blend_when_stuck_fix_is_on():
    msgs = rows(CALM + [HIGH, HIGH])                       # the sensor freezes right after the high reading
    on = run(EdgeProcessor(repair=True, stuck_fix=True), msgs)
    frozen = next(m for m in on if m["date"] == "2020-01-09")
    assert "stuck_reading" in frozen["flags"]
    w = STUCK_WEIGHTS[1]                                   # lead 1 day after the last good reading
    mean = (sum(r["AQI"] for r in CALM) + HIGH["AQI"]) / 8
    assert frozen["features"]["AQI"] == pytest.approx(w * 160 + (1 - w) * mean)
    assert 100 < frozen["features"]["AQI"] < 160           # between the mean and the frozen value
    off = run(EdgeProcessor(repair=True), msgs)             # default edge: unchanged behaviour
    assert next(m for m in off if m["date"] == "2020-01-09")["features"]["AQI"] == 160


def test_a_long_freeze_moves_toward_the_mean_each_day():
    msgs = rows(CALM + [HIGH] * 5)
    out = run(EdgeProcessor(repair=True, stuck_fix=True), msgs)
    est = [m["features"]["AQI"] for m in out if m["date"] >= "2020-01-09"]
    assert len(est) == 4 and all("stuck_reading" in m["flags"] for m in out if m["date"] >= "2020-01-09")
    assert est == sorted(est, reverse=True)                # the lower the weight, the closer to the mean


def test_a_reading_that_differs_in_one_field_is_not_frozen():
    nearly = dict(HIGH, PM10=151)
    out = run(EdgeProcessor(repair=True, stuck_fix=True), rows(CALM + [HIGH, nearly]))
    assert "stuck_reading" not in next(m for m in out if m["date"] == "2020-01-09")["flags"]


def test_too_few_fields_is_not_enough_to_call_a_reading_frozen():
    only_aqi = [{"AQI": 100 + a} for a in (0, 2, -2, 1, -1, 3, -3, 5, 5)]
    out = run(EdgeProcessor(repair=True, stuck_fix=True), rows(only_aqi))
    assert not any("stuck_reading" in m["flags"] for m in out)


def test_aqi_far_above_its_pollutants_is_replaced_by_the_rebuilt_value():
    bad = reading(250, 50, 90, 30)                         # AQI 250 but the pollutants give about 90
    rec = aqi_from_pollutants({"PM2.5": 50, "PM10": 90, "NO2": 30})
    assert 250 > rec + RECON_OFFSET + RECON_TOL
    on = run(EdgeProcessor(repair=True, recon_check=True), rows(CALM + [bad]))
    m = next(m for m in on if m["date"] == "2020-01-08")
    assert "mismatch_AQI" in m["flags"] and m["features"]["AQI"] == pytest.approx(rec + RECON_OFFSET)
    off = run(EdgeProcessor(repair=True), rows(CALM + [bad]))
    assert next(m for m in off if m["date"] == "2020-01-08")["features"]["AQI"] == 250      # off by default


def test_aqi_within_tolerance_and_consistent_data_are_left_alone():
    ok = reading(140, 50, 90, 30)                           # 140 < rebuilt (90) + offset + tolerance
    out = run(EdgeProcessor(repair=True, recon_check=True, stuck_fix=True), rows(CALM + [ok]))
    assert all(not any(f.startswith(("mismatch", "stuck")) for f in m["flags"]) for m in out)
    assert out[-1]["features"]["AQI"] == 140


def test_edge_constants_match_the_calibration_on_training_data():
    from src.calibrate_faults import calibrate_recon, calibrate_stuck
    r = calibrate_recon()
    assert r["tol"] == RECON_TOL and round(r["offset"], 1) == RECON_OFFSET
    assert {k: round(v, 2) for k, v in calibrate_stuck()["weights"].items()} == STUCK_WEIGHTS
