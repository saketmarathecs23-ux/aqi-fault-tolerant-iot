"""The comparison filters (src/filter_comparison.py) behave as their textbook definitions say."""
import pandas as pd

from src import config
from src.edge_node import EdgeProcessor
from src.filter_comparison import FilterEdge

BASE = [100, 102, 98, 101, 99, 103, 97]       # 7 normal AQI readings (median 100, MAD 2)


def rows(values, pm25=None):
    dates = pd.date_range("2020-01-01", periods=len(values))
    out = [{"seq": i, "city": config.CITY, "date": str(d.date()), "AQI": v, **{p: None for p in config.POLLUTANTS}}
           for i, (d, v) in enumerate(zip(dates, values))]
    if pm25 is not None:
        for r, v in zip(out, pm25):
            r["PM2.5"] = v
    return out


def last_features(proc, msgs):
    out = []
    for m in msgs:
        out += proc.process(m)
    return out[-1]


def test_no_filter_passes_a_spike_through():
    f = last_features(FilterEdge("none"), rows(BASE + [300]))
    assert f["features"]["AQI"] == 300 and f["flags"] == []


def test_hampel_replaces_a_spike_with_the_window_median():
    f = last_features(FilterEdge("hampel", 3.0), rows(BASE + [300]))
    assert "spike_AQI" in f["flags"] and f["features"]["AQI"] == 100     # median of BASE


def test_hampel_threshold_is_per_field_and_can_be_loosened():
    loose = {**{p: 3.0 for p in config.POLLUTANTS}, "AQI": 100.0}        # t so large that 300 is not an outlier
    f = last_features(FilterEdge("hampel", loose), rows(BASE + [300]))
    assert f["features"]["AQI"] == 300


def test_hampel_leaves_normal_readings_alone():
    f = last_features(FilterEdge("hampel", 3.0), rows(BASE + [101]))
    assert f["flags"] == [] and f["features"]["AQI"] == 101


def test_rolling_median_smooths_every_reading_not_just_outliers():
    f = last_features(FilterEdge("median"), rows(BASE + [300]))
    assert 97 <= f["features"]["AQI"] <= 103                              # the spike is gone
    g = last_features(FilterEdge("median"), rows(BASE + [110]))
    assert g["features"]["AQI"] != 110                                    # a mild, genuine value is also pulled to the median


def test_filters_still_handle_invalid_values_like_the_edge():
    f = last_features(FilterEdge("none"), rows(BASE + [9999]))
    assert "invalid_AQI" in f["flags"] and f["features"]["AQI"] == 97     # last valid value


def test_edge_crosscheck_can_be_switched_off_for_the_ablation():
    pm = [45, 46, 44, 45, 47, 45, 46, 150]                                # 150 is only 3.3x the median
    on = last_features(EdgeProcessor(repair=True), rows([100] * 8, pm))
    off = last_features(EdgeProcessor(repair=True, crosscheck=False), rows([100] * 8, pm))
    assert "mismatch_PM2.5" in on["flags"] and "mismatch_PM2.5" not in off["flags"]
    assert off["features"]["PM2.5"] == 150


def test_filters_can_use_the_pm25_aqi_crosscheck():
    """A loose Hampel (t=100) does not flag PM2.5 = 150 among ~45s, but the cross-check does."""
    pm = [45, 46, 44, 45, 47, 45, 46, 150]
    plain = last_features(FilterEdge("hampel", 100.0), rows([100] * 8, pm))
    both = last_features(FilterEdge("hampel", 100.0, crosscheck=True), rows([100] * 8, pm))
    only = last_features(FilterEdge("none", crosscheck=True), rows([100] * 8, pm))
    assert plain["features"]["PM2.5"] == 150 and plain["flags"] == []
    for f in (both, only):
        assert "mismatch_PM2.5" in f["flags"] and f["features"]["PM2.5"] == 46
