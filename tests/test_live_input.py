"""aqicn gives PM2.5 as a US-EPA sub-index; check the conversion back to ug/m3 (no network needed)."""
from src.live_input import describe, us_aqi_to_pm25


def test_band_edges_map_to_breakpoint_concentrations():
    assert us_aqi_to_pm25(0) == 0.0
    assert us_aqi_to_pm25(50) == 9.0
    assert us_aqi_to_pm25(101) == 35.5
    assert us_aqi_to_pm25(150) == 55.4
    assert us_aqi_to_pm25(None) is None


def test_saved_reading_137_is_about_50_ugm3():
    # 35.5 + (137 - 101) * (55.4 - 35.5) / (150 - 101) = 50.1
    assert us_aqi_to_pm25(137) == 50.1


def test_describe_keeps_sub_index_and_estimate_apart():
    rec = describe({"aqi": 137, "dominentpol": "pm25", "iaqi": {"pm25": {"v": 137}}})
    assert rec["pm25_us_aqi"] == 137 and rec["pm25_ugm3_est"] == 50.1
    assert "pm25_ugm3" not in rec
