"""Leakage checks for the target and the features (Phase 1 acceptance)."""
import subprocess
import sys

import pandas as pd

from src import config
from src.data_prep import build_features, load_clean
from src.features import add_features, add_target, cpcb_category


def _clean():
    return load_clean()


def test_target_is_exactly_next_calendar_day_within_city():
    clean = _clean()
    t = add_target(clean)
    for city, g in t.groupby("City"):
        next_aqi, gap = g["AQI"].shift(-1), (g["Date"].shift(-1) - g["Date"]).dt.days
        ok = gap == 1
        assert (g.loc[ok, "AQI_next"] == next_aqi[ok]).all(), city      # next day's AQI, same city
        assert g.loc[~ok, "AQI_next"].isna().all(), city                # data gap or last row: no label


def test_horizon_target_is_exactly_h_days_later():
    t = add_target(_clean(), horizon=3)
    t = t[t["AQI_next"].notna()]
    lookup = _clean().set_index(["City", "Date"])["AQI"]
    keys = list(zip(t["City"], t["Date"] + pd.Timedelta(days=3)))
    assert (lookup.loc[keys].to_numpy() == t["AQI_next"].to_numpy()).all()


def test_split_purges_training_rows_whose_answer_is_in_the_test_period():
    from src.train_model import load_data, split_by_date
    train, test, cutoff = split_by_date(load_data())
    assert (train["Date"] + pd.Timedelta(days=1) < cutoff).all()
    assert test["Date"].min() == cutoff


def test_last_row_of_each_city_has_no_target_and_is_dropped():
    clean = _clean()
    t = add_target(clean)
    last = t.groupby("City").tail(1)
    assert last["AQI_next"].isna().all()
    final = build_features(clean)
    assert len(final) < len(t)
    assert final["AQI_next"].notna().all()


def test_no_cross_city_bleed_in_lags():
    clean = _clean()
    f = add_features(clean)
    # Every city starts with NaN lags: nothing was borrowed from the previous city.
    assert f.groupby("City").head(1)["AQI_lag1"].isna().all()
    assert f.groupby("City").head(3)["AQI_lag3"].isna().all()    # lag3 needs 3 earlier rows
    assert f.groupby("City").head(6)["AQI_roll7"].isna().all()   # a 7-row window is not full in the first 6 rows


def test_lag_values_match_previous_rows():
    f = add_features(_clean())
    blr = f[f["City"] == config.CITY].reset_index(drop=True)
    assert blr["AQI_lag1"].iloc[5] == blr["AQI"].iloc[4]
    assert blr["AQI_roll3"].iloc[5] == blr["AQI"].iloc[3:6].mean()


def test_final_table_has_no_warmup_nans_and_keeps_city():
    final = build_features(_clean())
    assert final[["AQI_lag1", "AQI_lag3", "AQI_roll7", "AQI_next"]].notna().all().all()
    assert "City" in final.columns and "City_Bengaluru" in final.columns


def test_cpcb_bands():
    assert [cpcb_category(x) for x in (0, 50, 51, 200, 201, 400, 401)] == [
        "Good", "Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def test_features_module_has_no_project_imports():
    code = "import sys; import src.features; print([m for m in sys.modules if m.startswith('src.')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=config.ROOT)
    assert "src.features" in out.stdout
    assert "src.config" not in out.stdout and "src.data_prep" not in out.stdout
    assert "src.train_model" not in out.stdout
