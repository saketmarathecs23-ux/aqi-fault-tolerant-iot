"""Dashboard tests: the data collector, and the Streamlit page rendered headlessly."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import dashboard_data
from src.dashboard_data import Collector

APP = str(Path(__file__).resolve().parent.parent / "src" / "dashboard.py")


def raw_msg(date, aqi):
    return json.dumps({"date": date, "AQI": aqi, "seq": 0, "city": "Bengaluru"})


def pred_msg(date, today, pred, flags=()):
    return json.dumps({"city": "Bengaluru", "date": date, "seq": 0, "aqi_today": today, "pred": pred,
                       "lo": pred - 15, "hi": pred + 20, "category": "Satisfactory", "flags": list(flags)})


def filled_collector():
    c = Collector()
    c.connected = True
    c.ingest("status", b"online")
    for i, d in enumerate(["2020-06-01", "2020-06-02", "2020-06-03"]):
        c.ingest("raw", raw_msg(d, 60 + i))
        c.ingest("prediction", pred_msg(d, 60 + i, 62 + i, flags=["spike_AQI"] if i == 2 else []))
    return c


def test_collector_keeps_latest_per_date_and_orders_series():
    c = filled_collector()
    c.ingest("raw", raw_msg("2020-06-02", 99))              # a newer message for the same date replaces the old
    readings, preds = c.series()
    assert list(readings["date"].dt.strftime("%Y-%m-%d")) == ["2020-06-01", "2020-06-02", "2020-06-03"]
    assert readings.loc[1, "Raw sensor AQI"] == 99
    assert list(preds["date"].dt.strftime("%Y-%m-%d")) == ["2020-06-02", "2020-06-03", "2020-06-04"]  # predicts next day
    assert c.latest_prediction()["date"] == "2020-06-03" and c.status == "online"


def test_recent_table_newest_first_with_flags():
    table = filled_collector().recent_table()
    assert table.iloc[0]["Reading date"] == "2020-06-03" and table.iloc[0]["Edge flags"] == "spike_AQI"


def test_collector_forgets_oldest_dates():
    c = Collector()
    for i in range(dashboard_data.MAX_DAYS + 5):
        date = (pd.Timestamp("2018-01-01") + pd.Timedelta(days=i)).date()
        c.ingest("raw", raw_msg(str(date), 50))
    assert len(c.raw) == dashboard_data.MAX_DAYS


def test_page_renders_with_data():
    dashboard_data.set_collector(filled_collector())
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert any("Predicted AQI tomorrow" in label for label in labels)
    assert any("flagged" in w.value for w in at.warning)          # the spike_AQI edge flag is shown


def test_page_shows_error_when_no_broker():
    c = Collector()
    c.connect = lambda *a, **k: None                              # simulate a broker that cannot be reached
    dashboard_data.set_collector(c)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("No MQTT broker" in e.value for e in at.error)


@pytest.fixture(autouse=True)
def reset_collector():
    yield
    dashboard_data.set_collector(None)
