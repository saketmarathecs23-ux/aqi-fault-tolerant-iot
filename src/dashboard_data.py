"""Data side of the dashboard (no Streamlit imports, so it can be unit-tested):
an MQTT collector that keeps the latest readings / predictions / status, plus small helpers."""
import json
import threading

import pandas as pd

from src import config
from src.mqtt_util import make_client

CATEGORY_COLORS = {"Good": "#2E9E5B", "Satisfactory": "#8DBF3F", "Moderate": "#E6C200",
                   "Poor": "#F28C28", "Very Poor": "#E03C31", "Severe": "#9E1F1A"}
MAX_DAYS = 400


class Collector:
    """Listens to aqi/<city>/{raw,prediction,status} and keeps the newest data, keyed by reading date."""

    def __init__(self, city=config.CITY):
        self.city = city
        self.raw, self.preds = {}, {}          # reading date (str) -> message
        self.status = "unknown"
        self.connected, self.error = False, None
        self.lock = threading.Lock()

    def ingest(self, kind, payload):
        """Store one message. kind is 'raw', 'prediction' or 'status'; payload is bytes/str."""
        text = payload.decode() if isinstance(payload, bytes) else payload
        with self.lock:
            if kind == "status":
                self.status = text
                return
            msg = json.loads(text)
            store = self.raw if kind == "raw" else self.preds
            store[msg["date"]] = msg
            while len(store) > MAX_DAYS:                       # forget the oldest dates
                store.pop(min(store))

    def connect(self, host=config.MQTT_HOST, port=config.MQTT_PORT):
        try:
            client = make_client(f"dashboard-{self.city}", host, port)
        except OSError as e:
            self.connected, self.error = False, str(e)
            return
        topics = {config.topic(self.city, k): k for k in ("raw", "prediction", "status")}
        client.on_connect = lambda c, u, f, rc, p: [c.subscribe(t, qos=config.QOS) for t in topics]
        client.on_message = lambda c, u, m: self.ingest(topics[m.topic], m.payload)
        client.loop_start()
        self.client, self.connected, self.error = client, True, None

    def series(self):
        """(readings, predictions) DataFrames sorted by date, ready to chart."""
        with self.lock:
            raw, preds = list(self.raw.values()), list(self.preds.values())
        readings = pd.DataFrame({"date": [pd.Timestamp(m["date"]) for m in raw],
                                 "Raw sensor AQI": [m.get("AQI") for m in raw]})
        cleaned = pd.DataFrame({"date": [pd.Timestamp(m["date"]) for m in preds],
                                "Edge-cleaned AQI": [m["aqi_today"] for m in preds]})
        both = readings.merge(cleaned, on="date", how="outer").sort_values("date").reset_index(drop=True)
        pred_df = pd.DataFrame({"date": [pd.Timestamp(m["date"]) + pd.Timedelta(days=1) for m in preds],
                                "Predicted AQI": [m["pred"] for m in preds],
                                "low": [m["lo"] for m in preds], "high": [m["hi"] for m in preds]})
        return both, pred_df.sort_values("date").reset_index(drop=True)

    def latest_prediction(self):
        with self.lock:
            return self.preds[max(self.preds)] if self.preds else None

    def recent_table(self, n=10):
        with self.lock:
            msgs = [self.preds[d] for d in sorted(self.preds)[-n:]][::-1]
        return pd.DataFrame([{"Reading date": m["date"], "AQI today": m["aqi_today"], "Predicted tomorrow": m["pred"],
                              "Range": f"{m['lo']:.0f}-{m['hi']:.0f}", "Category": m["category"],
                              "Edge flags": ", ".join(m["flags"])} for m in msgs])


_collector = None


def get_collector():
    """One shared collector per process; retries the broker connection if it was not up yet."""
    global _collector
    if _collector is None:
        _collector = Collector()
    if not _collector.connected:
        _collector.connect()
    return _collector


def set_collector(c):
    """For tests: install a pre-filled collector."""
    global _collector
    _collector = c


def dataset_pm25_range():
    """Bengaluru PM2.5 in the 2015-2020 dataset: min, 5th pct, median, 95th pct, max."""
    s = pd.read_csv(config.RAW_CSV, usecols=["City", "PM2.5"])
    s = s[s["City"] == config.CITY]["PM2.5"].dropna()
    q = s.quantile([0.05, 0.5, 0.95])
    return {"min": s.min(), "p5": q[0.05], "median": q[0.5], "p95": q[0.95], "max": s.max()}


def latest_live_record():
    """Newest saved aqicn reading (data/live/*.json), or None."""
    files = sorted(config.LIVE_DIR.glob("aqicn_bengaluru_*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8"))
