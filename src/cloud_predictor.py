"""Cloud predictor: loads the saved Random Forest and turns feature messages into predictions.

Predictor is a plain class (no networking). CloudNode wraps it with MQTT:
subscribe aqi/<city>/features, publish aqi/<city>/prediction.

Run:  python -m src.cloud_predictor
"""
import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import cpcb_category
from src.mqtt_util import make_client


class Predictor:
    def __init__(self, bundle_path=config.MODEL_DIR / "rf_pooled.pkl", bundle=None):
        """bundle: an already-loaded model bundle (used by augmented_training.py to test other models)."""
        bundle = bundle if bundle is not None else joblib.load(bundle_path)
        self.model, self.cols = bundle["model"], bundle["feature_cols"]
        # One message at a time is far too small to be worth threads: single-threaded prediction is much faster
        # and gives identical numbers. (Only matters for the experiments, which predict thousands of small batches.)
        try:
            self.model.set_params(rf__n_jobs=1)
        except ValueError:
            pass
        self.q10, self.q90 = bundle["resid_q10"], bundle["resid_q90"]

    def _row(self, msg):
        # City one-hot columns are rebuilt here from the city name; everything else comes from the edge.
        feats, city = msg["features"], msg["city"]
        return {c: (1.0 if c == f"City_{city}" else 0.0) if c.startswith("City_")
                else (np.nan if feats.get(c) is None else feats[c]) for c in self.cols}

    def predict_batch(self, msgs):
        """Raw next-day AQI predictions for many feature messages at once (used by the experiments)."""
        if not msgs:
            return np.array([])
        return self.model.predict(pd.DataFrame([self._row(m) for m in msgs], columns=self.cols))

    def predict(self, msg):
        """Feature message -> prediction message (next-day AQI, ~80% range, health category)."""
        feats, city = msg["features"], msg["city"]
        pred = float(self.predict_batch([msg])[0])
        lo, hi = max(0.0, pred + self.q10), min(500.0, pred + self.q90)
        return {"city": city, "date": msg["date"], "seq": msg.get("seq"), "aqi_today": feats.get("AQI"),
                "pred": round(pred, 2), "lo": round(lo, 2), "hi": round(hi, 2),
                "category": cpcb_category(pred), "flags": msg.get("flags", []),
                "late": msg.get("late", False)}


class CloudNode:
    def __init__(self, city=config.CITY, host=config.MQTT_HOST, port=config.MQTT_PORT):
        self.predictor, self.city, self.host, self.port = Predictor(), city, host, port
        self.client = None

    def start(self):
        self.client = make_client(f"cloud-{self.city}", self.host, self.port)
        self.client.on_connect = lambda c, u, f, rc, p: c.subscribe(config.topic(self.city, "features"), qos=config.QOS)
        self.client.on_message = self._on_message
        self.client.loop_start()

    def _on_message(self, client, userdata, message):
        out = self.predictor.predict(json.loads(message.payload))
        client.publish(config.topic(self.city, "prediction"), json.dumps(out), qos=config.QOS)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()


def main():
    node = CloudNode()
    node.start()
    print(f"Cloud predictor running, listening on {config.topic(node.city, 'features')}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        node.stop()


if __name__ == "__main__":
    main()
