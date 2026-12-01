"""Virtual sensor: replays Bengaluru's daily readings (from the cleaned CSV) as MQTT messages.

SensorReplay is a plain generator of message dicts (an optional fault injector can corrupt the
stream, see fault_injector.py). Publisher sends them to aqi/<city>/raw with QoS 1 and sets a
Last Will on aqi/<city>/status so the broker announces "offline" if this process dies.

Run:  python -m src.mqtt_publisher --start 2020-05-15 --days 30 --interval 1.0
"""
import argparse
import json
import time

import pandas as pd

from src import config
from src.data_prep import load_clean
from src.edge_node import FIELDS
from src.mqtt_util import make_client


class SensorReplay:
    def __init__(self, rows, injector=None, city=config.CITY):
        """rows: cleaned DataFrame for one city, sorted by Date."""
        self.rows, self.injector, self.city = rows.reset_index(drop=True), injector, city

    def _clean_messages(self):
        for seq, row in self.rows.iterrows():
            msg = {"seq": int(seq), "city": self.city, "date": str(row["Date"].date())}
            for f in FIELDS:
                msg[f] = None if pd.isna(row[f]) else float(row[f])   # NaN is not valid JSON, so send null
            yield msg

    def messages(self):
        stream = self._clean_messages()
        return self.injector.apply(stream) if self.injector else stream


class Publisher:
    def __init__(self, replay, interval=1.0, city=config.CITY, host=config.MQTT_HOST, port=config.MQTT_PORT):
        self.replay, self.interval, self.city = replay, interval, city
        status = config.topic(city, "status")
        self.client = make_client(f"sensor-{city}", host, port, will=(status, "offline"))
        self.status_topic, self.raw_topic = status, config.topic(city, "raw")

    def run(self):
        self.client.loop_start()
        self.client.publish(self.status_topic, "online", qos=config.QOS, retain=True)
        sent = 0
        for msg in self.replay.messages():
            self.client.publish(self.raw_topic, json.dumps(msg), qos=config.QOS).wait_for_publish()
            sent += 1
            time.sleep(self.interval)
        self.client.publish(self.status_topic, "offline", qos=config.QOS, retain=True).wait_for_publish()
        self.client.loop_stop()
        self.client.disconnect()
        return sent


def bengaluru_rows(start=None, end=None):
    d = load_clean()
    d = d[d["City"] == config.CITY]
    if start:
        d = d[d["Date"] >= pd.Timestamp(start)]
    if end:
        d = d[d["Date"] <= pd.Timestamp(end)]
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-05-15")
    parser.add_argument("--days", type=int, default=30, help="how many readings to send")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between readings")
    args = parser.parse_args()
    rows = bengaluru_rows(args.start).head(args.days)
    print(f"Replaying {len(rows)} {config.CITY} readings from {rows['Date'].min().date()} "
          f"every {args.interval}s", flush=True)
    sent = Publisher(SensorReplay(rows), interval=args.interval).run()
    print(f"Sent {sent} readings", flush=True)


if __name__ == "__main__":
    main()
