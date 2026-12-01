"""One-command demo of the closed loop: broker (if none is running) + edge node + cloud predictor
+ virtual sensor, with live predictions printed as they arrive.

Run:  python -m src.run_demo [--days 20] [--interval 0.5] [--start 2020-05-15] [--no-repair]
If a broker (e.g. Mosquitto) is already listening on localhost:1883 it is used; otherwise an
amqtt broker is started for you.
"""
import argparse
import json
import subprocess
import sys
import time

from src import config
from src.mqtt_publisher import Publisher, SensorReplay, bengaluru_rows
from src.mqtt_util import broker_available, make_client


def spawn(*module_args):
    return subprocess.Popen([sys.executable, "-m", *module_args], cwd=config.ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-05-15")
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args()

    children = []
    try:
        if not broker_available():
            print("No broker on localhost:1883 -> starting the built-in amqtt broker")
            children.append(spawn("src.local_broker"))
            while not broker_available():
                time.sleep(0.2)
        children.append(spawn("src.edge_node", *(["--no-repair"] if args.no_repair else [])))
        children.append(spawn("src.cloud_predictor"))
        time.sleep(3)                                   # let the nodes connect and subscribe

        def show_prediction(c, u, m):
            p = json.loads(m.payload)
            flag = f"  flags={p['flags']}" if p["flags"] else ""
            print(f"[prediction] reading {p['date']}  AQI today {p['aqi_today']:.0f} -> tomorrow {p['pred']:.1f} "
                  f"(80% range {p['lo']:.0f}-{p['hi']:.0f}, {p['category']}){flag}", flush=True)

        def show_status(c, u, m):
            print(f"[status] sensor is {m.payload.decode()}", flush=True)

        monitor = make_client("demo-monitor")
        monitor.message_callback_add(config.topic(config.CITY, "prediction"), show_prediction)
        monitor.message_callback_add(config.topic(config.CITY, "status"), show_status)
        monitor.on_connect = lambda c, u, f, rc, p: [c.subscribe(config.topic(config.CITY, k), qos=1)
                                                    for k in ("prediction", "status")]
        monitor.loop_start()
        time.sleep(1)

        rows = bengaluru_rows(args.start).head(args.days)
        print(f"Sensor replaying {len(rows)} readings from {rows['Date'].min().date()} "
              f"(first 6 are warm-up, no prediction yet)\n", flush=True)
        Publisher(SensorReplay(rows), interval=args.interval).run()
        time.sleep(2)                                   # let the last predictions arrive
        monitor.loop_stop()
    except KeyboardInterrupt:
        pass
    finally:
        for p in children:
            p.terminate()


if __name__ == "__main__":
    main()
