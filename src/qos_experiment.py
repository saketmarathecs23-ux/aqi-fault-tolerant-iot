"""QoS 0 vs QoS 1 under simulated packet loss (optional experiment).

What this is and is not: it shows the RETRY BEHAVIOUR of QoS 1 under an assumed loss rate. It is
not a network measurement: the loss is decided by a random number generator on the sender, and the
broker itself never drops anything, so the loss figures follow from the model (QoS 1 loses a reading
only if all 1 + MAX_RETRIES attempts fail, about loss^4). The real broker shows that duplicates and
retries flow through the pipeline correctly. A real lossy link (e.g. `tc netem` on Linux) is future work.

Loss model (simulated on the sensor side, messages still travel through a real MQTT broker):
  every transmission attempt, and every PUBACK on its way back, is lost with probability `loss`.
  QoS 0: one attempt, never retried -> a lost packet is a lost reading.
  QoS 1: the sender retries (up to MAX_RETRIES times) until it gets a PUBACK. If only the PUBACK
         is lost the broker receives the reading twice (a duplicate), which the edge node removes.
We count lost readings, duplicates and transmissions per reading, and also push what arrived through
the edge node and cloud model to see the effect on prediction accuracy.

Run:  python -m src.qos_experiment
"""
import json
import random
import subprocess
import sys
import threading
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.cloud_predictor import Predictor
from src.edge_node import EdgeProcessor
from src.mqtt_publisher import SensorReplay
from src.mqtt_util import broker_available, make_client
from src.robustness_experiment import score_all_days, setup

LOSSES = [0.0, 0.05, 0.10, 0.20]
SEEDS = [1, 2, 3]
MAX_RETRIES = 3
PORT = 18832


def transmit(rng, qos, loss):
    """Simulate sending one reading. Returns (attempts, deliveries to the broker)."""
    if qos == 0:
        return 1, int(rng.random() >= loss)
    attempts = deliveries = 0
    for _ in range(1 + MAX_RETRIES):
        attempts += 1
        if rng.random() < loss:          # packet lost: no PUBACK comes back, so retry
            continue
        deliveries += 1                  # the broker got it
        if rng.random() >= loss:         # PUBACK made it back: done
            break
        # PUBACK lost: the sender cannot tell, retries, and the broker sees a duplicate
    return attempts, deliveries


def run_cell(messages, qos, loss, seed, port=PORT):
    """Send all messages through the broker with the loss model. Returns (received list, total attempts)."""
    topic = f"qos/{uuid.uuid4().hex}"
    received, ready = [], threading.Event()
    sub = make_client(f"qos-sub-{uuid.uuid4().hex[:6]}", "127.0.0.1", port)
    sub.on_subscribe = lambda c, u, mid, rc, props: ready.set()
    sub.on_message = lambda c, u, m: received.append(json.loads(m.payload))
    sub.on_connect = lambda c, u, f, rc, p: c.subscribe(topic, qos=1)
    sub.loop_start()
    ready.wait(5)

    pub = make_client(f"qos-pub-{uuid.uuid4().hex[:6]}", "127.0.0.1", port)
    pub.loop_start()
    rng, attempts = random.Random(seed), 0
    for msg in messages:
        a, d = transmit(rng, qos, loss)
        attempts += a
        payload = json.dumps(msg)
        for _ in range(d):
            info = pub.publish(topic, payload, qos=qos)
            if qos == 1:
                info.wait_for_publish()

    # Wait until deliveries stop arriving (0.5 s of quiet), but never longer than 10 s in total.
    last, started, stable_since = -1, time.time(), time.time()
    while time.time() - stable_since < 0.5 and time.time() - started < 10:
        if len(received) != last:
            last, stable_since = len(received), time.time()
        time.sleep(0.05)
    pub.loop_stop(); pub.disconnect(); sub.loop_stop(); sub.disconnect()
    return received, attempts


def score(received, truth, predictor):
    """Run what arrived through the edge (repair ON) and cloud model; RMSE over EVERY test day
    (lost days get the persistence fallback, see robustness_experiment.score_all_days)."""
    edge, feats = EdgeProcessor(repair=True), []
    for msg in received:
        feats += edge.process(msg)
    s = score_all_days(feats, truth, predictor)
    return s["RMSE"], s["Days predicted %"]


def main():
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    replay_rows, truth, cutoff = setup()
    messages = list(SensorReplay(replay_rows).messages())
    predictor = Predictor()
    n = len(messages)

    broker = subprocess.Popen([sys.executable, "-m", "src.local_broker", "--port", str(PORT)], cwd=config.ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while not broker_available("127.0.0.1", PORT):
            time.sleep(0.2)
        print(f"Sending {n} readings (test period) per run, {len(SEEDS)} seeds per cell, "
              f"QoS 1 retries up to {MAX_RETRIES} times\n")
        rows = []
        for loss in LOSSES:
            for qos in (0, 1):
                cells = []
                for seed in SEEDS:
                    received, attempts = run_cell(messages, qos, loss, seed)
                    unique = len({m["date"] for m in received})
                    rmse, avail = score(received, truth, predictor)
                    cells.append({"lost": 100 * (n - unique) / n, "dups": 100 * (len(received) - unique) / n,
                                  "tx": attempts / n, "rmse": rmse, "avail": avail})
                c = pd.DataFrame(cells).mean()
                rows.append({"Packet loss": f"{loss:.0%}", "QoS": qos, "Readings lost %": c["lost"],
                             "Duplicates received %": c["dups"], "Transmissions per reading": c["tx"],
                             "Test days predicted %": c["avail"], "RMSE": c["rmse"]})
                print(f"loss {loss:.0%} QoS {qos}: lost {c['lost']:.1f}%  duplicates {c['dups']:.1f}%  "
                      f"tx/reading {c['tx']:.2f}  days predicted {c['avail']:.1f}%  RMSE {c['rmse']:.2f}", flush=True)
    finally:
        broker.kill()

    table = pd.DataFrame(rows)
    print("\nQoS comparison (mean over seeds):")
    print(table.round(2).to_string(index=False))
    table.round(3).to_csv(config.ASSETS_DIR / "qos_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for qos, color in ((0, "tab:red"), (1, "tab:green")):
        t = table[table["QoS"] == qos]
        x = [float(s.strip("%")) for s in t["Packet loss"]]
        axes[0].plot(x, t["Readings lost %"], marker="o", color=color, label=f"QoS {qos}")
        axes[1].plot(x, t["Transmissions per reading"], marker="o", color=color, label=f"QoS {qos}")
    axes[0].set_xlabel("Packet loss (%)"); axes[0].set_ylabel("Readings lost (%)"); axes[0].legend()
    axes[0].set_title("Reliability: QoS 1 retries lost packets")
    axes[1].set_xlabel("Packet loss (%)"); axes[1].set_ylabel("Transmissions per reading"); axes[1].legend()
    axes[1].set_title("Cost: retries use more bandwidth")
    plt.tight_layout(); plt.savefig(config.ASSETS_DIR / "qos.png", dpi=150); plt.close()
    print(f"\nSaved qos_table.csv and qos.png to report/assets/")


if __name__ == "__main__":
    main()
