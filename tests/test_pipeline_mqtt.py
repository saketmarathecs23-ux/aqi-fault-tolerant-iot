"""End-to-end MQTT test: publisher -> broker -> edge -> broker -> cloud -> broker -> collector.
Starts its own throw-away amqtt broker on a test port; skipped if amqtt is not installed."""
import json
import subprocess
import sys
import threading
import time

import pytest

from src import config
from src.cloud_predictor import CloudNode, Predictor
from src.edge_node import EdgeNode, EdgeProcessor
from src.mqtt_publisher import Publisher, SensorReplay, bengaluru_rows
from src.mqtt_util import broker_available, make_client

amqtt = pytest.importorskip("amqtt")
PORT = 18831


@pytest.fixture(scope="module")
def broker():
    proc = subprocess.Popen([sys.executable, "-m", "src.local_broker", "--port", str(PORT)], cwd=config.ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if broker_available("127.0.0.1", PORT):
            break
        time.sleep(0.2)
    else:
        proc.kill()
        pytest.skip("test broker did not start")
    yield
    proc.kill()


def collect(topic, store, port=PORT):
    client = make_client(f"collector-{topic}", "127.0.0.1", port)
    client.on_connect = lambda c, u, f, rc, p: c.subscribe(topic, qos=1)
    client.on_message = lambda c, u, m: store.append(m.payload.decode())
    client.loop_start()
    return client


def test_closed_loop_matches_in_process_run(broker):
    rows = bengaluru_rows("2020-05-01").head(25)
    city = "Bengaluru"

    # What the in-process pipeline predicts for the same readings.
    proc, predictor, expected = EdgeProcessor(repair=True), Predictor(), {}
    for msg in SensorReplay(rows).messages():
        for feat in proc.process(msg):
            expected[feat["date"]] = predictor.predict(feat)
    assert len(expected) == 25 - 6

    got = []
    collector = collect(config.topic(city, "prediction"), got)
    edge, cloud = EdgeNode(repair=True, host="127.0.0.1", port=PORT), CloudNode(host="127.0.0.1", port=PORT)
    edge.start(); cloud.start()
    time.sleep(1.0)                                   # let subscriptions settle
    sent = Publisher(SensorReplay(rows), interval=0.0, host="127.0.0.1", port=PORT).run()

    deadline = time.time() + 30
    while len(got) < len(expected) and time.time() < deadline:
        time.sleep(0.2)
    edge.stop(); cloud.stop(); collector.loop_stop(); collector.disconnect()

    assert sent == 25
    preds = {p["date"]: p for p in map(json.loads, got)}
    assert set(preds) == set(expected)
    for date, exp in expected.items():
        assert preds[date]["pred"] == pytest.approx(exp["pred"], abs=0.01)
        assert preds[date]["category"] == exp["category"]


def test_last_will_announces_offline_when_sensor_dies(broker):
    status = []
    collector = collect(config.topic("Bengaluru", "status"), status)
    time.sleep(0.5)
    pub = Publisher(SensorReplay(bengaluru_rows().head(3)), interval=0.0, host="127.0.0.1", port=PORT)
    pub.client.loop_start()
    pub.client.publish(pub.status_topic, "online", qos=1, retain=True).wait_for_publish()
    time.sleep(0.5)
    pub.client._sock.close()                           # abrupt death: no DISCONNECT packet
    deadline = time.time() + 10
    while "offline" not in status and time.time() < deadline:
        time.sleep(0.2)
    collector.loop_stop(); collector.disconnect()
    assert "online" in status and "offline" in status
