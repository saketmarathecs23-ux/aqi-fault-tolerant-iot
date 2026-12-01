"""Small helpers shared by the publisher, edge node and cloud predictor."""
import socket

import paho.mqtt.client as mqtt

from src import config


def make_client(client_id, host=config.MQTT_HOST, port=config.MQTT_PORT, will=None):
    """Create and connect a paho client. TLS / username / password come from config (env vars),
    so pointing at a hosted broker needs no code change.
    will = (topic, payload) sets the Last Will: the broker publishes it if we die unexpectedly."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    if config.MQTT_USER:
        client.username_pw_set(config.MQTT_USER, config.MQTT_PASS)
    if config.MQTT_TLS:
        client.tls_set()
    if will:
        client.will_set(will[0], will[1], qos=config.QOS, retain=True)
    client.connect(host, port, keepalive=30)
    return client


def broker_available(host=config.MQTT_HOST, port=config.MQTT_PORT, timeout=1.0):
    """True if something is listening on host:port (used to skip broker tests)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
