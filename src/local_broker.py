"""A tiny pure-Python MQTT broker (amqtt) for development and tests, so the project runs
without installing Mosquitto. For the final demo you can use Mosquitto instead; nothing else changes.
Run:  python -m src.local_broker [--port 1883]
"""
import argparse
import asyncio
import logging

from amqtt.broker import Broker

from src import config


async def serve(port):
    cfg = {
        "listeners": {"default": {"type": "tcp", "bind": f"127.0.0.1:{port}"}},
        "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}},
    }
    broker = Broker(cfg)
    await broker.start()
    print(f"amqtt broker listening on 127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
    await asyncio.Event().wait()       # run forever


def main():
    logging.getLogger("amqtt").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=config.MQTT_PORT)
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
