"""
Subscribe to the live App detection stream and print each message.

  python mqtt_app_listener.py
  python mqtt_app_listener.py --topic digital_twin/pw --broker broker.emqx.io
"""

from __future__ import annotations

import argparse
import json
import random

import paho.mqtt.client as mqtt

DEFAULT_BROKER = "34.150.228.188"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "digital_twin/app"


def make_client(client_id: str) -> mqtt.Client:
  # paho 2.x requires an explicit callback API version; 1.x has neither.
  if hasattr(mqtt, "CallbackAPIVersion"):
    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id)
  return mqtt.Client(client_id)


def main() -> None:
  parser = argparse.ArgumentParser(description="Print live MQTT app messages")
  parser.add_argument("--broker", default=DEFAULT_BROKER)
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--topic", default=DEFAULT_TOPIC)
  parser.add_argument("--max-messages", type=int, default=0, help="0 = run forever")
  args = parser.parse_args()

  count = 0

  def handle_connect(client, reason_code) -> None:
    if reason_code == 0:
      print(f"[app] connected {args.broker}:{args.port}", flush=True)
      client.subscribe(args.topic, qos=0)
      print(f"[app] subscribed {args.topic}", flush=True)
    else:
      print(f"[app] connection failed: {reason_code}", flush=True)

  def on_connect_v2(client, userdata, flags, reason_code, properties):
    handle_connect(client, reason_code)

  def on_connect_v1(client, userdata, flags, rc):
    handle_connect(client, rc)

  def on_message(client, userdata, message):
    nonlocal count
    count += 1
    text = message.payload.decode("utf-8", errors="replace")
    try:
      print(f"[{count}] {json.loads(text)}", flush=True)
    except json.JSONDecodeError:
      print(f"[{count}] {text}", flush=True)
    if args.max_messages and count >= args.max_messages:
      client.disconnect()

  client = make_client(f"app-listener-{random.randint(0, 99999)}")
  client.on_connect = on_connect_v2 if hasattr(mqtt, "CallbackAPIVersion") else on_connect_v1
  client.on_message = on_message
  client.connect(args.broker, args.port, 60)
  client.loop_forever()
  print(f"[app] done ({count} messages)", flush=True)


if __name__ == "__main__":
  main()
