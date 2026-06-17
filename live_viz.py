"""
Real-time MQTT top-view visualization.

Start this first, then run mqtt_simulator.py (or connect to a real broker).

  python live_viz.py
  python mqtt_simulator.py --start 0 --end 500 --loop
"""

from __future__ import annotations

import argparse
import random
import signal
import sys
from pathlib import Path

import paho.mqtt.client as mqtt

from live_visualizer import LiveTopViewVisualizer
from visualize import DEFAULT_BACKGROUND

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "coordinate_transform_model_2ndF-1k_new.pt"

DEFAULT_BROKER = "broker.emqx.io"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "digital_twin/detection"


def main() -> None:
  parser = argparse.ArgumentParser(description="Live MQTT top-view plotter")
  parser.add_argument("--broker", default=DEFAULT_BROKER)
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--topic", default=DEFAULT_TOPIC)
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--background", type=Path, default=DEFAULT_BACKGROUND)
  parser.add_argument("--trail", type=int, default=12, help="Trajectory tail length")
  args = parser.parse_args()

  if not args.model.exists():
    raise FileNotFoundError(f"Model not found: {args.model}")
  if not args.background.exists():
    raise FileNotFoundError(f"Background not found: {args.background}")

  viz = LiveTopViewVisualizer(
    model_path=args.model,
    background=args.background,
    trail_length=args.trail,
  )

  def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[live] connected: {reason_code}", flush=True)
    client.subscribe(args.topic, qos=0)
    print(f"[live] subscribed: {args.topic}", flush=True)
    print("[live] waiting for data... (Q / ESC to quit)", flush=True)

  def on_message(client, userdata, msg):
    try:
      viz.push_payload(msg.payload)
    except Exception as exc:
      print(f"[live] parse error: {exc}", flush=True)

  def shutdown(*_):
    viz.stop()
    client.disconnect()
    sys.exit(0)

  signal.signal(signal.SIGINT, shutdown)

  client_id = f"live-viz-{random.randint(0, 10000)}"
  client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id)
  client.on_connect = on_connect
  client.on_message = on_message
  client.connect(args.broker, args.port, 60)
  client.loop_start()

  try:
    viz.run_display_loop()
  finally:
    client.loop_stop()
    client.disconnect()
    print(f"[live] stopped after {viz.total_frames} frames", flush=True)


if __name__ == "__main__":
  main()
