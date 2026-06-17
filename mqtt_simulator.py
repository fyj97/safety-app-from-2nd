"""
Simulate an external MQTT detection stream from local track txt sample data.

Run in one terminal:
  python mqtt_simulator.py

Then in another terminal:
  python mqtt_consumer.py
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from mqtt_format import frame_to_json, frame_to_raw_txt, read_track_file_for_mqtt
from track_parser import list_frame_range

ROOT = Path(__file__).resolve().parent
DEFAULT_TRACK_DIR = ROOT / "sample_data" / "track"

DEFAULT_BROKER = "broker.emqx.io"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "digital_twin/detection"
DEFAULT_SOURCE_FPS = 30.0
DEFAULT_PUBLISH_FPS = 10.0


def on_connect(client, userdata, flags, reason_code, properties):
  print(f"[simulator] connected: {reason_code}", flush=True)
  if userdata.get("connected_event"):
    userdata["connected_event"].set()


def publish_frame(client: mqtt.Client, topic: str, frame, payload_format: str) -> None:
  if payload_format == "json":
    payload = frame_to_json(frame)
  else:
    payload = frame_to_raw_txt(frame)
  result = client.publish(topic, payload, qos=0)
  if result.rc != 0:
    print(f"[simulator] publish failed rc={result.rc} frame={frame.index}")


def main() -> None:
  parser = argparse.ArgumentParser(description="Publish sample track data over MQTT")
  parser.add_argument("--broker", default=DEFAULT_BROKER)
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--topic", default=DEFAULT_TOPIC)
  parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
  parser.add_argument("--start", type=int, default=0)
  parser.add_argument("--end", type=int, default=None)
  parser.add_argument("--fps", type=float, default=DEFAULT_PUBLISH_FPS, help="MQTT publish rate")
  parser.add_argument(
    "--source-fps",
    type=float,
    default=DEFAULT_SOURCE_FPS,
    help="Assumed fps of source track txt files (for downsampling)",
  )
  parser.add_argument(
    "--frame-step",
    type=int,
    default=None,
    help="Publish every Nth frame (default: round(source_fps / fps))",
  )
  parser.add_argument("--no-downsample", action="store_true", help="Publish every frame (no skip)")
  parser.add_argument("--loop", action="store_true", help="Loop video when finished")
  parser.add_argument(
    "--format",
    choices=["json", "raw"],
    default="json",
    help="json = structured payload; raw = DeepStream txt body",
  )
  parser.add_argument("--vehicles-only", action="store_true", help="Only publish car/truck/bus")
  args = parser.parse_args()

  if not args.track_dir.exists():
    raise FileNotFoundError(f"Track dir not found: {args.track_dir}")

  min_idx, max_idx, total = list_frame_range(args.track_dir)
  end = args.end if args.end is not None else max_idx
  if args.no_downsample:
    frame_step = 1
  elif args.frame_step is not None:
    frame_step = max(1, args.frame_step)
  else:
    frame_step = max(1, round(args.source_fps / args.fps))

  print(f"[simulator] broker={args.broker}:{args.port} topic={args.topic}")
  print(f"[simulator] track={args.track_dir}")
  print(
    f"[simulator] frames {args.start}-{end} ({total} available), "
    f"publish {args.fps} fps, downsample 1/{frame_step} (source ~{args.source_fps} fps)"
  )
  print(f"[simulator] format={args.format}")

  client_id = f"track-sim-{random.randint(0, 10000)}"
  connected_event = threading.Event()
  client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id, userdata={"connected_event": connected_event})
  client.on_connect = on_connect
  client.connect(args.broker, args.port, 60)
  client.loop_start()
  if not connected_event.wait(timeout=10):
    raise RuntimeError("MQTT simulator failed to connect")
  time.sleep(0.5)

  try:
    while True:
      sent = 0
      for path in sorted(args.track_dir.glob("*.txt"), key=lambda p: int(p.stem)):
        frame_idx = int(path.stem)
        if frame_idx < args.start or frame_idx > end:
          continue
        if not args.no_downsample and ((frame_idx - args.start) % frame_step) != 0:
          continue

        if args.vehicles_only:
          from track_parser import read_track_file
          frame = read_track_file(path, plottable_only=True)
          frame.detections = [d for d in frame.detections if d.cls != "person"]
        else:
          frame = read_track_file_for_mqtt(str(path))

        publish_frame(client, args.topic, frame, args.format)
        sent += 1
        if sent % 30 == 0:
          print(f"[simulator] published frame {frame_idx} ({sent} total)")
        time.sleep(1.0 / args.fps)

      if not args.loop:
        break
      print("[simulator] loop restart")
  finally:
    client.loop_stop()
    client.disconnect()
    print("[simulator] done")


if __name__ == "__main__":
  main()
