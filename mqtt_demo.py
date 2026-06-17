"""
Local end-to-end demo: simulator thread + consumer in one process.
Useful when you don't want two terminals.
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from mqtt_format import frame_to_json, read_track_file_for_mqtt
from mqtt_simulator import (
  DEFAULT_BROKER,
  DEFAULT_PORT,
  DEFAULT_PUBLISH_FPS,
  DEFAULT_SOURCE_FPS,
  DEFAULT_TOPIC,
  DEFAULT_TRACK_DIR,
)
from track_parser import list_frame_range, read_track_file

ROOT = Path(__file__).resolve().parent


def run_simulator(
  broker, port, topic, track_dir, start, end, fps, source_fps, frame_step, vehicles_only, stop_event,
):
  client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, f"demo-sim-{random.randint(0, 9999)}")
  client.connect(broker, port, 60)
  client.loop_start()
  delay = 1.0 / fps
  try:
    for path in sorted(track_dir.glob("*.txt"), key=lambda p: int(p.stem)):
      if stop_event.is_set():
        break
      idx = int(path.stem)
      if idx < start or idx > end:
        continue
      step = frame_step if frame_step is not None else max(1, round(source_fps / fps))
      if (idx - start) % step != 0:
        continue
      frame = (
        read_track_file(path, plottable_only=True)
        if vehicles_only
        else read_track_file_for_mqtt(str(path))
      )
      if vehicles_only:
        frame.detections = [d for d in frame.detections if d.cls != "person"]
      client.publish(topic, frame_to_json(frame), qos=1)
      time.sleep(delay)
  finally:
    client.loop_stop()
    client.disconnect()


def main():
  parser = argparse.ArgumentParser(description="One-shot MQTT demo")
  parser.add_argument("--broker", default=DEFAULT_BROKER)
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--topic", default=DEFAULT_TOPIC)
  parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK_DIR)
  parser.add_argument("--start", type=int, default=0)
  parser.add_argument("--end", type=int, default=100)
  parser.add_argument("--fps", type=float, default=DEFAULT_PUBLISH_FPS)
  parser.add_argument("--source-fps", type=float, default=DEFAULT_SOURCE_FPS)
  parser.add_argument("--frame-step", type=int, default=None)
  parser.add_argument("--vehicles-only", action="store_true")
  args = parser.parse_args()

  min_idx, max_idx, _ = list_frame_range(args.track_dir)
  print(f"Demo: publish {args.start}-{args.end} on {args.topic}")
  print("Start consumer in another shell:")
  print(f"  python mqtt_consumer.py --max-frames {args.end - args.start + 1}")
  print("Or press Enter to start simulator now...")
  input()

  stop_event = threading.Event()
  run_simulator(
    args.broker,
    args.port,
    args.topic,
    args.track_dir,
    args.start,
    args.end,
    args.fps,
    args.source_fps,
    args.frame_step,
    args.vehicles_only,
    stop_event,
  )


if __name__ == "__main__":
  main()
