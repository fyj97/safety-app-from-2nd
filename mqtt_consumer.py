"""
Subscribe to MQTT detection stream, transform to top view.

For real-time plotting use live_viz.py instead:
  python live_viz.py

This script is for batch recording (JSON + optional GIF).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import paho.mqtt.client as mqtt

from coordinate_transform import load_model, transform_frame_objects
from live_visualizer import LiveTopViewVisualizer
from visualize import DEFAULT_BACKGROUND
from mqtt_format import ObjectStreamAssembler

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "coordinate_transform_model_2ndF-1k_new.pt"

DEFAULT_BROKER = "34.150.228.188"
DEFAULT_PORT = 1883
DEFAULT_TOPIC = "digital_twin/app"


def main() -> None:
  parser = argparse.ArgumentParser(description="MQTT consumer (batch record mode)")
  parser.add_argument("--broker", default=DEFAULT_BROKER)
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--topic", default=DEFAULT_TOPIC)
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--output-dir", type=Path, default=ROOT / "output_mqtt")
  parser.add_argument("--max-frames", type=int, default=300)
  parser.add_argument("--fps", type=int, default=30)
  parser.add_argument("--background", type=Path, default=DEFAULT_BACKGROUND)
  parser.add_argument("--no-gif", action="store_true")
  args = parser.parse_args()

  if not args.model.exists():
    raise FileNotFoundError(f"Model not found: {args.model}")

  from coordinate_transform import load_model
  model = load_model(str(args.model))
  output_dir = args.output_dir
  output_dir.mkdir(parents=True, exist_ok=True)
  json_dir = output_dir / "mqtt_topview_json"
  json_dir.mkdir(parents=True, exist_ok=True)
  frames_rgb: list = []
  frame_count = 0
  animator = LiveTopViewVisualizer(args.model, args.background).animator
  assembler = ObjectStreamAssembler()

  def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[consumer] connected: {reason_code}", flush=True)
    client.subscribe(args.topic, qos=1)

  def on_message(client, userdata, msg):
    nonlocal frame_count
    try:
      frame = assembler.add(msg.payload)
      if frame is None:
        return
      objects = transform_frame_objects(model, frame)
      with open(json_dir / f"{frame_count:06d}.json", "w", encoding="utf-8") as f:
        json.dump({"frame": frame.index, "objects": objects}, f, indent=2)
      if frame_count < args.max_frames and not args.no_gif:
        bgr = animator.render_frame(frame.index, objects, fps=args.fps)
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
      frame_count += 1
      if frame_count >= args.max_frames:
        client.disconnect()
    except Exception as exc:
      print(f"[consumer] error: {exc}", flush=True)

  client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, f"track-consumer-{random.randint(0, 10000)}")
  client.on_connect = on_connect
  client.on_message = on_message
  client.connect(args.broker, args.port, 60)
  print(f"[consumer] recording {args.max_frames} frames from {args.topic}", flush=True)
  client.loop_forever()

  if frames_rgb:
    gif_path = output_dir / "mqtt_topview_animation.gif"
    imageio.mimsave(gif_path, frames_rgb, fps=args.fps, loop=0)
    print(f"[consumer] saved {gif_path}", flush=True)
  print(f"[consumer] done ({frame_count} frames)", flush=True)


if __name__ == "__main__":
  main()
