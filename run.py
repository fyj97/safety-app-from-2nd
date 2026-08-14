"""
Read MQTT-style track txt files, transform to top view, save JSON + animation.

Input format (same as Xinyu/MQTT_test pipeline):
  line 1-2: timestamps
  line 3+:  <class> <id> <x1> <y1> <x2> <y2> <confidence>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import torch

from coordinate_transform import load_model, transform_bbox
from track_parser import iter_track_frames, list_frame_range
from visualize import DEFAULT_BACKGROUND, TopViewAnimator

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "coordinate_transform_model_2ndF-1k_new.pt"
DEFAULT_TRACK_DIR = ROOT / "trackL2ndFloor-D-2022-06-25_T-02_00_01"


def transform_frame(frame, model) -> list[dict]:
  objects: list[dict] = []
  for det in frame.detections:
    top_x, top_y = transform_bbox(model, det.x1, det.y1, det.x2, det.y2)
    objects.append(
      {
        "object_id": det.object_id,
        "class": det.cls,
        "confidence": det.confidence,
        "camera_bbox": [det.x1, det.y1, det.x2, det.y2],
        "top_x": round(top_x, 1),
        "top_y": round(top_y, 1),
      }
    )
  return objects


def main() -> None:
  parser = argparse.ArgumentParser(description="Camera view → top view transform + animation")
  parser.add_argument(
    "--track-dir",
    type=Path,
    default=DEFAULT_TRACK_DIR,
    help="Folder of per-frame MQTT track txt files",
  )
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="PyTorch weights (.pt)")
  parser.add_argument("--output-dir", type=Path, default=ROOT / "output", help="Output folder")
  parser.add_argument("--start", type=int, default=0, help="First frame index")
  parser.add_argument("--end", type=int, default=None, help="Last frame index (inclusive)")
  parser.add_argument("--max-frames", type=int, default=300, help="Cap frames for animation")
  parser.add_argument("--fps", type=int, default=30, help="Animation FPS")
  parser.add_argument(
    "--background",
    type=Path,
    default=DEFAULT_BACKGROUND,
    help="Top-view intersection background PNG (1920x1080)",
  )
  parser.add_argument("--skip-json", action="store_true", help="Skip writing per-frame JSON")
  args = parser.parse_args()

  if not args.track_dir.exists():
    raise FileNotFoundError(f"Track directory not found: {args.track_dir}")
  if not args.model.exists():
    raise FileNotFoundError(f"Model weights not found: {args.model}")

  min_idx, max_idx, total = list_frame_range(args.track_dir)
  end = args.end if args.end is not None else max_idx
  print(f"Track dir: {args.track_dir}")
  print(f"Frames available: {min_idx}–{max_idx} ({total} files)")
  print(f"Processing: {args.start}–{end}")

  args.output_dir.mkdir(parents=True, exist_ok=True)
  json_dir = args.output_dir / "topview_json"
  if not args.skip_json:
    json_dir.mkdir(parents=True, exist_ok=True)

  model = load_model(str(args.model))
  animator = TopViewAnimator(
    background_path=str(args.background) if args.background else None,
    trail_length=25,
  )

  frames_rgb: list = []
  processed = 0

  for frame in iter_track_frames(args.track_dir, start=args.start, end=end):
    objects = transform_frame(frame, model)

    if not args.skip_json:
      payload = {
        "frame": frame.index,
        "timestamp_ns": frame.timestamp_ns,
        "offset_ns": frame.offset_ns,
        "objects": objects,
      }
      with open(json_dir / f"{frame.index}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if processed < args.max_frames:
      bgr = animator.render_frame(frame.index, objects, fps=args.fps)
      frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    processed += 1
    if processed % 50 == 0:
      print(f"  processed {processed} frames (latest: {frame.index})")

  if not frames_rgb:
    raise RuntimeError("No frames processed — check --start/--end range.")

  gif_path = args.output_dir / "topview_animation.gif"
  mp4_path = args.output_dir / "topview_animation.mp4"

  imageio.mimsave(gif_path, frames_rgb, fps=args.fps, loop=0)
  imageio.mimsave(mp4_path, frames_rgb, fps=args.fps, codec="libx264", quality=8)

  summary = {
    "track_dir": str(args.track_dir),
    "frames_transformed": processed,
    "animation_frames": len(frames_rgb),
    "frame_range": [args.start, end],
    "gif": str(gif_path),
    "mp4": str(mp4_path),
    "json_dir": str(json_dir) if not args.skip_json else None,
  }
  with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

  print(f"Done. {processed} frames transformed.")
  print(f"  GIF: {gif_path}")
  print(f"  MP4: {mp4_path}")
  if not args.skip_json:
    print(f"  JSON: {json_dir}/")


if __name__ == "__main__":
  main()
