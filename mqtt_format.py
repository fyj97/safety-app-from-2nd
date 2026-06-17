"""Encode/decode per-frame detection messages for MQTT."""

from __future__ import annotations

import json
from typing import Any

from track_parser import TrackDetection, TrackFrame, parse_track_lines, read_track_file


def frame_to_dict(frame: TrackFrame) -> dict[str, Any]:
  return {
    "frame": frame.index,
    "timestamp_ns": frame.timestamp_ns,
    "offset_ns": frame.offset_ns,
    "detections": [
      {
        "class": det.cls,
        "id": det.object_id.split("_", 1)[-1],
        "object_id": det.object_id,
        "bbox": [det.x1, det.y1, det.x2, det.y2],
        "confidence": det.confidence,
      }
      for det in frame.detections
    ],
  }


def frame_to_json(frame: TrackFrame) -> str:
  return json.dumps(frame_to_dict(frame))


def dict_to_frame(data: dict[str, Any]) -> TrackFrame:
  detections: list[TrackDetection] = []
  for item in data.get("detections", []):
    cls = item["class"]
    obj_id = item.get("id", item.get("object_id", "0").split("_")[-1])
    x1, y1, x2, y2 = item["bbox"]
    detections.append(
      TrackDetection(
        cls=cls,
        object_id=item.get("object_id", f"{cls}_{obj_id}"),
        x1=float(x1),
        y1=float(y1),
        x2=float(x2),
        y2=float(y2),
        confidence=float(item.get("confidence", 1.0)),
      )
    )
  return TrackFrame(
    index=int(data["frame"]),
    timestamp_ns=data.get("timestamp_ns"),
    offset_ns=data.get("offset_ns"),
    detections=detections,
  )


def frame_to_raw_txt(frame: TrackFrame) -> str:
  lines = []
  if frame.timestamp_ns is not None:
    lines.append(str(frame.timestamp_ns))
  if frame.offset_ns is not None:
    lines.append(str(frame.offset_ns))
  for det in frame.detections:
    raw_id = det.object_id.split("_", 1)[-1]
    lines.append(
      f"{det.cls} {raw_id} {det.x1:.6f} {det.y1:.6f} {det.x2:.6f} {det.y2:.6f} {det.confidence:.6f}"
    )
  return "\n".join(lines) + "\n"


def parse_mqtt_payload(payload: bytes) -> TrackFrame:
  text = payload.decode("utf-8").strip()
  if not text:
    raise ValueError("Empty MQTT payload")

  if text.startswith("{"):
    return dict_to_frame(json.loads(text))

  lines = text.splitlines()
  timestamp_ns = None
  offset_ns = None
  body_start = 0
  if len(lines) >= 2:
    try:
      timestamp_ns = int(lines[0].strip())
      offset_ns = int(lines[1].strip())
      body_start = 2
    except ValueError:
      body_start = 0

  detections = parse_track_lines(
    [line.strip() for line in lines[body_start:] if line.strip()],
    plottable_only=False,
  )
  frame_index = 0
  if timestamp_ns is not None:
    frame_index = timestamp_ns
  return TrackFrame(
    index=frame_index,
    timestamp_ns=timestamp_ns,
    offset_ns=offset_ns,
    detections=detections,
  )


def read_track_file_for_mqtt(path: str) -> TrackFrame:
  """Read a txt file with all object classes (not only vehicles)."""
  return read_track_file(path, plottable_only=False)
