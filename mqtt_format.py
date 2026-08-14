"""Encode/decode per-frame detection messages for MQTT."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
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


def is_object_message(data: dict[str, Any]) -> bool:
  return "object_name" in data and "bbox" in data


def object_message_to_detection(data: dict[str, Any]) -> TrackDetection:
  cls = str(data["object_name"])
  bbox = data["bbox"]
  confidence = 1.0
  extra = data.get("additional_values") or []
  if extra:
    try:
      confidence = float(extra[0])
    except (TypeError, ValueError):
      pass
  return TrackDetection(
    cls=cls,
    object_id=f"{cls}_{data.get('object_id', 0)}",
    x1=float(bbox["x1"]),
    y1=float(bbox["y1"]),
    x2=float(bbox["x2"]),
    y2=float(bbox["y2"]),
    confidence=confidence,
  )


DEFAULT_OBJECT_TTL = 0.8
DEFAULT_SNAPSHOT_INTERVAL = 1 / 30
# Overlapping person boxes with different track IDs are treated as one pedestrian.
PERSON_IOU_MERGE = 0.28
PERSON_CENTER_MERGE_RATIO = 0.40


def _bbox_iou(a: TrackDetection, b: TrackDetection) -> float:
  ix1 = max(a.x1, b.x1)
  iy1 = max(a.y1, b.y1)
  ix2 = min(a.x2, b.x2)
  iy2 = min(a.y2, b.y2)
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  if inter <= 0:
    return 0.0
  area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
  area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
  union = area_a + area_b - inter
  return inter / union if union > 0 else 0.0


def _bottom_center(det: TrackDetection) -> tuple[float, float]:
  return ((det.x1 + det.x2) * 0.5, det.y2)


def _bbox_width(det: TrackDetection) -> float:
  return max(1.0, det.x2 - det.x1)


def _better_person_bbox(current: TrackDetection, incoming: TrackDetection) -> TrackDetection:
  """Prefer the box whose bottom is closer to the ground (feet), then the taller one."""
  if incoming.y2 > current.y2 + 10:
    return incoming
  if current.y2 > incoming.y2 + 10:
    return current
  h_in = incoming.y2 - incoming.y1
  h_cur = current.y2 - current.y1
  if h_in > h_cur * 1.15:
    return incoming
  if h_cur > h_in * 1.15:
    return current
  return incoming if incoming.confidence >= current.confidence else current


def _persons_are_same(a: TrackDetection, b: TrackDetection) -> bool:
  iou = _bbox_iou(a, b)
  if iou >= PERSON_IOU_MERGE:
    return True
  ax, ay = _bottom_center(a)
  bx, by = _bottom_center(b)
  dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
  scale = 0.5 * (_bbox_width(a) + _bbox_width(b))
  return dist <= PERSON_CENTER_MERGE_RATIO * scale and iou >= 0.05


class ObjectStreamAssembler:
  """
  Rebuild frames from a one-message-per-object stream.

  The live publisher spreads a single frame's objects over ~340 ms (p90 ~1 s)
  and interleaves neighbouring frames, so grouping by `source_file` yields
  mostly partial frames and a flickering view. Instead, keep the newest
  detection per object and emit a snapshot of everything still fresh at a
  steady cadence.
  """

  def __init__(
    self,
    ttl: float = DEFAULT_OBJECT_TTL,
    interval: float | None = DEFAULT_SNAPSHOT_INTERVAL,
  ) -> None:
    self.ttl = ttl
    self.interval = interval
    self._lock = threading.Lock()
    self._objects: dict[str, tuple[float, TrackDetection]] = {}
    self._last_emit = 0.0
    self._index = 0
    self._timestamp_ns: int | None = None

  def add(self, payload: bytes) -> TrackFrame | None:
    """
    Feed one payload.

    Returns a snapshot when `interval` has elapsed. With `interval=None` the
    caller drives the cadence via `snapshot()` instead; messages arrive in
    bursts, so a timer gives a steadier output rate than message arrival does.
    """
    try:
      data = json.loads(payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
      return parse_mqtt_payload(payload)
    if not isinstance(data, dict) or not is_object_message(data):
      return dict_to_frame(data) if "detections" in data else parse_mqtt_payload(payload)

    now = time.monotonic()
    detection = object_message_to_detection(data)
    source = data.get("source_file")
    stem = Path(source).stem if source else ""
    timestamp = data.get("timestamp")

    with self._lock:
      self._upsert(now, detection)
      if stem.isdigit():
        self._index = int(stem)
      if timestamp is not None:
        self._timestamp_ns = int(float(timestamp) * 1e9)
      if self.interval is None or now - self._last_emit < self.interval:
        return None
      self._last_emit = now
      return self._build(now)

  def _upsert(self, now: float, detection: TrackDetection) -> None:
    key = detection.object_id
    if key in self._objects:
      self._objects[key] = (now, detection)
      return
    if detection.cls == "person":
      match = self._matching_person(detection)
      if match is not None:
        prev_ts, prev = self._objects[match]
        chosen = (
          _better_person_bbox(prev, detection)
          if now - prev_ts < 0.15
          else detection
        )
        self._objects[match] = (
          now,
          TrackDetection(
            cls=prev.cls,
            object_id=match,
            x1=chosen.x1,
            y1=chosen.y1,
            x2=chosen.x2,
            y2=chosen.y2,
            confidence=chosen.confidence,
          ),
        )
        return
    self._objects[key] = (now, detection)

  def _matching_person(self, detection: TrackDetection) -> str | None:
    best_key: str | None = None
    best_iou = -1.0
    for key, (_, existing) in self._objects.items():
      if existing.cls != "person":
        continue
      if not _persons_are_same(existing, detection):
        continue
      iou = _bbox_iou(existing, detection)
      if iou > best_iou:
        best_iou = iou
        best_key = key
    return best_key

  def snapshot(self) -> TrackFrame | None:
    """Current state of every object still within `ttl`."""
    now = time.monotonic()
    with self._lock:
      self._last_emit = now
      return self._build(now)

  def _build(self, now: float) -> TrackFrame | None:
    cutoff = now - self.ttl
    self._objects = {
      key: entry for key, entry in self._objects.items() if entry[0] >= cutoff
    }
    if not self._objects:
      return None
    return TrackFrame(
      index=self._index,
      timestamp_ns=self._timestamp_ns,
      offset_ns=None,
      detections=[detection for _, detection in self._objects.values()],
    )
