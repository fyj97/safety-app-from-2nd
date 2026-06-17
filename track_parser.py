"""Parse MQTT / DeepStream per-frame track txt files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from coordinate_transform import PLOTTABLE_CLASSES


@dataclass
class TrackDetection:
  cls: str
  object_id: str
  x1: float
  y1: float
  x2: float
  y2: float
  confidence: float


@dataclass
class TrackFrame:
  index: int
  timestamp_ns: int | None
  offset_ns: int | None
  detections: list[TrackDetection]


def parse_track_lines(lines: list[str], plottable_only: bool = True) -> list[TrackDetection]:
  """Parse body lines (after the two timestamp header lines)."""
  detections: list[TrackDetection] = []
  for line in lines:
    parts = line.split()
    if len(parts) < 7:
      continue
    cls, obj_id = parts[0], parts[1]
    if plottable_only and cls not in PLOTTABLE_CLASSES:
      continue
    x1, y1, x2, y2 = map(float, parts[2:6])
    confidence = float(parts[6])
    detections.append(
      TrackDetection(
        cls=cls,
        object_id=f"{cls}_{obj_id}",
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=confidence,
      )
    )
  return detections


def read_track_file(path: str | Path, plottable_only: bool = True) -> TrackFrame:
  path = Path(path)
  frame_index = int(path.stem)
  with open(path, "r", encoding="utf-8") as f:
    raw_lines = f.readlines()

  timestamp_ns = None
  offset_ns = None
  body_start = 0
  if len(raw_lines) >= 2:
    try:
      timestamp_ns = int(raw_lines[0].strip())
      offset_ns = int(raw_lines[1].strip())
      body_start = 2
    except ValueError:
      body_start = 0

  detections = parse_track_lines(
    [line.strip() for line in raw_lines[body_start:] if line.strip()],
    plottable_only=plottable_only,
  )
  return TrackFrame(
    index=frame_index,
    timestamp_ns=timestamp_ns,
    offset_ns=offset_ns,
    detections=detections,
  )


def iter_track_frames(
  track_dir: str | Path,
  start: int = 0,
  end: int | None = None,
) -> Iterator[TrackFrame]:
  track_dir = Path(track_dir)
  txt_files = sorted(
    (p for p in track_dir.glob("*.txt") if p.stem.isdigit()),
    key=lambda p: int(p.stem),
  )
  for path in txt_files:
    frame_index = int(path.stem)
    if frame_index < start:
      continue
    if end is not None and frame_index > end:
      break
    yield read_track_file(path)


def list_frame_range(track_dir: str | Path) -> tuple[int, int, int]:
  track_dir = Path(track_dir)
  indices = sorted(int(p.stem) for p in track_dir.glob("*.txt") if p.stem.isdigit())
  if not indices:
    raise FileNotFoundError(f"No track txt files found in {track_dir}")
  return indices[0], indices[-1], len(indices)
