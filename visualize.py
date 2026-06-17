"""Render top-view animation frames."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_BACKGROUND = ROOT / "assets" / "top-view-bkg.png"
FALLBACK_BACKGROUND = DEFAULT_BACKGROUND

TOPVIEW_W = 1920
TOPVIEW_H = 1080
DISPLAY_W = 1088
DISPLAY_H = 720

# Danger zones from the original pipeline (for reference overlay).
ZONE_COORDS = {
  "z_1": (790, 690, 960, 840),
  "z_2": (960, 690, 1150, 840),
  "z_3": (790, 550, 960, 690),
  "z_4": (960, 550, 1150, 690),
  "z_5": (790, 370, 960, 550),
  "z_6": (960, 370, 1150, 550),
  "z_7": (790, 250, 960, 370),
  "z_8": (960, 250, 1150, 370),
  "z_9": (660, 370, 790, 550),
  "z_10": (660, 550, 790, 690),
}

CLASS_COLORS = {
  "car": (80, 180, 255),
  "truck": (80, 255, 120),
  "bus": (255, 180, 80),
  "person": (50, 50, 255),
}

CLASS_RADIUS = {
  "car": 10,
  "truck": 10,
  "bus": 10,
  "person": 7,
}


def _color_for_id(object_id: str) -> tuple[int, int, int]:
  seed = sum(ord(c) for c in object_id)
  return (
    80 + seed % 176,
    80 + (seed * 3) % 176,
    80 + (seed * 7) % 176,
  )


def imread_unicode(path: str | Path) -> np.ndarray | None:
  """OpenCV imread that works with non-ASCII paths on Windows."""
  try:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
      return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
  except OSError:
    return None


def resolve_background_path(background_path: str | Path | None = None) -> Path | None:
  if background_path is not None:
    path = Path(background_path)
    if path.exists():
      return path
    raise FileNotFoundError(f"Background image not found: {path}")
  for candidate in (DEFAULT_BACKGROUND, FALLBACK_BACKGROUND):
    if candidate.exists():
      return candidate
  return None


def create_background(background_path: str | Path | None = None) -> tuple[np.ndarray, bool]:
  """Return (image, is_photo_background)."""
  resolved = resolve_background_path(background_path)
  if resolved is not None:
    img = imread_unicode(resolved)
    if img is not None:
      if img.shape[1] != TOPVIEW_W or img.shape[0] != TOPVIEW_H:
        img = cv2.resize(img, (TOPVIEW_W, TOPVIEW_H))
      return img, True

  img = np.full((TOPVIEW_H, TOPVIEW_W, 3), 32, dtype=np.uint8)
  for name, (x1, y1, x2, y2) in ZONE_COORDS.items():
    cv2.rectangle(img, (x1, y1), (x2, y2), (55, 55, 55), 1)
    cv2.putText(
      img,
      name,
      (x1 + 4, y1 + 18),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.45,
      (90, 90, 90),
      1,
      cv2.LINE_AA,
    )
  cv2.putText(
    img,
    "top view (no background image found)",
    (40, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (180, 180, 180),
    2,
    cv2.LINE_AA,
  )
  return img, False


class TopViewAnimator:
  def __init__(self, background_path: str | Path | None = None, trail_length: int = 20):
    self.base_img, self.uses_photo_background = create_background(background_path)
    self.trail_length = trail_length
    self.trails: dict[str, deque[tuple[float, float]]] = {}
    self._object_classes: dict[str, str] = {}

  def _trail_for(self, object_id: str) -> deque[tuple[float, float]]:
    if object_id not in self.trails:
      self.trails[object_id] = deque(maxlen=self.trail_length)
    return self.trails[object_id]

  @staticmethod
  def _clamp_point(x: float, y: float) -> tuple[int, int]:
    xi = int(max(0, min(TOPVIEW_W - 1, x)))
    yi = int(max(0, min(TOPVIEW_H - 1, y)))
    return xi, yi

  def update(self, objects: list[dict]) -> np.ndarray:
    active_ids = {obj["object_id"] for obj in objects}

    for obj in objects:
      oid = obj["object_id"]
      self._object_classes[oid] = obj["class"]
      self._trail_for(oid).append((obj["top_x"], obj["top_y"]))

    # Drop history for objects not in the current frame (no ghost tails).
    for oid in list(self.trails.keys()):
      if oid not in active_ids:
        del self.trails[oid]
        self._object_classes.pop(oid, None)

    img = self.base_img.copy()
    if not self.uses_photo_background:
      for zone_rect in ZONE_COORDS.values():
        x1, y1, x2, y2 = zone_rect
        cv2.rectangle(img, (x1, y1), (x2, y2), (45, 45, 45), 1)

    for object_id in active_ids:
      trail = self.trails.get(object_id)
      if not trail or len(trail) < 2:
        continue
      pts = [self._clamp_point(x, y) for x, y in trail]
      cls = self._object_classes.get(object_id, "car")
      base_color = CLASS_COLORS.get(cls, _color_for_id(object_id))
      for i in range(1, len(pts)):
        alpha = i / len(pts)
        color = tuple(int(c * alpha) for c in base_color)
        cv2.line(img, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

    for obj in objects:
      x, y = self._clamp_point(obj["top_x"], obj["top_y"])
      color = CLASS_COLORS.get(obj["class"], _color_for_id(obj["object_id"]))
      radius = CLASS_RADIUS.get(obj["class"], 9)
      cv2.circle(img, (x, y), radius, color, -1, cv2.LINE_AA)
      cv2.circle(img, (x, y), radius, (0, 0, 0), 2, cv2.LINE_AA)
      label = obj["object_id"].replace("_", " ")
      cv2.putText(
        img,
        label,
        (x + 10, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
      )

    return cv2.resize(img, (DISPLAY_W, DISPLAY_H), interpolation=cv2.INTER_AREA)

  def render_frame(
    self,
    frame_index: int,
    objects: list[dict],
    fps: float,
    show_stats: bool = True,
  ) -> np.ndarray:
    img = self.update(objects)
    if not show_stats:
      return img
    cv2.putText(
      img,
      f"frame {frame_index}",
      (20, 36),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.9,
      (255, 255, 255),
      2,
      cv2.LINE_AA,
    )
    cv2.putText(
      img,
      f"objects {len(objects)}",
      (20, 68),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (220, 220, 220),
      2,
      cv2.LINE_AA,
    )
    return img
