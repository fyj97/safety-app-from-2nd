"""Camera-view bbox → top-view point using the trained MLP."""

from __future__ import annotations

import torch
import torch.nn as nn

CAMERA_W = 3840
CAMERA_H = 2160
TOPVIEW_W = 1920
TOPVIEW_H = 1080

PLOTTABLE_CLASSES = frozenset({"car", "truck", "bus", "person"})
# Backward-compatible alias
VEHICLE_CLASSES = PLOTTABLE_CLASSES


class CoordinateTransform(nn.Module):
  def __init__(self):
    super().__init__()
    self.fc1 = nn.Linear(2, 64)
    self.fc2 = nn.Linear(64, 128)
    self.fc3 = nn.Linear(128, 64)
    self.fc4 = nn.Linear(64, 2)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = torch.relu(self.fc1(x))
    x = torch.relu(self.fc2(x))
    x = torch.relu(self.fc3(x))
    return self.fc4(x)

  def denormalize_output(self, output_point_normalized: torch.Tensor) -> torch.Tensor:
    top_max = torch.tensor([TOPVIEW_W, TOPVIEW_H], dtype=output_point_normalized.dtype)
    top_min = torch.tensor([0.0, 0.0], dtype=output_point_normalized.dtype)
    return output_point_normalized * (top_max - top_min) + top_min


def load_model(weights_path: str) -> CoordinateTransform:
  model = CoordinateTransform()
  try:
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
  except TypeError:
    state = torch.load(weights_path, map_location="cpu")
  model.load_state_dict(state)
  model.eval()
  return model


def bbox_to_normalized_input(x1: float, y1: float, x2: float, y2: float) -> torch.Tensor:
  """Bottom-center of bbox, normalized to [0, 1] (same as MQTT pipeline)."""
  return torch.tensor(
    [(x1 + x2) / (2 * CAMERA_W), y2 / CAMERA_H],
    dtype=torch.float32,
  )


def transform_frame_objects(model: CoordinateTransform, frame) -> list[dict]:
  """Batch-transform all plottable detections in one frame."""
  dets = [d for d in frame.detections if d.cls in PLOTTABLE_CLASSES]
  if not dets:
    return []

  inputs = torch.stack(
    [bbox_to_normalized_input(d.x1, d.y1, d.x2, d.y2) for d in dets]
  )
  with torch.no_grad():
    outputs = model(inputs)
    tops = model.denormalize_output(outputs)

  objects: list[dict] = []
  for det, top in zip(dets, tops.tolist()):
    objects.append(
      {
        "object_id": det.object_id,
        "class": det.cls,
        "confidence": det.confidence,
        "camera_bbox": [det.x1, det.y1, det.x2, det.y2],
        "top_x": round(float(top[0]), 1),
        "top_y": round(float(top[1]), 1),
      }
    )
  return objects


def transform_bbox(
  model: CoordinateTransform,
  x1: float,
  y1: float,
  x2: float,
  y2: float,
) -> tuple[float, float]:
  with torch.no_grad():
    normalized = bbox_to_normalized_input(x1, y1, x2, y2)
    output = model(normalized)
    top = model.denormalize_output(output)
  return float(top[0]), float(top[1])
