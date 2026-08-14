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
# Top-view px: live tracker often emits 2–6 IDs for one pedestrian ~2–15 px apart.
DEFAULT_PERSON_MERGE_PX = 28.0


def get_device() -> torch.device:
  return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    device = output_point_normalized.device
    dtype = output_point_normalized.dtype
    top_max = torch.tensor([TOPVIEW_W, TOPVIEW_H], dtype=dtype, device=device)
    top_min = torch.tensor([0.0, 0.0], dtype=dtype, device=device)
    return output_point_normalized * (top_max - top_min) + top_min


def load_model(weights_path: str) -> CoordinateTransform:
  device = get_device()
  model = CoordinateTransform()
  try:
    state = torch.load(weights_path, map_location=device, weights_only=True)
  except TypeError:
    state = torch.load(weights_path, map_location=device)
  model.load_state_dict(state)
  model.eval()
  model.to(device)
  print(f"[coordinate_transform] device={device}", flush=True)
  return model


def bbox_to_normalized_input(
  x1: float,
  y1: float,
  x2: float,
  y2: float,
  device: torch.device,
) -> torch.Tensor:
  """Bottom-center of bbox, normalized to [0, 1] (same as MQTT pipeline)."""
  return torch.tensor(
    [(x1 + x2) / (2 * CAMERA_W), y2 / CAMERA_H],
    dtype=torch.float32,
    device=device,
  )


def merge_nearby_persons(
  objects: list[dict],
  radius: float = DEFAULT_PERSON_MERGE_PX,
) -> list[dict]:
  """Keep one person per nearby cluster so split track IDs do not draw extra dots."""
  if radius <= 0 or len(objects) < 2:
    return objects
  persons = [obj for obj in objects if obj.get("class") == "person"]
  others = [obj for obj in objects if obj.get("class") != "person"]
  if len(persons) < 2:
    return objects

  persons.sort(key=lambda obj: (-float(obj.get("confidence", 0.0)), obj["object_id"]))
  kept: list[dict] = []
  radius_sq = radius * radius
  for person in persons:
    px, py = float(person["top_x"]), float(person["top_y"])
    duplicate = False
    for chosen in kept:
      dx = px - float(chosen["top_x"])
      dy = py - float(chosen["top_y"])
      if dx * dx + dy * dy <= radius_sq:
        duplicate = True
        break
    if not duplicate:
      kept.append(person)
  return others + kept


def transform_frame_objects(
  model: CoordinateTransform,
  frame,
  person_merge_px: float = DEFAULT_PERSON_MERGE_PX,
) -> list[dict]:
  """Batch-transform all plottable detections in one frame."""
  dets = [d for d in frame.detections if d.cls in PLOTTABLE_CLASSES]
  if not dets:
    return []

  device = next(model.parameters()).device
  inputs = torch.stack(
    [bbox_to_normalized_input(d.x1, d.y1, d.x2, d.y2, device) for d in dets]
  )
  with torch.no_grad():
    outputs = model(inputs)
    tops = model.denormalize_output(outputs)

  objects: list[dict] = []
  for det, top in zip(dets, tops.cpu().tolist()):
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
  return merge_nearby_persons(objects, person_merge_px)


def transform_bbox(
  model: CoordinateTransform,
  x1: float,
  y1: float,
  x2: float,
  y2: float,
) -> tuple[float, float]:
  device = next(model.parameters()).device
  with torch.no_grad():
    normalized = bbox_to_normalized_input(x1, y1, x2, y2, device)
    output = model(normalized)
    top = model.denormalize_output(output)
  return float(top[0].cpu()), float(top[1].cpu())
