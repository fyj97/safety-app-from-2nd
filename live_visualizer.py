"""Real-time top-view visualizer: plot as soon as MQTT frames arrive."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from coordinate_transform import load_model, transform_frame_objects
from mqtt_format import ObjectStreamAssembler
from track_parser import TrackFrame
from visualize import DEFAULT_BACKGROUND, TopViewAnimator

WINDOW_NAME = "MQTT Live Top View"


class LiveTopViewVisualizer:
  """
  Thread-safe live viewer.
  MQTT callback only parses payloads; transform + render run on the display thread.
  """

  def __init__(
    self,
    model_path: str | Path,
    background: str | Path | None = None,
    trail_length: int = 25,
    queue_size: int = 32,
  ):
    self.model = load_model(str(model_path))
    self.animator = TopViewAnimator(
      background_path=str(background) if background else None,
      trail_length=trail_length,
    )
    self.assembler = ObjectStreamAssembler()
    self.queue: queue.Queue[TrackFrame] = queue.Queue(maxsize=queue_size)
    self.running = True
    self.total_frames = 0
    self._lock = threading.Lock()
    self._recv_fps = 0.0
    self._render_fps = 0.0
    self._recv_times: list[float] = []
    self._render_times: list[float] = []

  def push_payload(self, payload: bytes) -> None:
    frame = self.assembler.add(payload)
    if frame is None:
      return
    now = time.time()
    with self._lock:
      self.total_frames += 1
      self._recv_times.append(now)
      cutoff = now - 1.0
      self._recv_times = [t for t in self._recv_times if t >= cutoff]
      self._recv_fps = len(self._recv_times)

    try:
      self.queue.put_nowait(frame)
    except queue.Full:
      try:
        self.queue.get_nowait()
      except queue.Empty:
        pass
      self.queue.put_nowait(frame)

  def _note_render(self) -> None:
    now = time.time()
    with self._lock:
      self._render_times.append(now)
      cutoff = now - 1.0
      self._render_times = [t for t in self._render_times if t >= cutoff]
      self._render_fps = len(self._render_times)

  def _drain_latest(self) -> TrackFrame | None:
    latest = None
    while True:
      try:
        latest = self.queue.get_nowait()
      except queue.Empty:
        break
    return latest

  def _draw_hud(self, img: np.ndarray, frame: TrackFrame, objects: list[dict], received_at: float) -> np.ndarray:
    age_ms = (time.time() - received_at) * 1000
    with self._lock:
      recv_fps = self._recv_fps
      render_fps = self._render_fps
      total = self.total_frames
    lines = [
      "LIVE",
      f"frame {frame.index}",
      f"objects {len(objects)}",
      f"recv {recv_fps:.0f} fps | render {render_fps:.0f} fps",
      f"latency {age_ms:.0f} ms",
      f"total {total}",
      "press Q or ESC to quit",
    ]
    y = 28
    for i, text in enumerate(lines):
      color = (0, 220, 120) if i == 0 else (240, 240, 240)
      thickness = 2 if i == 0 else 1
      scale = 0.85 if i == 0 else 0.6
      cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
      cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
      y += 26 if i == 0 else 22
    return img

  def run_display_loop(self) -> None:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1088, 720)

    placeholder = self.animator.render_frame(0, [], fps=0)
    cv2.putText(
      placeholder,
      "waiting for MQTT data...",
      (200, 360),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.9,
      (180, 180, 180),
      2,
      cv2.LINE_AA,
    )
    cv2.imshow(WINDOW_NAME, placeholder)

    while self.running:
      frame = self._drain_latest()
      if frame is not None:
        received_at = time.time()
        objects = transform_frame_objects(self.model, frame)
        img = self.animator.render_frame(
          frame.index, objects, fps=max(self._render_fps, 1), show_stats=False
        )
        img = self._draw_hud(img, frame, objects, received_at)
        cv2.imshow(WINDOW_NAME, img)
        self._note_render()

      key = cv2.waitKey(1) & 0xFF
      if key in (27, ord("q"), ord("Q")):
        self.running = False
        break

    cv2.destroyAllWindows()

  def stop(self) -> None:
    self.running = False
