"""
Safety Warning web app (same pattern as safety-webapp).

Subscribes to a live MQTT detection stream (no simulator required):
  python web_app.py

Defaults: 34.150.228.188:1883 topic digital_twin/app
Override with MQTT_BROKER / MQTT_PORT / MQTT_TOPIC.

Open http://localhost:5000/
"""
from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from pathlib import Path

from flask import Flask, Response, render_template_string, send_from_directory
import paho.mqtt.client as mqtt

from coordinate_transform import DEFAULT_PERSON_MERGE_PX, load_model, transform_frame_objects
from mqtt_format import ObjectStreamAssembler

APP_DIR = Path(__file__).resolve().parent
BACKGROUND_IMAGE = "top-view-bkg.png"
MODEL_PATH = APP_DIR / "models" / "coordinate_transform_model_2ndF-1k_new.pt"

BROKER_HOST = os.environ.get("MQTT_BROKER", "34.150.228.188")
BROKER_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_TOPIC = os.environ.get("MQTT_TOPIC", "digital_twin/app")

TOPVIEW_W = 1920
TOPVIEW_H = 1080
SNAPSHOT_INTERVAL = 1 / float(os.environ.get("SNAPSHOT_FPS", "30"))
OBJECT_TTL = float(os.environ.get("OBJECT_TTL", "0.8"))
PERSON_MERGE_PX = float(os.environ.get("PERSON_MERGE_PX", str(DEFAULT_PERSON_MERGE_PX)))

app = Flask(__name__)
transform_model = None
stream_assembler = ObjectStreamAssembler(ttl=OBJECT_TTL, interval=None)
# One queue per viewer: a shared queue would split frames between them.
subscribers: set[queue.Queue[str]] = set()
subscribers_lock = threading.Lock()


def _local_urls(port: int) -> list[str]:
  urls = [f"http://127.0.0.1:{port}/"]
  try:
    hostname = socket.gethostname()
    for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
      ip = info[4][0]
      if not ip.startswith("127."):
        urls.append(f"http://{ip}:{port}/")
  except OSError:
    pass
  # Also probe a common outbound interface (works on many Linux cloud VMs).
  try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
      s.connect(("8.8.8.8", 80))
      ip = s.getsockname()[0]
      url = f"http://{ip}:{port}/"
      if url not in urls:
        urls.append(url)
  except OSError:
    pass
  return urls


def _resolve_broker(host: str) -> str:
  if host == "localhost" or host.startswith("127."):
    return host
  try:
    return socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
  except (socket.gaierror, IndexError):
    return host


def _mqtt_client():
  try:
    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
  except AttributeError:
    return mqtt.Client()


def _load_transform_model():
  global transform_model
  if not MODEL_PATH.exists():
    raise FileNotFoundError(f"model not found: {MODEL_PATH}")
  transform_model = load_model(str(MODEL_PATH))


def publish_frame(frame):
  objects = transform_frame_objects(
    transform_model, frame, person_merge_px=PERSON_MERGE_PX
  )
  payload = json.dumps(
    {
      "frame": frame.index,
      "timestamp_ns": frame.timestamp_ns,
      "objects": [
        {
          "id": obj["object_id"],
          "class": obj["class"],
          "x": obj["top_x"],
          "y": obj["top_y"],
          "confidence": obj["confidence"],
        }
        for obj in objects
      ],
    }
  )
  with subscribers_lock:
    targets = list(subscribers)
  for subscriber in targets:
    try:
      subscriber.put_nowait(payload)
    except queue.Full:
      # Drop the frame the viewer has not read yet; only the newest matters.
      try:
        subscriber.get_nowait()
      except queue.Empty:
        pass
      try:
        subscriber.put_nowait(payload)
      except queue.Full:
        pass


def on_mqtt_message(client, userdata, msg):
  if transform_model is None:
    return
  try:
    frame = stream_assembler.add(msg.payload)
    if frame is not None:
      publish_frame(frame)
  except Exception as exc:
    print(f"[web_app] frame error: {exc}", flush=True)


def start_snapshot_publisher():
  """Emit at a steady rate: the broker delivers objects in uneven bursts."""

  def loop():
    while True:
      time.sleep(SNAPSHOT_INTERVAL)
      if transform_model is None:
        continue
      try:
        frame = stream_assembler.snapshot()
        if frame is not None:
          publish_frame(frame)
      except Exception as exc:
        print(f"[web_app] snapshot error: {exc}", flush=True)

  threading.Thread(target=loop, daemon=True).start()


def start_mqtt_subscriber():
  client = _mqtt_client()
  client.on_message = on_mqtt_message
  host = _resolve_broker(BROKER_HOST)
  client.connect(host, BROKER_PORT, keepalive=60)
  client.subscribe(MQTT_TOPIC, qos=0)
  threading.Thread(target=client.loop_forever, daemon=True).start()
  print(f"[web_app] MQTT {host}:{BROKER_PORT} topic={MQTT_TOPIC}", flush=True)
  if BROKER_HOST in ("127.0.0.1", "localhost"):
    print("[web_app] local MQTT broker (recommended for 30 fps)", flush=True)
  else:
    print("[web_app] tip: for smoother 30 fps use local broker: MQTT_BROKER=127.0.0.1", flush=True)


@app.route("/background")
def serve_background():
  bg_dir = APP_DIR / "assets"
  path = bg_dir / BACKGROUND_IMAGE
  if not path.exists():
    from flask import abort
    abort(404)
  return send_from_directory(bg_dir, BACKGROUND_IMAGE, mimetype="image/png")


@app.route("/")
def index():
  html = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Safety Warning APP – Top View</title>
  <style>
    body {
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: #0f1419;
      color: #e6edf3;
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    header {
      padding: 12px 20px;
      background: #161b22;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    #status { font-size: 0.9rem; opacity: 0.85; }
    .header-right { display: flex; align-items: center; gap: 12px; }
    #btn-warning {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0;
      margin: 0;
      background: transparent;
      border: none;
      cursor: pointer;
      line-height: 0;
      -webkit-appearance: none;
      appearance: none;
      -webkit-tap-highlight-color: transparent;
      user-select: none;
    }
    #btn-warning:hover,
    #btn-warning:focus,
    #btn-warning:focus-visible,
    #btn-warning:active {
      background: transparent;
      border: none;
      outline: none;
      box-shadow: none;
      filter: none;
      opacity: 1;
      transform: none;
    }
    #btn-warning svg {
      display: block;
      pointer-events: none;
    }
    #warning-banner {
      display: none;
      position: fixed;
      top: 0; left: 0; right: 0;
      background: #b91c1c;
      color: #fff;
      padding: 18px 24px;
      font-weight: 700;
      font-size: 1.75rem;
      text-align: center;
      z-index: 1000;
      box-shadow: 0 4px 12px rgba(185, 28, 28, 0.5);
    }
    #warning-banner.show {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 16px;
      flex-wrap: wrap;
    }
    #warning-banner .close {
      background: rgba(255,255,255,0.2);
      border: none;
      color: #fff;
      padding: 8px 16px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 1.1rem;
    }
    main {
      flex: 1;
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 16px;
    }
    #canvas-container {
      background: #0d1117;
      border-radius: 12px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.5);
      overflow: hidden;
      width: min(100vw - 32px, 960px);
    }
    canvas { display: block; width: 100%; height: auto; }
    #legend {
      padding: 8px 20px 16px;
      font-size: 0.8rem;
      opacity: 0.75;
      text-align: center;
    }
    #collision-controls {
      padding: 0 20px 16px;
      text-align: center;
    }
    #collision-toggle {
      min-width: 190px;
      padding: 9px 16px;
      border: 1px solid #2ea043;
      border-radius: 8px;
      background: #163d24;
      color: #7dffa8;
      font-weight: 700;
      cursor: pointer;
    }
    #collision-toggle.off {
      border-color: #6e7681;
      background: #21262d;
      color: #9da7b3;
    }
    .dot { display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin: 0 4px 0 12px; vertical-align: middle; }
  </style>
</head>
<body>
  <div id="warning-banner">
    <span id="warning-text">⚠ Warning</span>
    <button class="close" type="button" id="warning-close">Dismiss</button>
  </div>
  <header>
    <div>Safety Warning APP – Top View</div>
    <div class="header-right">
      <div id="status">Connecting…</div>
      <button type="button" id="btn-warning" aria-label="Alert" title="Alert">
        <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true">
          <path fill="#f5c518" d="M12 3.1 L21.7 20.3 H2.3 Z"/>
          <rect fill="#161b22" x="11.15" y="9.1" width="1.7" height="6.2" rx="0.4"/>
          <circle fill="#161b22" cx="12" cy="17.5" r="1.05"/>
        </svg>
      </button>
    </div>
  </header>
  <main>
    <div id="canvas-container">
      <canvas id="scene" width="960" height="900"></canvas>
    </div>
  </main>
  <div id="legend">
    <span class="dot" style="background:#ffb450"></span>car
    <span class="dot" style="background:#78ff50"></span>truck
    <span class="dot" style="background:#50b4ff"></span>bus
    <span class="dot" style="background:#ff3232"></span>person
    · solid = history · dashed = predicted
  </div>
  <div id="collision-controls">
    <button type="button" id="collision-toggle" aria-pressed="true">
      Auto collision warning: ON
    </button>
  </div>

  <script>
    const statusEl = document.getElementById('status');
    const canvas = document.getElementById('scene');
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const X_MAX = {{ x_max }};
    const Y_MAX = {{ y_max }};
    const VIEW_X0 = X_MAX * 0.2;
    const VIEW_X1 = X_MAX * 0.8;
    const VIEW_Y0 = 0;
    const VIEW_Y1 = Y_MAX;
    const VIEW_W = VIEW_X1 - VIEW_X0;
    const VIEW_H = VIEW_Y1 - VIEW_Y0;

    function inView(x, y) {
      return x >= VIEW_X0 && x <= VIEW_X1 && y >= VIEW_Y0 && y <= VIEW_Y1;
    }

    const CLASS_COLORS = {
      car: '#ffb450',
      truck: '#78ff50',
      bus: '#50b4ff',
      person: '#ff3232',
    };
    const VEHICLE_CLASSES = new Set(['car', 'truck', 'bus']);
    const warningBanner = document.getElementById('warning-banner');
    const warningText = document.getElementById('warning-text');
    const collisionToggle = document.getElementById('collision-toggle');
    let autoWarningEnabled = true;
    let warningMode = null;
    let activeRiskKey = null;
    let dismissedRiskKey = null;
    let dismissedUntil = 0;
    let activeCollision = null;
    let lastWarningSoundAt = 0;
    const WARNING_HOLD_S = 3;
    let warningHoldUntil = 0;
    let warningTimer = null;

    function playDididi() {
      try {
        const ac = new (window.AudioContext || window.webkitAudioContext)();
        [0, 0.2, 0.4, 0.6, 0.8].forEach(delay => {
          const osc = ac.createOscillator();
          const gain = ac.createGain();
          osc.connect(gain);
          gain.connect(ac.destination);
          osc.frequency.value = 800;
          osc.type = 'sine';
          gain.gain.setValueAtTime(0.3, ac.currentTime + delay);
          gain.gain.exponentialRampToValueAtTime(0.01, ac.currentTime + delay + 0.12);
          osc.start(ac.currentTime + delay);
          osc.stop(ac.currentTime + delay + 0.12);
        });
      } catch (e) {}
    }

    function scheduleWarningHold(mode) {
      warningHoldUntil = performance.now() / 1000 + WARNING_HOLD_S;
      if (warningTimer) clearTimeout(warningTimer);
      warningTimer = setTimeout(() => {
        if (warningMode !== mode) return;
        // Auto warnings stay up while a collision risk is still active.
        if (mode === 'auto' && activeCollision && autoWarningEnabled) return;
        hideWarning();
      }, WARNING_HOLD_S * 1000);
    }

    function showWarning(message, mode, sound) {
      warningText.textContent = message;
      warningBanner.classList.add('show');
      warningMode = mode;
      scheduleWarningHold(mode);
      if (sound) playDididi();
    }

    function hideWarning() {
      warningBanner.classList.remove('show');
      warningMode = null;
      if (warningTimer) {
        clearTimeout(warningTimer);
        warningTimer = null;
      }
    }

    document.getElementById('btn-warning').onclick = () => {
      showWarning('⚠ Warning', 'manual', true);
    };
    document.getElementById('warning-close').onclick = () => {
      if (warningMode === 'auto' && activeRiskKey) {
        dismissedRiskKey = activeRiskKey;
        dismissedUntil = performance.now() / 1000 + 5;
      }
      activeCollision = null;
      hideWarning();
    };
    collisionToggle.onclick = () => {
      autoWarningEnabled = !autoWarningEnabled;
      collisionToggle.classList.toggle('off', !autoWarningEnabled);
      collisionToggle.setAttribute('aria-pressed', String(autoWarningEnabled));
      collisionToggle.textContent =
        'Auto collision warning: ' + (autoWarningEnabled ? 'ON' : 'OFF');
      if (!autoWarningEnabled) {
        activeCollision = null;
        activeRiskKey = null;
        if (warningMode === 'auto') hideWarning();
      }
    };

    function scale(x, y) {
      const sx = ((x - VIEW_X0) / VIEW_W) * W;
      const sy = ((y - VIEW_Y0) / VIEW_H) * H;
      return [sx, sy];
    }

    let backgroundImage = null;
    const bgImg = new Image();
    bgImg.onload = () => { backgroundImage = bgImg; };
    bgImg.src = '/background';

    const objectHistory = new Map();
    const objectClasses = new Map();
    const predictVelocity = new Map();
    const HISTORY_LEN = 40;
    const HISTORY_WINDOW_S = 2.5;
    const FIT_WINDOW_S = 1.0;
    const PERSON_FIT_WINDOW_S = 1.4;
    const PREDICT_HORIZON_S = 3.2;
    const PREDICT_HORIZON_PERSON_S = 6.4;
    const PREDICT_POINTS = 32;
    const MAX_PERSON_PREDICTION_LENGTH = 400;
    // Below this the heading is noise, and the arrow would be a few px long.
    const MIN_SPEED = 10;
    const MAX_DISPLACEMENT = 180;
    const COLLISION_TIME_TOLERANCE_S = 0.8;
    const recvTimes = [];
    let recvFps = 0;

    function noteRecv() {
      const now = performance.now() / 1000;
      recvTimes.push(now);
      const cutoff = now - 1.0;
      while (recvTimes.length && recvTimes[0] < cutoff) recvTimes.shift();
      recvFps = recvTimes.length;
    }

    // Samples arrive at irregular intervals, so a two-point difference swings
    // wildly. Least squares over a time window gives px/s that stays put.
    function fitVelocity(hist, now, fitWindow) {
      let n = 0, sumT = 0, sumX = 0, sumY = 0, sumTT = 0, sumTX = 0, sumTY = 0;
      const base = hist[hist.length - 1][2];
      for (let i = hist.length - 1; i >= 0; i--) {
        const t = hist[i][2];
        if (now - t > fitWindow) break;
        const dt = t - base;
        n++;
        sumT += dt; sumX += hist[i][0]; sumY += hist[i][1];
        sumTT += dt * dt; sumTX += dt * hist[i][0]; sumTY += dt * hist[i][1];
      }
      if (n < 3) return null;
      const denom = n * sumTT - sumT * sumT;
      if (Math.abs(denom) < 1e-6) return null;
      return {
        vx: (n * sumTX - sumT * sumX) / denom,
        vy: (n * sumTY - sumT * sumY) / denom,
      };
    }

    function updatePredictVelocity(id, hist, now, alpha, fitWindow) {
      const fit = fitVelocity(hist, now, fitWindow);
      if (!fit) return;
      const stored = predictVelocity.get(id);
      if (!stored) {
        predictVelocity.set(id, { vx: fit.vx, vy: fit.vy });
        return;
      }
      stored.vx = alpha * fit.vx + (1 - alpha) * stored.vx;
      stored.vy = alpha * fit.vy + (1 - alpha) * stored.vy;
    }

    function buildPredictionPoints(id, hist, horizon) {
      const stored = predictVelocity.get(id);
      if (!stored || hist.length < 2) return [];
      const speed = Math.hypot(stored.vx, stored.vy);
      if (speed < MIN_SPEED) return [];
      const effectiveHorizon = objectClasses.get(id) === 'person'
        ? Math.min(horizon, MAX_PERSON_PREDICTION_LENGTH / speed)
        : horizon;
      const last = hist[hist.length - 1];
      const out = [];
      for (let i = 1; i <= PREDICT_POINTS; i++) {
        const dt = (effectiveHorizon * i) / PREDICT_POINTS;
        out.push([last[0] + stored.vx * dt, last[1] + stored.vy * dt]);
      }
      return out;
    }

    function predictedLine(obj) {
      const hist = objectHistory.get(obj.id);
      const velocity = predictVelocity.get(obj.id);
      if (!hist || hist.length < 2 || !velocity) return null;
      const speed = Math.hypot(velocity.vx, velocity.vy);
      if (speed < MIN_SPEED) return null;
      let horizon = obj.class === 'person'
        ? PREDICT_HORIZON_PERSON_S
        : PREDICT_HORIZON_S;
      if (obj.class === 'person') {
        horizon = Math.min(horizon, MAX_PERSON_PREDICTION_LENGTH / speed);
      }
      const last = hist[hist.length - 1];
      return {
        id: obj.id,
        cls: obj.class,
        horizon,
        start: { x: last[0], y: last[1] },
        end: {
          x: last[0] + velocity.vx * horizon,
          y: last[1] + velocity.vy * horizon,
        },
      };
    }

    function segmentIntersection(a, b) {
      const rx = a.end.x - a.start.x;
      const ry = a.end.y - a.start.y;
      const sx = b.end.x - b.start.x;
      const sy = b.end.y - b.start.y;
      const denom = rx * sy - ry * sx;
      if (Math.abs(denom) < 1e-6) return null;
      const qpx = b.start.x - a.start.x;
      const qpy = b.start.y - a.start.y;
      const u = (qpx * sy - qpy * sx) / denom;
      const v = (qpx * ry - qpy * rx) / denom;
      if (u < 0 || u > 1 || v < 0 || v > 1) return null;
      return {
        x: a.start.x + u * rx,
        y: a.start.y + u * ry,
        timeA: u * a.horizon,
        timeB: v * b.horizon,
      };
    }

    function findCollisionRisk(items) {
      const vehicles = [];
      const people = [];
      for (const obj of items) {
        const line = predictedLine(obj);
        if (!line) continue;
        if (obj.class === 'person') people.push(line);
        else if (VEHICLE_CLASSES.has(obj.class)) vehicles.push(line);
      }

      let earliest = null;
      for (const vehicle of vehicles) {
        for (const person of people) {
          const hit = segmentIntersection(vehicle, person);
          if (!hit) continue;
          if (Math.abs(hit.timeA - hit.timeB) > COLLISION_TIME_TOLERANCE_S) {
            continue;
          }
          const eta = Math.max(hit.timeA, hit.timeB);
          if (!earliest || eta < earliest.eta) {
            earliest = {
              vehicleId: vehicle.id,
              personId: person.id,
              x: hit.x,
              y: hit.y,
              eta,
            };
          }
        }
      }
      return earliest;
    }

    function updateCollisionWarning(items) {
      if (!autoWarningEnabled) return;
      const now = performance.now() / 1000;
      const risk = findCollisionRisk(items);
      if (!risk) {
        activeRiskKey = null;
        dismissedRiskKey = null;
        // Keep the banner and collision marker up for the hold window.
        if (now < warningHoldUntil && warningMode === 'auto') return;
        activeCollision = null;
        if (warningMode === 'auto') hideWarning();
        return;
      }

      activeCollision = risk;
      const previousKey = activeRiskKey;
      const riskKey = risk.vehicleId + '|' + risk.personId;
      activeRiskKey = riskKey;
      if (dismissedRiskKey === riskKey && now < dismissedUntil) return;
      const shouldSound =
        riskKey !== previousKey || now - lastWarningSoundAt >= 10;
      if (shouldSound) lastWarningSoundAt = now;
      showWarning('⚠ Warning', 'auto', shouldSound);
    }

    function clearTrack(id) {
      objectHistory.delete(id);
      objectClasses.delete(id);
      predictVelocity.delete(id);
    }

    function clearCanvas() {
      if (backgroundImage) {
        ctx.drawImage(
          backgroundImage,
          VIEW_X0, VIEW_Y0, VIEW_W, VIEW_H,
          0, 0, W, H
        );
      } else {
        ctx.fillStyle = '#0d1117';
        ctx.fillRect(0, 0, W, H);
      }
    }

    function colorFor(obj) {
      return CLASS_COLORS[obj.class] || '#cccccc';
    }

    function updateObjectHistory(message) {
      const items = message.objects || [];
      const activeIds = new Set(items.map(o => o.id));
      const now = performance.now() / 1000;

      for (const id of Array.from(objectHistory.keys())) {
        if (!activeIds.has(id)) clearTrack(id);
      }

      for (const obj of items) {
        const id = obj.id;
        if (!inView(obj.x, obj.y)) {
          clearTrack(id);
          continue;
        }
        objectClasses.set(id, obj.class);
        const cx = obj.x, cy = obj.y;
        if (!objectHistory.has(id)) objectHistory.set(id, []);
        const hist = objectHistory.get(id);
        if (hist.length > 0) {
          const last = hist[hist.length - 1];
          const dx = cx - last[0], dy = cy - last[1];
          if (dx * dx + dy * dy > MAX_DISPLACEMENT * MAX_DISPLACEMENT) {
            hist.length = 0;
            predictVelocity.delete(id);
          } else if (dx === 0 && dy === 0) {
            continue;
          }
        }
        hist.push([cx, cy, now]);
        while (hist.length > HISTORY_LEN || (hist.length > 2 && now - hist[0][2] > HISTORY_WINDOW_S)) {
          hist.shift();
        }
        if (hist.length >= 2) {
          const isPerson = obj.class === 'person';
          const alpha = isPerson ? 0.08 : 0.12;
          const fitWindow = isPerson ? PERSON_FIT_WINDOW_S : FIT_WINDOW_S;
          updatePredictVelocity(id, hist, now, alpha, fitWindow);
        }
      }
    }

    function renderScene(message) {
      clearCanvas();

      const items = message.objects || [];
      const visibleItems = items.filter(obj => inView(obj.x, obj.y));

      for (const obj of visibleItems) {
        const color = colorFor(obj);
        const hist = objectHistory.get(obj.id) || [];
        if (hist.length >= 2 && obj.class !== 'person') {
          ctx.strokeStyle = color;
          ctx.globalAlpha = 0.55;
          ctx.lineWidth = 2;
          ctx.setLineDash([]);
          ctx.beginPath();
          const [x0, y0] = scale(hist[0][0], hist[0][1]);
          ctx.moveTo(x0, y0);
          for (let k = 1; k < hist.length; k++) {
            const [xk, yk] = scale(hist[k][0], hist[k][1]);
            ctx.lineTo(xk, yk);
          }
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        if (hist.length >= 2) {
          const isPerson = obj.class === 'person';
          const horizon = isPerson ? PREDICT_HORIZON_PERSON_S : PREDICT_HORIZON_S;
          const predicted = buildPredictionPoints(obj.id, hist, horizon);
          if (predicted.length > 0) {
            const last = hist[hist.length - 1];
            const [sx0, sy0] = scale(last[0], last[1]);
            ctx.strokeStyle = color;
            ctx.globalAlpha = 0.7;
            ctx.setLineDash([8, 5]);
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(sx0, sy0);
            predicted.forEach(p => {
              const [px, py] = scale(p[0], p[1]);
              ctx.lineTo(px, py);
            });
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.globalAlpha = 1;
          }
        }
      }

      ctx.font = '11px system-ui';
      ctx.textBaseline = 'middle';
      for (const obj of visibleItems) {
        const [sx, sy] = scale(obj.x, obj.y);
        const color = colorFor(obj);
        const radius = obj.class === 'person' ? 8 : 10;
        ctx.beginPath();
        ctx.fillStyle = color;
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#111';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = '#f0f0f0';
        ctx.fillText(obj.id.replace('_', ' '), sx + radius + 4, sy);
      }

      if (activeCollision && inView(activeCollision.x, activeCollision.y)) {
        const [cx, cy] = scale(activeCollision.x, activeCollision.y);
        const pulse = 13 + 4 * Math.sin(performance.now() / 120);
        ctx.strokeStyle = '#ff2020';
        ctx.lineWidth = 4;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(cx, cy, pulse, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx - 8, cy);
        ctx.lineTo(cx + 8, cy);
        ctx.moveTo(cx, cy - 8);
        ctx.lineTo(cx, cy + 8);
        ctx.stroke();
      }

      ctx.fillStyle = 'rgba(0,0,0,0.55)';
      ctx.fillRect(8, 8, 200, 70);
      ctx.fillStyle = '#7dffa8';
      ctx.font = 'bold 13px system-ui';
      ctx.fillText('LIVE', 16, 24);
      ctx.fillStyle = '#e6edf3';
      ctx.font = '12px system-ui';
      ctx.fillText('frame ' + message.frame, 16, 42);
      ctx.fillText('objects ' + visibleItems.length, 16, 56);
      ctx.fillText('recv ' + recvFps.toFixed(0) + ' fps', 16, 70);
    }

    clearCanvas();
    let latestFrame = null;
    const source = new EventSource('/stream');
    source.onopen = () => {
      statusEl.textContent = 'Connected – MQTT top view stream';
    };
    source.onerror = () => {
      statusEl.textContent = 'Connection lost – retrying…';
    };
    source.onmessage = (event) => {
      try {
        noteRecv();
        latestFrame = JSON.parse(event.data);
        updateObjectHistory(latestFrame);
        updateCollisionWarning(latestFrame.objects || []);
        statusEl.textContent = 'Connected – recv ' + recvFps.toFixed(0) + ' fps';
      } catch (e) {
        console.error('Parse error', e);
      }
    };

    function renderLoop() {
      if (latestFrame !== null) {
        renderScene(latestFrame);
      }
      requestAnimationFrame(renderLoop);
    }
    requestAnimationFrame(renderLoop);
  </script>
</body>
</html>
"""
  return render_template_string(html, x_max=TOPVIEW_W, y_max=TOPVIEW_H)


@app.route("/stream")
def stream():
  subscriber: queue.Queue[str] = queue.Queue(maxsize=1)
  with subscribers_lock:
    subscribers.add(subscriber)

  def event_stream():
    try:
      while True:
        yield f"data: {subscriber.get()}\n\n"
    finally:
      with subscribers_lock:
        subscribers.discard(subscriber)

  return Response(event_stream(), mimetype="text/event-stream")


if __name__ == "__main__":
  port = int(os.environ.get("PORT", "5000"))
  _load_transform_model()
  start_mqtt_subscriber()
  start_snapshot_publisher()
  print("[web_app] Open in browser:", flush=True)
  for url in _local_urls(port):
    print(f"  {url}", flush=True)
  print("[web_app] Phone: use the LAN/public IP above (not localhost).", flush=True)
  app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
