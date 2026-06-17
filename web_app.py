"""
Safety Warning web app (same pattern as safety-webapp).

Data pipeline unchanged:
  1. python mqtt_simulator.py     # publish track JSON to MQTT
  2. python web_app.py            # subscribe, coord transform, browser viz

Open http://localhost:5000/
"""
from __future__ import annotations

import json
import os
import queue
import socket
import threading
from pathlib import Path

from flask import Flask, Response, render_template_string, send_from_directory
import paho.mqtt.client as mqtt

from coordinate_transform import load_model, transform_frame_objects
from mqtt_format import parse_mqtt_payload
from mqtt_simulator import DEFAULT_BROKER, DEFAULT_PORT, DEFAULT_TOPIC

APP_DIR = Path(__file__).resolve().parent
BACKGROUND_IMAGE = "top-view-bkg.png"
MODEL_PATH = APP_DIR / "models" / "coordinate_transform_model_2ndF-1k_new.pt"

BROKER_HOST = DEFAULT_BROKER
BROKER_PORT = DEFAULT_PORT
MQTT_TOPIC = DEFAULT_TOPIC

TOPVIEW_W = 1920
TOPVIEW_H = 1080

app = Flask(__name__)
message_queue: queue.Queue[str] = queue.Queue()
transform_model = None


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


def on_mqtt_message(client, userdata, msg):
  if transform_model is None:
    return
  try:
    payload = msg.payload.decode("utf-8")
    frame = parse_mqtt_payload(payload.encode("utf-8"))
    objects = transform_frame_objects(transform_model, frame)
    out = {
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
    message_queue.put(json.dumps(out))
  except Exception as exc:
    print(f"[web_app] frame error: {exc}", flush=True)


def start_mqtt_subscriber():
  client = _mqtt_client()
  client.on_message = on_mqtt_message
  host = _resolve_broker(BROKER_HOST)
  client.connect(host, BROKER_PORT, keepalive=60)
  client.subscribe(MQTT_TOPIC, qos=0)
  threading.Thread(target=client.loop_forever, daemon=True).start()
  print(f"[web_app] MQTT {host}:{BROKER_PORT} topic={MQTT_TOPIC}", flush=True)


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
      padding: 8px 16px;
      background: #b91c1c;
      color: #fff;
      border: none;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.9rem;
    }
    #btn-warning:hover { background: #991b1b; }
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
      width: min(100vw - 32px, 544px);
    }
    canvas { display: block; width: 100%; height: auto; }
    #legend {
      padding: 8px 20px 16px;
      font-size: 0.8rem;
      opacity: 0.75;
      text-align: center;
    }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 4px 0 12px; vertical-align: middle; }
  </style>
</head>
<body>
  <div id="warning-banner">
    <span>⚠ Warning</span>
    <button class="close" type="button" id="warning-close">Dismiss</button>
  </div>
  <header>
    <div>Safety Warning APP – Top View</div>
    <div class="header-right">
      <div id="status">Connecting…</div>
      <button type="button" id="btn-warning">Alert</button>
    </div>
  </header>
  <main>
    <div id="canvas-container">
      <canvas id="scene" width="544" height="720"></canvas>
    </div>
  </main>
  <div id="legend">
    <span class="dot" style="background:#ffb450"></span>car
    <span class="dot" style="background:#78ff50"></span>truck
    <span class="dot" style="background:#50b4ff"></span>bus
    <span class="dot" style="background:#ff3232"></span>person
    · solid = history · dashed = predicted (vehicles)
  </div>

  <script>
    const statusEl = document.getElementById('status');
    const canvas = document.getElementById('scene');
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const X_MAX = {{ x_max }};
    const Y_MAX = {{ y_max }};
    // Center crop: keep middle 50% width (intersection area), full height.
    const VIEW_X0 = X_MAX * 0.25;
    const VIEW_X1 = X_MAX * 0.75;
    const VIEW_Y0 = 0;
    const VIEW_Y1 = Y_MAX;
    const VIEW_W = VIEW_X1 - VIEW_X0;
    const VIEW_H = VIEW_Y1 - VIEW_Y0;

    const CLASS_COLORS = {
      car: '#ffb450',
      truck: '#78ff50',
      bus: '#50b4ff',
      person: '#ff3232',
    };
    const VEHICLE_CLASSES = new Set(['car', 'truck', 'bus']);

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

    document.getElementById('btn-warning').onclick = () => {
      document.getElementById('warning-banner').classList.add('show');
      playDididi();
    };
    document.getElementById('warning-close').onclick = () => {
      document.getElementById('warning-banner').classList.remove('show');
    };

    function scale(x, y) {
      const cx = Math.max(VIEW_X0, Math.min(VIEW_X1, x));
      const cy = Math.max(VIEW_Y0, Math.min(VIEW_Y1, y));
      const sx = ((cx - VIEW_X0) / VIEW_W) * W;
      const sy = ((cy - VIEW_Y0) / VIEW_H) * H;
      return [sx, sy];
    }

    let backgroundImage = null;
    const bgImg = new Image();
    bgImg.onload = () => { backgroundImage = bgImg; };
    bgImg.src = '/background';

    const objectHistory = new Map();
    const HISTORY_LEN = 8;
    const PREDICT_POINTS = 10;
    const MAX_DISPLACEMENT = 180;

    function linearPredict(positions, numFuture) {
      if (positions.length < 3) return [];
      const n = positions.length;
      const t = Array.from({length: n}, (_, i) => i);
      const x = positions.map(p => p[0]);
      const y = positions.map(p => p[1]);
      let sumT = 0, sumX = 0, sumY = 0, sumTT = 0, sumTX = 0, sumTY = 0;
      for (let i = 0; i < n; i++) {
        sumT += t[i]; sumX += x[i]; sumY += y[i];
        sumTT += t[i] * t[i];
        sumTX += t[i] * x[i]; sumTY += t[i] * y[i];
      }
      const ax = (n * sumTX - sumT * sumX) / (n * sumTT - sumT * sumT);
      const bx = (sumX - ax * sumT) / n;
      const ay = (n * sumTY - sumT * sumY) / (n * sumTT - sumT * sumT);
      const by = (sumY - ay * sumT) / n;
      const out = [];
      for (let ti = n; ti < n + numFuture; ti++) {
        out.push([ax * ti + bx, ay * ti + by]);
      }
      return out;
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

    function drawFrame(message) {
      const activeIds = new Set((message.objects || []).map(o => o.id));

      for (const id of Array.from(objectHistory.keys())) {
        if (!activeIds.has(id)) objectHistory.delete(id);
      }

      clearCanvas();

      const items = message.objects || [];
      for (const obj of items) {
        const id = obj.id;
        const cx = obj.x, cy = obj.y;
        if (!objectHistory.has(id)) objectHistory.set(id, []);
        const hist = objectHistory.get(id);
        if (hist.length > 0) {
          const last = hist[hist.length - 1];
          const dx = cx - last[0], dy = cy - last[1];
          if (dx * dx + dy * dy > MAX_DISPLACEMENT * MAX_DISPLACEMENT) hist.length = 0;
        }
        hist.push([cx, cy]);
        if (hist.length > HISTORY_LEN) hist.shift();
      }

      for (const obj of items) {
        const color = colorFor(obj);
        const hist = objectHistory.get(obj.id) || [];
        if (hist.length >= 2) {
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

        if (VEHICLE_CLASSES.has(obj.class) && hist.length >= 3) {
          const predicted = linearPredict(hist, PREDICT_POINTS);
          if (predicted.length > 0) {
            const last = hist[hist.length - 1];
            const [sx0, sy0] = scale(last[0], last[1]);
            ctx.strokeStyle = color;
            ctx.setLineDash([6, 4]);
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(sx0, sy0);
            predicted.forEach(p => {
              const [px, py] = scale(p[0], p[1]);
              ctx.lineTo(px, py);
            });
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }
      }

      ctx.font = '11px system-ui';
      ctx.textBaseline = 'middle';
      for (const obj of items) {
        const [sx, sy] = scale(obj.x, obj.y);
        const color = colorFor(obj);
        const radius = obj.class === 'person' ? 5 : 7;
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

      ctx.fillStyle = 'rgba(0,0,0,0.55)';
      ctx.fillRect(8, 8, 200, 52);
      ctx.fillStyle = '#7dffa8';
      ctx.font = 'bold 13px system-ui';
      ctx.fillText('LIVE', 16, 24);
      ctx.fillStyle = '#e6edf3';
      ctx.font = '12px system-ui';
      ctx.fillText('frame ' + message.frame, 16, 42);
      ctx.fillText('objects ' + items.length, 16, 56);
    }

    clearCanvas();
    const source = new EventSource('/stream');
    source.onopen = () => {
      statusEl.textContent = 'Connected – MQTT top view stream';
    };
    source.onerror = () => {
      statusEl.textContent = 'Connection lost – retrying…';
    };
    source.onmessage = (event) => {
      try {
        drawFrame(JSON.parse(event.data));
      } catch (e) {
        console.error('Parse error', e);
      }
    };
  </script>
</body>
</html>
"""
  return render_template_string(html, x_max=TOPVIEW_W, y_max=TOPVIEW_H)


@app.route("/stream")
def stream():
  def event_stream():
    while True:
      payload = message_queue.get()
      yield f"data: {payload}\n\n"

  return Response(event_stream(), mimetype="text/event-stream")


if __name__ == "__main__":
  port = int(os.environ.get("PORT", "5000"))
  _load_transform_model()
  start_mqtt_subscriber()
  print("[web_app] Open in browser:", flush=True)
  for url in _local_urls(port):
    print(f"  {url}", flush=True)
  print("[web_app] Phone: use the LAN/public IP above (not localhost).", flush=True)
  app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
