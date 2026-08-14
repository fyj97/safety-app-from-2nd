# Safety App from 2nd Floor

Transforms **camera-view detection boxes** into **top-view coordinates** and streams them over MQTT to a web UI or OpenCV window. Built for the 2nd Floor intersection digital-twin demo.

**Live flow:** detector → MQTT broker `34.150.228.188:1883` (topic `digital_twin/app`) → web / visualization consumer

**Offline demo flow:** local track data → MQTT simulator → public broker → web / visualization consumer

---

## Features

- Camera bbox bottom-center → top-view point (1920×1080) via PyTorch MLP
- MQTT JSON stream (compatible with DeepStream / external detection sources)
- **Web visualization** (Flask + SSE, mobile-friendly, center-cropped intersection view)
- **OpenCV live window** (`live_viz.py`)
- **Offline batch processing** (JSON + GIF animation)

---

## Architecture

```
live detector                     sample_data/track/*.txt
     │                                    │
     │                                    ▼
     │                            mqtt_simulator.py
     │                                    │
     ▼                                    ▼
34.150.228.188:1883  ◄──publish──  broker.emqx.io:1883
topic: digital_twin/app            topic: digital_twin/detection
     │
     ▼
web_app.py / live_viz.py
(subscribe → transform → render)
     │
     ▼
(optional) mqtt_consumer.py → record JSON / GIF
```

---

## Requirements

| Item | Version |
|------|---------|
| Python | **3.8** |
| PyTorch | 2.4.1+cu118 (CUDA 11.8) or CPU build |
| NumPy | 1.24.4 (**do not use NumPy 2.x**) |

### Install

```bash
git clone https://github.com/fyj97/safety-app-from-2nd.git
cd safety-app-from-2nd

conda create -n safety-app python=3.8 -y
conda activate safety-app
pip install -r requirements.txt          # CUDA server
# pip install -r requirements-cpu.txt    # CPU-only machine
```

Verify CUDA (optional):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Quick Start

### Web app (recommended, mobile-friendly)

Against the live stream, one terminal is enough:

```bash
python web_app.py
```

To replay local sample data instead, publish it first and point the app at that broker:

```bash
# Terminal 1: publish MQTT detection stream
python mqtt_simulator.py --loop

# Terminal 2: web server
MQTT_BROKER=broker.emqx.io MQTT_TOPIC=digital_twin/detection python web_app.py
```

- On the server: http://localhost:5000/
- Phone / remote: `http://<server-public-ip>:5000/` (not `localhost`)
- Startup logs print reachable URLs

Custom port:

```bash
PORT=5001 python web_app.py
```

### OpenCV live window

```bash
python live_viz.py
```

### Offline batch

```bash
python run.py --start 0 --end 100
# Output: output/topview_json/  output/animation.gif
```

---

## Project layout

```
├── web_app.py              # Flask web + SSE top-view stream
├── mqtt_app_listener.py    # Print raw live MQTT messages (connectivity check)
├── mqtt_simulator.py       # Publish track txt as MQTT JSON
├── live_viz.py             # OpenCV live window entry point
├── live_visualizer.py      # Live rendering core
├── mqtt_consumer.py        # Subscribe and record JSON/GIF
├── run.py                  # Offline batch pipeline
├── coordinate_transform.py # Coordinate transform model
├── track_parser.py         # Track txt parser
├── mqtt_format.py          # MQTT JSON encode/decode
├── visualize.py            # Top-view drawing / animation
├── models/                 # PyTorch weights
├── assets/top-view-bkg.png # Top-view background
├── sample_data/track/      # 1000 sample track frames
├── scripts/firewall-port.sh
├── requirements.txt        # CUDA dependencies
└── requirements-cpu.txt    # CPU dependencies
```

---

## Coordinate transform

| Item | Detail |
|------|--------|
| Model | MLP: 2 → 64 → 128 → 64 → 2 |
| Weights | `models/coordinate_transform_model_2ndF-1k_new.pt` |
| Input | Bbox bottom-center, normalized: `x=(x1+x2)/(2×3840)`, `y=y2/2160` |
| Output | Top-view pixel coords (~1920×1080) |
| Plotted classes | `car`, `truck`, `bus`, `person` |

---

## MQTT defaults

| Setting | Live stream | Simulator |
|---------|-------------|-----------|
| Broker | `34.150.228.188` | `broker.emqx.io` |
| Port | `1883` | `1883` |
| Topic | `digital_twin/app` | `digital_twin/detection` |
| Publish rate | ~800 msg/s (one per object, ~22 frames/s) | 10 fps (source ~30 fps, default 1/3 frame skip) |

`web_app.py` reads `MQTT_BROKER` / `MQTT_PORT` / `MQTT_TOPIC` to override these.

### Message formats

Both are accepted. The live stream sends **one message per object**:

```json
{
  "object_name": "car",
  "object_id": 9,
  "bbox": {"x1": 2739.07, "y1": 449.05, "x2": 2832.11, "y2": 515.29},
  "source_file": "165.txt",
  "line_number": 3,
  "timestamp": 1785961258.489,
  "additional_values": ["0.802624"]
}
```

One frame's objects arrive spread over ~340 ms (p90 ~1 s) and interleaved with
neighbouring frames, so grouping by `source_file` would yield mostly partial frames
and a flickering view. `ObjectStreamAssembler` instead keeps the newest detection per
object and emits a snapshot of everything still fresh, on a timer:

| Env var | Default | Effect |
|---------|---------|--------|
| `SNAPSHOT_FPS` | `30` | Snapshot (SSE) output rate |
| `OBJECT_TTL` | `0.8` | Seconds an unseen object stays on screen |
| `PERSON_MERGE_PX` | `28` | Merge person IDs closer than this in top-view (stops split-ID double dots) |

The simulator sends **one message per frame**:

```json
{
  "frame": 42,
  "timestamp_ns": 1734577686548065000,
  "detections": [
    {"class": "car", "id": 11, "x1": 2891.0, "y1": 439.5, "x2": 2978.0, "y2": 503.5, "confidence": 0.85}
  ]
}
```

To connect another detector, publish either format to the subscribed topic — no changes needed in `web_app.py`.

### Quick check: is data flowing?

```bash
python mqtt_app_listener.py --max-messages 5
```

---

## CLI reference

### `mqtt_simulator.py`

| Flag | Description |
|------|-------------|
| `--loop` | Loop playback when finished |
| `--track-dir PATH` | Track txt directory (default `sample_data/track/`) |
| `--start` / `--end` | Frame range |
| `--fps` | MQTT publish rate (default 10) |
| `--vehicles-only` | Publish vehicles only |
| `--broker` / `--topic` | Custom broker / topic |

### `run.py`

| Flag | Description |
|------|-------------|
| `--start` / `--end` | Frame range |
| `--output-dir` | Output directory |
| `--fps` | GIF frame rate |
| `--skip-json` | Skip per-frame JSON |

### `live_viz.py`

| Flag | Description |
|------|-------------|
| `--trail` | Trajectory length (default 12) |
| `--background` | Background image path |

---

## Server deployment

### 1. Clone and install

```bash
git clone https://github.com/fyj97/safety-app-from-2nd.git
cd safety-app-from-2nd
conda activate safety-app
pip install -r requirements.txt
```

### 2. Open firewall port

If `ufw` is active and port 5000 is not allowed, external clients cannot connect:

```bash
sudo ufw allow 5000/tcp
sudo ufw reload
sudo ufw status | grep 5000
```

Or use the helper script:

```bash
sudo bash scripts/firewall-port.sh 5000
```

If 5000 is blocked upstream, use an already-open port (e.g. 5001):

```bash
sudo ufw allow 5001/tcp
PORT=5001 python web_app.py
```

### 3. Run in background (tmux)

```bash
tmux new -s web
conda activate safety-app
python web_app.py
# Ctrl+B, D to detach
```

### 4. Connectivity checks

```bash
# On server
curl -I http://127.0.0.1:5000/
ss -tlnp | grep 5000

# From local Windows
Test-NetConnection <server-ip> -Port 5000
```

---

## Web UI

- Top-view background + vehicle/person trails + linear prediction for vehicles (dashed)
- Optional vehicle–pedestrian predicted-path collision warning with ETA
- Center **50% horizontal crop** for mobile portrait viewing
- **Alert** button triggers warning banner and beep
- HUD: frame index and object count

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Phone cannot open page | Used `localhost` | Use `http://<public-ip>:5000/` |
| External timeout | `ufw` blocking port | `sudo ufw allow 5000/tcp` |
| Page loads, no animation | No data on the topic | Check with `python mqtt_app_listener.py --max-messages 5` |
| Objects flicker in and out | `OBJECT_TTL` shorter than the gap between an object's updates | Raise it, e.g. `OBJECT_TTL=1.2 python web_app.py` |
| One pedestrian shows as several red dots | Detector/tracker split IDs for the same person; TTL keeps the old ID | App merges nearby person IDs (camera IoU + ~28 px top-view). Raise/lower with `PERSON_MERGE_PX` |
| NumPy 2.x error | PyTorch incompatibility | `pip install "numpy<2"` or reinstall `requirements.txt` |
| Works on server, not externally | Upstream network firewall | Try port 80/443 or contact network admin |

---

## Sample data

`sample_data/track/` contains **1000 frames** (`0.txt` ~ `999.txt`). File format:

```
<timestamp_ns>
<timestamp_ns>
<class> <id> <x1> <y1> <x2> <y2> <confidence>
...
```

For the full dataset (~25k frames), provide your own path via `--track-dir`.

---

## License

Research / demo use. Model weights and sample data from the 2nd Floor safety-critical pipeline.
