# Safety App from 2nd Floor

Camera detection → top-view coordinate transform → live visualization (OpenCV or web).

## Setup

**Python 3.8** (conda or venv). On the CUDA server:

```bash
conda create -n safety-app python=3.8 -y
conda activate safety-app
pip install -r requirements.txt
```

`requirements.txt` pins **torch 2.4.1+cu118** (CUDA 11.8). For CPU-only machines use `requirements-cpu.txt` instead.

Bundled assets:

- `models/coordinate_transform_model_2ndF-1k_new.pt` – PyTorch coord transform weights
- `assets/top-view-bkg.png` – top-view background (1920×1080)
- `sample_data/track/` – 1000 sample MQTT-style track txt frames for simulation

## Run

**Web app (recommended)**

```bash
# terminal 1
python mqtt_simulator.py --loop

# terminal 2
python web_app.py
```

Open http://localhost:5000/ on the server machine.

**Phone / remote access:** use `http://<server-ip>:5000/` (not `localhost`). On startup, `web_app.py` prints reachable URLs. Open TCP port 5000 in the server firewall and cloud security group if needed.

**OpenCV live window**

```bash
python mqtt_simulator.py --loop
python live_viz.py
```

**Offline batch**

```bash
python run.py --start 0 --end 50
```

## MQTT defaults

| Setting | Value |
|---------|-------|
| Broker | `broker.emqx.io:1883` |
| Topic | `digital_twin/detection` |
| Publish rate | 10 fps (from ~30 fps source) |

Use `--track-dir` to point at your own track txt folder.
