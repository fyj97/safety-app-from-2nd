# Safety App from 2nd Floor

将 **相机视角检测框** 转换为 **俯视图坐标**，并通过 MQTT 实时推送到 Web 或 OpenCV 窗口展示。适用于 2nd Floor 路口数字孪生演示。

**在线演示流程：** 本地 track 数据 → MQTT 模拟器 → 公共 Broker → Web/可视化消费端

---

## 功能

- 相机 bbox 底边中点 → 俯视图 (1920×1080) 坐标（PyTorch MLP）
- MQTT JSON 流接入（与 DeepStream / 外部检测源兼容）
- **Web 可视化**（Flask + SSE，手机友好，居中裁剪路口区域）
- **OpenCV 实时窗口**（`live_viz.py`）
- **离线批处理**（JSON + GIF 动画）

---

## 架构

```
sample_data/track/*.txt
        │
        ▼
 mqtt_simulator.py  ──publish──►  broker.emqx.io:1883
        │                         topic: digital_twin/detection
        │                                    │
        │                                    ▼
        │                          web_app.py / live_viz.py
        │                          (subscribe → 坐标转换 → 渲染)
        ▼
   (可选) mqtt_consumer.py → 录制 JSON / GIF
```

---

## 环境要求

| 项目 | 版本 |
|------|------|
| Python | **3.8** |
| PyTorch | 2.4.1+cu118（CUDA 11.8）或 CPU 版 |
| NumPy | 1.24.4（**不要用 NumPy 2.x**） |

### 安装

```bash
git clone https://github.com/fyj97/safety-app-from-2nd.git
cd safety-app-from-2nd

conda create -n safety-app python=3.8 -y
conda activate safety-app
pip install -r requirements.txt          # CUDA 服务器
# pip install -r requirements-cpu.txt    # 无 GPU 机器
```

验证 CUDA（可选）：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 快速开始

### Web 应用（推荐，支持手机）

需要 **两个终端**：

```bash
# 终端 1：推送 MQTT 检测流
python mqtt_simulator.py --loop

# 终端 2：Web 服务
python web_app.py
```

- 服务器本机：http://localhost:5000/
- 手机 / 远程：`http://<服务器公网IP>:5000/`（不要用 `localhost`）
- 启动时终端会打印可访问的 URL

自定义端口：

```bash
PORT=5001 python web_app.py
```

### OpenCV 实时窗口

```bash
python mqtt_simulator.py --loop
python live_viz.py
```

### 离线批处理

```bash
python run.py --start 0 --end 100
# 输出：output/topview_json/  output/animation.gif
```

---

## 仓库结构

```
├── web_app.py              # Flask Web + SSE 实时俯视图
├── mqtt_simulator.py       # 从 track txt 模拟 MQTT 发布
├── live_viz.py             # OpenCV 实时窗口入口
├── live_visualizer.py      # 实时渲染核心逻辑
├── mqtt_consumer.py        # MQTT 订阅录制 JSON/GIF
├── run.py                  # 离线批处理
├── coordinate_transform.py # 坐标转换模型
├── track_parser.py         # track txt 解析
├── mqtt_format.py          # MQTT JSON 编解码
├── visualize.py            # 俯视图绘制 / 动画
├── models/                 # PyTorch 权重
├── assets/top-view-bkg.png # 俯视图背景
├── sample_data/track/      # 1000 帧示例 track 数据
├── scripts/firewall-port.sh
├── requirements.txt        # CUDA 依赖
└── requirements-cpu.txt    # CPU 依赖
```

---

## 坐标转换

| 项目 | 说明 |
|------|------|
| 模型 | MLP：2 → 64 → 128 → 64 → 2 |
| 权重 | `models/coordinate_transform_model_2ndF-1k_new.pt` |
| 输入 | bbox 底边中点，归一化：`x=(x1+x2)/(2×3840)`, `y=y2/2160` |
| 输出 | 俯视图像素坐标，约 1920×1080 |
| 绘制类别 | `car`, `truck`, `bus`, `person` |

---

## MQTT 默认配置

| 设置 | 值 |
|------|-----|
| Broker | `broker.emqx.io` |
| Port | `1883` |
| Topic | `digital_twin/detection` |
| 发布帧率 | 10 fps（源数据约 30 fps，默认 1/3 抽帧） |

### 消息格式（JSON）

```json
{
  "frame": 42,
  "timestamp_ns": 1734577686548065000,
  "detections": [
    {"class": "car", "id": 11, "x1": 2891.0, "y1": 439.5, "x2": 2978.0, "y2": 503.5, "confidence": 0.85}
  ]
}
```

接入真实检测源时，向同一 topic 发布上述格式即可，无需改 `web_app.py` 的数据管线。

---

## 常用命令行参数

### `mqtt_simulator.py`

| 参数 | 说明 |
|------|------|
| `--loop` | 播完后循环 |
| `--track-dir PATH` | track txt 目录（默认 `sample_data/track/`） |
| `--start` / `--end` | 帧范围 |
| `--fps` | MQTT 发布帧率（默认 10） |
| `--vehicles-only` | 只发布车辆 |
| `--broker` / `--topic` | 自定义 Broker / Topic |

### `run.py`

| 参数 | 说明 |
|------|------|
| `--start` / `--end` | 帧范围 |
| `--output-dir` | 输出目录 |
| `--fps` | GIF 帧率 |
| `--skip-json` | 不写 JSON |

### `live_viz.py`

| 参数 | 说明 |
|------|------|
| `--trail` | 轨迹长度（默认 12） |
| `--background` | 背景图路径 |

---

## 服务器部署

### 1. 拉代码并安装依赖

```bash
git clone https://github.com/fyj97/safety-app-from-2nd.git
cd safety-app-from-2nd
conda activate safety-app
pip install -r requirements.txt
```

### 2. 防火墙放行端口

若 `ufw` 已启用且未放行 5000，外网无法访问：

```bash
sudo ufw allow 5000/tcp
sudo ufw reload
sudo ufw status | grep 5000
```

或使用脚本：

```bash
sudo bash scripts/firewall-port.sh 5000
```

若 5000 未开放，可改用已放行的端口（例如 5001）：

```bash
sudo ufw allow 5001/tcp
PORT=5001 python web_app.py
```

### 3. 后台运行（tmux 示例）

```bash
tmux new -s safety
conda activate safety-app
python mqtt_simulator.py --loop
# Ctrl+B, D  detached

tmux new -s web
conda activate safety-app
python web_app.py
```

### 4. 远程访问检查

```bash
# 服务器上
curl -I http://127.0.0.1:5000/
ss -tlnp | grep 5000

# 本地 Windows
Test-NetConnection <服务器IP> -Port 5000
```

---

## Web 界面说明

- 俯视图背景 + 车辆/行人轨迹 + 车辆线性预测（虚线）
- 居中裁剪横向 **50%** 区域，便于手机竖屏查看路口
- **Alert** 按钮触发警告横幅与提示音
- 左下角 HUD：帧号、目标数量

---

## 故障排查

| 现象 | 可能原因 | 处理 |
|------|----------|------|
| 手机打不开页面 | 用了 `localhost` | 改用 `http://<公网IP>:5000/` |
| 外网超时 | `ufw` 未放行端口 | `sudo ufw allow 5000/tcp` |
| 页面空白无动画 | 未运行 simulator | 另开终端 `python mqtt_simulator.py --loop` |
| NumPy 2.x 报错 | PyTorch 不兼容 | `pip install "numpy<2"` 或重装 `requirements.txt` |
| 服务器本机可开、外网不行 | 上游网络防火墙 | 换 80/443 端口或联系网管 |

---

## 示例数据

`sample_data/track/` 内含 **1000 帧**（`0.txt` ~ `999.txt`）示例 track 文件，格式：

```
<timestamp_ns>
<timestamp_ns>
<class> <id> <x1> <y1> <x2> <y2> <confidence>
...
```

完整数据集（约 2.5 万帧）需自行准备，通过 `--track-dir` 指定路径。

---

## License

Research / demo use. Model weights and sample data from the 2nd Floor safety-critical pipeline.
