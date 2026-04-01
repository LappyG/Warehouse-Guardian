<![CDATA[<div align="center">

# 🏭 Warehouse Guardian

### Autonomous Logistics Safety System — Real-Time AI for Warehouse Environments

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo)](https://docs.ultralytics.com/)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.16-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*An end-to-end computer vision pipeline that combines **instance segmentation**, **pose estimation**, and **TensorRT optimization** to detect safety violations in warehouse environments — achieving sub-5ms inference on an NVIDIA T4 GPU.*

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Pipeline Stages](#-pipeline-stages)
- [Performance Benchmarks](#-performance-benchmarks)
- [Hardware Requirements](#-hardware-requirements)
- [Setup & Installation](#-setup--installation)
- [Usage](#-usage)
- [Production Deployment](#-production-deployment)
- [Robustness Testing](#-robustness-testing)
- [Project Structure](#-project-structure)
- [Acknowledgements](#-acknowledgements)

---

## 🔍 Overview

**Warehouse Guardian** is a production-grade AI safety system designed for autonomous logistics environments. It uses dual YOLOv8 models — one for **instance segmentation** and one for **human pose estimation** — to detect when workers enter designated robot pathways, triggering real-time **collision avoidance alerts**.

The system is fully optimized for edge deployment: models are exported from PyTorch → ONNX → **NVIDIA TensorRT** (FP16 and INT8 quantization), achieving **235+ FPS** raw inference and **75+ FPS** end-to-end throughput on a single T4 GPU.

### The Problem

In modern warehouses with autonomous robots (AGVs, AMRs), human-robot collisions are a critical safety concern. Traditional sensor-based geofencing is expensive, inflexible, and cannot adapt to dynamic floor plans.

### The Solution

Guardian replaces physical barriers with **virtual safety barriers** — AI-defined zones in the camera feed. When a human's pose keypoints (ankles, knees) enter the robot's designated lane (center 40% of the frame), the system:

1. **Detects** the breach via pose estimation keypoint analysis
2. **Alerts** with an on-frame `ROBOT HALT: Safety Breach!` overlay
3. **Logs** the violation with timestamp, type, and confidence to a CSV audit trail
4. **Visualizes** traffic density via real-time heatmap overlays

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Dual-Model Inference** | Simultaneous YOLOv8n-seg (segmentation) + YOLOv8n-pose (pose estimation) |
| **Virtual Safety Barriers** | Configurable zone-based collision detection using pose keypoints |
| **TensorRT Acceleration** | FP16 and INT8 quantized engines for sub-5ms inference latency |
| **Heatmap Analytics** | Built-in Ultralytics heatmap solution for warehouse traffic pattern analysis |
| **Safety Violation Logging** | Timestamped CSV audit trail for every detected breach |
| **Video Pipeline** | Full input → process → annotate → export video processing workflow |
| **Distance Estimation** | Pinhole camera model for approximate human-to-camera distance calculation |
| **Stress-Tested** | 1,000-frame latency stability tests with P50/P95/P99 metrics |
| **Multi-Stream Capacity** | Benchmarked camera-stream saturation point per GPU |
| **Robustness Validated** | Tested under low-light conditions and sensor noise (salt & pepper) |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    WAREHOUSE GUARDIAN PIPELINE                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────────┐  │
│  │  Camera   │───▶│  Frame Input │───▶│  Dual Model Inference │  │
│  │  Feed     │    │  (640×640)   │    │  ┌─────────────────┐  │  │
│  └──────────┘    └──────────────┘    │  │ YOLOv8n-seg     │  │  │
│                                      │  │ (Segmentation)  │  │  │
│                                      │  ├─────────────────┤  │  │
│                                      │  │ YOLOv8n-pose    │  │  │
│                                      │  │ (Pose Estimation│  │  │
│                                      │  └─────────────────┘  │  │
│                                      └───────────┬───────────┘  │
│                                                  │              │
│                                                  ▼              │
│                                      ┌───────────────────────┐  │
│                                      │  Safety Zone Analysis │  │
│                                      │  • Keypoint XY check  │  │
│                                      │  • 30%-70% lane zone  │  │
│                                      │  • Collision flag      │  │
│                                      └───────────┬───────────┘  │
│                                                  │              │
│                         ┌────────────────────────┼──────────┐   │
│                         ▼                        ▼          ▼   │
│              ┌──────────────────┐  ┌───────────────┐ ┌────────┐ │
│              │ Annotated Frame  │  │ Safety Logger  │ │Heatmap │ │
│              │ + Alert Overlay  │  │ (CSV Audit)    │ │Overlay │ │
│              └────────┬─────────┘  └───────────────┘ └────────┘ │
│                       ▼                                         │
│              ┌──────────────────┐                               │
│              │  Video Export    │                               │
│              │  (AVI → MP4)    │                               │
│              └──────────────────┘                               │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Pipeline Stages

### Stage 1 — Environment Setup & Model Loading

```python
# Install vision stack
!pip install ultralytics roboflow -q

# Load Nano models optimized for edge speed
seg_model  = YOLO('yolov8n-seg.pt')   # Instance segmentation
pose_model = YOLO('yolov8n-pose.pt')  # Human pose estimation
```

- Runs on **Google Colab** with T4 GPU (CUDA 13.0, Driver 580.82)
- Uses YOLOv8 **Nano** variants for optimal speed-accuracy tradeoff

### Stage 2 — Core Safety Logic

The `process_logistics_frame()` function implements the core detection pipeline:

1. **Pose Inference** — Runs YOLOv8-pose with FP16 half-precision
2. **Segmentation Inference** — Runs YOLOv8-seg for visual annotation
3. **Zone Analysis** — Checks if any human keypoint (normalized X coordinate) falls within the `0.3 – 0.7` danger zone
4. **Alert Rendering** — Draws virtual barrier lines (green = safe, red = breach) and overlays `ROBOT HALT` warning text

### Stage 3 — TensorRT Optimization

```python
seg_model.export(format='engine', device=0, half=True)
```

The PyTorch model is converted through a multi-stage pipeline:

```
PyTorch (.pt) → ONNX (.onnx, 13.2 MB) → TensorRT (.engine, 8.5 MB)
```

- **FP16 quantization** — Half-precision floating point for 2× memory savings
- **INT8 quantization** — 8-bit integer with COCO8 calibration dataset for maximum throughput
- Engine is compiled specifically for the **Tesla T4** architecture

### Stage 4 — Heatmap Analytics

```python
heatmap_obj = heatmap.Heatmap(
    model="yolov8n-seg.engine",  # Uses optimized TensorRT engine
    colormap=cv2.COLORMAP_JET,
    show=False
)
```

Generates warehouse traffic density heatmaps to identify high-risk zones and optimize floor layouts.

### Stage 5 — Video Processing Pipeline

Processes warehouse surveillance video frame-by-frame:
- Runs heatmap analysis via the TensorRT engine
- Overlays virtual safety barriers (white lane markers)
- Exports annotated video (`warehouse_final_analysis.avi` → `warehouse_final.mp4`)

### Stage 6 — Safety Violation Logging

```python
def log_safety_violation(violation_type, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_data.append({"Timestamp": timestamp, "Type": violation_type, "Confidence": confidence})
```

Every detected safety breach is logged to `warehouse_safety_log.csv` with:
- **Timestamp** — When the violation occurred
- **Type** — Classification (e.g., `Human_in_Lane`)
- **Confidence** — Model confidence score

### Stage 7 — Distance Estimation

Uses a simple **pinhole camera model** to estimate human-to-camera distance:

```
Distance (m) = (Actual Height × Focal Length) / Pixel Height
```

Default calibration: 1700mm average human height, 640px focal length.

---

## 📊 Performance Benchmarks

### Engine Verification (Single Frame)

| Metric | Value |
|---|---|
| Inference Latency | **4.25 ms** |
| Total Pipeline (pre + inf + post) | 100.73 ms |
| Max Throughput (inference only) | **235.3 FPS** |
| Quantization | FP16 (TensorRT) |
| Input Shape | (1, 3, 640, 640) |

### Framework Comparison

| Framework | Latency (ms) | Throughput (FPS) | Hardware |
|---|---|---|---|
| PyTorch (.pt) | 18.28 | 54.7 | NVIDIA T4 |
| TensorRT (.engine) | 11.99 | 83.4 | NVIDIA T4 |

### Stress Test Results (1,000 Frames)

| Metric | FP16 Engine | INT8 Engine |
|---|---|---|
| Median (P50) | 13.29 ms | 12.41 ms |
| P95 (Tail) | 17.95 ms | — |
| P99 (Worst) | 19.61 ms | — |
| Jitter (P99 − P50) | 6.32 ms | — |
| Throughput | **75.2 FPS** | **80.6+ FPS** |

### Multi-Stream Capacity (INT8 Engine)

| Camera Streams | Processing Time | Status |
|---|---|---|
| 1 | 13.20 ms | ✅ PASS |
| 2 | 25.27 ms | ✅ PASS |
| 3 | 50.58 ms | ❌ FAIL |

> **Finding:** A single T4 GPU can sustain **2 simultaneous camera streams** at 30 FPS. Beyond that, batch processing or additional GPUs are required.

---

## 🖥 Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **GPU** | NVIDIA T4 (16GB VRAM) | NVIDIA A100 / L4 |
| **CUDA** | 12.8+ | 13.0 |
| **TensorRT** | 10.x | 10.16+ |
| **RAM** | 12 GB | 16+ GB |
| **Python** | 3.10+ | 3.12 |

---

## 🚀 Setup & Installation

### Option 1: Google Colab (Recommended)

1. Upload `Guardian.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Select **Runtime → Change runtime type → T4 GPU**
3. Run all cells sequentially

### Option 2: Local / Server Setup

```bash
# 1. Create virtual environment
python3 -m venv guardian_env
source guardian_env/bin/activate

# 2. Install dependencies
pip install ultralytics roboflow torch torchvision opencv-python pandas matplotlib numpy

# 3. Verify GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"

# 4. Launch Jupyter
jupyter notebook Guardian.ipynb
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `ultralytics` | 8.4.33+ | YOLOv8 model framework |
| `roboflow` | Latest | Dataset management |
| `torch` | 2.10+ | Deep learning backend |
| `opencv-python` | Latest | Image/video processing |
| `pandas` | Latest | Safety log management |
| `matplotlib` | Latest | Latency visualization |
| `numpy` | Latest | Numerical operations |
| `tensorrt` | 10.16+ | GPU inference optimization |

---

## 💻 Usage

### Basic Safety Detection

```python
from ultralytics import YOLO
import cv2

# Load models
seg_model  = YOLO('yolov8n-seg.pt')
pose_model = YOLO('yolov8n-pose.pt')

# Process a frame
frame = cv2.imread('warehouse_frame.jpg')
annotated = process_logistics_frame(frame)
cv2.imwrite('result.jpg', annotated)
```

### TensorRT Optimized Inference

```python
# Load the pre-built TensorRT engine
model = YOLO('yolov8n-seg.engine', task='segment')

# Run inference (FP16)
results = model.predict(source='warehouse_feed.mp4', device=0, half=True)
```

### Process Video Feed

```python
cap = cv2.VideoCapture("warehouse_camera.mp4")
while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    annotated_frame = heatmap_obj.process(frame)
    # Add safety overlays, write to output video
```

---

## 🏭 Production Deployment

### Exported Assets

| File | Size | Description |
|---|---|---|
| `yolov8n-seg.pt` | 6.7 MB | Base PyTorch segmentation model |
| `yolov8n-pose.pt` | 6.5 MB | Base PyTorch pose model |
| `yolov8n-seg.onnx` | 13.2 MB | ONNX intermediate format |
| `yolov8n-seg.engine` | 8.5 MB | TensorRT FP16 engine (T4-specific) |
| `yolov8n-seg-int8.engine` | — | TensorRT INT8 engine (max speed) |
| `warehouse_safety_log.csv` | — | Safety violation audit trail |
| `Final_Benchmark_Report.csv` | — | Performance benchmarks |

### Deployment Recommendations

- **Edge Devices:** Use the `.engine` files for NVIDIA Jetson / T4 inference servers
- **Multi-Camera:** Budget **1 T4 GPU per 2 camera streams** at 30 FPS
- **Monitoring:** Integrate `warehouse_safety_log.csv` with your SIEM/alerting system
- **Re-calibration:** Re-export `.engine` files when deploying to a different GPU architecture

---

## 🧪 Robustness Testing

### Low-Light Simulation

The system was tested with **70% brightness reduction** to simulate poor warehouse lighting:

- **Result:** 2 detections maintained (vs. 6 in normal light)
- **Verdict:** Functional but degraded — consider IR-enhanced cameras for dark zones

### Sensor Noise (Salt & Pepper)

Simulated a **dusty/failing industrial camera sensor** with random pixel corruption:

- **Result:** 6 detections maintained — no missed humans
- **Verdict:** ✅ INT8 engine is **not brittle** — robust to sensor degradation

### Latency Stability

1,000-frame stress test showed:
- **FP16 Jitter:** 6.32 ms (P99 − P50) — stable for real-time safety
- Consistent throughput without thermal throttling on T4

---

## 📁 Project Structure

```
Guardian.ipynb
├── 📋 Cell 0   — Title: "The Autonomous Logistics Guardian"
├── ⚙️ Cell 1   — Environment setup (pip install, GPU verification)
├── 🧠 Cell 2   — Model loading (YOLOv8n-seg + YOLOv8n-pose)
├── 🔍 Cell 3   — Core safety logic (process_logistics_frame)
├── 🚀 Cell 4   — TensorRT FP16 export (PyTorch → ONNX → TensorRT)
├── 📝 Cell 5   — Safety violation logging system
├── 🌡️ Cell 6   — Heatmap engine initialization
├── 🎬 Cell 7   — Video processing pipeline
├── 🎥 Cell 8   — AVI → MP4 conversion (ffmpeg)
├── ✅ Cell 9   — TensorRT engine verification + benchmarks
├── 📐 Cell 14  — Distance estimation (pinhole camera model)
├── 📊 Cell 15  — Benchmark CSV report generation
├── ⏱️ Cell 16  — P99 latency measurement (1,000 iterations)
├── 🌙 Cell 17  — Low-light robustness test
├── 🔢 Cell 19  — INT8 quantization export
├── 📈 Cells 20-21 — FP16 vs INT8 professional benchmarking
├── 💾 Cell 22  — Google Drive backup (10 production assets)
├── 🔥 Cell 23  — 1,000-frame stress test (P50/P95/P99)
├── 📉 Cell 24  — Latency stability visualization (matplotlib)
├── 🚦 Cell 26  — Multi-stream capacity test (camera saturation)
├── 💽 Cell 27  — Final asset backup to Drive
├── 🧂 Cell 28  — Sensor noise robustness test
└── 📝 Cell 29  — Adversarial Alpha test documentation
```

---

## 🙏 Acknowledgements

- **[Ultralytics](https://ultralytics.com/)** — YOLOv8 model framework and solutions API
- **[NVIDIA](https://developer.nvidia.com/)** — TensorRT optimization and T4 GPU platform
- **[Google Colab](https://colab.research.google.com/)** — Cloud GPU compute environment
- **[Roboflow](https://roboflow.com/)** — Dataset management tools

---

<div align="center">

**Built with 🤖 for safer warehouses**

*Warehouse Guardian — Because every worker deserves to go home safe.*

</div>
]]>
