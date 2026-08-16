# Warehouse Guardian

Autonomous Logistics Safety System using Real-Time AI for warehouse environments.

## Overview
Warehouse Guardian detects when workers enter designated robot pathways to prevent human-robot collisions. It leverages YOLOv8 instance segmentation and pose estimation models, heavily optimized via NVIDIA TensorRT (FP16 and INT8) for sub-5ms inference. 

## Key Features
- **Collision Avoidance Alerts:** Real-time pose tracking to detect safety zone breaches.
- **Hardware Optimized:** Sub-15ms inference on NVIDIA T4 using TensorRT (FP16 & INT8 quantization).
- **Data Analytics:** Traffic density heatmaps and safety violation logs via CSV.
- **Resilient AI:** Robust to low-light environments and industrial sensor noise.
- **Distance Estimation:** Pinhole camera model integration for approximate distance calculation.

## Installation & Setup

1. **Environment:** Best run on Google Colab with a T4 GPU.
2. **Dependencies:**
   ```bash
   pip install ultralytics roboflow torch torchvision opencv-python pandas matplotlib numpy
   ```
3. **Usage:** Open `Guardian.ipynb` and run the cells sequentially.

## Performance
- **PyTorch (.pt):** 18.28 ms Latency, 54.7 FPS (NVIDIA T4)
- **TensorRT (.engine):** 11.99 ms Latency, 83.4 FPS (NVIDIA T4)
- **Max Throughput:** 235.3 FPS (Raw inference)
- **Multi-Stream Capacity:** Supports 2 simultaneous camera streams per T4 GPU at 30 FPS.

## Project Assets
Running the notebook outputs production-ready `.engine` files, ONNX weights, and analytical logs suitable for direct deployment on NVIDIA Jetson or T4 inference servers.
