# SafeZone AI Worker-Safety Platform

SafeZone AI is an end-to-end computer-vision safety platform for industrial monitoring. It performs real-time PPE compliance checks, geofence breach monitoring, pose-driven anatomical validation, and kinematic fall detection while streaming telemetry and incidents to a FastAPI + React dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Async-green)
![React](https://img.shields.io/badge/React-Vite-61DAFB)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-yellow)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-orange)

## Architecture (Upgraded)

### 1) Multi-model backend
- **Primary PPE detector/tracker:** `best.onnx` (fallback `best.pt`) via Ultralytics + ByteTrack.
- **Pose model:** `YOLO("yolo26n-pose.pt", task="pose")` for 17 COCO keypoints per worker.
- **Fusion path:** Person tracks are associated with pose skeletons each frame to anchor PPE decisions to anatomy.

### 2) Anatomical PPE gating
- **Helmet gating:** Helmet/hardhat detections are accepted only when the detection center is near head landmarks (`nose`, `eyes`, `ears`) with radius scaled by shoulder width.
- **Jacket/Vest gating:** Vest/jacket detections are accepted only if center lies inside a torso polygon formed by keypoints `5-6-12-11` (shoulders/hips).
- **Pose-verified no-helmet:** If a worker has visible head keypoints and no anatomically anchored helmet for **7+ consecutive frames**, SafeZone logs:
	- `NO-HELMET (Pose Verified)`

### 3) Kinematic fall detection
- Computes torso inclination angle $\theta$ from vertical using shoulder-midpoint to hip-midpoint vector.
- Draws the spine vector + angle annotation per worker.
- If $\theta > 55^\circ$ for **4 consecutive frames**, logs:
	- `KINEMATIC-FALL (Pose >55 deg)`

### 4) Industrial image conditioning pipeline
- Uses PIL `ImageStat` luminance check per frame.
- Applies LAB-space CLAHE (`clipLimit=2.2`, `tileGridSize=(8,8)`) when mean luminance `< 125`.
- Uses Laplacian variance gate (`skimage.filters.laplace`) and skips inference on severely blurred frames when variance `< 0.0008`.

### 5) Ingestion + APIs
- WebSocket frame pipeline at `/ws/video`.
- Incident audit endpoints backed by SQLite:
	- `GET /api/incidents`
	- `DELETE /api/incidents`
- Runtime processing controls:
	- `GET /api/config`
	- `POST /api/config`
		- `low_light_clahe`
		- `pose_fall_detection`
		- `blur_gate`
- GStreamer appsink validator:
	- `POST /api/gstreamer/inspect`
	- builds and tests a GStreamer appsink string for RTSP/file URIs.

### 6) Telemetry
The backend sends per-frame JSON metrics:
- `violations_count`
- `danger_zone_breaches`
- `has_alert`
- `latency_ms`
- `luma`
- `snapshot` (incident crop when available)

The frontend monitor displays live toggles and readouts:
- Low-Light CLAHE
- YOLO26-Pose Gating
- Blur Gate
- Pipeline Latency (ms)
- Frame Luma

## INT8 Quantization Benchmark

From the project quantization benchmark:
- **FP32 model size:** `11.80 MB`
- **INT8 model size:** `3.30 MB`
- **Size reduction:** `72.0%`
- **FP32 latency:** `10.16 ms`
- **FP32 throughput:** `98.5 FPS`

## Docker

A production-ready container setup is provided in [Dockerfile](Dockerfile):
- Base: `python:3.11-slim`
- System packages:
	- `libgl1`
	- `libglib2.0-0`
	- `gstreamer1.0-tools`
	- `gstreamer1.0-plugins-base`
	- `gstreamer1.0-plugins-good`
- Python packages:
	- `fastapi`
	- `uvicorn[standard]`
	- `ultralytics`
	- `onnx`
	- `onnxruntime`
	- `opencv-python-headless`
	- `scikit-image`
	- `pillow`
	- `numpy`

Exposes port `8000` and runs `uvicorn main:app`.

## Local run

1. Start backend:
	 - `uvicorn main:app --host 0.0.0.0 --port 8000`
2. Start frontend:
	 - in `frontend/`, run `npm install` then `npm run dev`
3. Open monitor UI and stream webcam or uploaded video.

## Notes
- Incidents and snapshots are persisted in SQLite (`safety_incidents.db`) and `incidents/`.
- Hazard geofence visualization and static mount remain active at `/incidents`.