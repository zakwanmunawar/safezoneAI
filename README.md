# Real-Time Worker Safety & Hazard Detection System

An end-to-end computer vision and full-stack telemetry application designed to monitor industrial zones, detect personal protective equipment (PPE) compliance, and stream live alerts to a web dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Async-green)
![React](https://img.shields.io/badge/React-Vite-61DAFB)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-yellow)

## 🚀 Overview
This system bridges deep learning computer vision with modern web architecture. It processes video feeds to identify safety violations (such as missing hardhats or safety vests) in real time, pushing instant telemetry data and bounding-box coordinates through WebSockets to a responsive React dashboard.

## 🛠️ Tech Stack
*   **Deep Learning & Inference:** PyTorch, Ultralytics YOLOv8 (`.pt` / `.onnx`), OpenCV
*   **Backend API & Streaming:** FastAPI, Uvicorn, WebSockets (Async IO)
*   **Frontend UI:** React, Vite, Tailwind CSS / Custom CSS, Lucide Icons
*   **Version Control:** Git, Custom Production `.gitignore`

---

## ⚙️ System Architecture