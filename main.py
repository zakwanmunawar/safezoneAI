"""
Real-Time Worker Safety & Hazard Detection System - Backend API
Author: Zakwan Munawar
Description: FastAPI WebSocket server managing real-time video frame ingestion, 
             YOLOv8 inference execution, and telemetry streaming to the React dashboard.
"""

import cv2
import numpy as np
import base64
import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model
model = YOLO("best.pt", task="detect")

# Hazard Polygon normalized for a 640x360 stream
HAZARD_POLYGON = np.array([
    [30, 40],
    [220, 40],
    [220, 220],
    [30, 220]
], np.int32)

@app.websocket("/ws/video")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("✅ System: Client connected to WebSocket")
    
    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue

            frame = cv2.resize(frame, (640, 360))

            # STRICTER CONFIDENCE (0.60) to prevent detecting hair as a helmet!
            results = model.track(
                source=frame, 
                persist=True, 
                tracker="bytetrack.yaml",
                conf=0.60, 
                verbose=False
            )
            
            violations_count = 0
            danger_zone_breaches = 0
            has_alert = False
            snapshot_b64 = None

            # Draw the Hazard Geofence
            cv2.polylines(frame, [HAZARD_POLYGON], isClosed=True, color=(0, 0, 255), thickness=2)
            cv2.putText(frame, "HAZARD ZONE", (HAZARD_POLYGON[0][0], HAZARD_POLYGON[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                names = results[0].names
                track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_id = int(box.cls[0])
                    label_name = names[cls_id] if cls_id in names else "Worker"
                    conf = float(box.conf[0])

                    id_prefix = f"ID:{track_id} " if track_id is not None else ""
                    display_text = f"{id_prefix}{label_name} ({conf:.2f})"

                    # PPE check
                    if "NO-" in label_name or label_name.lower() in ["no-hardhat", "no-safety vest"]:
                        violations_count += 1
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 0)

                    # Geofence Breach Detection
                    center_bottom = (int((x1 + x2) / 2), y2)
                    if cv2.pointPolygonTest(HAZARD_POLYGON, center_bottom, False) >= 0:
                        danger_zone_breaches += 1
                        has_alert = True
                        color = (0, 0, 255)

                        crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
                        if crop.size > 0:
                            _, crop_buf = cv2.imencode('.jpg', crop)
                            snapshot_b64 = base64.b64encode(crop_buf).decode('utf-8')

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    (text_w, text_h), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    label_bg_y1 = max(0, y1 - text_h - 8)
                    cv2.rectangle(frame, (x1, label_bg_y1), (x1 + text_w + 8, label_bg_y1 + text_h + 8), color, -1)
                    cv2.putText(frame, display_text, (x1 + 4, label_bg_y1 + text_h + 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            metrics = {
                "violations_count": violations_count,
                "danger_zone_breaches": danger_zone_breaches,
                "has_alert": has_alert,
                "snapshot": snapshot_b64
            }
            await websocket.send_text(json.dumps(metrics))

            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            await websocket.send_bytes(buffer.tobytes())

    except WebSocketDisconnect:
        print("❌ System: Client disconnected")
    except Exception as e:
        print(f"❌ System WebSocket error: {e}")