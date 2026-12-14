"""
Real-Time Worker Safety & Hazard Detection System - Backend API
Author: Zakwan Munawar
Features: ONNX Runtime inference, Adaptive Person-Anchored or Direct PPE Tracking,
          ByteTrack Temporal Debouncing, Polygon Geofencing, Pose Gating,
          Kinematic Fall Detection, Image Conditioning, SQLite Audit Logging & Static Snapshots.
"""

import os
import time
import sqlite3
import base64
import json
import asyncio
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageStat
from skimage.filters import laplace
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load ONNX model (fallback to best.pt) and preserve exact class names
MODEL_PATH = "best.onnx" if os.path.exists("best.onnx") else "best.pt"
model = YOLO(MODEL_PATH, task="detect")
pose_model = YOLO("yolo26n-pose.pt", task="pose")

CLASS_NAMES = model.names
if os.path.exists("best.pt"):
    pt_meta = YOLO("best.pt", task="detect")
    CLASS_NAMES = pt_meta.names
    del pt_meta

HAS_PERSON_CLASS = any(str(v).lower() in ["person", "worker"] for v in CLASS_NAMES.values())
print(f"✅ Loaded detector {MODEL_PATH} | Classes: {CLASS_NAMES} | Person-anchor mode: {HAS_PERSON_CLASS}")
print("✅ Loaded pose model yolo26n-pose.pt")

# 2. SQLite Audit Database & Static Snapshot Directory
os.makedirs("incidents", exist_ok=True)
app.mount("/incidents", StaticFiles(directory="incidents"), name="incidents")

conn = sqlite3.connect("safety_incidents.db", check_same_thread=False)
conn.execute("""
    CREATE TABLE IF NOT EXISTS incidents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        track_id INTEGER,
        violation_type TEXT,
        in_hazard_zone INTEGER,
        confidence REAL,
        snapshot_path TEXT
    )
""")
conn.commit()

# Inference runs at 640x360 for low latency; overlays render at 960x540 for crisp text/boxes
PROC_W, PROC_H = 640, 360
DISP_W, DISP_H = 960, 540
SCALE_X = DISP_W / PROC_W
SCALE_Y = DISP_H / PROC_H

# Hazard Polygon normalized for 640x360 processing frame
HAZARD_POLYGON = np.array([
    [30, 40],
    [220, 40],
    [220, 220],
    [30, 220]
], np.int32)

HAZARD_POLYGON_DISP = np.array(
    [[int(x * SCALE_X), int(y * SCALE_Y)] for x, y in HAZARD_POLYGON],
    np.int32
)

DEBOUNCE_FRAMES = 6       # Require 6 consecutive frames before confirming violation
COOLDOWN_SECONDS = 30.0   # Log/alert once per track ID every 30s
POSE_NO_HELMET_FRAMES = 7
FALL_ANGLE_DEG = 55.0
FALL_STREAK_FRAMES = 4

# Incremented whenever /api/incidents is cleared so active WebSocket cooldowns reset immediately
db_reset_counter = 0

# Clean UI Color Palette (BGR) - tuned to avoid JPEG chroma bleeding
COLOR_SAFE_BOX = (85, 205, 95)
COLOR_SAFE_BG = (34, 118, 48)
COLOR_DANGER_BOX = (70, 75, 235)
COLOR_DANGER_BG = (42, 42, 185)
COLOR_HUD_BG = (18, 22, 30)
COLOR_HUD_ACCENT = (245, 195, 75)   # Crisp sky-blue (BGR)
COLOR_SPINE = (0, 205, 255)
COLOR_TEXT_LIGHT = (248, 250, 252)

FONT = cv2.FONT_HERSHEY_SIMPLEX

runtime_config = {
    "low_light_clahe": True,
    "pose_fall_detection": True,
    "blur_gate": True,
}


class ConfigPayload(BaseModel):
    low_light_clahe: bool = True
    pose_fall_detection: bool = True
    blur_gate: bool = True


class GStreamerInspectPayload(BaseModel):
    uri: str


# ---------- Crisp Drawing Helpers ----------

def scale_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        int(box[0] * SCALE_X),
        int(box[1] * SCALE_Y),
        int(box[2] * SCALE_X),
        int(box[3] * SCALE_Y),
    )


def scale_pt(pt: tuple[int, int]) -> tuple[int, int]:
    return (int(pt[0] * SCALE_X), int(pt[1] * SCALE_Y))


def draw_translucent_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.78
):
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(img.shape[1], pt2[0]), min(img.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def draw_label_pill(
    img: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_TEXT_LIGHT,
    border_color: tuple[int, int, int] | None = None,
    font_scale: float = 0.50,
    pad_x: int = 8,
    pad_y: int = 5,
    alpha: float = 0.88,
):
    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 1)
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2 + 2

    x1 = max(2, min(anchor_x, img.shape[1] - box_w - 2))
    y1 = max(2, anchor_y - box_h)
    x2 = x1 + box_w
    y2 = y1 + box_h

    draw_translucent_rect(img, (x1, y1), (x2, y2), bg_color, alpha=alpha)
    if border_color is not None:
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)

    text_y = y1 + pad_y + th
    cv2.putText(img, text, (x1 + pad_x, text_y), FONT, font_scale, text_color, 1, cv2.LINE_AA)


def draw_neat_box(
    img: np.ndarray,
    box_disp: tuple[int, int, int, int],
    label: str,
    is_danger: bool
):
    x1, y1, x2, y2 = box_disp
    box_color = COLOR_DANGER_BOX if is_danger else COLOR_SAFE_BOX
    pill_bg = COLOR_DANGER_BG if is_danger else COLOR_SAFE_BG

    # Clean thin outline + crisp corner accents
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
    corner = max(8, min(18, (x2 - x1) // 5, (y2 - y1) // 5))
    t = 2
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner, y1), box_color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner), box_color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner, y1), box_color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner), box_color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner, y2), box_color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner), box_color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner, y2), box_color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner), box_color, t, cv2.LINE_AA)

    draw_label_pill(
        img,
        label,
        anchor_x=x1,
        anchor_y=y1 - 3,
        bg_color=pill_bg,
        text_color=COLOR_TEXT_LIGHT,
        border_color=box_color,
        font_scale=0.50,
    )


def draw_hazard_zone(img: np.ndarray):
    overlay = img.copy()
    cv2.fillPoly(overlay, [HAZARD_POLYGON_DISP], (45, 45, 200))
    cv2.addWeighted(overlay, 0.14, img, 0.86, 0, img)
    cv2.polylines(img, [HAZARD_POLYGON_DISP], isClosed=True, color=COLOR_DANGER_BOX, thickness=2, lineType=cv2.LINE_AA)

    zx, zy = int(HAZARD_POLYGON_DISP[0][0]), int(HAZARD_POLYGON_DISP[0][1])
    draw_label_pill(
        img,
        "HAZARD ZONE",
        anchor_x=zx,
        anchor_y=zy - 4,
        bg_color=COLOR_DANGER_BG,
        text_color=COLOR_TEXT_LIGHT,
        border_color=COLOR_DANGER_BOX,
        font_scale=0.48,
        alpha=0.90,
    )


def draw_hud_pill(img: np.ndarray, model_name: str, latency_ms: float, luma_mean: float):
    part_model = f"{model_name}"
    part_stats = f"  |  {latency_ms:.1f} ms  |  Luma {luma_mean:.1f}"
    font_scale = 0.50

    (w1, th), _ = cv2.getTextSize(part_model, FONT, font_scale, 1)
    (w2, _), _ = cv2.getTextSize(part_stats, FONT, font_scale, 1)

    pad_x, pad_y = 12, 7
    pill_w = w1 + w2 + pad_x * 2
    pill_h = th + pad_y * 2 + 2

    x2 = img.shape[1] - 14
    x1 = max(10, x2 - pill_w)
    y1 = 12
    y2 = y1 + pill_h

    draw_translucent_rect(img, (x1, y1), (x2, y2), COLOR_HUD_BG, alpha=0.80)
    cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_HUD_ACCENT, 1, cv2.LINE_AA)

    text_y = y1 + pad_y + th
    cv2.putText(img, part_model, (x1 + pad_x, text_y), FONT, font_scale, COLOR_HUD_ACCENT, 1, cv2.LINE_AA)
    cv2.putText(img, part_stats, (x1 + pad_x + w1, text_y), FONT, font_scale, COLOR_TEXT_LIGHT, 1, cv2.LINE_AA)


# ---------- Geometry, Pose & Conditioning Helpers ----------

def point_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def iou_xyxy(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
    b_area = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(a_area + b_area - inter)


def box_overlap_ratio(box: tuple[int, int, int, int], polygon: np.ndarray) -> float:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    box_area = float((x2 - x1) * (y2 - y1))
    box_poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    inter_area, _ = cv2.intersectConvexConvex(box_poly, polygon.astype(np.float32))
    return float(inter_area) / box_area


def kp_visible(kp: tuple[float, float, float], thresh: float = 0.30) -> bool:
    return kp is not None and len(kp) >= 3 and float(kp[2]) >= thresh


def get_shoulder_width(pose_list: list[tuple[float, float, float]], fallback: float = 42.0) -> float:
    if len(pose_list) < 7:
        return fallback
    k5 = pose_list[5]
    k6 = pose_list[6]
    if kp_visible(k5) and kp_visible(k6):
        return max(16.0, float(np.hypot(k6[0] - k5[0], k6[1] - k5[1])))
    return fallback


def get_torso_polygon(pose_list: list[tuple[float, float, float]]) -> np.ndarray | None:
    needed = [5, 6, 12, 11]  # ordered polygon: L-shoulder, R-shoulder, R-hip, L-hip
    if len(pose_list) <= 12:
        return None
    points = []
    for idx in needed:
        kp = pose_list[idx]
        if not kp_visible(kp, 0.25):
            return None
        points.append([float(kp[0]), float(kp[1])])
    return np.array(points, dtype=np.float32)


def is_anatomically_valid(label: str, box: tuple[int, int, int, int], pose_list: list[tuple[float, float, float]]) -> bool:
    if not pose_list:
        return False

    lbl = label.lower()
    cx, cy = point_center(box)
    shoulder_width = get_shoulder_width(pose_list)

    if any(k in lbl for k in ["helmet", "hardhat"]):
        head_indices = [0, 1, 2, 3, 4]  # nose, eyes, ears
        head_points = [pose_list[i] for i in head_indices if len(pose_list) > i and kp_visible(pose_list[i], 0.30)]

        if head_points:
            max_head_radius = 0.70 * shoulder_width
            for hx, hy, _ in head_points:
                if np.hypot(cx - hx, cy - hy) <= max_head_radius:
                    return True
            return False

        # Back-facing fallback: anchor helmet above shoulder midpoint when face keypoints are occluded
        if len(pose_list) > 6 and kp_visible(pose_list[5], 0.30) and kp_visible(pose_list[6], 0.30):
            sh_mid_x = (pose_list[5][0] + pose_list[6][0]) / 2.0
            sh_mid_y = (pose_list[5][1] + pose_list[6][1]) / 2.0
            expected_head_y = sh_mid_y - 0.55 * shoulder_width
            return (
                abs(cx - sh_mid_x) <= 0.75 * shoulder_width
                and abs(cy - expected_head_y) <= 0.75 * shoulder_width
            )
        return False

    if any(k in lbl for k in ["jacket", "vest", "safety vest"]):
        torso_poly = get_torso_polygon(pose_list)
        if torso_poly is None:
            return False
        inside = cv2.pointPolygonTest(torso_poly.astype(np.float32), (float(cx), float(cy)), False)
        return inside >= 0

    return True


def has_visible_head(pose_list: list[tuple[float, float, float]]) -> bool:
    if len(pose_list) < 5:
        return False
    visible = sum(1 for i in [0, 1, 2, 3, 4] if kp_visible(pose_list[i], 0.30))
    return visible >= 1


def has_head_or_shoulders(pose_list: list[tuple[float, float, float]]) -> bool:
    if has_visible_head(pose_list):
        return True
    return len(pose_list) > 6 and kp_visible(pose_list[5], 0.30) and kp_visible(pose_list[6], 0.30)


def torso_inclination_from_vertical(
    pose_list: list[tuple[float, float, float]]
) -> tuple[float | None, tuple[int, int] | None, tuple[int, int] | None]:
    if len(pose_list) <= 12:
        return None, None, None

    shoulders = []
    hips = []
    for idx in [5, 6]:
        kp = pose_list[idx]
        if kp_visible(kp, 0.25):
            shoulders.append((float(kp[0]), float(kp[1])))
    for idx in [11, 12]:
        kp = pose_list[idx]
        if kp_visible(kp, 0.25):
            hips.append((float(kp[0]), float(kp[1])))

    if not shoulders or not hips:
        return None, None, None

    sx = float(np.mean([p[0] for p in shoulders]))
    sy = float(np.mean([p[1] for p in shoulders]))
    hx = float(np.mean([p[0] for p in hips]))
    hy = float(np.mean([p[1] for p in hips]))

    dx = hx - sx
    dy = hy - sy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None, None, None

    theta = abs(np.degrees(np.arctan2(dx, dy)))  # angle from vertical axis
    return theta, (int(sx), int(sy)), (int(hx), int(hy))


def draw_spine_overlay(disp_frame: np.ndarray, s_pt: tuple[int, int], h_pt: tuple[int, int], theta: float):
    s_disp = scale_pt(s_pt)
    h_disp = scale_pt(h_pt)
    line_color = COLOR_DANGER_BOX if theta > FALL_ANGLE_DEG else COLOR_SPINE
    cv2.line(disp_frame, s_disp, h_disp, line_color, 2, cv2.LINE_AA)
    cv2.circle(disp_frame, s_disp, 4, line_color, -1, cv2.LINE_AA)
    cv2.circle(disp_frame, h_disp, 4, line_color, -1, cv2.LINE_AA)
    draw_label_pill(
        disp_frame,
        f"{theta:.1f} deg",
        anchor_x=s_disp[0] + 8,
        anchor_y=s_disp[1] + 4,
        bg_color=COLOR_HUD_BG,
        text_color=line_color,
        border_color=line_color,
        font_scale=0.42,
        pad_x=5,
        pad_y=3,
        alpha=0.78,
    )


def extract_pose_workers(frame: np.ndarray) -> list[dict]:
    results = pose_model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=640,
        conf=0.25,
        verbose=False,
    )
    workers = []
    if not results or len(results) == 0:
        return workers

    r0 = results[0]
    if r0.boxes is None or r0.keypoints is None or len(r0.boxes) == 0:
        return workers

    boxes_xyxy = r0.boxes.xyxy.cpu().numpy().astype(int)
    track_ids = (
        r0.boxes.id.int().cpu().tolist()
        if r0.boxes.id is not None
        else list(range(len(boxes_xyxy)))
    )
    kp_xy = r0.keypoints.xy.cpu().numpy()
    kp_conf = (
        r0.keypoints.conf.cpu().numpy()
        if hasattr(r0.keypoints, "conf") and r0.keypoints.conf is not None
        else None
    )

    count = min(len(boxes_xyxy), len(kp_xy))
    for i in range(count):
        xyxy = tuple(map(int, boxes_xyxy[i]))
        person_pose = []
        for k in range(min(17, kp_xy[i].shape[0])):
            x = float(kp_xy[i][k][0])
            y = float(kp_xy[i][k][1])
            c = float(kp_conf[i][k]) if kp_conf is not None else 1.0
            person_pose.append((x, y, c))
        workers.append({"id": int(track_ids[i]), "box": xyxy, "pose": person_pose})
    return workers


def find_pose_for_person(
    person_box: tuple[int, int, int, int],
    pose_workers: list[dict]
) -> list[tuple[float, float, float]] | None:
    best_iou = 0.0
    best_pose = None
    for worker in pose_workers:
        iou = iou_xyxy(person_box, worker["box"])
        if iou > best_iou:
            best_iou = iou
            best_pose = worker.get("pose")
    return best_pose if best_iou >= 0.10 else None


def measure_luma(frame: np.ndarray) -> float:
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("L")
    return float(ImageStat.Stat(pil_img).mean[0])


def apply_lab_clahe(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_chan = clahe.apply(l_chan)
    enhanced = cv2.merge((l_chan, a_chan, b_chan))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def laplacian_variance(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(np.var(laplace(gray)))


def build_gstreamer_appsink_pipeline(uri: str) -> str:
    uri = uri.strip()
    if uri.lower().startswith("rtsp://"):
        return (
            f'rtspsrc location="{uri}" latency=200 ! '
            "rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! "
            "appsink drop=true max-buffers=1 sync=false"
        )

    path = os.path.abspath(uri)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    norm = path.replace('\\', '\\\\')
    return (
        f'filesrc location="{norm}" ! '
        "decodebin ! videoconvert ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def is_inside_person_region(ppe_box, person_box, region="head"):
    px1, py1, px2, py2 = person_box
    cx = (ppe_box[0] + ppe_box[2]) / 2.0
    cy = (ppe_box[1] + ppe_box[3]) / 2.0
    p_height = max(1, py2 - py1)

    if not (px1 <= cx <= px2):
        return False
    if region == "head":
        return py1 <= cy <= (py1 + 0.40 * p_height)
    if region == "torso":
        return (py1 + 0.15 * p_height) <= cy <= (py1 + 0.85 * p_height)
    return py1 <= cy <= py2


def log_incident(track_id: int, violation_type: str, in_zone: bool, conf: float, crop: np.ndarray):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fname = f"incidents/id{track_id}_{int(time.time())}.jpg"
    if crop is not None and crop.size > 0:
        cv2.imwrite(fname, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    conn.execute(
        "INSERT INTO incidents (timestamp, track_id, violation_type, in_hazard_zone, confidence, snapshot_path) VALUES (?, ?, ?, ?, ?, ?)",
        (ts, track_id, violation_type, int(in_zone), round(conf, 3), fname)
    )
    conn.commit()


def run_tracking(frame: np.ndarray):
    return model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.50,
        imgsz=640,
        verbose=False
    )


# ---------- REST Endpoints ----------

@app.get("/api/incidents")
def get_incidents(limit: int = 20):
    cursor = conn.execute(
        "SELECT id, timestamp, track_id, violation_type, in_hazard_zone, confidence, snapshot_path FROM incidents ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    cols = [d[0] for d in cursor.description]
    return [dict(zip(cols, row)) for row in cursor.fetchall()]


@app.get("/api/config")
def get_config():
    return runtime_config


@app.post("/api/config")
def update_config(payload: ConfigPayload):
    runtime_config.update(payload.model_dump())
    return runtime_config


@app.post("/api/gstreamer/inspect")
def inspect_gstreamer(payload: GStreamerInspectPayload):
    pipeline = build_gstreamer_appsink_pipeline(payload.uri)
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    opened = bool(cap.isOpened())
    readable = False
    if opened:
        readable, _ = cap.read()
    cap.release()
    return {
        "uri": payload.uri,
        "pipeline": pipeline,
        "opened": opened,
        "readable": bool(readable),
        "ok": bool(opened and readable),
    }


@app.delete("/api/incidents")
def clear_incidents():
    global db_reset_counter
    conn.execute("DELETE FROM incidents")
    conn.commit()
    db_reset_counter += 1
    for f in os.listdir("incidents"):
        try:
            os.remove(os.path.join("incidents", f))
        except OSError:
            pass
    return {"status": "cleared"}


# ---------- Real-Time WebSocket Stream ----------

@app.websocket("/ws/video")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("✅ System: Client connected to WebSocket")

    violation_streak = defaultdict(int)
    no_helmet_pose_streak = defaultdict(int)
    fall_streak = defaultdict(int)
    last_logged_time = {}
    confirmed_violation_ids = set()
    confirmed_zone_ids = set()
    local_reset_counter = db_reset_counter

    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            raw_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if raw_frame is None:
                continue

            # Reset in-memory cooldowns and counters whenever the UI clears the DB
            if local_reset_counter != db_reset_counter:
                local_reset_counter = db_reset_counter
                last_logged_time.clear()
                confirmed_violation_ids.clear()
                confirmed_zone_ids.clear()
                violation_streak.clear()
                no_helmet_pose_streak.clear()
                fall_streak.clear()

            # Keep inference at 640x360; render overlays on a sharp 960x540 canvas
            frame = cv2.resize(raw_frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
            disp_frame = cv2.resize(raw_frame, (DISP_W, DISP_H), interpolation=cv2.INTER_CUBIC)
            t0 = time.perf_counter()

            luma_mean = measure_luma(frame)
            conditioned = frame
            if runtime_config.get("low_light_clahe", True) and luma_mean < 125.0:
                conditioned = apply_lab_clahe(frame)

            blur_var = laplacian_variance(conditioned)
            blur_skipped = runtime_config.get("blur_gate", True) and blur_var < 0.0008

            if blur_skipped:
                results = []
                pose_workers = []
            else:
                results = await asyncio.to_thread(run_tracking, conditioned)
                pose_workers = []
                if runtime_config.get("pose_fall_detection", True):
                    pose_workers = await asyncio.to_thread(extract_pose_workers, conditioned)

            latency_ms = (time.perf_counter() - t0) * 1000

            has_alert = False
            snapshot_b64 = None

            draw_hazard_zone(disp_frame)

            detections = []
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)

                for box, tid in zip(boxes, track_ids):
                    coords = tuple(map(int, box.xyxy[0]))
                    cls_id = int(box.cls[0])
                    label = str(CLASS_NAMES.get(cls_id, f"Class-{cls_id}"))
                    conf = float(box.conf[0])
                    detections.append({"box": coords, "id": tid, "label": label, "conf": conf})

            persons = [d for d in detections if d["label"].lower() in ["person", "worker"]]
            others = [d for d in detections if d["label"].lower() not in ["person", "worker"]]

            now = time.time()

            # MODE A: Person boxes are detected -> anchor PPE to Person head/torso
            if HAS_PERSON_CLASS and len(persons) > 0:
                for p in persons:
                    px1, py1, px2, py2 = p["box"]
                    tid = p["id"] if p["id"] is not None else -1
                    if tid == -1:
                        continue
                    p_conf = p["conf"]
                    pose_list = find_pose_for_person(p["box"], pose_workers) if runtime_config.get("pose_fall_detection", True) else None

                    has_helmet = False
                    no_helmet = False
                    no_vest = False

                    for item in others:
                        lbl = item["label"].lower()
                        if lbl in ["helmet", "hardhat"] and is_inside_person_region(item["box"], p["box"], "head"):
                            if pose_list and runtime_config.get("pose_fall_detection", True) and not is_anatomically_valid(lbl, item["box"], pose_list):
                                continue
                            has_helmet = True
                            ix1, iy1, ix2, iy2 = scale_box(item["box"])
                            cv2.rectangle(disp_frame, (ix1, iy1), (ix2, iy2), COLOR_SAFE_BOX, 1, cv2.LINE_AA)
                        elif lbl in ["no-helmet", "no-hardhat"] and is_inside_person_region(item["box"], p["box"], "head"):
                            if pose_list and runtime_config.get("pose_fall_detection", True) and not is_anatomically_valid(lbl.replace("no-", ""), item["box"], pose_list):
                                continue
                            no_helmet = True
                        elif lbl in ["no-safety vest", "no-vest"] and is_inside_person_region(item["box"], p["box"], "torso"):
                            if pose_list and runtime_config.get("pose_fall_detection", True) and not is_anatomically_valid("vest", item["box"], pose_list):
                                continue
                            no_vest = True

                    pose_verified_no_helmet = False
                    if runtime_config.get("pose_fall_detection", True) and pose_list and has_head_or_shoulders(pose_list):
                        if has_helmet:
                            no_helmet_pose_streak[tid] = 0
                        else:
                            no_helmet_pose_streak[tid] += 1
                        pose_verified_no_helmet = no_helmet_pose_streak[tid] >= POSE_NO_HELMET_FRAMES
                    else:
                        no_helmet_pose_streak[tid] = 0

                    if no_helmet or no_vest:
                        violation_streak[tid] += 1
                    else:
                        violation_streak[tid] = max(0, violation_streak[tid] - 1)

                    ppe_violated = (violation_streak[tid] >= DEBOUNCE_FRAMES) or pose_verified_no_helmet
                    footpoint = (int((px1 + px2) / 2), py2)
                    in_zone = (
                        cv2.pointPolygonTest(HAZARD_POLYGON, footpoint, False) >= 0
                        or box_overlap_ratio((px1, py1, px2, py2), HAZARD_POLYGON) >= 0.15
                    )

                    status_tags = []
                    if ppe_violated:
                        confirmed_violation_ids.add(tid)
                        status_tags.append("NO-HELMET (Pose)" if pose_verified_no_helmet else "NO-PPE")
                    elif has_helmet:
                        status_tags.append("PPE-OK")

                    if in_zone:
                        confirmed_zone_ids.add(tid)
                        status_tags.append("ZONE-BREACH")

                    fall_incident = False
                    if runtime_config.get("pose_fall_detection", True) and pose_list:
                        theta, s_pt, h_pt = torso_inclination_from_vertical(pose_list)
                        if theta is not None and s_pt and h_pt:
                            draw_spine_overlay(disp_frame, s_pt, h_pt, theta)
                        if theta is not None and theta > FALL_ANGLE_DEG:
                            fall_streak[tid] += 1
                        else:
                            fall_streak[tid] = 0

                        if fall_streak[tid] >= FALL_STREAK_FRAMES:
                            fall_incident = True
                            confirmed_violation_ids.add(tid)
                            status_tags.append("KIN-FALL")
                    else:
                        fall_streak[tid] = 0

                    is_danger = ppe_violated or in_zone or fall_incident
                    dx1, dy1, dx2, dy2 = scale_box((px1, py1, px2, py2))
                    crop = disp_frame[max(0, dy1):min(DISP_H, dy2), max(0, dx1):min(DISP_W, dx2)]

                    if crop.size > 0:
                        _, crop_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        snapshot_b64 = base64.b64encode(crop_buf).decode("utf-8")

                    event_labels = []
                    if pose_verified_no_helmet:
                        event_labels.append("NO-HELMET (Pose Verified)")
                    elif ppe_violated:
                        event_labels.append("NO-PPE")
                    if in_zone:
                        event_labels.append("ZONE-BREACH")
                    if fall_incident:
                        event_labels.append("KINEMATIC-FALL (Pose >55 deg)")

                    for ev in event_labels:
                        key = (tid, ev)
                        if now - last_logged_time.get(key, 0) > COOLDOWN_SECONDS:
                            last_logged_time[key] = now
                            has_alert = True
                            log_incident(tid, ev, in_zone, p_conf, crop)

                    tag_str = f" [{' | '.join(status_tags)}]" if status_tags else ""
                    draw_neat_box(disp_frame, (dx1, dy1, dx2, dy2), f"ID:{tid} Worker{tag_str}", is_danger)

            # MODE B: Model outputs PPE/Hazard classes directly (no Person class in best.onnx)
            else:
                # 1) Filter detections first so pose workers can verify anchored helmets
                valid_detections = []
                valid_helmets = []
                for d in detections:
                    tid = d["id"] if d["id"] is not None else -1
                    if tid == -1:
                        continue
                    lbl = d["label"]
                    conf = d["conf"]
                    is_helmet = any(k in lbl.lower() for k in ["helmet", "hardhat"])

                    if is_helmet:
                        if runtime_config.get("pose_fall_detection", True) and pose_workers:
                            if not any(is_anatomically_valid(lbl, d["box"], w["pose"]) for w in pose_workers):
                                continue
                        elif conf < 0.72:
                            continue
                        valid_helmets.append(d)

                    valid_detections.append((d, is_helmet))

                # 2) Pose-based Kinematic Fall & Pose-Verified NO-HELMET detection
                if runtime_config.get("pose_fall_detection", True):
                    for worker in pose_workers:
                        pose_tid = 10000 + worker["id"]
                        pose_pts = worker["pose"]
                        wx1, wy1, wx2, wy2 = scale_box(worker["box"])

                        # Spine inclination & fall check
                        theta, s_pt, h_pt = torso_inclination_from_vertical(pose_pts)
                        if theta is not None and s_pt and h_pt:
                            draw_spine_overlay(disp_frame, s_pt, h_pt, theta)

                        if theta is not None and theta > FALL_ANGLE_DEG:
                            fall_streak[pose_tid] += 1
                        else:
                            fall_streak[pose_tid] = 0

                        fall_triggered = fall_streak[pose_tid] >= FALL_STREAK_FRAMES

                        # Missing-helmet check (works for front- and back-facing workers)
                        has_anchored_helmet = any(
                            is_anatomically_valid("helmet", h["box"], pose_pts)
                            for h in valid_helmets
                        )
                        if has_head_or_shoulders(pose_pts) and worker["box"][1] > 5:
                            if has_anchored_helmet:
                                no_helmet_pose_streak[pose_tid] = 0
                            else:
                                no_helmet_pose_streak[pose_tid] += 1
                        else:
                            no_helmet_pose_streak[pose_tid] = 0

                        no_helmet_triggered = no_helmet_pose_streak[pose_tid] >= POSE_NO_HELMET_FRAMES

                        pose_events = []
                        if fall_triggered:
                            pose_events.append(("KINEMATIC-FALL (Pose >55 deg)", 0.90))
                        if no_helmet_triggered:
                            pose_events.append(("NO-HELMET (Pose Verified)", 0.85))

                        if pose_events:
                            confirmed_violation_ids.add(pose_tid)
                            badge = " | ".join("KIN-FALL" if "FALL" in ev else "NO-HELMET" for ev, _ in pose_events)
                            crop = disp_frame[max(0, wy1):min(DISP_H, wy2), max(0, wx1):min(DISP_W, wx2)].copy()

                            for ev_label, ev_conf in pose_events:
                                key = (pose_tid, ev_label)
                                if now - last_logged_time.get(key, 0) > COOLDOWN_SECONDS:
                                    last_logged_time[key] = now
                                    has_alert = True
                                    if crop.size > 0:
                                        _, crop_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                                        snapshot_b64 = base64.b64encode(crop_buf).decode("utf-8")
                                    log_incident(pose_tid, ev_label, False, ev_conf, crop)

                            draw_neat_box(disp_frame, (wx1, wy1, wx2, wy2), f"Worker #{worker['id']} [{badge}]", True)

                # 3) Evaluate PPE / Hazard boxes with polygon-overlap geofencing (ignoring Helmets)
                for d, is_helmet in valid_detections:
                    x1, y1, x2, y2 = d["box"]
                    tid = d["id"]
                    lbl = d["label"]
                    conf = d["conf"]

                    is_violation = ("no-" in lbl.lower()) or ("fall" in lbl.lower())
                    if is_violation:
                        violation_streak[tid] += 1
                    else:
                        violation_streak[tid] = max(0, violation_streak[tid] - 1)

                    confirmed_viol = violation_streak[tid] >= DEBOUNCE_FRAMES

                    # Trigger geofence if >=15% of a non-helmet body/jacket box enters HAZARD_POLYGON
                    in_zone = False if is_helmet else (box_overlap_ratio((x1, y1, x2, y2), HAZARD_POLYGON) >= 0.15)

                    if confirmed_viol:
                        confirmed_violation_ids.add(tid)
                    if in_zone:
                        confirmed_zone_ids.add(tid)

                    is_danger = confirmed_viol or in_zone
                    dx1, dy1, dx2, dy2 = scale_box((x1, y1, x2, y2))

                    if is_danger and (now - last_logged_time.get((tid, lbl), 0) > COOLDOWN_SECONDS):
                        last_logged_time[(tid, lbl)] = now
                        has_alert = True
                        crop = disp_frame[max(0, dy1):min(DISP_H, dy2), max(0, dx1):min(DISP_W, dx2)].copy()
                        if crop.size > 0:
                            _, crop_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            snapshot_b64 = base64.b64encode(crop_buf).decode("utf-8")
                        v_label = f"ZONE-BREACH ({lbl})" if (in_zone and not confirmed_viol) else lbl
                        log_incident(tid, v_label, in_zone, conf, crop)

                    display_text = f"ID:{tid} {lbl} {conf:.2f}"
                    draw_neat_box(disp_frame, (dx1, dy1, dx2, dy2), display_text, is_danger)

            if blur_skipped:
                draw_label_pill(
                    disp_frame,
                    "BLUR GATE: frame skipped",
                    anchor_x=14,
                    anchor_y=40,
                    bg_color=COLOR_HUD_BG,
                    text_color=COLOR_SPINE,
                    border_color=COLOR_SPINE,
                    font_scale=0.50,
                )

            # Crisp top-right telemetry HUD pill
            draw_hud_pill(disp_frame, MODEL_PATH, latency_ms, luma_mean)

            metrics = {
                "violations_count": len(confirmed_violation_ids),
                "danger_zone_breaches": len(confirmed_zone_ids),
                "has_alert": has_alert,
                "snapshot": snapshot_b64,
                "latency_ms": round(latency_ms, 2),
                "luma": round(luma_mean, 2),
            }
            await websocket.send_text(json.dumps(metrics))

            _, buffer = cv2.imencode(".jpg", disp_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            await websocket.send_bytes(buffer.tobytes())

    except WebSocketDisconnect:
        print("❌ System: Client disconnected")
    except Exception as e:
        print(f"❌ System WebSocket error: {e}")