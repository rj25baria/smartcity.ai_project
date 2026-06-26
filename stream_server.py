"""Smart City AI - Web Stream Server

Streams MJPEG from screen capture with RED boxes and includes
heuristic detection (weapons, fights, traffic accidents) + threat scoring.

Endpoints:
- /                 -> index.html
- /video_feed      -> MJPEG stream
- /counts          -> current counts + fps + threat + events
- /history         -> recent rich events history
"""

from __future__ import annotations

from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO
import torch
import mss
import cv2
import numpy as np
import time
from collections import Counter
import threading
from datetime import datetime

app = Flask(__name__)

# ========== GLOBALS ==========
current_counts: dict[str, int] = {}
current_fps: float = 0.0
current_threat: str = "LOW"
current_threat_score: int = 0
last_detections: dict = {}
current_events_history: list[dict] = []

is_running = True
frame_buffer: np.ndarray | None = None
frame_lock = threading.Lock()

# ========== CONFIG ==========
IMGSZ = 960
CONF = 0.35
IOU = 0.45
WEAPON_CONF_THR = 0.75
VEHICLE_IOU_THR = 0.30
PROXIMITY_THR_PX = 100
SUDDEN_MOTION_THR_PX_PER_S = 250
PERSIST_FRAMES_FOR_FIGHT = 2

HISTORY_MAX = 10

# ========== INIT ==========
print("===================================")
print("   SMART CITY AI - WEB STREAM")
print("===================================")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")

model = YOLO("yolov8l.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.to(DEVICE)

if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

print("Model loaded!")

WEAPON_LABELS = {"knife", "gun", "pistol", "revolver", "rifle", "firearm"}
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "van"}
PERSON_LABEL = "person"


def bbox_to_xywh(x1: float, y1: float, x2: float, y2: float):
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return cx, cy, w, h


def iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea
    if unionArea == 0:
        return 0.0
    return interArea / unionArea


def distance(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def detection_loop():
    global current_counts, current_fps, current_threat, current_threat_score, last_detections
    global frame_buffer, is_running, current_events_history

    persons_history: dict[str, dict] = {}  # pid -> {center, last_ts}
    fights_tracker: dict[frozenset, int] = {}  # frozenset({pid_a,pid_b}) -> consecutive_count

    prev_frame_time = time.time()

    with mss.mss() as sct:
        monitor = sct.monitors[1]

        while is_running:
            try:
                screenshot = np.array(sct.grab(monitor))
                frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

                results = model.track(
                    frame,
                    persist=True,
                    imgsz=IMGSZ,
                    conf=CONF,
                    iou=IOU,
                    half=(DEVICE == "cuda"),
                    device=DEVICE,
                    verbose=False,
                )

                counts = Counter()
                annotated = frame.copy()

                persons = []
                vehicles = []
                weapons = []

                res0 = results[0] if results else None
                if res0 is not None and getattr(res0, "boxes", None) is not None:
                    for box in res0.boxes:
                        try:
                            cls_idx = int(box.cls[0])
                            name = res0.names[cls_idx].lower()
                        except Exception:
                            continue

                        try:
                            conf = float(box.conf[0])
                        except Exception:
                            conf = 0.0

                        try:
                            coords = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = (
                                float(coords[0]),
                                float(coords[1]),
                                float(coords[2]),
                                float(coords[3]),
                            )
                        except Exception:
                            continue

                        track_id = None
                        try:
                            track_id = int(box.id[0])
                        except Exception:
                            track_id = None

                        counts[name] += 1
                        cx, cy, _, _ = bbox_to_xywh(x1, y1, x2, y2)

                        if name in VEHICLE_LABELS:
                            vehicles.append(
                                {"bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf, "label": name}
                            )
                        elif name in WEAPON_LABELS or "weapon" in name:
                            if conf >= WEAPON_CONF_THR:
                                weapons.append(
                                    {"bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf, "label": name}
                                )
                        elif name == PERSON_LABEL:
                            persons.append(
                                {"id": track_id, "bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf}
                            )

                        # Draw RED boxes
                        x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(annotated, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)

                        label = f"{name}:{conf:.2f}" if (name in WEAPON_LABELS or name == PERSON_LABEL) else name
                        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        y_text_top = max(0, y1i - h - 8)
                        cv2.rectangle(annotated, (x1i, y_text_top), (x1i + w + 8, y1i), (0, 0, 255), -1)
                        cv2.putText(
                            annotated,
                            label,
                            (x1i + 4, y1i - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2,
                        )

                # Traffic accidents: vehicle pairs with IoU
                accidents = []
                if len(vehicles) >= 2:
                    for i in range(len(vehicles)):
                        for j in range(i + 1, len(vehicles)):
                            iou_v = iou(vehicles[i]["bbox"], vehicles[j]["bbox"])
                            if iou_v >= VEHICLE_IOU_THR:
                                accidents.append(
                                    {
                                        "pair": (i, j),
                                        "iou": round(iou_v, 2),
                                        "labels": (vehicles[i]["label"], vehicles[j]["label"]),
                                        "centers": (vehicles[i]["center"], vehicles[j]["center"]),
                                    }
                                )

                # Fight detection: proximity + sudden motion
                detected_fights = []

                current_persons_map: dict[str, dict] = {}
                temp_id_counter = 0
                for p in persons:
                    pid = p["id"] if p["id"] is not None else f"tmp_{temp_id_counter}"
                    if p["id"] is None:
                        temp_id_counter += 1
                    current_persons_map[str(pid)] = {"center": p["center"], "bbox": p["bbox"], "conf": p["conf"]}

                frame_ts = time.time()
                speeds: dict[str, float] = {}
                for pid, cur in current_persons_map.items():
                    prev = persons_history.get(pid)
                    if prev:
                        dt = max(1e-3, frame_ts - prev["last_ts"])
                        speeds[pid] = distance(cur["center"], prev["center"]) / dt
                    else:
                        speeds[pid] = 0.0

                processed_pairs = set()
                for pid_a, a in current_persons_map.items():
                    for pid_b, b in current_persons_map.items():
                        if pid_a == pid_b:
                            continue
                        pair_key = tuple(sorted([pid_a, pid_b]))
                        if pair_key in processed_pairs:
                            continue
                        processed_pairs.add(pair_key)

                        dist = distance(a["center"], b["center"])
                        if dist <= PROXIMITY_THR_PX:
                            speed_a = speeds.get(pid_a, 0.0)
                            speed_b = speeds.get(pid_b, 0.0)

                            pair_fset = frozenset([pid_a, pid_b])
                            if speed_a >= SUDDEN_MOTION_THR_PX_PER_S or speed_b >= SUDDEN_MOTION_THR_PX_PER_S:
                                fights_tracker[pair_fset] = fights_tracker.get(pair_fset, 0) + 1
                            else:
                                fights_tracker[pair_fset] = max(0, fights_tracker.get(pair_fset, 0) - 1)

                            if fights_tracker.get(pair_fset, 0) >= PERSIST_FRAMES_FOR_FIGHT:
                                detected_fights.append(
                                    {
                                        "pair": (pid_a, pid_b),
                                        "distance": round(dist, 1),
                                        "speeds": (
                                            round(speeds.get(pid_a, 0.0), 1),
                                            round(speeds.get(pid_b, 0.0), 1),
                                        ),
                                    }
                                )

                # decay fights tracker
                to_delete = []
                for k in list(fights_tracker.keys()):
                    ids = list(k)
                    if not any(id_ in current_persons_map for id_ in ids):
                        fights_tracker[k] = max(0, fights_tracker[k] - 1)
                    if fights_tracker[k] == 0:
                        to_delete.append(k)
                for k in to_delete:
                    del fights_tracker[k]

                # Update persons history
                for pid, curp in current_persons_map.items():
                    persons_history[pid] = {"center": curp["center"], "last_ts": frame_ts}

                # keep history size reasonable
                if len(persons_history) > 200:
                    sorted_items = sorted(persons_history.items(), key=lambda x: x[1]["last_ts"])
                    for k, _ in sorted_items[:50]:
                        del persons_history[k]

                # Threat scoring
                threat_score = 0
                threat_score += counts.get("person", 0) * 2
                threat_score += counts.get("suitcase", 0) * 3
                threat_score += counts.get("backpack", 0) * 2
                threat_score += counts.get("knife", 0) * 5
                threat_score += counts.get("gun", 0) * 5
                threat_score += 50 * len(weapons)
                threat_score += 40 * len(detected_fights)
                threat_score += 30 * len(accidents)

                if threat_score < 10:
                    threat = "LOW"
                elif threat_score < 25:
                    threat = "MEDIUM"
                else:
                    threat = "HIGH"

                # FPS
                current_fps = 1.0 / (time.time() - prev_frame_time + 0.001)
                prev_frame_time = time.time()

                # Overlay
                cv2.putText(
                    annotated,
                    f"THREAT: {threat} ({int(threat_score)})",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                y0 = 70
                if weapons:
                    cv2.putText(
                        annotated,
                        f"WEAPON(S): {len(weapons)}",
                        (20, y0),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                    y0 += 25
                if detected_fights:
                    cv2.putText(
                        annotated,
                        f"FIGHT(S): {len(detected_fights)}",
                        (20, y0),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                    y0 += 25
                if accidents:
                    cv2.putText(
                        annotated,
                        f"ACCIDENT(S): {len(accidents)}",
                        (20, y0),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2,
                    )

                # Shared state + history
                current_counts = dict(counts)
                current_threat = threat
                current_threat_score = int(threat_score)

                last_detections = {
                    "counts": dict(counts),
                    "weapons": [{"label": w["label"], "conf": round(w["conf"], 2)} for w in weapons],
                    "accidents": accidents,
                    "fights": detected_fights,
                    "threat": threat,
                    "threat_score": int(threat_score),
                }

                event = {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "top": sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5],
                    "weapons": last_detections["weapons"],
                    "accidents": accidents,
                    "fights": detected_fights,
                    "threat": threat,
                    "threat_score": int(threat_score),
                }
                current_events_history.append(event)
                current_events_history = current_events_history[-HISTORY_MAX:]

                with frame_lock:
                    frame_buffer = annotated.copy()

            except Exception:
                # Keep thread alive
                continue


@app.route("/")
def home():
    return render_template("index.html")


def generate_frames():
    global current_counts, current_fps

    while True:
        with frame_lock:
            frame = None if frame_buffer is None else frame_buffer.copy()
            _counts_snapshot = dict(current_counts)
            _fps_snapshot = current_fps

        if frame is None:
            time.sleep(0.01)
            continue

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            time.sleep(0.01)
            continue

        jpg_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: "
            + str(len(jpg_bytes)).encode()
            + b"\r\n\r\n"
            + jpg_bytes
            + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/counts")
def counts_endpoint():
    return jsonify(
        {
            "counts": dict(current_counts),
            "fps": current_fps,
            "threat": current_threat,
            "threat_score": current_threat_score,
            "weapons": last_detections.get("weapons", []),
            "fights": last_detections.get("fights", []),
            "accidents": last_detections.get("accidents", []),
        }
    )


@app.route("/history")
def history_endpoint():
    return jsonify({"history": current_events_history})


if __name__ == "__main__":
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

