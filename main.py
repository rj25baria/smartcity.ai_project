"""
File: scripts/smartcity_detect.py
Description:
A screen-capture detector using YOLOv8 (Ultralytics) that logs structured detections and adds
heuristic fight, weapon and traffic-accident detection without installing extra packages.

Key heuristics implemented:
- Weapon detection: look for weapon-related labels with confidence threshold.
- Traffic accident: detect vehicle pairs with IoU above threshold in the same frame.
- Fight detection (heuristic): use tracked person centers across frames to detect sudden
  relative motion + proximity between two persons across consecutive frames.

Logs structured JSON-like lines to detections.txt and updates an OpenCV dashboard with flags.
"""

from ultralytics import YOLO
import torch
import mss
import cv2
import numpy as np
import time
from collections import Counter, defaultdict
import math
import json

# -----------------------------
# Configuration
# -----------------------------
WEAPON_LABELS = {"knife", "gun", "pistol", "revolver", "rifle", "firearm"}
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "van"}
PERSON_LABEL = "person"

WEAPON_CONF_THR = 0.75
VEHICLE_IOU_THR = 0.30
PROXIMITY_THR_PX = 100  # pixels for person-person proximity
SUDDEN_MOTION_THR_PX_PER_S = 250  # sudden movement threshold (heuristic)
PERSIST_FRAMES_FOR_FIGHT = 2  # frames of condition to declare fight

LOG_INTERVAL = 3.0  # seconds

# -----------------------------
# Helper functions
# -----------------------------
def bbox_to_xywh(x1, y1, x2, y2):
    """Return center x,y and width,height for a bbox."""
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return cx, cy, w, h

def iou(boxA, boxB):
    """Compute IoU between two bboxes in xyxy format."""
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

def distance(a, b):
    """Euclidean distance between points a and b."""
    return math.hypot(a[0] - b[0], a[1] - b[1])

# -----------------------------
# Model & environment init
# -----------------------------
print("===================================")
print("      SMART CITY AI STARTING")
print("===================================")

print("CUDA Available:", torch.cuda.is_available())
model = YOLO("yolov8l.pt")

if torch.cuda.is_available():
    model.to("cuda")

last_log_time = time.time()
prev_frame_time = time.time()
prev_frame_gray = None

# State for heuristic fight detection
# persons_history: track_id_or_temp -> {center: (x,y), last_ts: ts}
persons_history = {}
# fights tracker: frozenset(pair_ids) -> consecutive_count
fights_tracker = defaultdict(int)

# -----------------------------
# SCREEN CAPTURE LOOP
# -----------------------------
with mss.mss() as sct:
    monitor = sct.monitors[1]

    while True:
        screenshot = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
        h_frame, w_frame = frame.shape[:2]
 
        # YOLO detection + tracking
        results = model.track(
            frame,
            persist=True,
            imgsz=960,
            conf=0.35,
            iou=0.45,
            half=True,
            verbose=False,
        )

        counts = Counter()
        persons = []  # list of dicts: {id, bbox, center, conf}
        vehicles = []  # list of dicts: {bbox, center, conf, label}
        weapons = []  # list of dicts: {bbox, center, conf, label}
        frame_ts = time.time()

        res0 = results[0] if len(results) > 0 else None

        if res0 is not None and getattr(res0, "boxes", None) is not None:
            for box in res0.boxes:
                # class index
                try:
                    cls_idx = int(box.cls[0])
                    name = res0.names[cls_idx].lower()
                except Exception:
                    # fallback: skip if label missing
                    continue

                # confidence
                try:
                    conf = float(box.conf[0])
                except Exception:
                    conf = 0.0

                # bbox coords (xyxy)
                try:
                    coords = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                except Exception:
                    # best-effort fallback
                    try:
                        coords = box.xyxy[0]
                        x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                    except Exception:
                        continue

                # track id if available
                track_id = None
                try:
                    # box.id may exist for tracked outputs
                    track_id = int(box.id[0])
                except Exception:
                    track_id = None

                counts[name] += 1

                cx, cy, bw, bh = bbox_to_xywh(x1, y1, x2, y2)

                if name in VEHICLE_LABELS:
                    vehicles.append({"bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf, "label": name})
                elif name in WEAPON_LABELS or "weapon" in name:
                    if conf >= WEAPON_CONF_THR:
                        weapons.append({"bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf, "label": name})
                elif name == PERSON_LABEL:
                    persons.append({"id": track_id, "bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": conf})
                # other objects ignored for heuristics

        # -----------------------------
        # Heuristic: traffic accident detection (IoU among vehicles)
        # -----------------------------
        accidents = []
        if len(vehicles) >= 2:
            for i in range(len(vehicles)):
                for j in range(i + 1, len(vehicles)):
                    b1 = vehicles[i]["bbox"]
                    b2 = vehicles[j]["bbox"]
                    iou_v = iou(b1, b2)
                    if iou_v >= VEHICLE_IOU_THR:
                        accidents.append({
                            "pair": (i, j),
                            "iou": round(iou_v, 2),
                            "labels": (vehicles[i]["label"], vehicles[j]["label"]),
                            "centers": (vehicles[i]["center"], vehicles[j]["center"]),
                        })

        # -----------------------------
        # Heuristic: fight detection using person tracking + proximity + sudden motion
        # -----------------------------
        detected_fights = []

        # Build current persons map keyed by track id or temporary id
        current_persons_map = {}
        temp_id_counter = 0
        for p in persons:
            pid = p["id"] if p["id"] is not None else f"tmp_{temp_id_counter}"
            if p["id"] is None:
                temp_id_counter += 1
            current_persons_map[pid] = {"center": p["center"], "bbox": p["bbox"], "conf": p["conf"]}

        # Compare with history to compute motion (speed)
        speeds = {}  # pid -> px/sec
        for pid, cur in current_persons_map.items():
            prev = persons_history.get(pid)
            if prev:
                dt = max(1e-3, frame_ts - prev["last_ts"])
                sp = distance(cur["center"], prev["center"]) / dt
                speeds[pid] = sp
            else:
                speeds[pid] = 0.0

        # Evaluate pairwise proximity & sudden motion
        processed_pairs = set()
        for pid_a, a in current_persons_map.items():
            for pid_b, b in current_persons_map.items():
                if pid_a == pid_b:
                    continue
                pair_key = tuple(sorted([str(pid_a), str(pid_b)]))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)

                dist = distance(a["center"], b["center"])
                if dist <= PROXIMITY_THR_PX:
                    # check sudden motion for either actor
                    speed_a = speeds.get(pid_a, 0.0)
                    speed_b = speeds.get(pid_b, 0.0)
                    if speed_a >= SUDDEN_MOTION_THR_PX_PER_S or speed_b >= SUDDEN_MOTION_THR_PX_PER_S:
                        # increment consecutive count for this pair
                        key = frozenset([str(pid_a), str(pid_b)])
                        fights_tracker[key] += 1
                    else:
                        # if proximity alone, increment small counter (optional)
                        key = frozenset([str(pid_a), str(pid_b)])
                        fights_tracker[key] = max(0, fights_tracker[key] - 1)

                    # if sustained for enough frames -> declare fight
                    key = frozenset([str(pid_a), str(pid_b)])
                    if fights_tracker[key] >= PERSIST_FRAMES_FOR_FIGHT:
                        detected_fights.append({
                            "pair": (pid_a, pid_b),
                            "distance": round(dist, 1),
                            "speeds": (round(speeds.get(pid_a, 0.0), 1), round(speeds.get(pid_b, 0.0), 1)),
                        })

        # Decay fights_tracker slowly for pairs not seen
        to_delete = []
        for k in list(fights_tracker.keys()):
            # if neither id present now, reduce count
            ids = list(k)
            if not any(id_ in current_persons_map for id_ in ids):
                fights_tracker[k] = max(0, fights_tracker[k] - 1)
            if fights_tracker[k] == 0:
                to_delete.append(k)
        for k in to_delete:
            del fights_tracker[k]

        # -----------------------------
        # Threat scoring (augment previous approach)
        # -----------------------------
        threat_score = 0
        threat_score += counts.get("person", 0) * 2
        threat_score += counts.get("suitcase", 0) * 3
        threat_score += counts.get("backpack", 0) * 2
        threat_score += counts.get("handbag", 0)

        # weapon / fight / accident add strong weights
        if len(weapons) > 0:
            threat_score += 50 * len(weapons)
        if len(detected_fights) > 0:
            threat_score += 40 * len(detected_fights)
        if len(accidents) > 0:
            threat_score += 30 * len(accidents)

        if threat_score < 10:
            threat = "LOW"
            bar_value = 3
        elif threat_score < 25:
            threat = "MEDIUM"
            bar_value = 6
        else:
            threat = "HIGH"
            bar_value = 10

        # -----------------------------
        # Logging (structured)
        # -----------------------------
        current_time = time.time()
        if current_time - last_log_time >= LOG_INTERVAL:
            log_payload = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "counts": dict(counts),
                "weapons": [
                    {"label": w["label"], "conf": round(w["conf"], 2), "center": (round(w["center"][0], 1), round(w["center"][1], 1))}
                    for w in weapons
                ],
                "accidents": accidents,
                "fights": detected_fights,
                "threat": threat,
                "threat_score": int(threat_score),
            }

            line = json.dumps(log_payload)
            print(line)
            with open("detections.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")

            last_log_time = current_time

        # -----------------------------
        # Dashboard rendering (small panel)
        # -----------------------------
        dashboard = np.zeros((700, 450, 3), dtype=np.uint8)

        # Grid background
        for x in range(0, 450, 25):
            cv2.line(dashboard, (x, 0), (x, 700), (20, 20, 20), 1)
        for y in range(0, 700, 25):
            cv2.line(dashboard, (0, y), (450, y), (20, 20, 20), 1)

        GREEN = (0, 255, 0)
        WHITE = (255, 255, 255)
        RED = (0, 0, 255)
        AMBER = (0, 165, 255)

        cv2.rectangle(dashboard, (5, 5), (445, 695), GREEN, 2)
        cv2.putText(dashboard, "SMARTCITYAI", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, GREEN, 2)
        cv2.line(dashboard, (20, 60), (420, 60), GREEN, 1)

        blink = int(time.time() * 2) % 2
        status_color = (0, 255, 0) if blink else (0, 120, 0)
        cv2.circle(dashboard, (30, 100), 8, status_color, -1)
        cv2.putText(dashboard, "STATUS : ONLINE", (50, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
        fps = 1.0 / max(1e-3, (time.time() - prev_frame_time))
        prev_frame_time = time.time()
        cv2.putText(dashboard, f"FPS : {fps:.1f}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)

        # Objects
        cv2.putText(dashboard, "OBJECTS DETECTED", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
        cv2.line(dashboard, (20, 215), (420, 215), GREEN, 1)
        y_pos = 255
        sorted_objects = sorted(dict(counts).items(), key=lambda x: x[1], reverse=True)
        for obj, cnt in sorted_objects[:12]:
            cv2.putText(dashboard, f"{obj.upper()} : {cnt}", (25, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)
            y_pos += 35

        # Threat
        cv2.putText(dashboard, "THREAT LEVEL", (20, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
        cv2.line(dashboard, (20, 575), (420, 575), GREEN, 1)
        # choose color by threat
        threat_col = GREEN if threat == "LOW" else (AMBER if threat == "MEDIUM" else RED)
        cv2.putText(dashboard, threat, (20, 620), cv2.FONT_HERSHEY_SIMPLEX, 1, threat_col, 2)

        # Threat Bar
        start_x = 140
        for i in range(10):
            color = (0, 255, 0) if i < bar_value else (50, 50, 50)
            cv2.rectangle(dashboard, (start_x + i * 25, 600), (start_x + i * 25 + 18, 625), color, -1)

        # Flags for events
        flag_y = 120
        if len(weapons) > 0:
            cv2.putText(dashboard, f"WEAPON(S) DETECTED: {len(weapons)}", (20, flag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
            flag_y += 28
        if len(detected_fights) > 0:
            cv2.putText(dashboard, f"FIGHT DETECTED: {len(detected_fights)}", (20, flag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
            flag_y += 28
        if len(accidents) > 0:
            cv2.putText(dashboard, f"ACCIDENT(S): {len(accidents)}", (20, flag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMBER, 2)
            flag_y += 28

        # Clock
        current_clock = time.strftime("%H:%M:%S")
        cv2.putText(dashboard, current_clock, (20, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)

        cv2.imshow("SmartCityAI Dashboard", dashboard)

        # optionally draw overlays on frame for debugging (boxes & ids)
        vis = frame.copy()
        # draw persons
        for p in persons:
            x1, y1, x2, y2 = map(int, p["bbox"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
            pid = p.get("id")
            label = f"person:{pid}" if pid is not None else "person"
            cv2.putText(vis, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
        # draw weapons
        for w in weapons:
            x1, y1, x2, y2 = map(int, w["bbox"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{w['label']}:{w['conf']:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        # draw accidents
        for acc in accidents:
            (x1, y1, x2, y2) = acc["centers"][0] if "centers" in acc and acc["centers"] else ((0, 0), (0, 0))
            # highlight the pair bboxes if possible (we already have vehicles list)
            # simpler: annotate text
            cv2.putText(vis, f"ACCIDENT IoU:{acc['iou']}", (10, 30 + 20 * accidents.index(acc)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMBER, 2)

        cv2.imshow("SmartCityAI Feed", vis)

        # -----------------------------
        # Update history for next iteration
        # -----------------------------
        for pid, curp in current_persons_map.items():
            persons_history[pid] = {"center": curp["center"], "last_ts": frame_ts}

        # keep history size reasonable
        if len(persons_history) > 200:
            # remove oldest by last_ts
            sorted_items = sorted(persons_history.items(), key=lambda x: x[1]["last_ts"])
            for k, _ in sorted_items[:50]:
                del persons_history[k]

        # Exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()