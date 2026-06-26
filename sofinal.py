"""Smart City AI - Web Stream Server
Captures screen, runs YOLOv8, draws RED boxes, streams MJPEG to the browser.

Endpoints (Flask):
- /              -> index.html
- /video_feed   -> MJPEG stream
- /counts       -> current counts + fps (JSON)
- /history      -> last detections history (JSON)
"""

from __future__ import annotations

from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO
import cv2
import mss
import numpy as np
import threading
import time
from collections import Counter
from datetime import datetime

import torch

app = Flask(__name__)

# ========== GLOBALS ==========
current_frame = None
current_counts: Counter[str] = Counter()
current_fps: float = 0.0
frame_lock = threading.Lock()
is_running = True

SELECTED_REGION: dict[str, int] | None = None

detection_history: list[dict] = []


def _select_region_if_requested() -> dict[str, int] | None:
    """Optional ROI selector (blocking)."""
    mode_choice = input("Enter choice (1 Full Screen, 2 Select Region): ").strip()
    if mode_choice != "2":
        return None

    print("[*] Region selector opening... (press SPACE/ENTER to confirm, 'c' to cancel)")

    # Create a single-frame for ROI selection
    with mss.mss() as sct:
        # Use monitor 1 as the base
        temp_screenshot = np.array(sct.grab(sct.monitors[1]))
        temp_frame = cv2.cvtColor(temp_screenshot, cv2.COLOR_BGRA2BGR)

        roi = cv2.selectROI("Select Screen Share Region", temp_frame, showCrosshair=True)
        cv2.destroyWindow("Select Screen Share Region")

        if roi[2] > 0 and roi[3] > 0:
            return {"left": int(roi[0]), "top": int(roi[1]), "width": int(roi[2]), "height": int(roi[3])}

        print("[!] No region selected. Using full screen instead.")
        return None


def _get_monitor(mss_obj: mss.mss):
    if SELECTED_REGION:
        # mss expects a dict with left/top/width/height
        return SELECTED_REGION
    return mss_obj.monitors[1]


def capture_and_detect(model: YOLO, device: str):
    """Background thread: capture screen, run YOLO, draw RED boxes."""
    global current_frame, current_counts, current_fps, is_running, detection_history

    prev_time = time.time()

    with mss.mss() as sct:
        while is_running:
            try:
                monitor = _get_monitor(sct)

                screenshot = np.array(sct.grab(monitor))
                frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

                # YOLO track
                results = model.track(
                    frame,
                    persist=True,
                    imgsz=960,
                    conf=0.25,
                    iou=0.45,
                    half=(device == "cuda"),
                    device=device,
                    verbose=False,
                )

                counts: Counter[str] = Counter()
                annotated = frame.copy()

                res0 = results[0] if results else None
                if res0 is not None and getattr(res0, "boxes", None) is not None:
                    for box in res0.boxes:
                        cls_id = int(box.cls.cpu().numpy())
                        label = model.names[cls_id]
                        counts[label] += 1

                        x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])

                        # RED rectangle
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)

                        # Label background
                        (label_w, label_h), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                        )
                        top_left = (x1, y1 - label_h - 8)
                        bottom_right = (x1 + label_w + 10, y1)
                        cv2.rectangle(annotated, top_left, bottom_right, (0, 0, 255), -1)

                        # White label text on RED background
                        cv2.putText(
                            annotated,
                            label,
                            (x1 + 5, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1,
                        )

                # update shared state
                with frame_lock:
                    current_frame = annotated
                    current_counts = counts

                # fps
                now = time.time()
                elapsed = now - prev_time
                if elapsed > 0:
                    current_fps = 1.0 / elapsed
                prev_time = now

                if counts:
                    top_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
                    detection_history.append(
                        {"ts": datetime.now().isoformat(timespec="seconds"), "top": top_items}
                    )
                    detection_history[:] = detection_history[-10:]

            except Exception:
                # Keep thread alive even if a capture/detect iteration fails.
                continue


@app.route("/")
def home():
    return render_template("index.html")


def generate_frames():
    """MJPEG stream generator."""
    global current_frame, current_counts, current_fps

    while True:
        with frame_lock:
            frame = None if current_frame is None else current_frame.copy()
            counts = dict(current_counts)
            _fps_val = current_fps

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
    with frame_lock:
        return jsonify({"counts": dict(current_counts), "fps": current_fps})


@app.route("/history")
def history_endpoint():
    return jsonify({"history": detection_history})


if __name__ == "__main__":
    print("===================================")
    print("   SMART CITY AI - WEB STREAM")
    print("===================================")

    print(f"CUDA Available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using Device: {device}")

    SELECTED_REGION = _select_region_if_requested()

    print("[*] Loading YOLOv8 model...")
    model = YOLO("yolov8l.pt")
    model.to(device)
    print("[✓] Model loaded successfully")

    t = threading.Thread(target=capture_and_detect, args=(model, device), daemon=True)
    t.start()

    # Start Flask server
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

