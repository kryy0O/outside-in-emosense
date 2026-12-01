"""
EmoSense AI — Live AI engine (Flask)

You do NOT need to run this yourself:
`streamlit run app.py` starts it automatically in the background.
(You can still run it alone with `python api.py` for testing.)

Endpoints
  GET  /          health check
  POST /analyze   one webcam frame -> emotion, PAD dimensions, face box
  POST /explain   one webcam frame -> AI heatmap (which face parts mattered)
  POST /save      save the current live result to History
"""
import base64
import logging
import socket
import threading
from datetime import datetime

import cv2
import numpy as np
from deepface import DeepFace
from flask import Flask, jsonify, request
from flask_cors import CORS

from emotion_core import add_journey_point, append_history, quadrant, to_dimensions

PORT = 5050

app = Flask(__name__)
CORS(app)  # let the Streamlit page (localhost:8501) call this API

# Don't print a log line for every single webcam frame
logging.getLogger("werkzeug").setLevel(logging.ERROR)

# One DeepFace call at a time (the model is shared with app.py)
model_lock = threading.Lock()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def decode_image(data_url: str):
    """'data:image/jpeg;base64,...'  ->  BGR numpy image (or None)."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def encode_image(img_bgr) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def analyze_full(img_bgr) -> dict:
    """Face detection + emotion on a whole image. Raises ValueError if no face."""
    with model_lock:
        result = DeepFace.analyze(img_path=img_bgr, actions=["emotion"],
                                  enforce_detection=True, silent=True)
    return result[0] if isinstance(result, list) else result


def emotion_on_crop(face_bgr) -> dict:
    """Emotion scores for an already-cropped face (skips face detection)."""
    with model_lock:
        result = DeepFace.analyze(img_path=face_bgr, actions=["emotion"],
                                  detector_backend="skip", enforce_detection=False,
                                  silent=True)
    result = result[0] if isinstance(result, list) else result
    return {k: float(v) for k, v in result["emotion"].items()}


# ─────────────────────────────────────────────
# Explainable AI: occlusion heatmap
# ─────────────────────────────────────────────
FACE_ZONES = [            # (name, top %, bottom %) of the face box — approximate
    ("Eyes & brows", 0.00, 0.48),
    ("Nose & cheeks", 0.48, 0.66),
    ("Mouth & chin", 0.66, 1.00),
]


def explain_face(img_bgr, grid: int = 8) -> dict:
    """
    Occlusion sensitivity (Zeiler & Fergus, 2014):
    cover one small patch of the face at a time, re-run the model, and measure
    how much the predicted emotion's score drops. Bigger drop = more important.
    """
    found = analyze_full(img_bgr)
    r = found["region"]
    H, W = img_bgr.shape[:2]
    x, y = max(int(r["x"]), 0), max(int(r["y"]), 0)
    w, h = min(int(r["w"]), W - x), min(int(r["h"]), H - y)
    face = img_bgr[y:y + h, x:x + w].copy()

    base_scores = emotion_on_crop(face)
    target = max(base_scores, key=base_scores.get)
    base = base_scores[target]

    fill = face.reshape(-1, 3).mean(axis=0)          # average skin colour
    ph, pw = max(int(h * 2 / grid), 1), max(int(w * 2 / grid), 1)   # patch = 2 cells
    heat = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            cy, cx = int((i + 0.5) * h / grid), int((j + 0.5) * w / grid)
            y0, y1 = max(cy - ph // 2, 0), min(cy + ph // 2, h)
            x0, x1 = max(cx - pw // 2, 0), min(cx + pw // 2, w)
            covered = face.copy()
            covered[y0:y1, x0:x1] = fill
            heat[i, j] = max(base - emotion_on_crop(covered).get(target, 0.0), 0.0)

    # Share of importance per face zone
    total = float(heat.sum())
    rows_center = (np.arange(grid) + 0.5) / grid
    zones = {}
    for name, top, bottom in FACE_ZONES:
        mask = (rows_center >= top) & (rows_center < bottom)
        zones[name] = round(100 * float(heat[mask].sum()) / total, 1) if total > 0 else 0.0

    # Colour overlay
    norm = heat / heat.max() if heat.max() > 0 else heat
    big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colors = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.15 + 0.55 * big)[..., None]
    face_overlay = (face * (1 - alpha) + colors * alpha).astype(np.uint8)

    frame_overlay = img_bgr.copy()
    frame_overlay[y:y + h, x:x + w] = face_overlay
    cv2.rectangle(frame_overlay, (x, y), (x + w, y + h), (255, 255, 255), 1)

    return {
        "target": target,
        "base_score": round(base, 1),
        "zones": zones,
        "face": face,
        "face_overlay": face_overlay,
        "frame_overlay": frame_overlay,
        "max_drop": round(float(heat.max()), 1),
    }


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({"ok": True, "service": "EmoSense live engine"})


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True, silent=True) or {}
    try:
        img = decode_image(data.get("image", ""))
        if img is None:
            return jsonify({"ok": False, "reason": "bad_image"})

        result = analyze_full(img)
        scores = {k: round(float(v), 1) for k, v in result["emotion"].items()}
        dominant = result["dominant_emotion"]
        dims = to_dimensions(scores)
        dims["zone"] = quadrant(dims["valence"], dims["arousal"])

        H, W = img.shape[:2]
        r = result.get("region", {})
        face = {"x": r.get("x", 0) / W, "y": r.get("y", 0) / H,
                "w": r.get("w", 0) / W, "h": r.get("h", 0) / H}

        session = data.get("session")
        if session:
            add_journey_point(str(session), dominant, dims)

        return jsonify({"ok": True, "dominant": dominant, "scores": scores,
                        "dims": dims, "face": face})

    except ValueError:
        # DeepFace raises ValueError when it can't find a face
        return jsonify({"ok": False, "reason": "no_face"})
    except Exception as e:
        return jsonify({"ok": False, "reason": "error", "error": str(e)})


@app.route("/explain", methods=["POST"])
def explain():
    data = request.get_json(force=True, silent=True) or {}
    try:
        img = decode_image(data.get("image", ""))
        if img is None:
            return jsonify({"ok": False, "reason": "bad_image"})
        ex = explain_face(img)
        return jsonify({"ok": True, "target": ex["target"], "base_score": ex["base_score"],
                        "zones": ex["zones"], "max_drop": ex["max_drop"],
                        "image": encode_image(ex["frame_overlay"])})
    except ValueError:
        return jsonify({"ok": False, "reason": "no_face"})
    except Exception as e:
        return jsonify({"ok": False, "reason": "error", "error": str(e)})


@app.route("/save", methods=["POST"])
def save_moment():
    """Save the current live result to History."""
    data = request.get_json(force=True, silent=True) or {}
    scores = data.get("scores")
    dominant = data.get("dominant")
    if not scores or not dominant:
        return jsonify({"ok": False})
    append_history({
        "time":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source":   "Live",
        "dominant": dominant,
        "scores":   {k: round(float(v), 2) for k, v in scores.items()},
    })
    return jsonify({"ok": True})


# ─────────────────────────────────────────────
# Background start (used by app.py)
# ─────────────────────────────────────────────
def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_in_background(port: int = PORT) -> bool:
    """Start the engine in a background thread (called once by app.py)."""
    if _port_in_use(port):
        return True  # already running (e.g. you also ran `python api.py`)

    thread = threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=port, debug=False,
                               use_reloader=False, threaded=True),
        daemon=True,
    )
    thread.start()
    return True


if __name__ == "__main__":
    print(f"EmoSense live engine running on http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
