"""
EmoSense AI — AI engine (DeepFace)

All face analysis lives here and runs inside the Streamlit app, so the same
code works on your PC and online (no separate server or second port needed).

  analyze_frame(img)   one webcam frame -> emotion, PAD dimensions, face box
  explain_face(img)    AI heatmap: which parts of the face mattered
"""
import base64
import threading

import cv2
import numpy as np
from deepface import DeepFace

from emotion_core import quadrant, to_dimensions

# One DeepFace call at a time (the model is shared by every page and visitor)
model_lock = threading.Lock()


# ─────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────
def decode_image(data_url: str):
    """'data:image/jpeg;base64,...'  ->  BGR numpy image (or None)."""
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_url)
    except (ValueError, TypeError):
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def encode_image(img_bgr, quality: int = 88) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def is_no_face_error(err: Exception) -> bool:
    return "face could not be detected" in str(err).lower()


# ─────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────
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


def analyze_frame(img_bgr) -> dict:
    """One live webcam frame -> everything the live panel shows."""
    if img_bgr is None:
        return {"ok": False, "reason": "bad_image"}
    try:
        result = analyze_full(img_bgr)
    except ValueError as e:
        if is_no_face_error(e):
            return {"ok": False, "reason": "no_face"}
        return {"ok": False, "reason": "error", "error": str(e)}
    except Exception as e:  # model download problems etc.
        return {"ok": False, "reason": "error", "error": str(e)}

    scores = {k: round(float(v), 1) for k, v in result["emotion"].items()}
    dims = to_dimensions(scores)
    dims["zone"] = quadrant(dims["valence"], dims["arousal"])
    H, W = img_bgr.shape[:2]
    r = result.get("region", {}) or {}
    face = {"x": r.get("x", 0) / W, "y": r.get("y", 0) / H,
            "w": r.get("w", 0) / W, "h": r.get("h", 0) / H}
    return {"ok": True, "dominant": result["dominant_emotion"], "scores": scores,
            "dims": dims, "face": face}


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
