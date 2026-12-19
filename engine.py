"""
EmoSense AI — AI engine

All face analysis lives here and runs inside the Streamlit app, so the same
code works on your PC and online (no separate server or second port needed).

Every photo or webcam frame goes through the same 3 steps:
    1. find the faces           (face detector)
    2. crop the biggest face    (the person closest to the camera)
    3. emotion model            -> 7 probabilities (+ valence/arousal for the improved model)

We keep two complete pipelines so the improvement can be measured and shown:
    "improved"  YuNet face detector  +  3 CNNs voting together (2× EfficientNet on AffectNet, FER+)  (default)
    "original"  OpenCV Haar cascade  +  DeepFace CNN trained on FER-2013      (our first version)

Main functions:
    analyze_full(img, pipeline)    biggest face + emotion scores
    analyze_frame(img, pipeline)   one webcam frame -> everything the live panel shows
    explain_face(img, pipeline)    AI heatmap: which parts of the face mattered
"""
import os

# DeepFace can run on TensorFlow or on ONNX Runtime. ONNX Runtime gives the same
# answers with a fraction of the memory, which keeps the free online server alive.
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")
# DeepFace's default YuNet threshold (0.9) skips dim or tilted faces that are clearly faces.
os.environ.setdefault("yunet_score_threshold", "0.6")

import base64  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import threading  # noqa: E402
import urllib.request  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from deepface import DeepFace  # noqa: E402

from emotion_core import quadrant, to_dimensions  # noqa: E402

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

PIPELINES = {
    "improved": {
        "label": "Improved · YuNet + ensemble of 3 CNNs (AffectNet + FER+)",
        "short": "Improved",
        "detector": "yunet",
        "align": False,      # the AffectNet models were trained on plain (unrotated) face crops
        "model": "ensemble",
    },
    "original": {
        "label": "Original · Haar cascade + DeepFace CNN (FER-2013)",
        "short": "Original",
        "detector": "opencv",
        "align": True,       # DeepFace's default: rotate so the eyes are level
        "model": "deepface",
    },
}
DEFAULT_PIPELINE = "improved"

# One model call at a time (the models are shared by every page and visitor)
model_lock = threading.Lock()

# All AI work runs on this one thread. Streamlit uses many threads, and on Linux each thread gets
# its own memory pool; doing the big image work in one place keeps memory from fragmenting
# (measured: ~560 MB instead of ~900 MB on the 1 GB online server).
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emosense-ai")


def _on_worker(fn, *args, **kwargs):
    return _worker.submit(fn, *args, **kwargs).result()


def release_memory():
    """Hand freed memory back to the system right away (Linux; harmless elsewhere)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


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


def _no_face():
    return ValueError("Face could not be detected in the image.")


# ─────────────────────────────────────────────
# Step 1–2: find and crop faces
# ─────────────────────────────────────────────
def detect_faces(img_bgr, detector: str = "yunet", align: bool = False) -> list:
    """
    All faces in the image, biggest first:
        [{"crop": BGR uint8 face, "box": {"x","y","w","h"} in pixels, "confidence": float}]
    align=True rotates the face so the eyes are level (used by the original pipeline).
    The biggest face is the person in front of the camera, not someone walking behind.
    """
    try:
        found = DeepFace.extract_faces(img_path=img_bgr, detector_backend=detector,
                                       enforce_detection=True, align=align,
                                       color_face="bgr", normalize_face=False)
    except ValueError:
        return []
    faces = []
    for f in found:
        area = f.get("facial_area") or {}
        crop = np.ascontiguousarray(np.clip(f["face"], 0, 255).astype(np.uint8))
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            continue
        faces.append({"crop": crop,
                      "box": {k: int(area.get(k, 0)) for k in ("x", "y", "w", "h")},
                      "confidence": float(f.get("confidence") or 0.0)})
    faces.sort(key=lambda f: f["box"]["w"] * f["box"]["h"], reverse=True)
    return faces


# ─────────────────────────────────────────────
# Step 3a: improved model — an ensemble of three CNNs that vote together
#
#   EfficientNet-B0  trained on AffectNet's 287,651 hand-labelled real-world photos
#                    (8 emotions + valence + arousal), colour 224×224
#   EfficientNet-B2  trained on AffectNet (7 emotions), colour 260×260
#                    both by Savchenko et al. (HSEmotion / EmotiEffLib, Apache-2.0)
#   FER+ CNN         by Microsoft, trained on FER-2013 faces re-labelled by 10 people each
#                    (Barsoum et al., 2016; ONNX Model Zoo, MIT), grayscale 64×64
#
# Soft voting: the three probability lists are averaged. Each model makes different
# mistakes, so the average is right more often than any single model.
# ─────────────────────────────────────────────
_EFF = "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/"
_EFF2 = "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/"
_FERP = "validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
ONNX_MODELS = {
    "effnet_b0": {"file": "enet_b0_8_va_mtl.onnx", "size": 224,
                  "urls": [_EFF + "enet_b0_8_va_mtl.onnx", _EFF2 + "enet_b0_8_va_mtl.onnx"]},
    "effnet_b2": {"file": "enet_b2_7.onnx", "size": 260,
                  "urls": [_EFF + "enet_b2_7.onnx", _EFF2 + "enet_b2_7.onnx"]},
    "ferplus":   {"file": "emotion-ferplus-8.onnx", "size": 64,
                  "urls": ["https://media.githubusercontent.com/media/onnx/models/main/" + _FERP,
                           "https://github.com/onnx/models/raw/main/" + _FERP]},
}
ENSEMBLE = ["effnet_b0", "effnet_b2", "ferplus"]

# Each model's output order -> our EMOTIONS order (angry disgust fear happy sad surprise neutral)
_ORDER = {
    "effnet_b0": [0, 2, 3, 4, 6, 7, 5],   # Anger Contempt Disgust Fear Happiness Neutral Sadness Surprise (contempt left out)
    "effnet_b2": [0, 1, 2, 3, 5, 6, 4],   # Anger Disgust Fear Happiness Neutral Sadness Surprise
    "ferplus":   [4, 5, 6, 1, 3, 2, 0],   # neutral happiness surprise sadness anger disgust fear contempt
}
_N_CLASSES = {"effnet_b0": 8, "effnet_b2": 7, "ferplus": 8}
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_CHUNK = 4            # faces per model call: keeps memory low on the 1 GB online server
_sessions = {}


def _model_dir() -> str:
    path = os.path.join(os.path.expanduser("~"), ".emosense")
    os.makedirs(path, exist_ok=True)
    return path


def _lean_options():
    """Keep memory low: don't cache big buffers between calls, use 2 CPU threads (the online server has 2)."""
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    return so


def _session(name: str):
    """Load a model once (downloads it the first time: 16 + 31 + 35 MB)."""
    if name not in _sessions:
        spec = ONNX_MODELS[name]
        path = os.path.join(_model_dir(), spec["file"])
        if not os.path.isfile(path):
            error = None
            for url in spec["urls"]:
                try:
                    urllib.request.urlretrieve(url, path + ".part")
                    if os.path.getsize(path + ".part") < 1_000_000:
                        raise IOError("download was incomplete")
                    os.replace(path + ".part", path)
                    break
                except Exception as e:  # try the next address
                    error = e
            else:
                raise RuntimeError(f"Couldn't download the emotion model {spec['file']} ({error}). "
                                   "Check the internet connection.")
        _sessions[name] = ort.InferenceSession(path, _lean_options(), providers=["CPUExecutionProvider"])
    return _sessions[name]


def _resize(img, size):
    interp = cv2.INTER_AREA if min(img.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def _prep(name: str, face_bgr):
    size = ONNX_MODELS[name]["size"]
    if name == "ferplus":     # grayscale, raw 0–255 pixels
        return _resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY), size).astype(np.float32)[None]
    x = _resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), size)      # colour, ImageNet normalisation
    return ((x.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _run(name: str, faces_bgr: list):
    """One model on many faces -> raw outputs [n, k]."""
    session = _session(name)
    inp = session.get_inputs()[0].name
    step = 1 if name == "ferplus" else _CHUNK          # the FER+ graph takes one face at a time
    out = []
    for i in range(0, len(faces_bgr), step):
        batch = np.stack([_prep(name, f) for f in faces_bgr[i:i + step]])
        out.append(session.run(None, {inp: batch})[0])
    return np.concatenate(out)


def _ensemble_probs(faces_bgr: list, flip: bool = True):
    """
    -> (probabilities [n, 7] in EMOTIONS order, valence/arousal [n, 2])
    flip=True also classifies the mirror image and averages both answers
    (test-time augmentation: a smile is a smile in a mirror too).
    """
    n = len(faces_bgr)
    faces = list(faces_bgr) + ([cv2.flip(f, 1) for f in faces_bgr] if flip else [])
    votes, va = [], None
    for name in ENSEMBLE:
        out = _run(name, faces)
        logits = out[:, :_N_CLASSES[name]]               # effnet_b0 also outputs valence, arousal after these
        votes.append(_softmax(logits[:, _ORDER[name]]))
        if name == "effnet_b0":
            va = np.clip(out[:, 8:10], -1, 1)
    probs = np.mean(votes, axis=0)
    if flip:
        probs, va = (probs[:n] + probs[n:]) / 2, (va[:n] + va[n:]) / 2
    return probs / probs.sum(axis=1, keepdims=True), va


# ─────────────────────────────────────────────
# Step 3b: original model — DeepFace CNN trained on FER-2013 (48×48 grayscale)
# ─────────────────────────────────────────────
def _deepface_probs(faces_bgr: list):
    rows = []
    for face in faces_bgr:
        r = DeepFace.analyze(img_path=face, actions=["emotion"], detector_backend="skip",
                             enforce_detection=False, silent=True)
        r = r[0] if isinstance(r, list) else r
        rows.append([float(r["emotion"][e]) / 100.0 for e in EMOTIONS])
    return np.array(rows), None


def warm_up():
    """Download and load the improved pipeline's models in the background, so the first analysis is quick."""
    def _load():
        try:
            for name in ENSEMBLE:
                _session(name)
            detect_faces(np.zeros((64, 64, 3), np.uint8), "yunet")   # loads YuNet (finds no face, that's fine)
        except Exception:
            pass             # a real analysis will show the error message if something is wrong
    _worker.submit(_load)


def emotion_probs(faces_bgr: list, pipeline: str = DEFAULT_PIPELINE, flip: bool = True):
    """Face crops -> (probabilities [n, 7], valence/arousal [n, 2] or None). Call inside model_lock."""
    if PIPELINES[pipeline]["model"] == "ensemble":
        return _ensemble_probs(faces_bgr, flip=flip)
    return _deepface_probs(faces_bgr)


def _scores(row) -> dict:
    return {e: round(100.0 * float(row[i]), 2) for i, e in enumerate(EMOTIONS)}


# ─────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────
_calls = [0]


def analyze_full(img_bgr, pipeline: str = DEFAULT_PIPELINE, flip: bool = True) -> dict:
    _calls[0] += 1
    if _calls[0] % 25 == 0:          # now and then, give freed memory back (live webcam runs for a long time)
        _worker.submit(release_memory)
    return _on_worker(_analyze_full, img_bgr, pipeline, flip)


def _analyze_full(img_bgr, pipeline: str = DEFAULT_PIPELINE, flip: bool = True) -> dict:
    """
    Biggest face + emotion. Raises ValueError("Face could not be detected") if there is no face.
    -> {"dominant_emotion", "emotion": {7 scores in %}, "region": {x,y,w,h}, "faces": n,
        "va": {"valence", "arousal"} (improved model only), "crop": the face the AI saw}
    """
    cfg = PIPELINES[pipeline]
    with model_lock:
        faces = detect_faces(img_bgr, cfg["detector"], cfg["align"])
        if not faces:
            raise _no_face()
        probs, va = emotion_probs([faces[0]["crop"]], pipeline, flip=flip)
    scores = _scores(probs[0])
    result = {"dominant_emotion": max(scores, key=scores.get), "emotion": scores,
              "region": faces[0]["box"], "faces": len(faces), "crop": faces[0]["crop"]}
    if va is not None:
        result["va"] = {"valence": round(float(va[0][0]), 3), "arousal": round(float(va[0][1]), 3)}
    return result


def emotion_on_crop(face_bgr, pipeline: str = DEFAULT_PIPELINE) -> dict:
    """Emotion scores (%) for an already-cropped face (skips face detection)."""
    probs, _ = _on_worker(emotion_probs, [face_bgr], pipeline)
    return {e: float(v) for e, v in _scores(probs[0]).items()}


def analyze_frame(img_bgr, pipeline: str = DEFAULT_PIPELINE) -> dict:
    """One live webcam frame -> everything the live panel shows."""
    if img_bgr is None:
        return {"ok": False, "reason": "bad_image"}
    try:
        # no mirror check for live frames: the moving average over frames already steadies them
        result = analyze_full(img_bgr, pipeline, flip=False)
    except ValueError as e:
        if is_no_face_error(e):
            return {"ok": False, "reason": "no_face"}
        return {"ok": False, "reason": "error", "error": str(e)}
    except Exception as e:  # model download problems etc.
        return {"ok": False, "reason": "error", "error": str(e)}

    scores = {k: round(float(v), 1) for k, v in result["emotion"].items()}
    H, W = img_bgr.shape[:2]
    r = result["region"]
    face = {"x": r["x"] / W, "y": r["y"] / H, "w": r["w"] / W, "h": r["h"] / H}
    out = {"ok": True, "dominant": result["dominant_emotion"], "scores": scores,
           "face": face, "faces": result["faces"]}
    if "va" in result:
        out["va"] = result["va"]
    return finish_frame(out)


def finish_frame(out: dict) -> dict:
    """Add the emotion-map position (and quadrant name) to a frame result."""
    dims = to_dimensions(out["scores"])
    dims["zone"] = quadrant(dims["valence"], dims["arousal"])
    out["dims"] = dims
    return out


# ─────────────────────────────────────────────
# Explainable AI: occlusion heatmap
# ─────────────────────────────────────────────
FACE_ZONES = [            # (name, top %, bottom %) of the face box — approximate
    ("Eyes & brows", 0.00, 0.48),
    ("Nose & cheeks", 0.48, 0.66),
    ("Mouth & chin", 0.66, 1.00),
]


def explain_face(img_bgr, grid: int = 8, pipeline: str = DEFAULT_PIPELINE) -> dict:
    try:
        return _on_worker(_explain_face, img_bgr, grid, pipeline)
    finally:
        _worker.submit(release_memory)


def _explain_face(img_bgr, grid: int = 8, pipeline: str = DEFAULT_PIPELINE) -> dict:
    """
    Occlusion sensitivity (Zeiler & Fergus, 2014):
    cover one small patch of the face at a time, re-run the model, and measure
    how much the predicted emotion's score drops. Bigger drop = more important.
    """
    cfg = PIPELINES[pipeline]
    with model_lock:
        faces = detect_faces(img_bgr, cfg["detector"], cfg["align"])
    if not faces:
        raise _no_face()
    face, box = faces[0]["crop"], faces[0]["box"]
    h, w = face.shape[:2]

    fill = face.reshape(-1, 3).mean(axis=0)          # average skin colour
    ph, pw = max(int(h * 2 / grid), 1), max(int(w * 2 / grid), 1)   # patch = 2 cells
    covered = []
    for i in range(grid):
        for j in range(grid):
            cy, cx = int((i + 0.5) * h / grid), int((j + 0.5) * w / grid)
            y0, y1 = max(cy - ph // 2, 0), min(cy + ph // 2, h)
            x0, x1 = max(cx - pw // 2, 0), min(cx + pw // 2, w)
            c = face.copy()
            c[y0:y1, x0:x1] = fill
            covered.append(c)

    with model_lock:   # 1 original + 64 covered faces (one batch for the improved model)
        probs, _ = emotion_probs([face] + covered, pipeline, flip=False)
    probs = 100.0 * probs
    target_i = int(probs[0].argmax())
    target, base = EMOTIONS[target_i], float(probs[0][target_i])
    heat = np.maximum(base - probs[1:, target_i], 0).reshape(grid, grid).astype(np.float32)

    # Share of importance per face zone
    total = float(heat.sum())
    rows_center = (np.arange(grid) + 0.5) / grid
    zones = {}
    for name, top, bottom in FACE_ZONES:
        mask = (rows_center >= top) & (rows_center < bottom)
        zones[name] = round(100 * float(heat[mask].sum()) / total, 1) if total > 0 else 0.0

    # Colour overlay on the face the AI saw
    norm = heat / heat.max() if heat.max() > 0 else heat
    big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colors = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.15 + 0.55 * big)[..., None]
    face_overlay = (face * (1 - alpha) + colors * alpha).astype(np.uint8)

    # ...and pasted back into the whole frame
    H, W = img_bgr.shape[:2]
    x, y = max(box["x"], 0), max(box["y"], 0)
    bw, bh = min(box["w"], W - x), min(box["h"], H - y)
    frame_overlay = img_bgr.copy()
    if bw > 0 and bh > 0:
        frame_overlay[y:y + bh, x:x + bw] = cv2.resize(face_overlay, (bw, bh))
        cv2.rectangle(frame_overlay, (x, y), (x + bw, y + bh), (255, 255, 255), 1)

    return {
        "target": target,
        "base_score": round(base, 1),
        "zones": zones,
        "face": face,
        "face_overlay": face_overlay,
        "frame_overlay": frame_overlay,
        "max_drop": round(float(heat.max()), 1),
    }
