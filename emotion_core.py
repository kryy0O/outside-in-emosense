"""
EmoSense AI — shared emotion logic

1) Dimensional emotion model (PAD: Pleasure/Valence, Arousal, Dominance)
   DeepFace gives 7 category scores. We turn them into ONE point in
   emotion space by taking a weighted average of each emotion's position.

   Positions are approximate PAD values for each emotion, based on
   Russell & Mehrabian (1977). Range: -1 (low) to +1 (high).

2) History and mood-journey storage (used by app.py when running on a PC)
"""
import json
import os
import threading

# ─────────────────────────────────────────────
# Dimensional model
# ─────────────────────────────────────────────
#            valence  arousal  dominance
PAD = {
    "happy":    (0.81,  0.51,  0.46),
    "surprise": (0.40,  0.67, -0.13),
    "angry":    (-0.51, 0.59,  0.25),
    "fear":     (-0.64, 0.60, -0.43),
    "disgust":  (-0.60, 0.35,  0.11),
    "sad":      (-0.63, -0.27, -0.33),
    "neutral":  (0.00,  0.00,  0.00),
}


def to_dimensions(scores: dict) -> dict:
    """7 emotion percentages  ->  {valence, arousal, dominance} in [-1, 1]."""
    total = sum(float(scores.get(e, 0)) for e in PAD) or 1.0
    v = a = d = 0.0
    for emotion, (pv, pa, pd) in PAD.items():
        w = float(scores.get(emotion, 0)) / total
        v += w * pv
        a += w * pa
        d += w * pd
    return {"valence": round(v, 3), "arousal": round(a, 3), "dominance": round(d, 3)}


def quadrant(valence: float, arousal: float) -> str:
    """Plain-language name for where a point sits on the map."""
    if abs(valence) < 0.15 and abs(arousal) < 0.15:
        return "Neutral"
    if valence >= 0 and arousal >= 0:
        return "Joyful · excited"
    if valence < 0 and arousal >= 0:
        return "Tense · stressed"
    if valence < 0:
        return "Down · low energy"
    return "Relaxed · content"


# ─────────────────────────────────────────────
# History storage
# ─────────────────────────────────────────────
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emosense_history.json")
_file_lock = threading.Lock()


def load_history() -> list:
    with _file_lock:
        if not os.path.exists(HISTORY_FILE):
            return []
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []


def write_history(history: list) -> None:
    with _file_lock:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, default=float)


def append_history(entry: dict) -> None:
    history = load_history()
    history.append(entry)
    write_history(history)


def clear_history() -> None:
    with _file_lock:
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)


# ─────────────────────────────────────────────
# Mood journey storage (one session = one live-webcam run)
# ─────────────────────────────────────────────
JOURNEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emosense_journeys.json")
MAX_SESSIONS = 15
MAX_POINTS = 3600          # ~1 hour per session at 1 point/second
_journey_lock = threading.Lock()
_journey_cache = {"mtime": None, "sessions": []}


def _read_journeys() -> list:
    """Read the journey file, reusing the cached copy if the file hasn't changed."""
    if not os.path.exists(JOURNEY_FILE):
        _journey_cache.update(mtime=None, sessions=[])
        return _journey_cache["sessions"]
    mtime = os.path.getmtime(JOURNEY_FILE)
    if mtime != _journey_cache["mtime"]:
        try:
            with open(JOURNEY_FILE, encoding="utf-8") as f:
                sessions = json.load(f)
        except (json.JSONDecodeError, OSError):
            sessions = []
        _journey_cache.update(mtime=mtime, sessions=sessions)
    return _journey_cache["sessions"]


def load_journeys() -> list:
    """All recorded sessions, oldest first."""
    with _journey_lock:
        return [dict(s) for s in _read_journeys()]


def add_journey_point(session_id: str, dominant: str, dims: dict) -> None:
    """Append one live result to a session (creates the session if new)."""
    from datetime import datetime
    import time

    with _journey_lock:
        sessions = _read_journeys()
        session = next((s for s in reversed(sessions) if s["id"] == session_id), None)
        now = time.time()
        if session is None:
            session = {
                "id": session_id,
                "start": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "start_ts": now,
                "points": [],
            }
            sessions.append(session)
            del sessions[:-MAX_SESSIONS]
        if len(session["points"]) < MAX_POINTS:
            session["points"].append({
                "t": round(now - session["start_ts"], 1),
                "dominant": dominant,
                "v": dims["valence"], "a": dims["arousal"], "d": dims["dominance"],
            })
        with open(JOURNEY_FILE, "w", encoding="utf-8") as f:
            json.dump(sessions, f)
        _journey_cache.update(mtime=os.path.getmtime(JOURNEY_FILE), sessions=sessions)


def clear_journeys() -> None:
    with _journey_lock:
        if os.path.exists(JOURNEY_FILE):
            os.remove(JOURNEY_FILE)
        _journey_cache.update(mtime=None, sessions=[])


# ─────────────────────────────────────────────
# Evaluation (accuracy test on labeled photos)
# ─────────────────────────────────────────────
EMOTION_ORDER = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]

# Folder / file names we accept for each emotion (lower-case)
LABEL_ALIASES = {
    "happy": "happy", "happiness": "happy", "joy": "happy", "smile": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry", "mad": "angry",
    "fear": "fear", "fearful": "fear", "afraid": "fear", "scared": "fear",
    "surprise": "surprise", "surprised": "surprise",
    "disgust": "disgust", "disgusted": "disgust",
    "neutral": "neutral", "calm": "neutral",
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _tokens(text: str) -> list:
    import re
    return [t for t in re.split(r"[^a-z]+", text.lower()) if t]


def label_from_path(path: str):
    """True emotion of a test photo, from its folder name or file name.
    'happy/img1.jpg', 'test/sad/01.png' and 'angry_ryan_02.jpg' all work."""
    parts = path.replace("\\", "/").split("/")
    for part in reversed(parts[:-1]):                      # folders, nearest first
        if part.lower() in LABEL_ALIASES:
            return LABEL_ALIASES[part.lower()]
    for tok in _tokens(os.path.splitext(parts[-1])[0]):     # then the file name
        if tok in LABEL_ALIASES:
            return LABEL_ALIASES[tok]
    return None


def condition_from_path(path: str, common_prefix: int = 0) -> str:
    """Optional test condition = a folder that is not an emotion name,
    e.g. 'dim/happy/1.jpg' -> 'dim'. Leading folders shared by every file are skipped."""
    folders = path.replace("\\", "/").split("/")[:-1][common_prefix:]
    others = [f for f in folders if f.lower() not in LABEL_ALIASES and not f.startswith(".")]
    return others[-1] if others else "all"


def common_folder_depth(paths: list) -> int:
    """How many leading folders every path shares (e.g. a zip's top folder)."""
    split = [p.replace("\\", "/").split("/")[:-1] for p in paths]
    if not split:
        return 0
    depth = 0
    for level in zip(*split):
        if len(set(level)) == 1 and level[0].lower() not in LABEL_ALIASES:
            depth += 1
        else:
            break
    return depth


def compute_metrics(results: list) -> dict:
    """results: [{'true': emotion, 'pred': emotion or None (no face), 'conf': float, 'condition': str}]"""
    evaluated = [r for r in results if r["pred"] is not None]
    n_eval = len(evaluated)
    correct = sum(1 for r in evaluated if r["pred"] == r["true"])

    # Confusion matrix: rows = true emotion, columns = predicted emotion
    matrix = {t: {p: 0 for p in EMOTION_ORDER} for t in EMOTION_ORDER}
    for r in evaluated:
        matrix[r["true"]][r["pred"]] += 1

    per_class = {}
    for e in EMOTION_ORDER:
        tp = matrix[e][e]
        fp = sum(matrix[t][e] for t in EMOTION_ORDER if t != e)
        fn = sum(matrix[e][p] for p in EMOTION_ORDER if p != e)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / support if support else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall else (0.0 if support else None))
        per_class[e] = {"support": support, "precision": precision, "recall": recall, "f1": f1,
                        "no_face": sum(1 for r in results if r["true"] == e and r["pred"] is None)}

    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    by_condition = {}
    for cond in sorted({r["condition"] for r in results}):
        rs = [r for r in results if r["condition"] == cond]
        ev = [r for r in rs if r["pred"] is not None]
        by_condition[cond] = {
            "n": len(rs),
            "detected": len(ev),
            "accuracy": (sum(1 for r in ev if r["pred"] == r["true"]) / len(ev)) if ev else None,
        }

    conf_ok = [r["conf"] for r in evaluated if r["pred"] == r["true"]]
    conf_bad = [r["conf"] for r in evaluated if r["pred"] != r["true"]]
    return {
        "n_total": len(results),
        "n_evaluated": n_eval,
        "n_no_face": len(results) - n_eval,
        "accuracy": correct / n_eval if n_eval else None,
        "strict_accuracy": correct / len(results) if results else None,   # no face counts as wrong
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "matrix": matrix,
        "per_class": per_class,
        "by_condition": by_condition,
        "avg_conf_correct": sum(conf_ok) / len(conf_ok) if conf_ok else None,
        "avg_conf_wrong": sum(conf_bad) / len(conf_bad) if conf_bad else None,
    }
