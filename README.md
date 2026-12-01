# Outside In · EmoSense AI

**From the outside of your face to the inside of your feelings.**

A facial emotion recognition web app for the *Introduction to AI* course at Yuan Ze University.
It reads 7 emotions from a live webcam or a photo, places every result on a dimensional
emotion map, explains which parts of the face the AI used, records how mood changes over
time, and measures its own accuracy.

---

## Quick start (Windows)

1. Install **Python 3** from the Microsoft Store.
2. Unzip this folder (for example to your Desktop).
3. Double-click **`setup.bat`** once. It installs everything (5–10 minutes, needs internet).
4. Double-click **`run.bat`**. The app opens at **http://localhost:8501**.

Every time after that, only `run.bat` is needed. Keep the black window open while using the app.
The first analysis downloads the AI model (about a minute, needs internet).

**Manual setup** (any OS):

```
python -m venv venv
venv\Scripts\activate          (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

---

## Use it online (iPad, phone, any computer)

The app can run for free on **Streamlit Community Cloud**, which gives it an `https://` link,
so the live webcam works on an iPad or phone too.

1. Go to **share.streamlit.io** and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `kryy0O/outside-in-emosense` · Branch: `main` · Main file: `app.py`.
4. Open **Advanced settings** and choose **Python 3.12**. Click **Deploy**.

The first start takes several minutes (installing TensorFlow). Online, every visitor's results
stay in their own browser session and are never shared.

---

## Features

| Page | What it does |
|---|---|
| 🏠 **Home** | Overview, latest result, emotion map of all saved results (2D valence–arousal or 3D PAD) |
| 🔍 **Analyze → Live webcam** | Real-time emotion (works on PC, iPad and phone), 7 confidence bars, moving dot on the emotion map, **AR emoji** that follows your face, **🔬 Explain** heatmap, **📌 Save moment**, **⏹ Stop** |
| 🔍 **Analyze → Upload** | Analyze a photo (auto-rotates phone photos), emotion map, and an **AI heatmap** explaining the decision |
| 🧭 **Mood Journey** | Every live session as a path through emotion space: mood over time, path on the map, time in each zone, CSV export |
| 📋 **History** | All saved results with scores, valence/arousal/dominance and zone, trend chart, CSV export |
| 🧪 **Evaluate** | Accuracy test on labeled photos: accuracy, macro F1, confusion matrix, per-emotion precision/recall/F1, accuracy by lighting/angle, dimension check, mistakes gallery, CSV export |
| 📖 **About** | Method, limitations, references (for the demo) |

---

## How it works

```
Camera / photo ─► OpenCV face detection ─► DeepFace CNN (48×48 grayscale, pre-trained on FER-2013)
               ─► 7 emotion probabilities ─► emotion map (valence · arousal · dominance)
               ─► dashboard, heatmap, mood journey, history, evaluation
```

**Files**

| File | Role |
|---|---|
| `app.py` | The website (Streamlit): all pages and charts |
| `engine.py` | AI engine: DeepFace emotion analysis and the occlusion heatmap |
| `live_component.py` | Live webcam panel (browser camera ↔ Python, Streamlit components v2) |
| `emotion_core.py` | Emotion-map math, evaluation metrics, saving history and journeys |
| `requirements.txt` | Python packages |
| `packages.txt` | System libraries for Streamlit Community Cloud |

The live webcam sends one frame at a time from the browser to Python and gets the result back,
so no second server or port is needed. Only the live panel refreshes for each frame.

Data files created on your PC: `emosense_history.json`, `emosense_journeys.json`
(numbers only, no photos). Online, nothing is written to disk.

### Dimensional emotion model

Each emotion has a fixed position (valence, arousal, dominance), approximately following
Russell & Mehrabian (1977). A result is the weighted average using DeepFace's probabilities:

```
valence = Σ pᵢ × vᵢ      (same for arousal and dominance)
```

Example: happy 60.7%, neutral 28.5%, sad 9.9% → 0.607×0.81 + 0.285×0 + 0.099×(−0.63) + … ≈ **+0.42**.

### Explainable AI: occlusion heatmap

The face is split into an 8×8 grid. Each patch is covered in turn with the face's average color and
the model is run again (65 runs). The bigger the drop in the predicted emotion's score, the more that
area mattered. Importance is summed into eyes & brows, nose & cheeks, and mouth & chin
(Zeiler & Fergus, 2014).

### Evaluation

Zip your test photos in folders named after the emotion:

```
test_photos.zip
├── happy/    01.jpg 02.jpg …
├── sad/
├── angry/
├── fear/
├── surprise/
├── disgust/
└── neutral/
```

Or name files like `happy_01.jpg`. To test lighting and angles, add condition folders:
`bright/happy/…`, `dim/happy/…`, `side/happy/…`. An empty template is in `test_photos/`.

Reported metrics: accuracy (faces found), strict accuracy (no face = wrong), macro F1,
per-emotion precision / recall / F1, confusion matrix, accuracy by condition, average confidence
when right vs wrong.

---

## Limitations

- Reads facial **expression**, not true inner feeling.
- Emotion-map positions are approximate; the mapping is a calculation, not a model trained on
  valence/arousal labels.
- Accuracy drops with poor lighting, side angles and occlusion; one face at a time.
- Training data can carry bias, so results are feedback, never diagnosis.
- Privacy: everything runs locally. Photos and webcam frames are not stored.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Terminal asks for **Email** | Press Enter (first run only) |
| *localhost refused to connect* | The app isn't running. Double-click `run.bat` and keep the window open |
| **ImportError** in the browser | Files are mixed versions. Download the whole project again (Code → Download ZIP) and replace all files |
| Camera blocked | Allow camera in Chrome's address bar, close other apps using the camera |
| "Live webcam needs a newer Streamlit" | Double-click `setup.bat` again (updates packages), then `run.bat` |
| Camera doesn't open on iPad/phone | Use the online `https://` link; browsers only allow cameras on secure pages |

---

## References

- Serengil, S. I., & Özpınar, A. (2021). HyperExtended LightFace: A facial attribute analysis framework.
  *7th International Conference on Engineering and Emerging Technologies (ICEET)*. doi:10.1109/ICEET53442.2021.9659697
- Goodfellow, I. J., et al. (2013). Challenges in representation learning: A report on three machine
  learning contests (FER-2013 dataset). *ICONIP 2013*.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology, 39*(6), 1161–1178.
- Russell, J. A., & Mehrabian, A. (1977). Evidence for a three-factor theory of emotions.
  *Journal of Research in Personality, 11*(3), 273–294.
- Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV 2014*.
- Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. *CVPR 2001*.

**Stack:** Python · Streamlit · DeepFace · TensorFlow · OpenCV · Plotly · Pandas
