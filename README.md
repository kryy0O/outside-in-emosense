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
3. Double-click **`setup.bat`** once. It installs everything (a few minutes, needs internet).
4. Double-click **`run.bat`**. The app opens at **http://localhost:8501**.

Every time after that, only `run.bat` is needed. Keep the black window open while using the app.
The first analysis downloads the AI models (about 90 MB, needs internet).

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

The first start takes a few minutes (installing packages). Online, every visitor's results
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
Camera / photo ─► YuNet face detector (biggest face)
               ─► 3 CNNs vote (EfficientNet-B0 + EfficientNet-B2 on AffectNet, Microsoft FER+),
                  on the face and its mirror image
               ─► 7 emotion probabilities (+ the network's own valence/arousal)
               ─► emotion map (valence · arousal · dominance)
               ─► dashboard, heatmap, mood journey, history, evaluation
```

The original pipeline (OpenCV Haar cascade + DeepFace CNN trained on 48×48 grayscale FER-2013
faces) is still available in the sidebar under **AI model**, so both can be compared.

**Files**

| File | Role |
|---|---|
| `app.py` | The website (Streamlit): all pages and charts |
| `engine.py` | AI engine: face detection, both emotion models (improved + original) and the occlusion heatmap |
| `live_component.py` | Live webcam panel (browser camera ↔ Python, Streamlit components v2) |
| `emotion_core.py` | Emotion-map math, evaluation metrics, saving history and journeys |
| `requirements.txt` | Python packages |
| `packages.txt` | System libraries for Streamlit Community Cloud |

The live webcam sends one frame at a time from the browser to Python and gets the result back,
so no second server or port is needed. Only the live panel refreshes for each frame.

Data files created on your PC: `emosense_history.json`, `emosense_journeys.json`
(numbers only, no photos). Online, nothing is written to disk.

### Accuracy upgrade (measured)

We tested every candidate on public test sets that none of the models was trained on:
RAF-DB basic test set (3,068 real colour photos) and FER-2013 PrivateTest (3,589 grayscale faces).

| Model | RAF-DB accuracy | RAF-DB balanced | RAF-DB macro F1 | FER-2013 accuracy |
|---|---|---|---|---|
| Original · DeepFace CNN (FER-2013) | 51.0% | 34.9% | 33.8% | 55.8% |
| FER+ CNN (Microsoft) | 66.7% | 47.4% | 48.7% | 56.8% |
| EfficientNet-B0 (AffectNet) | 73.7% | 66.3% | 60.3% | 57.4% |
| EfficientNet-B2 (AffectNet) | 74.9% | 66.8% | 61.8% | 57.4% |
| **Improved · all 3 voting + mirror** | **78.3%** | **67.7%** | **65.2%** | **62.2%** |

*Balanced* = average of the per-emotion recalls, so rare emotions (fear, disgust) count as much as happy.

Whole pipeline (face detection + emotion) on 800 RAF-DB test faces placed inside a bigger frame, like a
webcam shot. *Hard* = dim (45% brightness), small (120 px), tilted 15° and noisy.

| Test | AI | Faces found | Right overall |
|---|---|---|---|
| Normal frame | Original (Haar + DeepFace) | 63.1% | 35.6% |
| Normal frame | **Improved** | **96.1%** | **73.4%** |
| Hard frame | Original (Haar + DeepFace) | 39.4% | 20.2% |
| Hard frame | **Improved** | **66.5%** | **45.2%** |
The original model found only 3% of disgust and 21% of surprise photos in RAF-DB.

Other improvements: YuNet face detector instead of the Haar cascade (finds dim, small and tilted faces),
biggest face chosen when several people are in view, and a moving
average over webcam frames so the live label doesn't flicker. Everything runs on ONNX Runtime
instead of TensorFlow, which uses far less memory.

### Dimensional emotion model

Each emotion has a fixed position (valence, arousal, dominance), approximately following
Russell & Mehrabian (1977). A result is the weighted average using the model's probabilities:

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
| OpenCV / `cv2` error after updating | Double-click `setup.bat` again (it replaces the old OpenCV package) |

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
- Savchenko, A. V., Savchenko, L. V., & Makarov, I. (2022). Classifying emotions and engagement in online learning
  based on a single facial expression recognition neural network. *IEEE Transactions on Affective Computing*.
- Mollahosseini, A., Hasani, B., & Mahoor, M. H. (2017). AffectNet: A database for facial expression, valence,
  and arousal computing in the wild. *IEEE Transactions on Affective Computing, 10*(1), 18–31.
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*.
- Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. *Machine Intelligence Research, 20*(5), 656–665.
- Barsoum, E., Zhang, C., Canton Ferrer, C., & Zhang, Z. (2016). Training deep networks for facial expression
  recognition with crowd-sourced label distribution (FER+). *ICMI 2016*.
- Li, S., Deng, W., & Du, J. (2017). Reliable crowdsourcing and deep locality-preserving learning for expression
  recognition in the wild (RAF-DB). *CVPR 2017*.

**Stack:** Python · Streamlit · DeepFace · ONNX Runtime · OpenCV · Plotly · Pandas
