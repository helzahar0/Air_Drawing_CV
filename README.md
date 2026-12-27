# AirScribe ✨

Draw with your mouse, or in the air with your finger in front of a webcam, and AirScribe recognizes the **digit (0–9)**.

## Features
- **Web app (Streamlit):** freehand drawing, eraser, colors, brush size, image upload, text sticker, PNG export and digit prediction.
- **Air Drawing Studio (desktop):** webcam hand tracking with MediaPipe, with Normal, Neon Glow, Rainbow and Mirror modes.
- **Image processing pipeline:** HOG, skeletonization, chain code, shape number and zoning features, classified with an SVM.

## Quick start (Windows)
Double-click `run.bat`. It sets up Python and the libraries on the first run (internet required), then opens the camera.

## Manual setup (Python 3.11)
```
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements-desktop.txt
python air_drawing_features.py   # camera studio
streamlit run app.py             # web app
```

## Hand gestures
| Fingers (thumb not counted) | Action |
|---|---|
| Index finger | Draw |
| Fist or 2 fingers | Pen up |
| 3 fingers | Predict |
| 4 fingers / open palm (hold 1 s) | Clear |

**Keys:** `E` mode, `M` color, `X` clear, `+/-` brush size, `F` flip camera, `D` tracking view, `Q` quit. `B` / `C` set or clear the background (used only in the basic fallback tracking).

## Deployment (Streamlit Community Cloud)
Create an app from this repository with `app.py` as the main file and Python 3.11. It installs `requirements.txt`.

Turn on **Camera Mode** for live air drawing. Hand tracking runs in your browser (allow camera access).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Web interface |
| `web_camera/index.html` | In-browser air drawing |
| `air_drawing_features.py` | Camera drawing studio |
| `hand_tracker.py` | MediaPipe hand tracking with classical fallback |
| `hand_segmentation.py` | Skin and background segmentation |
| `fingertip_gesture.py` | Fingertip detection and finger counting |
| `role4_drawing_engine.py` | 28×28 preprocessing and HOG |
| `role5_feature_extraction.py` | Skeleton, chain code and zoning |
| `role6_model_training3.py` | Model comparison and evaluation |
| `train_model.py` | Trains the default SVM model |
| `model_loader.py` | Loads or trains the model |

## Training on your own data
Put images in `data/0` … `data/9`, then run:
```
python role6_model_training3.py --data_dir data --out_dir results
```
