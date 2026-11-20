# Universal Real-Time Currency Denomination Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform: Linux | Windows | macOS | Raspberry Pi](https://img.shields.io/badge/Platform-Linux%20|%20Windows%20|%20macOS%20|%20RPi-orange.svg)]()

> [!IMPORTANT]
> **Counterfeit & Authenticity Disclaimer**: This application is an assistive aid designed for **currency denomination identification only**. It does **NOT** verify banknote authenticity, security features, watermarks, or detect counterfeit currency.

A high-speed, fully offline assistive computer vision application designed for visually impaired individuals. Runs real-time vision on standard webcam feeds or portable camera modules to detect, recognize, and vocalize banknotes with low latency, robust color invariance, and zero cloud dependency.

---

## 🌟 Architecture & Color-Independent Pipeline

Earlier single-stage approaches relied heavily on color histograms, leading to severe failure modes under warm/cool indoor lighting, camera white balance drift, and false triggers (such as detecting skin tones or bare hands as ₹20).

The system features a **two-stage, multi-signal, color-independent pipeline**:

```
Webcam Frame (Color or Grayscale)
    │
    ▼
[Stage 1: Banknote Localizer] ───► 4-Corner Detection & Perspective Rectification (256x128)
(Single-Class YOLOv8n/v11n ONNX)                 │
                                                ▼
                                    [Stage 2: Color-Agnostic Classifier] (MobileNetV3 Grayscale)
                                                │ (Probability Distribution)
    ┌───────────────────────────────────────────┴───────────────────────────────────────────┐
    ▼                                                                                       ▼
[Verifier A: Offline Numeral Reader]                                        [Verifier B: Structural Matcher]
(RapidOCR / Digit Contour Whitelist)                                         (ORB / SIFT Keypoint Inliers)
    │                                                                                       │
    └───────────────────────────────────────────┬───────────────────────────────────────────┘
                                                ▼
                                    [Decision Fusion Engine]
                        (Weighted Composite Score & Gating Logic)
                                                │
                                                ▼
                                    [Temporal 3/5 Stabilizer]
                                (Multi-Note Conflict & Cooldown)
                                                │
                                                ▼
                                    [Offline Non-Blocking TTS]
                               (SAPI5 / pyttsx3 / espeak / piper)
```

1. **Stage 1: Banknote Localizer (`detector.py`)**
   - High-throughput single-class (`banknote`) YOLOv8n / YOLOv11n ONNX engine.
   - Extracts bounding boxes and extracts 4-corner perspective unwarping to produce canonical upright 256×128 banknote crops.
   - Fallback contour-based quadrilateral detector when ONNX localizer model is absent.

2. **Stage 2: Color-Agnostic Classifier (`classifier.py`)**
   - MobileNetV3-Small neural network trained strictly on grayscale crops replicated across 3 channels.
   - Completely immune to lighting temperature and skin-color confusion.
   - Outputs canonical label format: `<CURRENCY>_<DENOM>` (e.g. `INR_500`) + `unknown`.

3. **Verifier A: Offline Numeral Reader (`numeral_reader.py`)**
   - Scans canonical denomination corner and center regions for printed digits.
   - Restricted to valid denomination digit whitelists in both 0° and 180° orientations.

4. **Verifier B: Structural Feature Matcher (`feature_matcher.py`)**
   - Evaluates ORB keypoints and homography inlier ratios against local reference crops (`references/<CURRENCY>/<DENOM>/`).
   - Degrades gracefully if no reference images are configured.

5. **Decision Fusion Engine (`fusion.py`)**
   - Combines classifier, numeral reader, and structural matcher signals.
   - High-confidence bypass (>=88%) or requires verifier agreement.
   - Rate-limited "Unable to read note, please try again" prompt on persistent verifier conflict.

6. **Temporal 3-of-5 Stabilizer (`stabilizer.py`)**
   - Enforces a 5-frame rolling consensus window across `CURRENCY_DENOM` tokens.
   - Detects multiple competing stable notes and issues conflict alert (*"Multiple notes detected, please show one note at a time"*).

7. **Multi-Currency Registry (`registry.py`, `currencies/`)**
   - Data-driven declarative YAML configuration for any currency (`inr.yaml`, `usd.yaml`, `eur.yaml`, `gbp.yaml`).
   - Add new currencies by adding data without code modifications.

---

## 📁 Repository Layout

```
currency-detector/
├── detect.py                 # Real-time multi-stage video pipeline & CLI
├── detector.py               # Stage 1: Single-class banknote localizer & perspective unwarper
├── classifier.py             # Stage 2: Color-independent MobileNetV3 classifier
├── numeral_reader.py         # Offline numeral OCR & contour digit reader
├── feature_matcher.py        # ORB/SIFT structural keypoint verifier
├── fusion.py                 # Multi-signal decision fusion & gating
├── stabilizer.py             # Temporal 3-of-5 consensus stabilizer
├── tts_engine.py             # Threaded non-blocking TTS engine
├── registry.py               # Declarative multi-currency registry
├── utils.py                  # Letterboxing, HUD overlay, live debug telemetry
├── evaluate.py               # Robustness, color-invariance & latency test harness
├── config.yaml               # Application configuration
├── requirements.txt          # Python dependencies
├── run_tests.py              # Self-contained test suite runner
├── TRAINING.md               # Complete model training & multi-currency guide
├── currencies/               # Currency YAML definitions
│   ├── inr.yaml
│   ├── usd.yaml
│   ├── eur.yaml
│   └── gbp.yaml
├── references/               # Optional reference crops for structural matcher
│   ├── INR/
│   ├── USD/
│   ├── EUR/
│   └── GBP/
├── scripts/
│   ├── make_single_class_labels.py   # Converts YOLO annotations to class 0
│   └── make_classifier_dataset.py     # Crops notes to 256x128 for classifier
├── tests/                    # 29 unit and integration tests
└── models/                   # Directory for ONNX models
```

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/your-username/currency-detector.git
cd currency-detector

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux / macOS

# Install dependencies
python -m pip install -r requirements.txt
```

### 2. Run Interactive Simulation / Demo Mode
You can immediately test the full audio, fusion, stabilizer, and visual pipeline without physical camera or ONNX weights:
```bash
python detect.py --demo
```
Press `1`-`6` on your keyboard to simulate presenting ₹10, ₹20, ₹50, ₹100, ₹200, ₹500 notes, or `m` to simulate multi-note conflict!

### 3. Run Live Video Assistant
```bash
# Standard camera mode (default camera 0, active currency INR)
python detect.py

# With live debug telemetry HUD showing Stage 1, Stage 2, OCR, and Fusion state:
python detect.py --live-debug

# Headless audio-only mode (ideal for Raspberry Pi or wearable devices):
python detect.py --headless

# Hindi voice feedback:
python detect.py --language hi

# Multi-currency mode:
python detect.py --currencies INR,USD
```

---

## ⚙️ Command-Line Reference

| Flag | Description | Default |
|---|---|---|
| `--demo` | Launch interactive keyboard simulation mode | Disabled |
| `--live-debug` | Display detailed multi-stage telemetry HUD | Disabled |
| `--currencies CODE` | Comma-separated active currencies (e.g. `INR`, `INR,USD`) | `INR` |
| `--localizer PATH` | Path to Stage 1 localizer ONNX model | `models/localizer.onnx` |
| `--classifier PATH` | Path to Stage 2 classifier ONNX model | `models/classifier.onnx` |
| `--camera INDEX` | Camera device index | `0` |
| `--show` / `--headless` | Graphical window vs voice-only mode | Show |
| `--language {en,hi}` | Speech language dialect | `en` |
| `--tts-backend` | Audio engine (`pyttsx3`, `espeak`, `piper`, `dummy`) | Auto |
| `--cooldown SEC` | Minimum cooldown between repeating same note | `3.0` |
| `--conf FLOAT` | Minimum decision fusion confidence threshold | `0.68` |

---

## 🧪 Testing & Evaluation

### Run Self-Contained Test Suite
Execute the 29-test comprehensive test suite verifying color-invariance, temporal stabilization, fusion gating, and registry parsing:
```bash
python run_tests.py
```

### Run Robustness & Latency Evaluation Harness
Evaluate the pipeline against synthetic color corruptions (sepia, grayscale, extreme HSV jitter, white balance shifts), spatial corruptions (rotations, partial occlusions, blur), negative controls (hands, surfaces), and benchmark inference latency:
```bash
python evaluate.py --out evaluation_report.json
```

---

## 📚 Model Training & Multi-Currency Expansion

Consult [`TRAINING.md`](TRAINING.md) for full instructions on:
1. Training the Stage 1 Single-Class Banknote Localizer on YOLOv8n/YOLOv11n.
2. Cropping and training the Stage 2 Grayscale MobileNetV3-Small Classifier.
3. Using the free 1-click Google Colab notebook (`train_on_colab.ipynb`).
4. Adding new currencies (USD, EUR, GBP, JPY) purely through data and YAML definitions.
