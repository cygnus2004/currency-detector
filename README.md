# Universal Real-Time Currency Denomination Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Android MinSDK 24](https://img.shields.io/badge/Android-API%2024%2B%20(Kotlin)-3DDC84.svg)](android/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> [!IMPORTANT]
> **Counterfeit & Authenticity Disclaimer**: This application is an assistive aid designed for **currency denomination identification only**. It does **NOT** verify banknote authenticity, security features, watermarks, or detect counterfeit currency.

An offline, real-time assistive computer vision application designed for visually impaired users. It runs across **Desktop/Edge Python** (`detect.py`), a **Wi-Fi Mobile Web App** (`serve_mobile.py`), and a **Native Android App** (`android/` using CameraX + ONNX Runtime Mobile) to detect, verify, stabilize, and announce Indian Rupee banknotes (`₹10`, `₹20`, `₹50`, `₹100`, `₹200`, `₹500`, `₹2000`) with zero cloud dependency.

---

## 📊 Executive Summary & Key Numbers

| Metric | Measured Value | Notes |
|---|---|---|
| **Supported Classes** | **8 classes** | `INR_10`, `INR_20`, `INR_50`, `INR_100`, `INR_200`, `INR_500`, `INR_2000`, `unknown` |
| **Classifier Model Size** | **1.99 MB** (`2,089,708` bytes) | MobileNetV2 ($\alpha=0.35$) ONNX opset 13 (BatchNorm folded), **539,108 parameters** |
| **Localizer Fallback Model** | **12.26 MB** (`12,851,106` bytes) | YOLOv8 ONNX (`640×640` input), invoked only when geometric contour detector misses |
| **Android APK Size** | **74.36 MB** (`77,969,113` bytes) | Self-contained debug APK (`minSdk 24`, `targetSdk 35`, CameraX 1.4.1 + ORT 1.18.0) |
| **ONNX Conversion Fidelity** | `max_abs_diff = 8.96e-05` | Numerical parity vs. unfolded Keras NumPy reference forward pass |
| **Stage 2 Classifier Latency** | **3.78 ms** (**264.7 FPS**) | CPU inference (`224×224×3` RGB) via ONNX Runtime `CPUExecutionProvider` |
| **Full Fast-Path Latency** | **11.37 ms** (**88.0 FPS**) | Contour Localizer + Classifier + Numeral + Color + Fusion on 720p CPU frame |
| **Worst-Case Fallback Latency** | **137.23 ms** (**7.3 FPS**) | When no contour is found and `640×640` YOLO ONNX fallback runs on CPU |
| **Datasets Curated** | **10,448** raw / **10,533** cropped | `IndianCurrencyDataset` (`10,448`) & `new_classifier_data` (`8,429` train / `2,104` val) |
| **Unknown / Negative FAR** | **0.00%** (`0 / 104`) | On `new_classifier_data/val/unknown` (both raw classifier and fusion engine) |
| **Automated Test Suite** | **30 / 30 passing** | Across 9 unit & integration modules (`python run_tests.py`) |

---

## 🏗️ System Architecture

The application implements a **two-stage, multi-signal verification pipeline** across both the Python desktop/server runtime and the on-device Android app so that a single noisy model spike cannot trigger false announcements.

### 1. Python Desktop & Mobile-Server Pipeline (`detect.py` / `serve_mobile.py`)

```
Camera Frame (1280×720 BGR)
    │
    ▼
[Stage 1: Banknote Localizer] ──► Contour Fast-Path (6.96 ms) or YOLO ONNX Fallback (125.92 ms)
    │                             Extracts 4-corner perspective warp (256×128 canonical crop)
    ▼
[Stage 2: MobileNetV2 ONNX Classifier] (3.78 ms | 224×224 RGB normalized to [-1, 1])
    │
    ├───────────────────────────────┬───────────────────────────────┐
    ▼                               ▼                               ▼
[Verifier A: Numeral Reader]  [Verifier B: ORB Matcher]    [Verifier C: HSV Color Verifier]
(0.32 ms | Corner/Center OCR) (0.00 ms when refs absent)   (0.31 ms | Median HSV Signature)
    │                               │                               │
    └───────────────────────────────┴───────────────────────────────┘
                                    ▼
                        [Decision Fusion Engine] (0.005 ms)
         Weighted M-of-N Consensus (0.50 Clf + 0.25 Col + 0.15 Num + 0.10 Mat)
           Bypass if Conf ≥ 0.93 | Confirm if Score ≥ 0.72 & Verifier Agrees
                                    │
                                    ▼
                        [Temporal 3-of-5 Stabilizer]
              Rolling 5-Frame Window, Multi-Note Conflict Detection
                                    │
                                    ▼
                    [Offline Non-Blocking TTS Thread]
           Windows SAPI5 / pyttsx3 / espeak / piper (EN & HI, 3.0s Cooldown)
```

### 2. On-Device Android Pipeline (`CurrencyAnalyzer.kt` + `CurrencyStabilizer.kt`)

Because the Android app classifies directly from the live CameraX preview without running the 12.26 MB YOLO localizer, [`CurrencyAnalyzer`](android/app/src/main/java/com/currency/detector/CurrencyAnalyzer.kt) enforces a **4-gate verification pipeline** inside a visible **2:1 yellow viewfinder guide box** ([activity_main.xml](android/app/src/main/res/layout/activity_main.xml)) before any frame enters the temporal buffer:

1. **Gate 1 — Spatial Texture, Lighting & 4-Quadrant Detail**:
   * Rejects dark/glare frames (`meanLuma` outside `[32, 240]`) and uniform surfaces (`stdLuma < 16`).
   * Requires overall gradient density `avgEdge >= 10.0` AND every 2×2 quadrant (`112×112`) `>= 4.5` to filter blank walls, skin, and single-edge shadows.
2. **Gate 2 — High-Confidence, Margin & Non-Unknown Guard**:
   * Rejects `unknown` labels and requires `topConf >= 0.88`, margin over 2nd class `>= 0.60`, and `P(unknown) <= 0.05`.
3. **Gate 3 — Multi-Scale Inner 80% Crop Consistency**:
   * Re-runs `classifier.onnx` on an inset 80% inner crop and requires the exact same denomination at `>= 0.75` confidence (eliminating single-scale background hallucinations).
   * Automatically checks `90°` vertical orientation if horizontal orientation does not pass.
4. **Gate 4 — HSV Color Contradiction Guard**:
   * Computes O(N) zero-allocation histogram median HSV on the central 50% crop and blocks impossible color matches (e.g., grey surfaces firing `₹20` or dark/blue scenes firing `₹200`).
5. **Temporal Anti-Chatter Stabilizer (`CurrencyStabilizer.kt`)**:
   * Enforces **5-of-7 frame consensus**, a **1,500 ms** minimum switch interval between different denominations, a **3,500 ms** repeat cooldown for the same note, and **5 empty frames** before state reset.

---

## 📈 Performance, Latency & Evaluation Results

### 1. CPU Efficiency Breakdown (Measured via `onnxruntime` on CPU)

| Pipeline Stage | Average Latency (ms) | Share of Fast-Path | Throughput |
|---|---|---|---|
| **Stage 1: Contour Localizer + Perspective Warp** | `6.96 ms` | `61.2%` | `143.7 FPS` |
| **Stage 2: MobileNetV2 ONNX (`224×224` RGB)** | `3.78 ms` | `33.2%` | `264.7 FPS` |
| **Verifier A: Offline Numeral Reader** | `0.32 ms` | `2.8%` | — |
| **Verifier C: HSV Color Fingerprint Verifier** | `0.31 ms` | `2.7%` | — |
| **Verifier B: ORB Feature Matcher** | `0.00 ms` *(bypassed without refs)* | `0.0%` | — |
| **Decision Fusion Engine** | `0.0054 ms` | `<0.1%` | — |
| **Total Fast-Path End-to-End Pipeline** | **`11.37 ms`** | **100%** | **`88.0 FPS`** |
| *Stage 1 Fallback: YOLOv8n (`640×640` ONNX)* | *`125.92 ms`* | — | *`7.3 FPS` total* |

### 2. Dataset Breakdown

| Dataset | Purpose | Total Images | Per-Class Distribution |
|---|---|---|---|
| **`IndianCurrencyDataset/`** | Raw full-scene dataset | **10,448** | `Rs.10`: 1,257 · `Rs.20`: 1,437 · `Rs.50`: 1,429 · `Rs.100`: 1,835 · `Rs.200`: 1,599 · `Rs.500`: 1,388 · `Rs.2000`: 1,503 |
| **`dataset/new_classifier_data/train`** | Cropped training set | **8,429** | `INR_10`: 1,006 · `INR_20`: 1,150 · `INR_50`: 1,144 · `INR_100`: 1,200 · `INR_200`: 1,200 · `INR_500`: 1,111 · `INR_2000`: 1,200 · `unknown`: 418 |
| **`dataset/new_classifier_data/val`** | Cropped validation set | **2,104** | `INR_10`: 251 · `INR_20`: 287 · `INR_50`: 285 · `INR_100`: 300 · `INR_200`: 300 · `INR_500`: 277 · `INR_2000`: 300 · `unknown`: 104 |

### 3. Validation Results on `dataset/new_classifier_data/val` (`n = 2,104`)

Evaluated end-to-end with `ColorIndependentClassifier` (`224×224` RGB `[-1, 1]`) + `ColorVerifier` + `OfflineNumeralReader` + `DecisionFusionEngine`:

| Class | Samples | Raw Classifier Acc | Fused Pipeline Acc | Precision When Spoken | Abstained (Rejected) |
|---|---|---|---|---|---|
| **`INR_10`** | 251 | `70.5%` | `70.5%` | `78.0%` | 24 |
| **`INR_20`** | 287 | `21.3%` | `21.3%` | `24.6%` | 39 |
| **`INR_50`** | 285 | `62.8%` | `62.8%` | `73.4%` | 41 |
| **`INR_100`** | 300 | `71.3%` | `70.0%` | `76.9%` | 27 |
| **`INR_200`** | 300 | `95.3%` | `95.0%` | `96.3%` | 4 |
| **`INR_500`** | 277 | `83.8%` | `83.0%` | `88.1%` | 16 |
| **`INR_2000`** | 300 | `85.3%` | `81.0%` | `87.4%` | 22 |
| **Overall Notes** | **2,000** | **`70.25%`** | **`69.25%`** | **`75.81%`** *(91.35% coverage)* | **173** |
| **`unknown`** | **104** | **100% rejected (`0.00%` FAR)** | **100% rejected (`0.00%` FAR)** | — | **104 / 104** |

> **Key Insights from Benchmarking**:
> * **RGB vs. Grayscale Impact**: Because the active ONNX classifier was exported from an RGB-trained Teachable Machine MobileNetV2 model, switching preprocessing from grayscale+CLAHE (`32.5%` on a 120-image subset) to RGB `[-1, 1]` scaling (`80.0%` on the same subset) boosted recognition by **+47.5 percentage points**.
> * **Abstention Improves Precision**: `DecisionFusionEngine` abstained on `173` uncertain/conflicting notes (`8.65%`), raising spoken precision from `70.25%` to **`75.81%`**.
> * **Known Domain Gap**: `dataset/new_classifier_data/val` contains 2:1 grayscale/color-augmented crops (particularly affecting `INR_20`), whereas the Teachable Machine model was trained on `224×224` color frames. On synthetic clutter patterns (checkerboards, wood stripes, gray noise, dark rooms) that triggered `0.81–0.94` raw softmax spikes, the Android 4-gate pipeline rejected **100% (4/4)** of distractors.

---

## ⚙️ Configuration Parameters Reference (`config.yaml` & Android)

| Component | Parameter | Python Default | Android Default |
|---|---|---|---|
| **Classifier** | Input Resolution / Scaling | `224×224` RGB, `[-1.0, 1.0]` | `224×224` RGB, `[-1.0, 1.0]` |
| **Classifier** | Confidence / Margin Gate | `conf ≥ 0.65`, `margin ≥ 0.20` | `conf ≥ 0.88`, `margin ≥ 0.60`, `unk ≤ 0.05` |
| **Fusion Engine** | Signal Weights | `0.50 Clf / 0.25 Col / 0.15 Num / 0.10 Mat` | Multi-crop (`≥0.75`) + HSV + Texture |
| **Fusion Engine** | High-Conf Bypass / Min Conf | `0.93` bypass / `0.72` min | Both primary & 80% inner crop required |
| **Stabilizer** | Rolling Window Consensus | `3-of-5` frames (`min_conf = 0.72`) | **`5-of-7` frames** |
| **TTS Engine** | Cooldowns & Switch Gap | `3.0 s` repeat / `1.8 s` min interval | `3.5 s` repeat / `1.5 s` switch gap |

---

## 📁 Repository Layout

```
currency-detector/
├── detect.py                          # Real-time multi-stage desktop pipeline & CLI
├── detector.py                        # Stage 1: Contour & YOLOv8 localizer + 4-corner warp
├── classifier.py                      # Stage 2: MobileNetV2 ONNX classifier (RGB [-1,1] & grayscale modes)
├── numeral_reader.py                  # Verifier A: Offline printed digit OCR / contour reader
├── feature_matcher.py                 # Verifier B: ORB keypoint & RANSAC homography matcher
├── color_verifier.py                  # Verifier C: HSV banknote color fingerprint verifier
├── fusion.py                          # Multi-signal weighted M-of-N decision fusion & gating
├── stabilizer.py                      # Temporal 3-of-5 consensus & conflict detector
├── tts_engine.py                      # Non-blocking threaded TTS (SAPI5 / pyttsx3 / espeak / piper)
├── registry.py                        # Declarative multi-currency YAML loader
├── serve_mobile.py                    # Local HTTP server for mobile web app & APK download
├── evaluate.py                        # Accuracy, corruption robustness & latency harness
├── evaluate_benchmark.py              # Precision/Recall/Confusion-Matrix analyzer for Android CSV logs
├── run_tests.py                       # Self-contained 30-test suite runner
├── config.yaml                        # Master configuration
├── currencies/                        # Declarative currency specs (inr.yaml, usd.yaml, eur.yaml, gbp.yaml)
├── scripts/
│   ├── convert_tfjs_to_onnx.py        # Pure-Python Teachable Machine TFJS -> ONNX opset-13 converter
│   ├── make_single_class_labels.py    # Converts multi-class YOLO labels to single-class
│   └── make_classifier_dataset.py     # Generates 256×128 banknote crops
├── models/
│   ├── classifier.onnx                # Active MobileNetV2 classifier (1.99 MB)
│   ├── classes.json                   # Canonical index-to-label mapping (8 classes)
│   └── localizer.onnx                 # YOLOv8 fallback localizer (12.26 MB)
├── android/                           # Native Kotlin Android app (CameraX + ONNX Runtime Mobile)
│   ├── build_apk.bat                  # One-click debug APK build script
│   └── app/src/main/
│       ├── assets/                    # Bundled classifier.onnx & classes.json
│       └── java/com/currency/detector/
│           ├── MainActivity.kt        # CameraX, TTS, haptic, & field-benchmark CSV logger
│           ├── CurrencyAnalyzer.kt    # 4-gate on-device ONNX analyzer
│           └── CurrencyStabilizer.kt  # 5-of-7 anti-chatter stabilizer
└── tests/                             # 30 unit & integration tests across 9 modules
```

---

## 🚀 Quick Start

### 1. Python Desktop Environment
```bash
python -m pip install -r requirements.txt

# Run live camera assistant with debug HUD
python detect.py --live-debug

# Interactive keyboard demo (no camera/weights needed)
python detect.py --demo

# Headless audio-only mode or Hindi voice feedback
python detect.py --headless --language hi
```

### 2. Mobile Web Server & Android APK
```bash
# Start Wi-Fi mobile server (port 8000) + /download-apk endpoint
python serve_mobile.py

# Or build the Android APK directly
android\build_apk.bat
# Output: android\app\build\outputs\apk\debug\app-debug.apk
```
Inside the Android app, tap **Test Mode** to log ground-truth vs. predicted detections across angles, export `benchmark_log.csv`, and generate a precision/recall/confusion-matrix report with:
```bash
python evaluate_benchmark.py benchmark_log.csv
```

### 3. Converting a New Teachable Machine Model
```bash
python scripts/convert_tfjs_to_onnx.py --input tm-my-image-model.zip --onnx-out models/classifier.onnx --classes-out models/classes.json
```
*(Remember to also copy `models/classifier.onnx` and `models/classes.json` into `android/app/src/main/assets/` and rebuild the APK.)*

### 4. Running Tests
```bash
python run_tests.py
```
