# Currency Model Training, Optimization & Multi-Currency Expansion Guide

This guide details the complete workflow for training the two-stage color-independent currency detection pipeline, preparing datasets, exporting and quantizing models to ONNX, and extending the system to support any global currency via declarative data configurations.

---

## 🏗️ 1. Pipeline Overview

The detection system separates **localization** from **classification** to ensure that lighting variations, skin tones, and camera color profiles cannot fool the model:

```
[Webcam Frame]
       │
       ▼
[Stage 1: Localizer] (Single-class 'banknote' YOLOv8n/v11n)
       │  Outputs: Bounding box + 4-corner perspective unwarp
       ▼
[Banknote Crop] (256x128 canonical rectangle)
       │
       ▼
[Stage 2: Classifier] (Grayscale MobileNetV3-Small)
       │  Input: 256x128 Grayscale replicated to 3 channels
       ▼
[Class: <CURRENCY>_<DENOM>] (e.g. INR_500, USD_20, EUR_50, unknown)
```

---

## 📦 2. Stage 1: Single-Class Banknote Localizer

The Stage 1 detector detects any banknote as a generic `banknote` object (class 0) regardless of currency or denomination.

### 2.1 Convert Existing YOLO Labels to Single-Class
If you have multi-class YOLO annotations (e.g. classes 0–5 for ₹10–₹500), convert all bounding boxes to class 0 using the provided utility:

```bash
python scripts/make_single_class_labels.py \
    --input dataset/yolo_dataset \
    --output dataset/yolo_single_class
```

This creates a dataset configured with:
```yaml
# dataset/yolo_single_class/data.yaml
nc: 1
names: ['banknote']
```

### 2.2 Train YOLOv8n / YOLOv11n Localizer
Train using the Ultralytics CLI on a machine with GPU (or via Google Colab):

```bash
yolo detect train \
    data=dataset/yolo_single_class/data.yaml \
    model=yolo11n.pt \
    epochs=80 \
    imgsz=640 \
    batch=32 \
    patience=15 \
    degrees=15.0 \
    perspective=0.0005 \
    mosaic=1.0 \
    device=0
```

### 2.3 Export to ONNX
Export the trained weights to ONNX format with graph simplification:

```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 simplify=True
cp runs/detect/train/weights/best.onnx models/localizer.onnx
```

---

## 🎨 3. Stage 2: Color-Independent Classifier

The Stage 2 classifier takes a rectified 256×128 note crop, converts it to grayscale, and predicts `<CURRENCY>_<DENOM>` along with an `unknown` class for background or non-currency objects.

### 3.1 Generate Classifier Crops
Crop notes from the dataset using ground-truth bounding boxes with a 5% margin to preserve edges:

```bash
python scripts/make_classifier_dataset.py \
    --images dataset/yolo_dataset/images \
    --labels dataset/yolo_dataset/labels \
    --output dataset/classifier_data \
    --currency INR
```

This automatically generates directory structures with normalized 256×128 images:
```
dataset/classifier_data/
├── train/
│   ├── INR_10/
│   ├── INR_20/
│   ├── INR_50/
│   ├── INR_100/
│   ├── INR_200/
│   ├── INR_500/
│   └── unknown/
└── val/
    ├── ...
```

### 3.2 PyTorch Classifier Training (`train_classifier.py`)
The training script applies strong color-destroying augmentations to ensure the model learns geometric textures, engravings, and structural motifs:
- **Random Grayscale**: p >= 0.5
- **Aggressive HSV Jitter**: Hue (0.4), Saturation (0.8), Brightness (0.6)
- **Channel Shuffling**: Simulates white balance and sensor color distortion
- **CLAHE Augmentation**: Simulates varying indoor lighting conditions
- **Spatial Augmentations**: Random rotations (±15°), perspective transforms, partial occlusions, and simulated folds.

Run training:
```bash
python train_classifier.py \
    --data dataset/classifier_data \
    --epochs 60 \
    --batch-size 64 \
    --lr 0.001 \
    --img-size 256 128 \
    --output models/classifier.onnx \
    --quantize
```

---

## ☁️ 4. Google Colab 1-Click Training Notebook

If training locally is blocked by system policies or GPU unavailability, use `train_on_colab.ipynb`:

1. Open [Google Colab](https://colab.research.google.com/) and upload `train_on_colab.ipynb`.
2. Connect to a free T4 GPU runtime (**Runtime → Change runtime type → T4 GPU**).
3. Zip and upload your dataset, or let the notebook download open banknote benchmarks.
4. Execute all cells:
   - Cell 1: Environment and GPU setup.
   - Cell 2: Dataset conversion and single-class label generation.
   - Cell 3: Stage 1 YOLOv11n localizer training and ONNX export.
   - Cell 4: Stage 2 crop dataset generation.
   - Cell 5: Stage 2 MobileNetV3-Small classifier training with color-destroying augmentations.
   - Cell 6: INT8 dynamic quantization and validation.
   - Cell 7: Download `trained_models.zip` containing `localizer.onnx` and `classifier.onnx`.
5. Place the exported files into `models/localizer.onnx` and `models/classifier.onnx`.

---

## 🌐 5. Adding New Currencies (Data-Driven Expansion)

To support a new currency (e.g. US Dollar `USD`, Euro `EUR`, British Pound `GBP`), no code changes are required. Simply provide data and registry definitions:

### Step 1: Collect Banknote Images
Collect images of the target currency banknotes (obverse and reverse) in varied orientations.

### Step 2: Crop and Label Training Data
Extract 256×128 crops and place them into folders matching the format `<CURRENCY>_<DENOM>`:
```
dataset/classifier_data/train/USD_1/
dataset/classifier_data/train/USD_5/
dataset/classifier_data/train/USD_10/
dataset/classifier_data/train/USD_20/
dataset/classifier_data/train/USD_50/
dataset/classifier_data/train/USD_100/
```

### Step 3: Add Reference Images for Structural Matcher
Provide clean front and back reference images in `references/<CURRENCY>/<DENOM>/`:
```
references/USD/20/
├── front.jpg
└── back.jpg
```

### Step 4: Configure Currency YAML Definition
Create or edit `currencies/<code_lower>.yaml` (e.g. `currencies/usd.yaml`):

```yaml
currency:
  code: USD
  symbol: "$"
  name: United States Dollar
  denominations:
    - "1"
    - "2"
    - "5"
    - "10"
    - "20"
    - "50"
    - "100"
  aspect_ratio_range: [2.2, 2.5]
  issuer_keywords:
    - "FEDERAL RESERVE NOTE"
    - "UNITED STATES OF AMERICA"
  phrases:
    en:
      "1": "One dollar"
      "5": "Five dollars"
      "10": "Ten dollars"
      "20": "Twenty dollars"
      "50": "Fifty dollars"
      "100": "One hundred dollars"
    hi:
      "1": "एक डॉलर"
      "5": "पांच डॉलर"
      "10": "दस डॉलर"
      "20": "बीस डॉलर"
      "50": "पचास डॉलर"
      "100": "सौ डॉलर"
```

### Step 5: Retrain Classifier & Run
Retrain the Stage 2 classifier on the combined multi-currency dataset. Launch with active currencies enabled:
```bash
python detect.py --currencies INR,USD
```

---

## 🔍 6. Data Collection Guidelines for Weak Classes

To achieve >95% operational accuracy, observe the following data curation practices:

1. **₹10 & ₹20 Notes**:
   - Smallest dimensions in the Mahatma Gandhi series (63 × 123 mm and 63 × 129 mm).
   - High circulation wear and creasing: actively source heavily folded, crumpled, and tape-repaired samples.
2. **₹100 Old vs. New Series**:
   - Both circulate concurrently in India: the older blue-grey notes and the Mahatma Gandhi New Series lavender notes.
   - Grayscale training completely eliminates confusion between the old blue-grey and new lavender note colors, relying on distinct reverse motifs (Mount Kanchenjunga vs. Rani ki Vav).
3. **Obverse vs. Reverse Balance**:
   - Visually impaired users present notes in arbitrary orientations.
   - Maintain a strict 50:50 ratio between front (Mahatma Gandhi portrait) and back (Konark Sun Temple wheel, Ellora Caves, Hampi Chariot, Rani ki Vav, Sanchi Stupa, Red Fort).
4. **Negative Controls (`unknown` class)**:
   - Train the classifier with at least 500–1000 negative samples: bare hands, fingers, wallets, tabletops, patterned fabrics, plain white paper, receipts, and newspapers to prevent false triggers.
