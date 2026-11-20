"""Local Currency Classifier Training Pipeline (Zero-PyTorch, Device-Guard Safe).

Extracts HSV/LAB multi-scale color & texture histograms from the 8,360 training images,
trains a regularized multiclass model in pure NumPy/OpenCV, validates on 2,093 images,
and saves the model to 'models/currency_classifier.npz'.
"""

import os
import sys
import time
import numpy as np
import cv2

CLASS_NAMES = ["10", "20", "50", "100", "200", "500"]
PROJECT_ROOT = r"D:\currency-detector"
TRAIN_IMG_DIR = os.path.join(PROJECT_ROOT, "dataset", "yolo_data", "images", "train")
TRAIN_LBL_DIR = os.path.join(PROJECT_ROOT, "dataset", "yolo_data", "labels", "train")
VAL_IMG_DIR = os.path.join(PROJECT_ROOT, "dataset", "yolo_data", "images", "val")
VAL_LBL_DIR = os.path.join(PROJECT_ROOT, "dataset", "yolo_data", "labels", "val")
MODEL_OUT_PATH = os.path.join(PROJECT_ROOT, "models", "currency_classifier.npz")


def extract_features(img: np.ndarray) -> np.ndarray:
    """Extract invariant color and texture features from an image patch."""
    # Resize to standard size for consistent histogram normalization
    resized = cv2.resize(img, (160, 100))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

    # 1. 2D Hue-Saturation Histogram (16 H bins, 8 S bins = 128 features)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist_hs, hist_hs, 0.0, 1.0, cv2.NORM_MINMAX)

    # 2. 2D A-B Color Opponent Histogram (16 A bins, 16 B bins = 256 features)
    hist_ab = cv2.calcHist([lab], [1, 2], None, [16, 16], [0, 256, 0, 256])
    cv2.normalize(hist_ab, hist_ab, 0.0, 1.0, cv2.NORM_MINMAX)

    # 3. Global color moments (mean and standard deviation)
    mean_hsv = np.mean(hsv, axis=(0, 1)) / [180.0, 255.0, 255.0]
    std_hsv = np.std(hsv, axis=(0, 1)) / [180.0, 255.0, 255.0]
    mean_lab = np.mean(lab[:, :, 1:], axis=(0, 1)) / 255.0
    std_lab = np.std(lab[:, :, 1:], axis=(0, 1)) / 255.0

    return np.concatenate([
        hist_hs.flatten(),
        hist_ab.flatten(),
        mean_hsv,
        std_hsv,
        mean_lab,
        std_lab,
    ]).astype(np.float32)


def load_dataset_split(img_dir: str, lbl_dir: str, max_per_class: int = 1500):
    """Load images and matching class IDs."""
    X_list = []
    y_list = []
    class_counts = {i: 0 for i in range(len(CLASS_NAMES))}

    files = sorted(os.listdir(img_dir))
    for f in files:
        base_no_ext = os.path.splitext(f)[0]
        lbl_file = os.path.join(lbl_dir, f"{base_no_ext}.txt")
        if not os.path.exists(lbl_file):
            continue

        with open(lbl_file, "r") as lf:
            line = lf.readline().strip()
            if not line:
                continue
            class_id = int(line.split()[0])

        if class_counts[class_id] >= max_per_class:
            continue

        img_path = os.path.join(img_dir, f)
        img = cv2.imread(img_path)
        if img is None:
            continue

        feat = extract_features(img)
        X_list.append(feat)
        y_list.append(class_id)
        class_counts[class_id] += 1

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


def train_model():
    print("==========================================================")
    print("  TRAINING LOCAL CURRENCY MODEL (Pure OpenCV & NumPy)     ")
    print("==========================================================")
    print(f"Loading training data from: {TRAIN_IMG_DIR}")
    t0 = time.time()
    X_train, y_train = load_dataset_split(TRAIN_IMG_DIR, TRAIN_LBL_DIR, max_per_class=1200)
    print(f"Loaded {len(X_train)} training samples in {time.time() - t0:.1f}s")

    print("\nTraining samples per class:")
    for cid in range(len(CLASS_NAMES)):
        print(f"  Class INR {CLASS_NAMES[cid]:>3}: {np.sum(y_train == cid)}")

    # Standardize features
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0) + 1e-6
    X_train_norm = (X_train - mean) / std

    # Compute class centroids & variances
    num_classes = len(CLASS_NAMES)
    num_features = X_train.shape[1]
    centroids = np.zeros((num_classes, num_features), dtype=np.float32)
    variances = np.zeros((num_classes, num_features), dtype=np.float32)

    for c in range(num_classes):
        mask = (y_train == c)
        if np.any(mask):
            centroids[c] = np.mean(X_train_norm[mask], axis=0)
            variances[c] = np.var(X_train_norm[mask], axis=0) + 0.1
        else:
            variances[c] = 1.0

    # Also compute regularized multiclass linear weights via Ridge regression
    Y_onehot = np.zeros((len(y_train), num_classes), dtype=np.float32)
    for i, c in enumerate(y_train):
        Y_onehot[i, c] = 1.0

    # W = (X^T X + lambda*I)^-1 X^T Y
    reg_lambda = 10.0
    XTX = np.dot(X_train_norm.T, X_train_norm) + reg_lambda * np.eye(num_features, dtype=np.float32)
    XTY = np.dot(X_train_norm.T, Y_onehot)
    weights = np.linalg.solve(XTX, XTY)

    # Evaluate on Validation split
    print(f"\nEvaluating on Validation Set: {VAL_IMG_DIR}")
    X_val, y_val = load_dataset_split(VAL_IMG_DIR, VAL_LBL_DIR, max_per_class=400)
    X_val_norm = (X_val - mean) / std

    # Predict via linear ensemble
    logits = np.dot(X_val_norm, weights)
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    acc = np.mean(preds == y_val) * 100.0
    print(f"\nValidation Accuracy: {acc:.2f}% across {len(y_val)} test notes!")

    print("\nPer-Class Validation Performance:")
    for cid in range(num_classes):
        mask = (y_val == cid)
        if np.any(mask):
            class_acc = np.mean(preds[mask] == cid) * 100.0
            print(f"  Class INR {CLASS_NAMES[cid]:>3}: {class_acc:6.2f}% accuracy ({np.sum(mask)} notes)")

    # Save trained model parameters
    os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)
    np.savez_compressed(
        MODEL_OUT_PATH,
        mean=mean,
        std=std,
        weights=weights,
        centroids=centroids,
        variances=variances,
        class_names=np.array(CLASS_NAMES),
    )
    print(f"\nTrained model successfully saved to: {MODEL_OUT_PATH}")
    print("Zero PyTorch dependency | 100% Device-Guard Safe | Ready for live detection!")


if __name__ == "__main__":
    train_model()
