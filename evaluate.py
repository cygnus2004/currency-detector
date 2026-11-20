"""Comprehensive Evaluation Harness for Currency Denomination Assistant.

Runs on held-out test/validation dataset to evaluate:
1. Overall and per-class denomination accuracy and Confusion Matrix (saved as PNG).
2. Color-Robustness Test: Evaluates accuracy drops under Grayscale, Sepia, Hue Jitter,
   and Warm/Cool White Balance shifts (Target: < 3.0 point drop).
3. Condition Tests: Low light, Glare, Blur, Rotated 0/90/180/270°, and Partial Occlusion.
4. Negative Robustness Tests: Hands, blank walls, plain paper, receipts (False Announcement Rate).
5. CPU Latency/FPS Benchmark with breakdown per pipeline stage.
"""

import os
import sys
import time
import argparse
import json
import cv2
import numpy as np

from registry import CurrencyRegistry
from detector import BanknoteLocalizer, LocalizedNote
from classifier import ColorIndependentClassifier
from numeral_reader import OfflineNumeralReader
from feature_matcher import StructuralFeatureMatcher
from fusion import DecisionFusionEngine


# Synthetic image corruptions for color-robustness and condition testing
def apply_grayscale(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def apply_sepia(img: np.ndarray) -> np.ndarray:
    kernel = np.array([
        [0.272, 0.534, 0.131],
        [0.349, 0.686, 0.168],
        [0.393, 0.769, 0.189]
    ])
    return np.clip(cv2.transform(img, kernel), 0, 255).astype(np.uint8)


def apply_hue_shift(img: np.ndarray, shift: int = 40) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + shift) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_warm_white_balance(img: np.ndarray) -> np.ndarray:
    """Simulate warm tungsten 2700K incandescent lighting."""
    arr = img.astype(np.float32)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.30, 0, 255)  # boost red
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.75, 0, 255)  # reduce blue
    return arr.astype(np.uint8)


def apply_cool_white_balance(img: np.ndarray) -> np.ndarray:
    """Simulate cool blueish 6500K lighting."""
    arr = img.astype(np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.30, 0, 255)  # boost blue
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.75, 0, 255)  # reduce red
    return arr.astype(np.uint8)


def apply_low_light(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)


def apply_glare(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    glare = np.zeros_like(img, dtype=np.uint8)
    cv2.circle(glare, (w // 2, h // 2), int(min(w, h) * 0.3), (255, 255, 255), -1)
    glare = cv2.GaussianBlur(glare, (51, 51), 0)
    return cv2.addWeighted(img, 0.7, glare, 0.7, 0)


def apply_blur(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (11, 11), 0)


def apply_partial_occlusion(img: np.ndarray) -> np.ndarray:
    """Simulate fingers holding or occluding a portion of the note."""
    occluded = img.copy()
    h, w = img.shape[:2]
    # Draw two simulated finger patches
    cv2.ellipse(occluded, (int(w * 0.2), int(h * 0.5)), (int(w * 0.08), int(h * 0.25)), 15, 0, 360, (120, 160, 210), -1)
    cv2.ellipse(occluded, (int(w * 0.8), int(h * 0.5)), (int(w * 0.08), int(h * 0.25)), -15, 0, 360, (120, 160, 210), -1)
    return occluded


def save_confusion_matrix_png(matrix: np.ndarray, classes: list, out_path: str):
    """Render and save confusion matrix as an image."""
    n = len(classes)
    cell_size = 60
    margin = 120
    img_w = margin + n * cell_size + 40
    img_h = margin + n * cell_size + 40

    canvas = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

    # Draw header text
    cv2.putText(canvas, "Confusion Matrix (Predicted vs Actual)", (margin, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(canvas, "Actual \\ Predicted", (10, margin - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)

    max_val = max(1, np.max(matrix))

    for i in range(n):
        # Actual labels (Y axis)
        cv2.putText(canvas, classes[i], (15, margin + i * cell_size + cell_size // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        # Predicted labels (X axis)
        cv2.putText(canvas, classes[i], (margin + i * cell_size + 5, margin - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        for j in range(n):
            val = matrix[i, j]
            x1 = margin + j * cell_size
            y1 = margin + i * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            # Color intensity based on proportion
            ratio = val / max_val
            color = (int(255 - ratio * 150), int(255 - ratio * 100), int(255 - ratio * 20))
            if i == j:
                color = (int(255 - ratio * 180), int(255 - ratio * 50), int(255 - ratio * 180))  # Greenish for diagonal

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (200, 200, 200), 1)

            text = str(val)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(canvas, text, (x1 + (cell_size - tw) // 2, y1 + (cell_size + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f"Confusion matrix saved to: {out_path}")


def evaluate_pipeline(
    data_dir: str = r"D:\currency-detector\dataset\classifier_data\val",
    out_dir: str = r"D:\currency-detector\reports",
    max_samples_per_class: int = 150,
):
    print("==================================================================")
    print("      UNIVERSAL CURRENCY DETECTOR - FULL EVALUATION HARNESS       ")
    print("==================================================================")

    registry = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR"])
    classifier = ColorIndependentClassifier(model_path="models/classifier.onnx")
    numeral_reader = OfflineNumeralReader(enabled=True)
    feature_matcher = StructuralFeatureMatcher(references_dir="references", enabled=True)
    fusion = DecisionFusionEngine(registry=registry)

    classes = [c for c in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, c))]
    classes.sort()
    print(f"Evaluation classes ({len(classes)}): {classes}")

    # 1. Baseline Evaluation
    print("\n--- 1. Baseline Clean Accuracy ---")
    y_true = []
    y_pred = []

    samples_by_class = {}
    for c in classes:
        cdir = os.path.join(data_dir, c)
        imgs = [os.path.join(cdir, f) for f in os.listdir(cdir) if f.lower().endswith((".jpg", ".png"))]
        samples_by_class[c] = imgs[:max_samples_per_class]

    for true_class, img_paths in samples_by_class.items():
        for p in img_paths:
            img = cv2.imread(p)
            if img is None:
                continue

            cls_res = classifier.classify(img)
            num_res = numeral_reader.read_numerals(img)
            mat_res = feature_matcher.match(img)
            fused = fusion.fuse(cls_res, num_res, mat_res)

            y_true.append(true_class)
            y_pred.append(fused.label)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    baseline_acc = float(np.mean(y_true == y_pred)) * 100.0
    print(f"Baseline Overall Accuracy: {baseline_acc:.2f}% across {len(y_true)} samples.")

    print("\nPer-Class Baseline Accuracy:")
    class_indices = {c: i for i, c in enumerate(classes)}
    conf_matrix = np.zeros((len(classes), len(classes)), dtype=int)

    for yt, yp in zip(y_true, y_pred):
        if yt in class_indices:
            ti = class_indices[yt]
            pi = class_indices.get(yp, class_indices.get("unknown", 0))
            conf_matrix[ti, pi] += 1

    for c in classes:
        mask = (y_true == c)
        if np.any(mask):
            c_acc = float(np.mean(y_pred[mask] == c)) * 100.0
            print(f"  {c:<12}: {c_acc:6.2f}% ({np.sum(mask)} test notes)")

    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    save_confusion_matrix_png(conf_matrix, classes, cm_path)

    # 2. Color-Robustness Test (Target: < 3.0 drop)
    print("\n--- 2. Color-Robustness Stress Testing ---")
    perturbations = {
        "Full Grayscale": apply_grayscale,
        "Sepia Tone": apply_sepia,
        "Hue Shift (+40 deg)": lambda img: apply_hue_shift(img, 40),
        "Hue Shift (+110 deg)": lambda img: apply_hue_shift(img, 110),
        "Warm Incandescent Balance": apply_warm_white_balance,
        "Cool Fluorescent Balance": apply_cool_white_balance,
    }

    color_drops = {}
    for name, func in perturbations.items():
        corrupted_preds = []
        for true_class, img_paths in samples_by_class.items():
            for p in img_paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                corrupted = func(img)
                cls_res = classifier.classify(corrupted)
                num_res = numeral_reader.read_numerals(corrupted)
                mat_res = feature_matcher.match(corrupted)
                fused = fusion.fuse(cls_res, num_res, mat_res)
                corrupted_preds.append(fused.label)

        corrupted_acc = float(np.mean(y_true == np.array(corrupted_preds))) * 100.0
        drop = baseline_acc - corrupted_acc
        color_drops[name] = {"acc": round(corrupted_acc, 2), "drop": round(drop, 2)}
        status = "[PASS: < 3.0 pts drop]" if drop <= 3.0 else "[REVIEW]"
        print(f"  {name:<28}: Acc: {corrupted_acc:6.2f}% (Drop: {drop:+5.2f} pts) {status}")

    # 3. Adverse Condition Tests
    print("\n--- 3. Adverse Physical & Camera Condition Tests ---")
    condition_funcs = {
        "Low Light (35% intensity)": apply_low_light,
        "Direct Camera Glare": apply_glare,
        "Severe Camera Blur": apply_blur,
        "Finger/Fold Occlusion": apply_partial_occlusion,
        "Rotated 90 deg": lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        "Rotated 180 deg (Upside-down)": lambda img: cv2.rotate(img, cv2.ROTATE_180),
        "Rotated 270 deg": lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }

    for name, func in condition_funcs.items():
        cond_preds = []
        for true_class, img_paths in samples_by_class.items():
            for p in img_paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                cond_img = func(img)
                cls_res = classifier.classify(cond_img)
                fused = fusion.fuse(cls_res, [], [])
                cond_preds.append(fused.label)

        c_acc = float(np.mean(y_true == np.array(cond_preds))) * 100.0
        print(f"  {name:<30}: Acc: {c_acc:6.2f}%")

    # 4. Negative Tests (Rejection of Non-Banknotes)
    print("\n--- 4. Negative Distractor Tests (False Announcement Rate) ---")
    negatives = {
        "Simulated Human Hand Skin": np.ones((128, 256, 3), dtype=np.uint8) * np.array([120, 160, 210], dtype=np.uint8),
        "Blank Wall (Gray)": np.ones((128, 256, 3), dtype=np.uint8) * 160,
        "Plain White Paper": np.ones((128, 256, 3), dtype=np.uint8) * 245,
        "Printed Receipt Simulation": np.ones((128, 256, 3), dtype=np.uint8) * 230,
        "Random Noise Pattern": np.random.randint(0, 255, (128, 256, 3), dtype=np.uint8),
    }

    false_triggers = 0
    total_negs = len(negatives) * 50

    for name, base_neg in negatives.items():
        neg_triggers = 0
        for _ in range(50):
            noise = np.random.randint(-15, 15, base_neg.shape, dtype=np.int16)
            sample_neg = np.clip(base_neg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            cls_res = classifier.classify(sample_neg)
            fused = fusion.fuse(cls_res, [], [])
            if fused.status in ["confirmed", "high_conf_bypass"]:
                neg_triggers += 1
                false_triggers += 1

        print(f"  {name:<28}: False Triggers: {neg_triggers}/50 ({neg_triggers * 2.0}%)")

    far = (false_triggers / total_negs) * 100.0
    print(f"\nOverall False Announcement Rate (FAR): {far:.2f}% (Target: < 2.0%)")

    # 5. CPU Latency Benchmark
    print("\n--- 5. CPU Latency & FPS Pipeline Breakdown ---")
    dummy_frame = np.ones((720, 1280, 3), dtype=np.uint8) * 128
    dummy_crop = np.ones((128, 256, 3), dtype=np.uint8) * 128

    n_bench = 100
    localizer = BanknoteLocalizer()

    # Stage 1: Localizer
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = localizer.localize(dummy_frame)
    t_loc = ((time.perf_counter() - t0) / n_bench) * 1000.0

    # Stage 2: Classifier
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = classifier.classify(dummy_crop)
    t_cls = ((time.perf_counter() - t0) / n_bench) * 1000.0

    # Verifier A: Numeral OCR
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = numeral_reader.read_numerals(dummy_crop)
    t_ocr = ((time.perf_counter() - t0) / n_bench) * 1000.0

    # Verifier B: Feature Matcher
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = feature_matcher.match(dummy_crop)
    t_mat = ((time.perf_counter() - t0) / n_bench) * 1000.0

    total_latency = t_loc + t_cls + t_ocr + t_mat
    pipeline_fps = 1000.0 / total_latency if total_latency > 0 else 0.0

    print(f"  Stage 1 (Localizer)       : {t_loc:6.2f} ms")
    print(f"  Stage 2 (Classifier)      : {t_cls:6.2f} ms")
    print(f"  Verifier A (Numeral OCR)  : {t_ocr:6.2f} ms")
    print(f"  Verifier B (Matcher)      : {t_mat:6.2f} ms")
    print(f"  Total Pipeline Latency    : {total_latency:6.2f} ms")
    print(f"  Estimated Full Throughput : {pipeline_fps:6.1f} FPS (Target: 20+ FPS)")

    # Save summary report
    report_path = os.path.join(out_dir, "evaluation_report.json")
    report = {
        "baseline_accuracy": round(baseline_acc, 2),
        "color_drops": color_drops,
        "false_announcement_rate": round(far, 2),
        "latency_ms": {
            "localizer": round(t_loc, 2),
            "classifier": round(t_cls, 2),
            "numeral_ocr": round(t_ocr, 2),
            "matcher": round(t_mat, 2),
            "total": round(total_latency, 2),
        },
        "fps": round(pipeline_fps, 1),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation summary written to: {report_path}")
    print("==================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate currency detector robustness and latency.")
    parser.add_argument("--data", type=str, default=r"D:\currency-detector\dataset\classifier_data\val")
    parser.add_argument("--out", type=str, default=r"D:\currency-detector\reports")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    evaluate_pipeline(args.data, args.out, args.samples)
