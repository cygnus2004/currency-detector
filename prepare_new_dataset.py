"""Prepare Balanced Dataset from IndianCurrencyDataset for MobileNetV3 Training.

Features:
- Maps Rs.10, Rs.20, Rs.50, Rs.100, Rs.200, Rs.500, Rs.2000 to standard labels.
- Includes 'unknown' negative class (faces, hands, room backgrounds, tables).
- Performs 80% Train / 20% Validation stratified split.
- Resizes to canonical 256x128 resolution for fast training and low latency.
- Compresses output into 'new_classifier_data.zip' ready for Colab / Cloud training.
"""

import os
import sys
import shutil
import random
import zipfile
import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "IndianCurrencyDataset")
OUT_DIR = os.path.join(BASE_DIR, "dataset", "new_classifier_data")
EXISTING_UNK = os.path.join(BASE_DIR, "dataset", "classifier_data")

CLASS_MAPPING = {
    "Rs.10": "INR_10",
    "Rs.20": "INR_20",
    "Rs.50": "INR_50",
    "Rs.100": "INR_100",
    "Rs.200": "INR_200",
    "Rs.500": "INR_500",
    "Rs.2000": "INR_2000",
}


def build_dataset(val_ratio: float = 0.20, target_size: tuple = (256, 128), max_per_class: int = 1500):
    print("==================================================")
    print("Building Balanced Banknote Training Dataset")
    print(f"Source: {SRC_DIR}")
    print(f"Destination: {OUT_DIR}")
    print(f"Target size: {target_size[0]}x{target_size[1]}")
    print("==================================================")

    if not os.path.exists(SRC_DIR):
        print(f"Error: {SRC_DIR} not found!")
        return

    random.seed(42)

    # Clean existing destination
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(os.path.join(OUT_DIR, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "val"), exist_ok=True)

    summary = {"train": {}, "val": {}}

    for src_folder, dst_class in CLASS_MAPPING.items():
        src_path = os.path.join(SRC_DIR, src_folder)
        if not os.path.isdir(src_path):
            continue

        train_dst = os.path.join(OUT_DIR, "train", dst_class)
        val_dst = os.path.join(OUT_DIR, "val", dst_class)
        os.makedirs(train_dst, exist_ok=True)
        os.makedirs(val_dst, exist_ok=True)

        files = [f for f in os.listdir(src_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(files)
        files = files[:max_per_class]

        num_val = int(len(files) * val_ratio)
        val_files = files[:num_val]
        train_files = files[num_val:]

        print(f"Processing {dst_class:10}: {len(train_files)} train, {len(val_files)} val...")

        for f in train_files:
            _process_and_save(os.path.join(src_path, f), os.path.join(train_dst, f), target_size)
        for f in val_files:
            _process_and_save(os.path.join(src_path, f), os.path.join(val_dst, f), target_size)

        summary["train"][dst_class] = len(train_files)
        summary["val"][dst_class] = len(val_files)

    # Include negative / unknown class (hands, faces, room backgrounds)
    _add_unknown_class(summary, val_ratio, target_size)

    # Export classes.json
    classes = sorted(list(summary["train"].keys()))
    import json
    with open(os.path.join(OUT_DIR, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    print("\n==================================================")
    print("Dataset Summary:")
    for c in classes:
        print(f"  {c:10}: {summary['train'].get(c, 0):4d} train | {summary['val'].get(c, 0):3d} val")
    print(f"Total: {sum(summary['train'].values())} train | {sum(summary['val'].values())} val")
    print(f"Classes: {classes}")
    print("==================================================")

    # Zip for easy Colab / Cloud upload
    zip_path = os.path.join(BASE_DIR, "new_classifier_data.zip")
    print(f"Zipping into {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, filenames in os.walk(OUT_DIR):
            for fn in filenames:
                fp = os.path.join(root, fn)
                arcname = os.path.relpath(fp, OUT_DIR)
                zf.write(fp, arcname)
    print(f"Done! Zip size: {os.path.getsize(zip_path) / (1024*1024):.1f} MB")


def _process_and_save(src: str, dst: str, target_size: tuple):
    try:
        img = Image.open(src).convert("RGB")
        resized = img.resize(target_size, Image.BILINEAR)
        resized.save(dst, "JPEG", quality=90)
    except Exception as e:
        pass


def _add_unknown_class(summary, val_ratio, target_size):
    """Add negative background and room crops from previous dataset."""
    train_dst = os.path.join(OUT_DIR, "train", "unknown")
    val_dst = os.path.join(OUT_DIR, "val", "unknown")
    os.makedirs(train_dst, exist_ok=True)
    os.makedirs(val_dst, exist_ok=True)

    unk_files = []
    for split in ["train", "val"]:
        p = os.path.join(EXISTING_UNK, split, "unknown")
        if os.path.exists(p):
            for f in os.listdir(p):
                fp = os.path.join(p, f)
                if os.path.isfile(fp):
                    unk_files.append(fp)

    random.shuffle(unk_files)
    num_val = int(len(unk_files) * val_ratio)
    val_files = unk_files[:num_val]
    train_files = unk_files[num_val:]

    for i, fp in enumerate(train_files):
        _process_and_save(fp, os.path.join(train_dst, f"unk_tr_{i}.jpg"), target_size)
    for i, fp in enumerate(val_files):
        _process_and_save(fp, os.path.join(val_dst, f"unk_val_{i}.jpg"), target_size)

    summary["train"]["unknown"] = len(train_files)
    summary["val"]["unknown"] = len(val_files)


if __name__ == "__main__":
    build_dataset()
