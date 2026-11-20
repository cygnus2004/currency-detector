"""Dataset Preparation and 80:20 Stratified Split for Indian Currency Detector.

Organizes raw images from 'Indian_currencyDataset' and 'Spoilt Indian Banknotes'
into standard YOLO format (images/train, images/val, labels/train, labels/val)
with an 80:20 train/validation split and generates data.yaml.
"""

import os
import shutil
import random
from typing import Dict, List, Tuple

# Fix random seed for reproducible split
random.seed(42)

BASE_DIR = r"D:\currency-detector"
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TARGET_DIR = os.path.join(DATASET_DIR, "yolo_data")

# Canonical class index mapping (Mahatma Gandhi New Series)
CLASS_NAMES = ["10", "20", "50", "100", "200", "500"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Source folder to class mapping
SOURCE_FOLDERS = {
    # Indian_currencyDataset
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "10"): "10",
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "20"): "20",
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "50"): "50",
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "100"): "100",
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "200"): "200",
    os.path.join(DATASET_DIR, "Indian_currencyDataset", "Indian_currencyDataset", "500"): "500",
    # Spoilt Indian Banknotes (New series)
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt New Indian Bank Notes", "New 10 Rupees"): "10",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt New Indian Bank Notes", "New 20 Rupees"): "20",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt New Indian Bank Notes", "New 50 Rupees"): "50",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt New Indian Bank Notes", "New 100 Rupees"): "100",
    # Spoilt Indian Banknotes (Old series)
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt Old Indian Bank Notes", "Old 10 Rupees"): "10",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt Old Indian Bank Notes", "Old 20 Rupees"): "20",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt Old Indian Bank Notes", "Old 50 Rupees"): "50",
    os.path.join(DATASET_DIR, "Spoilt Indian Banknotes", "Spoilt Old Indian Bank Notes", "Old 100 Rupees"): "100",
}


def prepare_yolo_dataset(split_ratio: float = 0.8) -> None:
    """Collect images, perform 80:20 split, write YOLO annotations and data.yaml."""
    print("==================================================")
    print("Organizing Dataset into 80:20 Train/Val YOLO Split")
    print("==================================================")

    # 1. Create directory structure
    for split in ["train", "val"]:
        os.makedirs(os.path.join(TARGET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(TARGET_DIR, "labels", split), exist_ok=True)

    # 2. Collect image paths per class
    class_images: Dict[str, List[Tuple[str, str]]] = {c: [] for c in CLASS_NAMES}

    for folder, label in SOURCE_FOLDERS.items():
        if not os.path.exists(folder):
            print(f"[WARN] Folder not found: {folder}")
            continue

        folder_prefix = "spoilt" if "Spoilt" in folder else "inr"
        sub_name = os.path.basename(folder).replace(" ", "_").lower()

        files = sorted(os.listdir(folder))
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                src_path = os.path.join(folder, f)
                unique_name = f"{folder_prefix}_{sub_name}_{f}"
                class_images[label].append((src_path, unique_name))

    # 3. Split 80:20 and copy
    total_train = 0
    total_val = 0

    print("\nClass Distribution:")
    for label in CLASS_NAMES:
        items = class_images[label]
        random.shuffle(items)
        n_total = len(items)
        n_train = int(n_total * split_ratio)
        train_items = items[:n_train]
        val_items = items[n_train:]

        total_train += len(train_items)
        total_val += len(val_items)

        cid = CLASS_TO_ID[label]
        # YOLO bounding box for note-centered photo: class_id cx cy w h (normalized)
        yolo_annotation = f"{cid} 0.5 0.5 0.96 0.94\n"

        # Copy train images and labels
        for src_path, unique_name in train_items:
            base_no_ext = os.path.splitext(unique_name)[0]
            dst_img = os.path.join(TARGET_DIR, "images", "train", unique_name)
            dst_lbl = os.path.join(TARGET_DIR, "labels", "train", f"{base_no_ext}.txt")

            shutil.copy2(src_path, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as lf:
                lf.write(yolo_annotation)

        # Copy val images and labels
        for src_path, unique_name in val_items:
            base_no_ext = os.path.splitext(unique_name)[0]
            dst_img = os.path.join(TARGET_DIR, "images", "val", unique_name)
            dst_lbl = os.path.join(TARGET_DIR, "labels", "val", f"{base_no_ext}.txt")

            shutil.copy2(src_path, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as lf:
                lf.write(yolo_annotation)

        print(f"  Class INR {label:>3}: {n_total:>5} total | {len(train_items):>5} train (80%) | {len(val_items):>4} val (20%)")

    # 4. Generate data.yaml
    data_yaml_path = os.path.join(TARGET_DIR, "data.yaml")
    # Use forward slashes for YOLO cross-platform compatibility
    yolo_root_posix = TARGET_DIR.replace("\\", "/")

    yaml_content = f"""# Indian Currency Denomination Dataset - Mahatma Gandhi New Series
path: {yolo_root_posix}
train: images/train
val: images/val

nc: 6
names: ['10', '20', '50', '100', '200', '500']
"""
    with open(data_yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)

    print("\n--------------------------------------------------")
    print(f"Dataset successfully organized at: {TARGET_DIR}")
    print(f"Total Images: {total_train + total_val} ({total_train} train, {total_val} validation)")
    print(f"data.yaml generated at: {data_yaml_path}")
    print("--------------------------------------------------\n")


if __name__ == "__main__":
    prepare_yolo_dataset(split_ratio=0.8)
