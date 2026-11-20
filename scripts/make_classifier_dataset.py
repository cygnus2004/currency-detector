"""Build Stage 2 Classifier Dataset by cropping notes from YOLO dataset.

Outputs a clean torchvision/PyTorch ImageFolder directory layout:
  dataset/classifier_data/
    train/
      INR_10/
      INR_20/
      ...
      INR_500/
      unknown/
    val/
      ...
"""

import os
import json
import argparse
import numpy as np
from PIL import Image

INR_CLASSES = {
    0: "INR_10",
    1: "INR_20",
    2: "INR_50",
    3: "INR_100",
    4: "INR_200",
    5: "INR_500",
}


def infer_face_tag(filename: str) -> str:
    """Infer front (obverse) vs back (reverse) face when possible from filename."""
    lower = filename.lower()
    if any(k in lower for k in ["front", "obverse", "gandhi", "portrait", "face"]):
        return "front"
    if any(k in lower for k in ["back", "reverse", "monument", "fort", "temple", "caves"]):
        return "back"
    return "unspecified"


def make_classifier_crops(
    yolo_dir: str = r"D:\currency-detector\dataset\yolo_data",
    dest_dir: str = r"D:\currency-detector\dataset\classifier_data",
    target_size: tuple = (256, 128),
    margin_ratio: float = 0.02,
):
    print("==================================================")
    print("Building Stage 2 Classifier Dataset (Cropped Notes)")
    print("==================================================")
    print(f"Source YOLO data: {yolo_dir}")
    print(f"Destination: {dest_dir}")
    print(f"Target crop size: {target_size[0]}x{target_size[1]}")

    stats = {"train": {}, "val": {}}

    for split in ["train", "val"]:
        src_img_dir = os.path.join(yolo_dir, "images", split)
        src_lbl_dir = os.path.join(yolo_dir, "labels", split)

        if not os.path.exists(src_lbl_dir):
            print(f"[WARN] Labels dir not found: {src_lbl_dir}")
            continue

        lbl_files = [f for f in os.listdir(src_lbl_dir) if f.endswith(".txt")]
        print(f"\nProcessing '{split}' split ({len(lbl_files)} annotations)...")

        # Ensure all category folders exist
        for cat in list(INR_CLASSES.values()) + ["unknown"]:
            os.makedirs(os.path.join(dest_dir, split, cat), exist_ok=True)
            stats[split][cat] = 0

        crop_idx = 0
        for lf in lbl_files:
            base_name = os.path.splitext(lf)[0]
            lbl_path = os.path.join(src_lbl_dir, lf)

            # Find matching image
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                candidate = os.path.join(src_img_dir, f"{base_name}{ext}")
                if os.path.exists(candidate):
                    img_path = candidate
                    break

            if not img_path:
                continue

            try:
                with Image.open(img_path) as img:
                    img_w, img_h = img.size
                    with open(lbl_path, "r", encoding="utf-8") as f:
                        lines = f.readlines()

                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue

                        class_id = int(parts[0])
                        if class_id not in INR_CLASSES:
                            continue

                        class_label = INR_CLASSES[class_id]
                        cx, cy, w, h = [float(x) for x in parts[1:5]]

                        # Calculate pixel coordinates
                        x1 = int((cx - w / 2.0) * img_w)
                        y1 = int((cy - h / 2.0) * img_h)
                        x2 = int((cx + w / 2.0) * img_w)
                        y2 = int((cy + h / 2.0) * img_h)

                        # Add small safety margin
                        pad_w = int(w * img_w * margin_ratio)
                        pad_h = int(h * img_h * margin_ratio)
                        x1 = max(0, x1 - pad_w)
                        y1 = max(0, y1 - pad_h)
                        x2 = min(img_w, x2 + pad_w)
                        y2 = min(img_h, y2 + pad_h)

                        if x2 <= x1 or y2 <= y1:
                            continue

                        # Crop and resize
                        crop = img.crop((x1, y1, x2, y2))
                        crop_resized = crop.resize(target_size, Image.Resampling.BILINEAR)

                        face_tag = infer_face_tag(base_name)
                        out_name = f"{class_label}_{face_tag}_{split}_{crop_idx:06d}.jpg"
                        out_path = os.path.join(dest_dir, split, class_label, out_name)

                        crop_resized.save(out_path, quality=95)
                        stats[split][class_label] += 1
                        crop_idx += 1

            except Exception as e:
                continue

        # Generate synthetic unknown samples (distractors, background, noise, hands)
        num_unknowns = max(50, int(crop_idx * 0.05))
        print(f"Generating {num_unknowns} 'unknown' negative crops for split '{split}'...")
        for i in range(num_unknowns):
            # Mix of textured noise, gradients, and skin-like / plain backgrounds
            noise_type = i % 3
            if noise_type == 0:
                # Random uniform / Gaussian texture
                arr = np.random.randint(40, 220, (target_size[1], target_size[0], 3), dtype=np.uint8)
            elif noise_type == 1:
                # Color gradients (desks, walls, paper)
                arr = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                c_start = np.random.randint(60, 200, 3)
                c_end = np.random.randint(60, 200, 3)
                for col in range(target_size[0]):
                    ratio = col / target_size[0]
                    arr[:, col] = (1 - ratio) * c_start + ratio * c_end
            else:
                # Simulated skin/hand patch with shading
                arr = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                arr[:, :] = [np.random.randint(110, 150), np.random.randint(140, 180), np.random.randint(190, 235)]

            unknown_img = Image.fromarray(arr)
            unk_path = os.path.join(dest_dir, split, "unknown", f"unknown_{split}_{i:05d}.jpg")
            unknown_img.save(unk_path, quality=90)
            stats[split]["unknown"] += 1

    # Save summary manifest
    manifest_path = os.path.join(dest_dir, "dataset_summary.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n--------------------------------------------------")
    print(f"Classifier dataset successfully created at: {dest_dir}")
    print("Class counts:")
    for split in ["train", "val"]:
        print(f"  [{split.upper()}]:")
        for cat, cnt in stats[split].items():
            print(f"    {cat:<10}: {cnt:>5} crops")
    print("--------------------------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Stage 2 classifier cropped dataset.")
    parser.add_argument("--source", type=str, default=r"D:\currency-detector\dataset\yolo_data")
    parser.add_argument("--dest", type=str, default=r"D:\currency-detector\dataset\classifier_data")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=128)
    args = parser.parse_args()
    make_classifier_crops(args.source, args.dest, (args.width, args.height))
