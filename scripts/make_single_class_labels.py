"""Convert multi-class YOLO annotations to single-class 'banknote' labels.

Used to train the Stage 1 generic banknote localizer (YOLOv8n / YOLOv11n).
"""

import os
import shutil
import argparse

CLASS_NAMES = ["banknote"]


def make_single_class_dataset(source_dir: str = r"D:\currency-detector\dataset\yolo_data",
                              dest_dir: str = r"D:\currency-detector\dataset\yolo_single_class"):
    print("==================================================")
    print("Creating Single-Class 'Banknote' Dataset")
    print("==================================================")
    print(f"Source: {source_dir}")
    print(f"Destination: {dest_dir}")

    for split in ["train", "val"]:
        src_lbl_dir = os.path.join(source_dir, "labels", split)
        src_img_dir = os.path.join(source_dir, "images", split)
        dst_lbl_dir = os.path.join(dest_dir, "labels", split)
        dst_img_dir = os.path.join(dest_dir, "images", split)

        os.makedirs(dst_lbl_dir, exist_ok=True)
        os.makedirs(dst_img_dir, exist_ok=True)

        if not os.path.exists(src_lbl_dir):
            print(f"[WARN] Split {split} not found in {source_dir}")
            continue

        label_files = [f for f in os.listdir(src_lbl_dir) if f.endswith(".txt")]
        print(f"Processing {len(label_files)} label files in '{split}'...")

        converted = 0
        for lf in label_files:
            src_lbl = os.path.join(src_lbl_dir, lf)
            dst_lbl = os.path.join(dst_lbl_dir, lf)

            with open(src_lbl, "r", encoding="utf-8") as f:
                lines = f.readlines()

            single_class_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # Convert class index to 0 ('banknote')
                    single_class_lines.append(f"0 {' '.join(parts[1:])}\n")

            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.writelines(single_class_lines)

            # Copy or hardlink/symlink image
            base_name = os.path.splitext(lf)[0]
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                img_name = f"{base_name}{ext}"
                src_img = os.path.join(src_img_dir, img_name)
                if os.path.exists(src_img):
                    dst_img = os.path.join(dst_img_dir, img_name)
                    if not os.path.exists(dst_img):
                        try:
                            # Try hardlink to save disk space
                            os.link(src_img, dst_img)
                        except Exception:
                            shutil.copy2(src_img, dst_img)
                    break

            converted += 1

        print(f"  Split '{split}': {converted} annotations mapped to class 0 ('banknote').")

    # Generate data.yaml
    data_yaml_path = os.path.join(dest_dir, "data.yaml")
    dest_posix = dest_dir.replace("\\", "/")
    yaml_content = f"""# Single-Class Generic Banknote Localizer Dataset
path: {dest_posix}
train: images/train
val: images/val

nc: 1
names: ['banknote']
"""
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print("--------------------------------------------------")
    print(f"Single-class dataset ready at: {dest_dir}")
    print(f"data.yaml created at: {data_yaml_path}")
    print("--------------------------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert YOLO dataset to single-class banknote dataset.")
    parser.add_argument("--source", type=str, default=r"D:\currency-detector\dataset\yolo_data")
    parser.add_argument("--dest", type=str, default=r"D:\currency-detector\dataset\yolo_single_class")
    args = parser.parse_args()
    make_single_class_dataset(args.source, args.dest)
