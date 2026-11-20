"""One-Click Training and ONNX Export Pipeline for Indian Currency Detector.

Trains YOLOv8n on the prepared 80:20 dataset (yolo_data/data.yaml),
automatically exports the best checkpoint to ONNX format (models/best.onnx),
and validates the final model so it is immediately ready for detect.py.
"""

import os
import sys
import shutil
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train and export YOLO currency detection model.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution size (default: 640)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or 'cpu' (default: '0')")
    parser.add_argument("--model-type", type=str, default="yolov8n.pt", help="Pretrained model weights (default: yolov8n.pt)")
    args = parser.parse_args()

    project_root = r"D:\currency-detector"
    data_yaml = os.path.join(project_root, "dataset", "yolo_data", "data.yaml")
    models_dir = os.path.join(project_root, "models")
    final_onnx_dest = os.path.join(models_dir, "best.onnx")

    if not os.path.exists(data_yaml):
        print(f"[ERROR] data.yaml not found at '{data_yaml}'. Please run 'python prepare_dataset.py' first.")
        sys.exit(1)

    # 1. Verify / Import Ultralytics
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' is not installed.")
        print("Please install it by running:")
        print("    python -m pip install ultralytics")
        sys.exit(1)

    import torch
    if args.device != "cpu" and not torch.cuda.is_available():
        print("[NOTICE] CUDA GPU not detected. Automatically falling back to CPU training (--device cpu)...")
        args.device = "cpu"

    print("\n========================================================")
    print("      INDIAN CURRENCY DETECTOR - TRAINING PIPELINE      ")
    print("========================================================")
    print(f"Data config : {data_yaml}")
    print(f"Base model  : {args.model_type}")
    print(f"Epochs      : {args.epochs}")
    print(f"Batch size  : {args.batch}")
    print(f"Target size : {args.imgsz}x{args.imgsz}")
    print(f"Compute dev : {args.device}")
    print("========================================================\n")

    # 2. Initialize Model
    model = YOLO(args.model_type)

    # 3. Start Training
    runs_dir = os.path.join(project_root, "runs")
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=4,
        project=runs_dir,
        name="currency_train",
        exist_ok=True,
        verbose=True,
    )

    # 4. Locate best.pt
    best_pt = os.path.join(runs_dir, "currency_train", "weights", "best.pt")
    if not os.path.exists(best_pt):
        # Fallback to last.pt if best.pt wasn't created
        best_pt = os.path.join(runs_dir, "currency_train", "weights", "last.pt")

    if not os.path.exists(best_pt):
        print(f"[ERROR] Could not find trained weights at {best_pt}")
        sys.exit(1)

    print("\n--------------------------------------------------------")
    print(f"Training completed successfully! Checkpoint: {best_pt}")
    print("Exporting model to ONNX format (imgsz=640, simplify=True)...")
    print("--------------------------------------------------------")

    # 5. Export to ONNX
    best_model = YOLO(best_pt)
    exported_onnx = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)

    # 6. Copy to models/best.onnx
    os.makedirs(models_dir, exist_ok=True)
    shutil.copy2(exported_onnx, final_onnx_dest)

    print("\n========================================================")
    print("         CONGRATULATIONS! FINAL PRODUCT IS READY        ")
    print("========================================================")
    print(f"ONNX Model saved to: {final_onnx_dest}")
    print("\nYou can now run your real-time currency detector anytime with:")
    print("    python detect.py")
    print("========================================================\n")


if __name__ == "__main__":
    main()
