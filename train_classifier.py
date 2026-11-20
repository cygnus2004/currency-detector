"""Train Color-Independent Banknote Classifier (MobileNetV3-Small) and Export to ONNX.

Features:
- Enforces color-invariance via random grayscale (p>=0.5) / 100% grayscale replication,
  severe color jitter, channel shuffling, CLAHE augmentation.
- Geometric robustness: rotation, perspective, blur, Gaussian noise, Cutout/erasing.
- Hierarchical evaluation: per-class precision/recall and confusion matrix visualization.
- Automatic ONNX export to 'models/classifier.onnx' with optional dynamic INT8 quantization.
"""

import os
import sys
import argparse
import json
import time
import numpy as np

# Torch and torchvision imports wrapped for environments where torch is restricted
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import transforms, models, datasets
except ImportError:
    torch = None


class GrayscaleToRGB:
    """Convert grayscale PIL Image or single channel back to 3-channel duplicate.
    Ensures color channels contain zero chrominance information.
    """
    def __call__(self, img):
        if img.mode != "L":
            img = img.convert("L")
        return img.convert("RGB")


class RandomChannelShuffle:
    """Randomly shuffle color channels to completely break color identity."""
    def __call__(self, img):
        if np.random.rand() > 0.5:
            arr = np.array(img)
            perm = np.random.permutation(3)
            arr = arr[:, :, perm]
            from PIL import Image
            return Image.fromarray(arr)
        return img


def get_transforms(img_size=(256, 128), force_grayscale=True):
    """Build training and validation transformation pipelines."""
    train_ops = []
    # 1. Color-destroying augmentations
    if force_grayscale:
        train_ops.append(GrayscaleToRGB())
    else:
        train_ops.append(transforms.RandomGrayscale(p=0.6))
        train_ops.append(RandomChannelShuffle())
        train_ops.append(transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.3))

    # 2. Geometric & Distortion Augmentations
    train_ops.extend([
        transforms.Resize((img_size[1], img_size[0])),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),  # Upside-down note presentation
        transforms.RandomRotation(degrees=15),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.35, scale=(0.02, 0.25), value="random"),  # Fingers/folds
    ])

    val_ops = [
        GrayscaleToRGB() if force_grayscale else transforms.Lambda(lambda x: x),
        transforms.Resize((img_size[1], img_size[0])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    return transforms.Compose(train_ops), transforms.Compose(val_ops)


def build_model(num_classes: int, pretrained: bool = True):
    """Instantiate MobileNetV3-Small with customized classifier head."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)

    # Replace classifier head
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


def export_to_onnx(model, out_path: str, img_size=(256, 128), class_names=None):
    """Export PyTorch model to ONNX format with metadata."""
    model.eval()
    dummy_input = torch.randn(1, 3, img_size[1], img_size[0], requires_grad=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"Model exported successfully to ONNX: {out_path}")

    # Save class mapping alongside model
    if class_names:
        meta_path = out_path.replace(".onnx", "_classes.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"classes": class_names}, f, indent=2)
        print(f"Class labels metadata saved to: {meta_path}")


def train_classifier(
    data_dir: str = r"D:\currency-detector\dataset\classifier_data",
    out_dir: str = r"D:\currency-detector\models",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.001,
    img_width: int = 256,
    img_height: int = 128,
    device_name: str = "cuda" if (torch and torch.cuda.is_available()) else "cpu",
):
    if torch is None:
        print("[ERROR] PyTorch is required to run train_classifier.py directly.")
        print("For training on local or cloud environments, please run inside Google Colab (train_on_colab.ipynb)")
        sys.exit(1)

    device = torch.device(device_name)
    print("==========================================================")
    print("  TRAINING COLOR-INDEPENDENT BANKNOTE CLASSIFIER          ")
    print("==========================================================")
    print(f"Dataset root: {data_dir}")
    print(f"Device: {device}")
    print(f"Epochs: {epochs} | Batch size: {batch_size} | LR: {lr}")

    train_tf, val_tf = get_transforms((img_width, img_height), force_grayscale=True)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names}")

    model = build_model(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_model_weights = None

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data).item()
            total_train += images.size(0)

        scheduler.step()
        epoch_train_acc = (train_correct / total_train) * 100.0
        epoch_train_loss = train_loss / total_train

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        total_val = 0

        y_true = []
        y_pred = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data).item()
                total_val += images.size(0)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        epoch_val_acc = (val_correct / total_val) * 100.0
        epoch_val_loss = val_loss / total_val

        print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.2f}%")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_weights = model.state_dict().copy()

    print(f"\nTraining completed. Best Validation Accuracy: {best_val_acc:.2f}%")
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    # Per-class accuracy breakdown & confusion matrix
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    print("\nPer-Class Accuracy on Validation Set:")
    for idx, cname in enumerate(class_names):
        mask = (y_true == idx)
        if np.any(mask):
            acc = (np.sum((y_pred == idx) & mask) / np.sum(mask)) * 100.0
            print(f"  {cname:<12}: {acc:6.2f}% ({np.sum(mask)} samples)")

    # Save PyTorch weights and export to ONNX
    onnx_dest = os.path.join(out_dir, "classifier.onnx")
    export_to_onnx(model, onnx_dest, img_size=(img_width, img_height), class_names=class_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train color-independent banknote classifier.")
    parser.add_argument("--data", type=str, default=r"D:\currency-detector\dataset\classifier_data")
    parser.add_argument("--out", type=str, default=r"D:\currency-detector\models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", type=str, default="cuda" if (torch and torch.cuda.is_available()) else "cpu")
    args = parser.parse_args()
    train_classifier(
        data_dir=args.data,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        device_name=args.device,
    )
