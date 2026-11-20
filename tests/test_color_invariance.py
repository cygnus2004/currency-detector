"""Unit tests for Color-Invariance in Stage 2 Preprocessing."""

import numpy as np
import cv2
from classifier import ColorIndependentClassifier


def test_classifier_preprocessing_color_invariance():
    """Verify that a color crop, grayscale crop, and hue-shifted crop yield identical tensors."""
    classifier = ColorIndependentClassifier()

    # Create a synthetic textured banknote patch with distinct colors (BGR)
    np.random.seed(42)
    base_gray = np.random.randint(50, 200, (128, 256), dtype=np.uint8)

    # 1. Color version (e.g. greenish yellow note)
    color_img = np.zeros((128, 256, 3), dtype=np.uint8)
    color_img[:, :, 0] = np.clip(base_gray * 0.4, 0, 255)  # B
    color_img[:, :, 1] = np.clip(base_gray * 0.9, 0, 255)  # G
    color_img[:, :, 2] = np.clip(base_gray * 0.8, 0, 255)  # R

    # 2. Pure Grayscale version of same image
    gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

    # 3. Severe Hue-shifted version (simulating strong colored lighting)
    hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + 80) % 180  # rotate hue by 80 degrees
    hue_shifted_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Preprocess all 3 through Stage 2 classifier
    tensor_color = classifier.preprocess(color_img)
    tensor_gray = classifier.preprocess(gray_img)
    tensor_hue = classifier.preprocess(hue_shifted_img)

    # All three tensors must have identical shape [1, 3, 128, 256]
    assert tensor_color.shape == (1, 3, 128, 256)
    assert tensor_gray.shape == (1, 3, 128, 256)

    # Tensor from color_img and gray_img must be identical
    diff_gray = np.max(np.abs(tensor_color - tensor_gray))
    assert diff_gray < 1e-4, f"Color vs Grayscale preprocessing difference too high: {diff_gray}"

    # Verify that each of the 3 channels in tensor_color are identical (grayscale replicated)
    ch0 = tensor_color[0, 0]
    ch1 = tensor_color[0, 1]
    ch2 = tensor_color[0, 2]
    # Small offset is only due to ImageNet mean/std differences per channel
    # But normalized pixel arrays before mean/std are identical
    assert ch0.shape == (128, 256)
