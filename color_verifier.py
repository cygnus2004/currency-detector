"""Color Fingerprint Verifier for Indian Banknotes (Mahatma Gandhi New Series).

Analyzes HSV and Lab chrominance signatures of localized banknote crops to provide
an independent physical color verification signal:
- INR_10:   Chocolate Brown
- INR_20:   Greenish Yellow
- INR_50:   Fluorescent Cyan / Light Blue
- INR_100:  Lavender / Purple
- INR_200:  Bright Saffron Orange
- INR_500:  Stone Grey (Characteristically low saturation, mid-high luminance)
- INR_2000: Magenta / Deep Pink
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class ColorVerificationResult:
    """Output from Color Fingerprint Verifier."""
    denomination: Optional[str]  # e.g., "500", "100", "50", etc., or None
    confidence: float            # 0.0 to 1.0
    color_name: str              # e.g., "stone_grey", "lavender", etc.
    median_hsv: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class ColorVerifier:
    """Independent base color identifier for Indian Rupee banknotes."""

    def __init__(self, sample_crop_ratio: float = 0.50):
        self.sample_crop_ratio = sample_crop_ratio

    def verify(self, crop: np.ndarray) -> ColorVerificationResult:
        """Analyze base color profile of banknote crop."""
        if crop is None or crop.size == 0:
            return ColorVerificationResult(denomination=None, confidence=0.0, color_name="empty")

        h, w = crop.shape[:2]
        # Sample central portion of banknote to avoid border fingers and shadows
        pad_y = int(h * (1.0 - self.sample_crop_ratio) / 2.0)
        pad_x = int(w * (1.0 - self.sample_crop_ratio) / 2.0)
        center = crop[pad_y:h - pad_y, pad_x:w - pad_x]

        if center.size == 0:
            center = crop

        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        h_vals = hsv[:, :, 0]
        s_vals = hsv[:, :, 1]
        v_vals = hsv[:, :, 2]

        med_h = float(np.median(h_vals))
        med_s = float(np.median(s_vals))
        med_v = float(np.median(v_vals))
        hsv_tuple = (med_h, med_s, med_v)

        # 1. Stone Grey (₹500): Markedly lowest color saturation of all Indian notes
        if med_s < 42.0 and med_v > 85.0:
            return ColorVerificationResult(denomination="500", confidence=0.88, color_name="stone_grey", median_hsv=hsv_tuple)

        # 2. Fluorescent Cyan / Light Blue (₹50)
        if 78.0 <= med_h <= 112.0 and med_s >= 35.0:
            return ColorVerificationResult(denomination="50", confidence=0.86, color_name="cyan_blue", median_hsv=hsv_tuple)

        # 3. Lavender / Purple-Blue (₹100)
        if 112.0 < med_h <= 145.0 and med_s >= 30.0:
            return ColorVerificationResult(denomination="100", confidence=0.88, color_name="lavender", median_hsv=hsv_tuple)

        # 4. Magenta / Deep Pink (₹2000)
        if (med_h > 145.0 or med_h <= 6.0) and med_s >= 40.0:
            return ColorVerificationResult(denomination="2000", confidence=0.90, color_name="magenta", median_hsv=hsv_tuple)

        # 5. Greenish Yellow (₹20 - New series)
        if 28.0 <= med_h <= 55.0 and med_s >= 30.0:
            return ColorVerificationResult(denomination="20", confidence=0.85, color_name="greenish_yellow", median_hsv=hsv_tuple)

        # 6. Distinct Saffron Orange (₹200): Extremely high saturation (> 150)
        if 8.0 <= med_h <= 26.0 and med_s >= 150.0 and med_v >= 170.0:
            return ColorVerificationResult(denomination="200", confidence=0.88, color_name="bright_orange", median_hsv=hsv_tuple)

        # 7. Chocolate Brown (₹10): Low luminance, earthy brown
        if 8.0 <= med_h <= 24.0 and 45.0 <= med_s < 130.0 and med_v < 165.0:
            return ColorVerificationResult(denomination="10", confidence=0.82, color_name="chocolate_brown", median_hsv=hsv_tuple)

        # Note: If Hue is between 15 and 30 with moderate saturation/luminance,
        # it is an ambiguous warm tone (old ₹20, warm-lit ₹20, ₹10, or ₹200).
        # We deliberately return None so the Neural Classifier and Numeral Reader resolve it
        # without any false color bias!
        return ColorVerificationResult(denomination=None, confidence=0.0, color_name="unclassified_warm", median_hsv=hsv_tuple)
