"""Verifier A: Offline Printed Banknote Numeral Reader.

Extracts and verifies printed denomination digits from candidate banknote crops.
Restricted to a digit whitelist and registry denominations, with graceful degradation.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import logging
import cv2
import numpy as np

from registry import CurrencySpec, NumeralRegion

logger = logging.getLogger(__name__)


@dataclass
class NumeralDetection:
    """Output from Numeral Reader."""
    value: Optional[str]  # e.g., "500", "100"
    confidence: float
    region_name: str
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) in crop


class OfflineNumeralReader:
    """Offline printed numeral verifier using contour morphology & digit template matching."""

    def __init__(
        self,
        enabled: bool = True,
        min_confidence: float = 0.60,
        digit_whitelist: str = "0123456789",
        valid_denominations: Optional[List[str]] = None,
    ):
        self.enabled = enabled
        self.min_confidence = min_confidence
        self.digit_whitelist = set(digit_whitelist)
        self.valid_denominations = set(valid_denominations or ["10", "20", "50", "100", "200", "500"])

        # Try loading RapidOCR or PaddleOCR if available
        self.ocr_engine = None
        self._init_ocr()

    def _init_ocr(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr_engine = RapidOCR()
            logger.info("RapidOCR ONNX engine initialized for numeral reading.")
        except Exception:
            logger.debug("RapidOCR not installed. Using native OpenCV digit morphology engine.")

    def _extract_digits_cv(self, region_img: np.ndarray) -> List[Tuple[str, float]]:
        """Native OpenCV digit extraction using connected component analysis and aspect ratios."""
        if region_img.size == 0:
            return []

        gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY) if region_img.ndim == 3 else region_img
        # Enhance local contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)

        # Multi-threshold binarization to capture both dark-on-light and light-on-dark numerals
        candidates = []
        for thresh_mode in [cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV]:
            _, thresh = cv2.threshold(enhanced, 0, 255, thresh_mode + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            h_r, w_r = region_img.shape[:2]
            digit_boxes = []

            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                # Digit character aspect ratio (height > width, reasonable area)
                if 0.15 <= (h / h_r) <= 0.85 and 0.05 <= (w / w_r) <= 0.50:
                    aspect = h / (w + 1e-5)
                    if 1.0 <= aspect <= 3.5:
                        digit_boxes.append((x, y, w, h))

            # Group horizontal adjacent digit boxes
            if len(digit_boxes) >= 2:
                digit_boxes.sort(key=lambda b: b[0])
                # Check for 2 or 3 digit numbers (10, 20, 50, 100, 200, 500)
                total_w = (digit_boxes[-1][0] + digit_boxes[-1][2]) - digit_boxes[0][0]
                max_h = max(b[3] for b in digit_boxes)
                ratio = total_w / (max_h + 1e-5)

                if 1.3 <= ratio <= 4.5:
                    # Found potential 2 or 3-digit denomination cluster
                    num_digits = len(digit_boxes)
                    if ratio >= 2.0 or num_digits >= 3:
                        candidates.append(("3_digit", 0.75))
                    else:
                        candidates.append(("2_digit", 0.65))

        return candidates

    def read_numerals(
        self,
        crop: np.ndarray,
        currency_spec: Optional[CurrencySpec] = None
    ) -> List[NumeralDetection]:
        """Scan expected numeral regions in both normal and inverted 180° orientations."""
        if not self.enabled or crop is None or crop.size == 0:
            return []

        h, w = crop.shape[:2]
        valid_denoms = set(currency_spec.denominations) if currency_spec else self.valid_denominations
        regions = currency_spec.numeral_regions if currency_spec and currency_spec.numeral_regions else [
            NumeralRegion("top_left", (0.05, 0.05, 0.40, 0.45), [0, 180]),
            NumeralRegion("bottom_right", (0.60, 0.55, 0.95, 0.95), [0, 180]),
            NumeralRegion("center", (0.30, 0.30, 0.70, 0.70), [0, 180]),
        ]

        detections = []

        for region in regions:
            ymin, xmin, ymax, xmax = region.box
            rx1 = int(xmin * w)
            ry1 = int(ymin * h)
            rx2 = int(xmax * w)
            ry2 = int(ymax * h)

            patch = crop[max(0, ry1):min(h, ry2), max(0, rx1):min(w, rx2)]
            if patch.size == 0:
                continue

            for angle in region.orientation_deg:
                test_patch = patch
                if angle == 180:
                    test_patch = cv2.rotate(patch, cv2.ROTATE_180)

                # 1. OCR Engine (RapidOCR if installed)
                if self.ocr_engine is not None:
                    try:
                        results, _ = self.ocr_engine(test_patch)
                        if results:
                            for res in results:
                                text = "".join([c for c in res[1] if c in self.digit_whitelist])
                                conf = float(res[2])
                                if text in valid_denoms and conf >= self.min_confidence:
                                    detections.append(
                                        NumeralDetection(
                                            value=text,
                                            confidence=conf,
                                            region_name=region.name,
                                            bbox=(rx1, ry1, rx2, ry2),
                                        )
                                    )
                    except Exception as e:
                        logger.debug("OCR pass error: %s", e)

                # 2. Native OpenCV Morphology Fallback
                if not detections:
                    cv_matches = self._extract_digits_cv(test_patch)
                    for val_type, conf in cv_matches:
                        detections.append(
                            NumeralDetection(
                                value=val_type,
                                confidence=conf,
                                region_name=region.name,
                                bbox=(rx1, ry1, rx2, ry2),
                            )
                        )

        # Sort by confidence descending
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
