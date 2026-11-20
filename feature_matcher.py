"""Verifier B: Structural Keypoint & Feature Matcher (ORB / SIFT).

Matches grayscale CLAHE-normalized candidate crops against a reference library of
banknotes (references/<currency>/<denom>/{front,back}.jpg) using ORB feature
descriptors and RANSAC geometric homography verification.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import logging
import os
import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Output from Structural Feature Matcher."""
    currency: str
    denomination: str
    inlier_ratio: float
    num_matches: int
    num_inliers: int
    reference_name: str


class StructuralFeatureMatcher:
    """Grayscale ORB/SIFT Banknote Feature Matcher."""

    def __init__(
        self,
        references_dir: str = "references",
        enabled: bool = True,
        min_inlier_ratio: float = 0.18,
        min_matches: int = 12,
        n_features: int = 500,
    ):
        self.references_dir = references_dir
        self.enabled = enabled
        self.min_inlier_ratio = min_inlier_ratio
        self.min_matches = min_matches
        self.n_features = n_features

        # Initialize ORB detector and FLANN/BFMatcher
        self.orb = cv2.ORB_create(nfeatures=self.n_features, fastThreshold=15)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # In-memory reference feature cache: { "INR_500_front": (keypoints, descriptors, (w, h)) }
        self.ref_cache: Dict[str, Tuple[List[Any], np.ndarray, Tuple[int, int]]] = {}
        self.load_references()

    def load_references(self) -> None:
        """Pre-index keypoints and descriptors for all available reference images."""
        if not self.enabled or not os.path.exists(self.references_dir):
            return

        loaded_count = 0
        for currency in os.listdir(self.references_dir):
            curr_dir = os.path.join(self.references_dir, currency)
            if not os.path.isdir(curr_dir):
                continue

            for denom in os.listdir(curr_dir):
                denom_dir = os.path.join(curr_dir, denom)
                if not os.path.isdir(denom_dir):
                    continue

                for ref_file in os.listdir(denom_dir):
                    if not ref_file.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue

                    ref_path = os.path.join(denom_dir, ref_file)
                    img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue

                    # Enhance contrast
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    img_enh = clahe.apply(img)

                    # Compute descriptors
                    kps, descs = self.orb.detectAndCompute(img_enh, None)
                    if descs is not None and len(kps) >= self.min_matches:
                        key = f"{currency.upper()}_{denom}_{os.path.splitext(ref_file)[0]}"
                        self.ref_cache[key] = (kps, descs, img.shape[:2])
                        loaded_count += 1

        if loaded_count > 0:
            logger.info("Loaded %d reference note faces into matcher cache.", loaded_count)
        else:
            logger.debug("References directory empty. Feature matcher will skip cleanly.")

    def match(self, crop: np.ndarray, candidate_currency: Optional[str] = None) -> List[MatchResult]:
        """Match candidate crop against reference notes."""
        if not self.enabled or not self.ref_cache or crop is None or crop.size == 0:
            return []

        # Convert to grayscale and CLAHE
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        query_img = clahe.apply(gray)

        q_kps, q_descs = self.orb.detectAndCompute(query_img, None)
        if q_descs is None or len(q_kps) < self.min_matches:
            return []

        results = []

        for ref_key, (r_kps, r_descs, r_shape) in self.ref_cache.items():
            parts = ref_key.split("_", 2)
            curr = parts[0]
            denom = parts[1]
            ref_name = parts[2] if len(parts) > 2 else "ref"

            if candidate_currency and curr != candidate_currency.upper():
                continue

            # kNN match (k=2) with Lowe's ratio test
            try:
                matches = self.matcher.knnMatch(q_descs, r_descs, k=2)
            except Exception:
                continue

            good_matches = []
            for m_pair in matches:
                if len(m_pair) == 2:
                    m, n = m_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)

            if len(good_matches) < self.min_matches:
                continue

            # RANSAC Homography verification
            src_pts = np.float32([q_kps[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([r_kps[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if mask is not None:
                inliers = int(np.sum(mask))
                inlier_ratio = inliers / (len(good_matches) + 1e-5)

                if inlier_ratio >= self.min_inlier_ratio:
                    results.append(
                        MatchResult(
                            currency=curr,
                            denomination=denom,
                            inlier_ratio=inlier_ratio,
                            num_matches=len(good_matches),
                            num_inliers=inliers,
                            reference_name=ref_name,
                        )
                    )

        # Sort by inlier ratio descending
        results.sort(key=lambda r: (r.inlier_ratio, r.num_inliers), reverse=True)
        return results
