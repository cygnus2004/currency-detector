"""Multi-Signal Flexible Consensus Fusion Engine.

Implements an M-of-N Flexible Consensus Gate (Multi-Check Agreement):
- Check 1: Deep Vision Classifier (MobileNetV3 on structural patterns)
- Check 2: Color Fingerprint Verifier (HSV / Lab chrominance signature)
- Check 3: Offline Numeral Reader (Digit OCR / 2-digit / 3-digit / 4-digit)
- Check 4: Structural Feature Matcher (ORB Keypoint Inliers)
- Check 5: Geometric Aspect Ratio Compatibility

Logic:
- Flexible "OR-like" consensus: Not all checks are compulsory (not an overly strict AND gate).
- However, at least 2 independent signals must agree on the same denomination
  (or an ultra-high confidence classifier >= 0.94 without contradictions).
- A lone unverified signal (like a face or shirt) is safely rejected.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import logging
import time

from classifier import ClassificationResult
from numeral_reader import NumeralDetection
from feature_matcher import MatchResult
from color_verifier import ColorVerificationResult
from registry import CurrencyRegistry

logger = logging.getLogger(__name__)


@dataclass
class FusedDecision:
    """Final decision output from Fusion Engine."""
    label: str  # e.g., "INR_500", "unknown", or "unable_to_read"
    currency: Optional[str] = None
    denomination: Optional[str] = None
    confidence: float = 0.0
    status: str = "confirmed"  # "confirmed", "consensus_passed", "high_conf_bypass", "rejected"
    agreeing_checks: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


class DecisionFusionEngine:
    """Combines classifier, color, numeral reader, and matcher evidence with flexible consensus."""

    def __init__(
        self,
        registry: CurrencyRegistry,
        weights: Optional[Dict[str, float]] = None,
        min_decision_confidence: float = 0.65,
        high_conf_bypass_threshold: float = 0.93,
        min_agreeing_signals: int = 2,
        require_verifier_agreement: bool = True,
        disagreement_cooldown_seconds: float = 4.0,
    ):
        self.registry = registry
        self.weights = weights or {"classifier": 0.50, "color": 0.25, "numeral": 0.15, "matcher": 0.10}
        self.min_decision_confidence = min_decision_confidence
        self.high_conf_bypass_threshold = high_conf_bypass_threshold
        self.min_agreeing_signals = min_agreeing_signals
        self.require_verifier_agreement = require_verifier_agreement
        self.disagreement_cooldown_seconds = disagreement_cooldown_seconds

        self.last_disagreement_time: float = 0.0

    def fuse(
        self,
        cls_result: ClassificationResult,
        numeral_results: Optional[List[NumeralDetection]] = None,
        match_results: Optional[List[MatchResult]] = None,
        color_result: Optional[ColorVerificationResult] = None,
        aspect_ratio: Optional[float] = None,
    ) -> FusedDecision:
        """Fuse multiple independent signals into an authenticated decision."""
        numeral_results = numeral_results or []
        match_results = match_results or []

        top_label = cls_result.top_label
        cls_conf = cls_result.confidence

        details = {
            "classifier": {"label": top_label, "confidence": round(cls_conf, 3)},
            "color": {
                "denom": color_result.denomination if color_result else None,
                "confidence": round(color_result.confidence, 3) if color_result else 0.0,
                "name": color_result.color_name if color_result else "none",
            },
            "numeral": [d.value for d in numeral_results[:2]],
            "matcher": [(m.denomination, round(m.inlier_ratio, 3)) for m in match_results[:2]],
            "aspect": round(aspect_ratio, 2) if aspect_ratio else None,
        }

        # 1. Reject unknown or background immediately
        if top_label == "unknown" or not top_label:
            return FusedDecision(
                label="unknown",
                confidence=cls_conf,
                status="rejected",
                details=details,
            )

        currency, denom = self.registry.parse_label(top_label)

        # 2. Count independent agreeing checks for denomination 'denom'
        agreeing_signals: List[str] = []

        # Check 1: Classifier votes if confidence is sufficient
        if cls_conf >= self.min_decision_confidence:
            agreeing_signals.append("classifier")

        # Check 2: Color Verifier votes if color matches denom
        if color_result and color_result.denomination == denom and color_result.confidence >= 0.70:
            agreeing_signals.append("color")

        # Check 3: Numeral Reader votes if digit or digit-length matches
        for nd in numeral_results:
            if nd.value == denom:
                agreeing_signals.append("numeral_exact")
                break
            elif denom in ["10", "20", "50"] and nd.value == "2_digit":
                agreeing_signals.append("numeral_2digit")
                break
            elif denom in ["100", "200", "500"] and nd.value == "3_digit":
                agreeing_signals.append("numeral_3digit")
                break
            elif denom == "2000" and nd.value in ["2000", "4_digit"]:
                agreeing_signals.append("numeral_4digit")
                break

        # Check 4: Structural ORB Matcher votes if inliers match
        for mr in match_results:
            if mr.denomination == denom and (currency is None or mr.currency == currency):
                agreeing_signals.append("matcher")
                break

        # Check 5: Aspect Ratio compatibility
        if aspect_ratio is not None:
            if denom in ["10", "20", "50"] and 1.80 <= aspect_ratio <= 2.12:
                agreeing_signals.append("aspect_ratio")
            elif denom in ["100", "200", "500"] and 2.05 <= aspect_ratio <= 2.38:
                agreeing_signals.append("aspect_ratio")
            elif denom == "2000" and 2.30 <= aspect_ratio <= 2.65:
                agreeing_signals.append("aspect_ratio")

        vote_count = len(agreeing_signals)
        details["agreeing_signals"] = agreeing_signals
        details["vote_count"] = vote_count

        # 3. Check for direct contradictions (e.g. Numeral says "500" but Classifier said "100")
        has_contradiction = any(
            nd.value in ["10", "20", "50", "100", "200", "500", "2000"] and nd.value != denom
            for nd in numeral_results
        )

        # 4. Consensus Decision Logic:
        # Case A: At least 2 independent signals agree on this denomination without contradiction
        if vote_count >= self.min_agreeing_signals and not has_contradiction:
            return FusedDecision(
                label=top_label,
                currency=currency,
                denomination=denom,
                confidence=max(cls_conf, 0.85),
                status="confirmed",
                agreeing_checks=agreeing_signals,
                details=details,
            )

        # Case B: Ultra-High-Confidence Classifier Bypass (>= 0.93) without any contradiction
        if cls_conf >= self.high_conf_bypass_threshold and not has_contradiction:
            return FusedDecision(
                label=top_label,
                currency=currency,
                denomination=denom,
                confidence=cls_conf,
                status="high_conf_bypass",
                agreeing_checks=agreeing_signals,
                details=details,
            )

        # Case C: Only 1 signal fired or there was a contradiction -> Reject to avoid false alarm
        return FusedDecision(
            label="unknown",
            confidence=cls_conf,
            status="rejected",
            agreeing_checks=agreeing_signals,
            details=details,
        )
