"""Unit tests for Multi-Signal Decision Fusion Logic."""

from fusion import DecisionFusionEngine, FusedDecision
from classifier import ClassificationResult
from numeral_reader import NumeralDetection
from feature_matcher import MatchResult
from registry import CurrencyRegistry


def test_fusion_high_confidence_bypass():
    """Verify high-confidence classifier prediction bypasses verifier requirement."""
    reg = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR"])
    fusion = DecisionFusionEngine(registry=reg, high_conf_bypass_threshold=0.88)

    cls_res = ClassificationResult(
        top_label="INR_500",
        confidence=0.92,
        probabilities={"INR_500": 0.92, "unknown": 0.08},
        margin=0.84,
    )

    decision = fusion.fuse(cls_res, numeral_results=[], match_results=[])
    assert decision.status == "high_conf_bypass"
    assert decision.label == "INR_500"
    assert decision.denomination == "500"


def test_fusion_requires_verifier_agreement():
    """Verify moderate-confidence prediction requires numeral or matcher agreement."""
    reg = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR"])
    fusion = DecisionFusionEngine(
        registry=reg,
        min_decision_confidence=0.68,
        high_conf_bypass_threshold=0.88,
        require_verifier_agreement=True,
    )

    cls_res = ClassificationResult(
        top_label="INR_100",
        confidence=0.75,
        probabilities={"INR_100": 0.75, "INR_50": 0.25},
        margin=0.50,
    )

    # 1. Disagreeing numeral (numeral says 50, classifier says 100) -> unable to read or rejected
    num_disagree = [NumeralDetection(value="50", confidence=0.80, region_name="corner")]
    decision_disagree = fusion.fuse(cls_res, numeral_results=num_disagree, match_results=[])
    assert decision_disagree.status in ["unable_to_read", "rejected"]

    # 2. Agreeing numeral (numeral says 100) -> confirmed
    num_agree = [NumeralDetection(value="100", confidence=0.85, region_name="corner")]
    decision_agree = fusion.fuse(cls_res, numeral_results=num_agree, match_results=[])
    assert decision_agree.status == "confirmed"
    assert decision_agree.label == "INR_100"


def test_fusion_rejects_unknown():
    """Verify unknown label is rejected immediately."""
    reg = CurrencyRegistry(currencies_dir="currencies")
    fusion = DecisionFusionEngine(registry=reg)

    cls_res = ClassificationResult(
        top_label="unknown",
        confidence=0.85,
        probabilities={"unknown": 0.85},
        margin=0.85,
    )

    decision = fusion.fuse(cls_res, numeral_results=[], match_results=[])
    assert decision.status == "rejected"
    assert decision.label == "unknown"
