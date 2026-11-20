"""Unit tests for Temporal Stabilizer on CURRENCY_DENOM labels."""

from dataclasses import dataclass
from stabilizer import TemporalStabilizer


@dataclass
class MockDetection:
    label: str
    confidence: float


def test_stabilizer_votes_on_currency_denom():
    """Verify stabilizer consensus on CURRENCY_DENOM formatted labels (e.g. INR_500)."""
    stab = TemporalStabilizer(buffer_size=5, min_hits=3, min_conf=0.70)

    # 2 frames are not enough
    assert stab.update([MockDetection("INR_500", 0.85)]).event is None
    assert stab.update([MockDetection("INR_500", 0.88)]).event is None

    # 3rd frame triggers stability
    res = stab.update([MockDetection("INR_500", 0.90)])
    assert res.event == "denomination"
    assert res.label == "INR_500"
    assert res.stable_hits >= 3


def test_stabilizer_detects_multicurrency_conflict():
    """Verify conflict alert when two different currencies or notes co-occur stably."""
    stab = TemporalStabilizer(buffer_size=5, min_hits=3, min_conf=0.70, conflict_confidence_margin=0.20)

    for _ in range(3):
        res = stab.update([
            MockDetection("INR_100", 0.85),
            MockDetection("INR_500", 0.86),
        ])

    assert res.event == "conflict"
    assert res.label == "conflict"
