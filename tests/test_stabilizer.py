"""Unit tests for Temporal Stabilization Buffer."""

from dataclasses import dataclass
from stabilizer import TemporalStabilizer, StabilizerResult


@dataclass
class MockDetection:
    label: str
    confidence: float


def test_stabilizer_requires_three_hits_for_announcement():
    """Verify that a note must appear in >= 3 out of 5 frames before triggering."""
    stab = TemporalStabilizer(buffer_size=5, min_hits=3, min_conf=0.75)

    # Frame 1: ₹100 note detected
    res1 = stab.update([MockDetection(label="100", confidence=0.85)])
    assert res1.event is None

    # Frame 2: ₹100 note detected
    res2 = stab.update([MockDetection(label="100", confidence=0.88)])
    assert res2.event is None

    # Frame 3: ₹100 note detected -> Should trigger stability
    res3 = stab.update([MockDetection(label="100", confidence=0.90)])
    assert res3.event == "denomination"
    assert res3.label == "100"
    assert res3.confidence >= 0.85


def test_stabilizer_filters_low_confidence():
    """Verify detections below min_conf (0.75) are discarded."""
    stab = TemporalStabilizer(buffer_size=5, min_hits=3, min_conf=0.75)

    # 4 frames with low confidence (< 0.75)
    for _ in range(4):
        res = stab.update([MockDetection(label="500", confidence=0.60)])
        assert res.event is None

    # Frame 5: One high confidence detection is not enough (needs 3)
    res = stab.update([MockDetection(label="500", confidence=0.92)])
    assert res.event is None


def test_stabilizer_detects_conflict_between_multiple_notes():
    """Verify conflict event when two denominations are concurrently stable."""
    stab = TemporalStabilizer(
        buffer_size=5, min_hits=3, min_conf=0.75, conflict_confidence_margin=0.20
    )

    # Both ₹100 and ₹500 visible concurrently in 3 frames
    for _ in range(3):
        res = stab.update([
            MockDetection(label="100", confidence=0.85),
            MockDetection(label="500", confidence=0.86),
        ])

    assert res.event == "conflict"
    assert res.label == "conflict"


def test_stabilizer_resets_after_n_empty_frames():
    """Verify buffer clears after reset_after_misses (default 10)."""
    stab = TemporalStabilizer(
        buffer_size=5, min_hits=3, min_conf=0.75, reset_after_misses=5
    )

    # Stabilize ₹20 note (3 frames)
    for _ in range(3):
        stab.update([MockDetection(label="20", confidence=0.90)])

    assert len(stab.buffer) == 3

    # Send 5 empty frames to trigger reset
    for _ in range(5):
        stab.update([])

    assert len(stab.buffer) == 0
    assert stab.consecutive_misses == 5


def test_stabilizer_handles_single_dominant_stable_note():
    """Verify that when one note is stable and a transient noise note appears, dominant note wins."""
    stab = TemporalStabilizer(buffer_size=5, min_hits=3, min_conf=0.75)

    # 3 frames of ₹200
    stab.update([MockDetection(label="200", confidence=0.95)])
    stab.update([MockDetection(label="200", confidence=0.92)])
    res = stab.update([
        MockDetection(label="200", confidence=0.94),
        MockDetection(label="10", confidence=0.76),  # single hit noise
    ])

    assert res.event == "denomination"
    assert res.label == "200"
