"""Temporal stabilization buffer for currency detection.

Filters instantaneous false positives and stabilizes predictions using rolling
consensus voting across recent frames. Handles multi-note conflicts and idle resets.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class StabilizerResult:
    """Result emitted by the stabilizer after evaluating the rolling window."""
    event: Optional[str]  # "denomination", "conflict", or None
    label: Optional[str]  # e.g., "100", "conflict", or None
    confidence: float = 0.0
    stable_hits: int = 0
    candidate_scores: Dict[str, float] = field(default_factory=dict)


class TemporalStabilizer:
    """Maintains a rolling window of detections and applies consensus voting."""

    def __init__(
        self,
        buffer_size: int = 5,
        min_hits: int = 3,
        min_conf: float = 0.75,
        reset_after_misses: int = 10,
        conflict_confidence_margin: float = 0.15,
    ):
        """Initialize stabilizer.

        Args:
            buffer_size: Number of recent frames tracked (default 5).
            min_hits: Minimum occurrences within buffer to achieve stability (default 3).
            min_conf: Minimum confidence threshold per frame detection (default 0.75).
            reset_after_misses: Consecutive empty frames before buffer clears (default 10).
            conflict_confidence_margin: Maximum confidence difference to treat two
                co-occurring stable notes as conflicting.
        """
        self.buffer_size = buffer_size
        self.min_hits = min_hits
        self.min_conf = min_conf
        self.reset_after_misses = reset_after_misses
        self.conflict_confidence_margin = conflict_confidence_margin

        # Buffer stores a list of valid (label, confidence) tuples for each frame
        self.buffer: deque[List[Tuple[str, float]]] = deque(maxlen=buffer_size)
        self.consecutive_misses = 0
        self.last_announced_event: Optional[str] = None

    def reset(self) -> None:
        """Clear the rolling buffer and reset miss counters."""
        self.buffer.clear()
        self.consecutive_misses = 0
        self.last_announced_event = None

    def update(self, detections: List[Any]) -> StabilizerResult:
        """Process detections from the current frame.

        Args:
            detections: List of Detection objects (or any object with .label and .confidence).

        Returns:
            StabilizerResult indicating if a denomination or conflict should be triggered.
        """
        # Filter detections for this frame by confidence threshold
        frame_candidates: List[Tuple[str, float]] = []
        if detections:
            for det in detections:
                label = getattr(det, "label", None)
                conf = getattr(det, "confidence", 0.0)
                if label is not None and conf >= self.min_conf:
                    frame_candidates.append((str(label), float(conf)))

        # Handle empty frame (miss)
        if not frame_candidates:
            self.consecutive_misses += 1
            # Append empty list to rolling buffer to push older frames out
            self.buffer.append([])

            if self.consecutive_misses >= self.reset_after_misses:
                if len(self.buffer) > 0:
                    logger.debug(
                        "No note seen for %d frames. Resetting stabilizer buffer.",
                        self.consecutive_misses,
                    )
                self.buffer.clear()
                self.last_announced_event = None

            return StabilizerResult(event=None, label=None)

        # We have valid detections in this frame
        self.consecutive_misses = 0
        self.buffer.append(frame_candidates)

        # Aggregate candidate statistics across the current buffer
        # A frame counts as 1 hit for a label regardless of duplicate bounding boxes
        label_hits: Dict[str, int] = {}
        label_conf_sums: Dict[str, float] = {}
        concurrent_frames: Dict[Tuple[str, str], int] = {}

        for frame_dets in self.buffer:
            seen_in_frame: Dict[str, float] = {}
            for lbl, c in frame_dets:
                # Keep highest confidence for that label if duplicated in same frame
                if lbl not in seen_in_frame or c > seen_in_frame[lbl]:
                    seen_in_frame[lbl] = c

            for lbl, c in seen_in_frame.items():
                label_hits[lbl] = label_hits.get(lbl, 0) + 1
                label_conf_sums[lbl] = label_conf_sums.get(lbl, 0.0) + c

            # Check co-occurrence in same frame
            labels_in_frame = list(seen_in_frame.keys())
            for i in range(len(labels_in_frame)):
                for j in range(i + 1, len(labels_in_frame)):
                    pair = tuple(sorted([labels_in_frame[i], labels_in_frame[j]]))
                    concurrent_frames[pair] = concurrent_frames.get(pair, 0) + 1

        # Determine stable candidates (hits >= min_hits and avg_conf >= min_conf)
        stable_candidates: List[Tuple[str, int, float]] = []  # (label, hits, avg_conf)
        candidate_avg_confs: Dict[str, float] = {}

        for lbl, hits in label_hits.items():
            avg_conf = label_conf_sums[lbl] / hits
            candidate_avg_confs[lbl] = avg_conf
            if hits >= self.min_hits and avg_conf >= self.min_conf:
                stable_candidates.append((lbl, hits, avg_conf))

        if not stable_candidates:
            return StabilizerResult(
                event=None, label=None, candidate_scores=candidate_avg_confs
            )

        # Sort candidates by average confidence descending, then by hits descending
        stable_candidates.sort(key=lambda x: (x[2], x[1]), reverse=True)

        # Check for multi-note conflict if 2 or more distinct denominations are stable
        if len(stable_candidates) >= 2:
            top_label, top_hits, top_conf = stable_candidates[0]
            second_label, second_hits, second_conf = stable_candidates[1]

            pair = tuple(sorted([top_label, second_label]))
            co_occurrences = concurrent_frames.get(pair, 0)

            # Conflict condition:
            # 1. Both denominations frequently seen concurrently in the same frames (>= 2 frames), OR
            # 2. Both meet the stable threshold and their confidences are close (diff <= margin)
            conf_diff = abs(top_conf - second_conf)
            if co_occurrences >= 2 or conf_diff <= self.conflict_confidence_margin:
                logger.info(
                    "Conflict detected between stable notes ₹%s and ₹%s.",
                    top_label,
                    second_label,
                )
                return StabilizerResult(
                    event="conflict",
                    label="conflict",
                    confidence=max(top_conf, second_conf),
                    stable_hits=max(top_hits, second_hits),
                    candidate_scores=candidate_avg_confs,
                )

            # If not conflicting, announce the highest-confidence stable one
            return StabilizerResult(
                event="denomination",
                label=top_label,
                confidence=top_conf,
                stable_hits=top_hits,
                candidate_scores=candidate_avg_confs,
            )

        # Exactly one stable denomination
        best_label, best_hits, best_conf = stable_candidates[0]
        return StabilizerResult(
            event="denomination",
            label=best_label,
            confidence=best_conf,
            stable_hits=best_hits,
            candidate_scores=candidate_avg_confs,
        )
