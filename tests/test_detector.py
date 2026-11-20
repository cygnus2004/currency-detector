"""Unit tests for Detection Math and Vectorized Non-Maximum Suppression."""

import numpy as np
from detector import nms_numpy, Detection, CurrencyDetector


def test_nms_numpy_suppresses_overlapping_boxes():
    """Verify NMS suppresses lower-confidence boxes with high IoU."""
    boxes = np.array([
        [100.0, 100.0, 200.0, 200.0],  # Box A
        [102.0, 101.0, 198.0, 199.0],  # Box B: almost identical to Box A (high IoU)
        [400.0, 400.0, 500.0, 500.0],  # Box C: completely disjoint
    ], dtype=np.float32)

    scores = np.array([0.90, 0.75, 0.85], dtype=np.float32)

    keep = nms_numpy(boxes, scores, iou_threshold=0.5)

    # Should keep Box A (idx 0) and Box C (idx 2); Box B (idx 1) should be suppressed
    assert 0 in keep
    assert 2 in keep
    assert 1 not in keep
    assert len(keep) == 2


def test_nms_numpy_handles_empty_input():
    """Verify NMS gracefully handles zero detections."""
    boxes = np.empty((0, 4), dtype=np.float32)
    scores = np.empty((0,), dtype=np.float32)
    keep = nms_numpy(boxes, scores, iou_threshold=0.5)
    assert keep == []


def test_detection_dataclass_contract():
    """Verify Detection dataclass holds expected attributes and tuple conversions."""
    det = Detection(
        class_id=3,
        label="100",
        confidence=0.92,
        bbox=(50.0, 60.0, 400.0, 250.0),
    )
    assert det.class_id == 3
    assert det.label == "100"
    assert det.confidence == 0.92
    assert det.bbox == (50.0, 60.0, 400.0, 250.0)

    t = det.to_tuple()
    assert t == (3, "100", 0.92, (50.0, 60.0, 400.0, 250.0))


def test_detector_postprocessing_synthetic():
    """Verify output tensor decoding logic for YOLOv8/v11 tensor layout."""
    # Create detector instance in dry mode without loading session
    detector = CurrencyDetector.__new__(CurrencyDetector)
    detector.classes = ["10", "20", "50", "100", "200", "500"]
    detector.input_size = (640, 640)
    detector.conf_threshold = 0.75
    detector.iou_threshold = 0.45

    # Synthesize YOLOv8 format output: [1, 4 + 6_classes, 8400]
    num_anchors = 8400
    tensor = np.zeros((1, 10, num_anchors), dtype=np.float32)

    # Set anchor 42 to predict ₹500 (class 5) at center (cx=320, cy=320, w=200, h=100)
    tensor[0, 0, 42] = 320.0  # cx
    tensor[0, 1, 42] = 320.0  # cy
    tensor[0, 2, 42] = 200.0  # w
    tensor[0, 3, 42] = 100.0  # h
    tensor[0, 4 + 5, 42] = 0.94  # class 5 ("500") score

    # Set anchor 100 to predict low confidence ₹10 (should be filtered)
    tensor[0, 0, 100] = 100.0
    tensor[0, 1, 100] = 100.0
    tensor[0, 2, 100] = 50.0
    tensor[0, 3, 100] = 50.0
    tensor[0, 4 + 0, 100] = 0.40  # < 0.75

    detections = detector.postprocess(
        tensor,
        orig_shape=(720, 1280),
        ratio=(0.5, 0.5),
        padding=(0.0, 140.0),
    )

    assert len(detections) == 1
    det = detections[0]
    assert det.label == "500"
    assert det.class_id == 5
    assert det.confidence >= 0.90


def test_banknote_localizer_returns_list():
    """Verify BanknoteLocalizer.localize() returns a list of LocalizedNote objects."""
    from detector import BanknoteLocalizer, LocalizedNote
    localizer = BanknoteLocalizer(model_path="non_existent_model.onnx")
    # Blank frame
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    notes = localizer.localize(blank)
    assert isinstance(notes, list)
    # Synthetic frame with a bright rectangle (banknote shape)
    synth = np.zeros((480, 640, 3), dtype=np.uint8)
    synth[100:300, 150:500] = 200
    notes_synth = localizer.localize(synth)
    assert isinstance(notes_synth, list)
    for n in notes_synth:
        assert isinstance(n, LocalizedNote)
        assert n.crop is not None
        assert n.crop.shape == (128, 256, 3)
