"""Unit tests for Image Preprocessing and Geometry Transformations."""

import numpy as np
from utils import letterbox, scale_coords, preprocess_frame


def test_letterbox_aspect_ratio_and_padding():
    """Verify letterbox resizes image keeping aspect ratio with symmetric padding."""
    # Input image 1280x720 (16:9 ratio)
    h_orig, w_orig = 720, 1280
    dummy_img = np.zeros((h_orig, w_orig, 3), dtype=np.uint8)

    target_size = (640, 640)
    padded, ratio, (dw, dh) = letterbox(dummy_img, new_shape=target_size, auto=False)

    # Output dimensions must match target
    assert padded.shape[:2] == (640, 640)

    # Scale ratio: min(640/720, 640/1280) = 640/1280 = 0.5
    expected_ratio = 640 / 1280
    assert abs(ratio[0] - expected_ratio) < 1e-4

    # Height should be resized to 720 * 0.5 = 360
    # Remaining padding height: (640 - 360) / 2 = 140 on top and bottom
    assert abs(dh - 140.0) < 1.0
    assert abs(dw - 0.0) < 1.0


def test_scale_coords_inversion():
    """Verify coordinates from letterbox space map accurately back to original image space."""
    orig_shape = (720, 1280)
    target_shape = (640, 640)

    # Let's say a box is detected at center of the letterboxed image:
    # y ranges from 140 to 500 (height = 360), x ranges from 0 to 640 (width = 640)
    boxes_letterbox = np.array([
        [0.0, 140.0, 640.0, 500.0],   # covers full original frame
        [160.0, 230.0, 480.0, 410.0],  # centered half-size box
    ], dtype=np.float32)

    scaled = scale_coords(
        boxes_letterbox,
        orig_shape=orig_shape,
        new_shape=target_shape,
    )

    # First box should map to original image corners [0, 0, 1280, 720]
    assert abs(scaled[0, 0] - 0.0) < 1.0
    assert abs(scaled[0, 1] - 0.0) < 1.0
    assert abs(scaled[0, 2] - 1280.0) < 1.0
    assert abs(scaled[0, 3] - 720.0) < 1.0

    # Second box should map to centered sub-region [320, 180, 960, 540]
    assert abs(scaled[1, 0] - 320.0) < 1.0
    assert abs(scaled[1, 1] - 180.0) < 1.0
    assert abs(scaled[1, 2] - 960.0) < 1.0
    assert abs(scaled[1, 3] - 540.0) < 1.0


def test_scale_coords_clipping():
    """Verify that bounding boxes that overshoot letterbox bounds are clipped."""
    orig_shape = (720, 1280)
    out_of_bounds = np.array([[-50.0, -20.0, 1000.0, 800.0]], dtype=np.float32)

    scaled = scale_coords(out_of_bounds, orig_shape=orig_shape)
    assert scaled[0, 0] >= 0.0
    assert scaled[0, 1] >= 0.0
    assert scaled[0, 2] <= 1280.0
    assert scaled[0, 3] <= 720.0


def test_preprocess_frame_execution():
    """Verify preprocess_frame maintains array shapes."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 120
    processed = preprocess_frame(frame, enable_clahe=True, enable_bilateral=False)
    assert processed.shape == frame.shape
