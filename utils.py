"""Image preprocessing, coordinate scaling, and visualization utilities.

Designed for low-latency currency detection pipelines with accessibility-focused
high-contrast overlays.
"""

from typing import Tuple, List, Optional, Any, Dict
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = True,
    stride: int = 32,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """Resize and pad image while meeting stride-multiple constraints.

    Args:
        img: Input image as numpy array (H, W, C).
        new_shape: Target dimensions (height, width).
        color: Padding color value. Default (114, 114, 114).
        auto: Minimum rectangle padding.
        scale_fill: Stretch image without maintaining aspect ratio.
        scale_up: Scale up if input is smaller than new_shape.
        stride: Stride multiple constraint.

    Returns:
        padded_image: Resized and padded image.
        ratio: (ratio_w, ratio_h) scaling factors.
        padding: (pad_w, pad_h) border padding added.
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:  # only scale down, do not scale up
        r = min(r, 1.0)

    # Compute padding
    ratio = (r, r)
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scale_fill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = (new_shape[1] / shape[1], new_shape[0] / shape[0])

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        if cv2 is not None:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        else:
            # Fallback for environments without OpenCV installed
            from PIL import Image
            pil_img = Image.fromarray(img)
            pil_img = pil_img.resize(new_unpad, resample=Image.BILINEAR)
            img = np.array(pil_img)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    if cv2 is not None:
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )
    else:
        # NumPy padding fallback
        pad_width = ((top, bottom), (left, right), (0, 0))
        img = np.pad(
            img,
            pad_width,
            mode="constant",
            constant_values=((color[0], color[0]), (color[1], color[1]), (color[2], color[2]))
            if img.ndim == 3 else color[0],
        )

    return img, ratio, (dw, dh)


def scale_coords(
    boxes: np.ndarray,
    orig_shape: Tuple[int, int],
    new_shape: Tuple[int, int] = (640, 640),
    ratio: Optional[Tuple[float, float]] = None,
    padding: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Rescale coordinates from letterboxed image back to original frame size.

    Args:
        boxes: Bounding boxes [N, 4] formatted as (x1, y1, x2, y2).
        orig_shape: Original image shape (height, width).
        new_shape: Letterboxed image shape (height, width).
        ratio: Precomputed (ratio_w, ratio_h) scale factors.
        padding: Precomputed (pad_w, pad_h) offsets.

    Returns:
        scaled_boxes: Coordinates transformed and clipped to original shape.
    """
    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32)

    boxes = np.copy(boxes)
    if ratio is None or padding is None:
        # Calculate ratio and padding if not provided
        r = min(new_shape[0] / orig_shape[0], new_shape[1] / orig_shape[1])
        new_unpad = (round(orig_shape[1] * r), round(orig_shape[0] * r))
        pad_w = (new_shape[1] - new_unpad[0]) / 2
        pad_h = (new_shape[0] - new_unpad[1]) / 2
        ratio = (r, r)
        padding = (pad_w, pad_h)

    pad_w, pad_h = padding
    rw, rh = ratio

    # Remove padding
    boxes[:, [0, 2]] -= pad_w
    boxes[:, [1, 3]] -= pad_h

    # Divide by ratio
    boxes[:, [0, 2]] /= rw
    boxes[:, [1, 3]] /= rh

    # Clip to original image bounds
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_shape[1])
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_shape[0])

    return boxes


def apply_clahe(
    frame: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast by applying CLAHE to the L channel of LAB image.

    Crucial for banknote feature enhancement in uneven or low-light indoor environments.
    """
    if cv2 is None:
        return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size)
    )
    l_enhanced = clahe.apply(l_channel)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_bilateral_filter(
    frame: np.ndarray,
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Smooth image noise while preserving critical banknote edges."""
    if cv2 is None:
        return frame
    return cv2.bilateralFilter(frame, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def preprocess_frame(
    frame: np.ndarray,
    enable_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    enable_bilateral: bool = False,
    bilateral_d: int = 5,
    bilateral_sigma_color: float = 50.0,
    bilateral_sigma_space: float = 50.0,
) -> np.ndarray:
    """Execute pipeline preprocessing operations on the raw camera frame."""
    out = frame
    if enable_clahe:
        out = apply_clahe(
            out, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size
        )
    if enable_bilateral:
        out = apply_bilateral_filter(
            out,
            d=bilateral_d,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space,
        )
    return out


# High-contrast palette for Indian Currency denominations (Mahatma Gandhi New Series)
# Accessible high-visibility colors:
# ₹10: Chocolate Brown -> (30, 80, 160)
# ₹20: Greenish Yellow -> (0, 215, 235)
# ₹50: Fluorescent Blue -> (235, 180, 0)
# ₹100: Lavender -> (200, 100, 180)
# ₹200: Bright Yellow -> (0, 215, 255)
# ₹500: Stone Grey / Cyan accent -> (0, 255, 120)
COLOR_PALETTE = {
    "10": (30, 80, 160),
    "20": (0, 215, 235),
    "50": (235, 180, 0),
    "100": (200, 100, 180),
    "200": (0, 215, 255),
    "500": (0, 255, 120),
}


def draw_detections(
    frame: np.ndarray,
    detections: List[Any],
    fps: Optional[float] = None,
    latency_ms: Optional[float] = None,
    announcement: Optional[str] = None,
    box_thickness: int = 3,
    font_scale: float = 0.8,
    live_debug: bool = False,
    debug_info: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render accessibility-friendly bounding boxes and status HUD onto the frame.

    Args:
        frame: BGR frame to draw on.
        detections: List of Detection objects with (.label, .confidence, .bbox).
        fps: Current processed frames per second.
        latency_ms: Processing latency in milliseconds.
        announcement: Active verbal feedback string.
        box_thickness: Line thickness for boxes.
        font_scale: Font scale for labels.
        live_debug: Toggle detailed multi-stage diagnostic overlay.
        debug_info: Diagnostic telemetry from classifier, OCR, and matcher.

    Returns:
        Frame with drawn overlays.
    """
    if cv2 is None:
        return frame

    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]

    # Draw detected notes
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        label = str(det.label)
        conf = det.confidence

        # Match color by denomination suffix if label is CURRENCY_DENOM (e.g. INR_100 -> 100)
        pure_denom = label.split("_")[-1] if "_" in label else label
        color = COLOR_PALETTE.get(pure_denom, (0, 220, 255))

        # Draw thick high-contrast bounding box
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, box_thickness)

        # Label badge
        text = f"{label} ({conf:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 2)

        # Background badge for text legibility
        badge_y1 = max(0, y1 - th - baseline - 8)
        badge_y2 = y1
        badge_x2 = min(w, x1 + tw + 10)

        cv2.rectangle(vis_frame, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        lum = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
        text_color = (0, 0, 0) if lum > 140 else (255, 255, 255)

        cv2.putText(
            vis_frame,
            text,
            (x1 + 5, y1 - baseline - 4),
            font,
            font_scale,
            text_color,
            2,
            cv2.LINE_AA,
        )

    # Top HUD Banner: Metrics (FPS, Latency)
    hud_h = 42
    cv2.rectangle(vis_frame, (0, 0), (w, hud_h), (20, 20, 20), -1)
    hud_text = []
    if fps is not None:
        hud_text.append(f"FPS: {fps:.1f}")
    if latency_ms is not None:
        hud_text.append(f"Latency: {latency_ms:.1f}ms")
    hud_text.append("Currency Accessibility Assistant")

    full_hud_str = " | ".join(hud_text)
    cv2.putText(
        vis_frame,
        full_hud_str,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Bottom Banner: Active Spoken Announcement
    if announcement:
        banner_h = 48
        cv2.rectangle(vis_frame, (0, h - banner_h), (w, h), (0, 100, 200), -1)
        banner_text = f"Speaking: \"{announcement}\""
        cv2.putText(
            vis_frame,
            banner_text,
            (15, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Live Debug Diagnostic Panel (Right side)
    if live_debug and debug_info:
        dbg_w = 340
        dbg_h = 240
        x_start = max(10, w - dbg_w - 10)
        y_start = hud_h + 10

        # Semi-transparent overlay box
        overlay = vis_frame.copy()
        cv2.rectangle(overlay, (x_start, y_start), (x_start + dbg_w, y_start + dbg_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.82, vis_frame, 0.18, 0, vis_frame)
        cv2.rectangle(vis_frame, (x_start, y_start), (x_start + dbg_w, y_start + dbg_h), (0, 200, 255), 1)

        cv2.putText(vis_frame, "LIVE DEBUG TELEMETRY", (x_start + 12, y_start + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # Stage 2 Classifier Top-3
        cls_info = debug_info.get("classifier", {})
        top3_text = cls_info.get("top3", "N/A")
        cv2.putText(vis_frame, f"Classifier: {top3_text}", (x_start + 12, y_start + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        # Numeral OCR
        num_info = debug_info.get("numeral", "None")
        cv2.putText(vis_frame, f"Numeral OCR: {num_info}", (x_start + 12, y_start + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        # Structural Matcher
        mat_info = debug_info.get("matcher", "None")
        cv2.putText(vis_frame, f"Matcher: {mat_info}", (x_start + 12, y_start + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        # Fused Decision
        fuse_info = debug_info.get("fused", "unknown")
        status_info = debug_info.get("status", "pending")
        cv2.putText(vis_frame, f"Fused Decision: {fuse_info}", (x_start + 12, y_start + 155), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
        cv2.putText(vis_frame, f"Status: {status_info}", (x_start + 12, y_start + 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return vis_frame
