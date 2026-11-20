"""Stage 1: Generic Banknote Localizer and Perspective Correction.

Implements single-class ('banknote') YOLOv8n/v11n ONNX inference via ONNX Runtime
with dynamic execution provider fallback (CUDA -> DirectML/CoreML -> CPU),
vectorized NMS, and 4-corner perspective unwarping to produce canonical upright crops.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Sequence, Any
import logging
import os
import cv2
import numpy as np

from utils import letterbox, scale_coords

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class LocalizedNote:
    """Represents a localized banknote candidate."""
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in original frame coordinates
    confidence: float
    crop: np.ndarray  # Perspective-warped or rectangular cropped image patch
    corners: Optional[np.ndarray] = None  # (4, 2) corner points if quadrilateral detected
    is_perspective_corrected: bool = False


@dataclass
class Detection:
    """Legacy detection interface for backwards compatibility."""
    class_id: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]

    def to_tuple(self) -> Tuple[int, str, float, Tuple[float, float, float, float]]:
        return (self.class_id, self.label, self.confidence, self.bbox)


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
    """Vectorized Non-Maximum Suppression (NMS)."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def order_corner_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points in clockwise order: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def perspective_warp_note(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    target_size: Tuple[int, int] = (256, 128),
    margin_ratio: float = 0.04
) -> Tuple[np.ndarray, bool]:
    """Perspective-correct banknote candidate to canonical upright rectangle.

    Attempts to extract 4 corners via contour polygon approximation.
    Falls back to straight bounding-box crop with margin.
    """
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Add margin
    bw = x2 - x1
    bh = y2 - y1
    pad_w = int(bw * margin_ratio)
    pad_h = int(bh * margin_ratio)

    mx1 = max(0, x1 - pad_w)
    my1 = max(0, y1 - pad_h)
    mx2 = min(w_frame, x2 + pad_w)
    my2 = min(h_frame, y2 + pad_h)

    crop_raw = frame[my1:my2, mx1:mx2]
    if crop_raw.size == 0:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8), False

    # Try detecting 4 corners inside the bounding box
    gray = cv2.cvtColor(crop_raw, cv2.COLOR_BGR2GRAY) if crop_raw.ndim == 3 else crop_raw
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (crop_raw.shape[0] * crop_raw.shape[1]) * 0.40

    quad_pts = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad_pts = approx.reshape(4, 2)
                break

    tw, th = target_size
    if quad_pts is not None:
        # Order corners and warp
        ordered = order_corner_points(quad_pts.astype(np.float32))
        dst_pts = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)

        # Check orientation: if vertical, rotate target coordinates
        w_side = np.linalg.norm(ordered[0] - ordered[1])
        h_side = np.linalg.norm(ordered[0] - ordered[3])
        if h_side > w_side:  # note held vertically
            dst_pts = np.array([[0, th - 1], [0, 0], [tw - 1, 0], [tw - 1, th - 1]], dtype=np.float32)

        M = cv2.getPerspectiveTransform(ordered, dst_pts)
        warped = cv2.warpPerspective(crop_raw, M, (tw, th), flags=cv2.INTER_LINEAR)
        return warped, True

    # Fallback: Plain resize of margin crop
    # If height > width, rotate 90 degrees to ensure horizontal orientation
    if crop_raw.shape[0] > crop_raw.shape[1]:
        crop_raw = cv2.rotate(crop_raw, cv2.ROTATE_90_CLOCKWISE)

    plain_resized = cv2.resize(crop_raw, (tw, th), interpolation=cv2.INTER_LINEAR)
    return plain_resized, False


class BanknoteLocalizer:
    """Stage 1: YOLO Single-Class Banknote Localizer with fallback to contour localizer."""

    def __init__(
        self,
        model_path: str = "models/localizer.onnx",
        input_size: Tuple[int, int] = (640, 640),
        target_crop_size: Tuple[int, int] = (256, 128),
        conf_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        preferred_providers: Optional[Sequence[str]] = None,
        input_width: Optional[int] = None,
        input_height: Optional[int] = None,
        **kwargs: Any,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(model_path) and not os.path.exists(model_path):
            cand = os.path.join(base_dir, model_path)
            if os.path.exists(cand):
                model_path = cand

        self.model_path = model_path
        if input_width is not None and input_height is not None:
            self.input_size = (input_width, input_height)
        else:
            self.input_size = input_size
        self.target_crop_size = target_crop_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self.session: Optional[Any] = None
        self.active_provider: str = "Contour / Geometric Localizer (Rule-Based)"
        self.input_name: Optional[str] = None
        self.output_names: List[str] = []

        self.preferred_providers = list(preferred_providers) if preferred_providers else [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]

        if os.path.exists(self.model_path) and ort is not None:
            self._init_session()
        else:
            logger.info("ONNX localizer not found at '%s'. Using geometric contour localizer.", self.model_path)

    def _init_session(self) -> None:
        available = ort.get_available_providers()
        selected = [p for p in self.preferred_providers if p in available]
        if not selected:
            selected = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = max(1, os.cpu_count() or 1)

        try:
            self.session = ort.InferenceSession(self.model_path, sess_options=sess_options, providers=selected)
            self.active_provider = self.session.get_providers()[0]
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            logger.info("ONNX Localizer loaded. Provider: %s", self.active_provider)
        except Exception as e:
            logger.warning("Failed to initialize ONNX localizer session: %s. Using contour fallback.", e)
            self.session = None

    def _detect_contours(self, frame: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
        """Fallback contour-based localizer finding 4-corner rectangular banknote candidates."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        min_area = (w * h) * 0.08
        max_area = (w * h) * 0.98

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
                rect = cv2.minAreaRect(cnt)
                (_, _), (rw, rh), _ = rect
                rot_aspect = max(rw, rh) / (min(rw, rh) + 1e-5) if min(rw, rh) > 0 else aspect

                # Match authentic Indian Banknote aspect ratio (1.35 to 2.80)
                if (1.35 <= aspect <= 2.80) or (1.35 <= rot_aspect <= 2.80):
                    solidity = area / ((bw * bh) + 1e-5)
                    if solidity >= 0.28:
                        conf = min(0.95, 0.55 + (area / (w * h)) * 0.40)
                        candidates.append((float(bx), float(by), float(bx + bw), float(by + bh), conf))

        return candidates

    def localize(self, frame: np.ndarray) -> List[LocalizedNote]:
        """Localize banknotes in frame and return perspective-corrected crops."""
        if frame is None or frame.size == 0:
            return []

        h_orig, w_orig = frame.shape[:2]
        boxes_with_conf = []

        # Fast path: Real-time geometric contour detector (~15ms on CPU)
        boxes_with_conf = self._detect_contours(frame)

        # Fallback to ONNX localizer only if contour detector found no rectangular banknote
        if not boxes_with_conf and self.session is not None:
            # YOLOv8/v11 Single-Class inference
            padded, ratio, padding = letterbox(frame, new_shape=self.input_size, auto=False)
            rgb = padded[:, :, ::-1] if padded.ndim == 3 else cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
            tensor = rgb.astype(np.float32) / 255.0
            tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
            tensor = np.ascontiguousarray(tensor)

            outputs = self.session.run(self.output_names, {self.input_name: tensor})
            preds = outputs[0]
            if preds.ndim == 3 and preds.shape[1] < preds.shape[2]:
                preds = np.transpose(preds, (0, 2, 1))
            preds = preds[0]  # [anchors, 5] (cx, cy, w, h, conf)

            scores = preds[:, 4]
            mask = scores >= self.conf_threshold
            if np.any(mask):
                xywh = preds[mask, :4]
                s = scores[mask]
                x1 = xywh[:, 0] - xywh[:, 2] / 2.0
                y1 = xywh[:, 1] - xywh[:, 3] / 2.0
                x2 = xywh[:, 0] + xywh[:, 2] / 2.0
                y2 = xywh[:, 1] + xywh[:, 3] / 2.0
                xyxy = np.stack([x1, y1, x2, y2], axis=1)

                keep = nms_numpy(xyxy, s, iou_threshold=self.iou_threshold)
                if keep:
                    scaled = scale_coords(xyxy[keep], (h_orig, w_orig), self.input_size, ratio, padding)
                    for b, score in zip(scaled, s[keep]):
                        bw = b[2] - b[0]
                        bh = b[3] - b[1]
                        aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
                        # Filter to banknote aspect ratios (1.35 to 2.8); ignore square face/person boxes
                        if 1.35 <= aspect <= 2.8:
                            boxes_with_conf.append((b[0], b[1], b[2], b[3], float(score)))

        results = []
        for x1, y1, x2, y2, conf in boxes_with_conf:
            bbox = (float(x1), float(y1), float(x2), float(y2))
            crop_warped, is_warped = perspective_warp_note(frame, bbox, target_size=self.target_crop_size)
            results.append(
                LocalizedNote(
                    bbox=bbox,
                    confidence=conf,
                    crop=crop_warped,
                    is_perspective_corrected=is_warped,
                )
            )
        return results

    def postprocess(
        self,
        output_tensor: np.ndarray,
        orig_shape: Tuple[int, int],
        ratio: Tuple[float, float],
        padding: Tuple[float, float],
    ) -> List[Detection]:
        """Decode raw YOLOv8/v11 output tensor and perform confidence filtering & NMS."""
        predictions = output_tensor
        if predictions.ndim == 3:
            if predictions.shape[1] < predictions.shape[2]:
                predictions = np.transpose(predictions, (0, 2, 1))
            predictions = predictions[0]

        if predictions.size == 0:
            return []

        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]

        class_ids = np.argmax(class_scores, axis=-1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return []

        filtered_boxes_xywh = boxes_xywh[mask]
        filtered_scores = confidences[mask]
        filtered_classes = class_ids[mask]

        cx = filtered_boxes_xywh[:, 0]
        cy = filtered_boxes_xywh[:, 1]
        w = filtered_boxes_xywh[:, 2]
        h = filtered_boxes_xywh[:, 3]

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_indices = nms_numpy(boxes_xyxy, filtered_scores, iou_threshold=self.iou_threshold)
        if not keep_indices:
            return []

        nms_boxes = boxes_xyxy[keep_indices]
        nms_scores = filtered_scores[keep_indices]
        nms_classes = filtered_classes[keep_indices]

        scaled_boxes = scale_coords(nms_boxes, orig_shape=orig_shape, new_shape=self.input_size, ratio=ratio, padding=padding)

        detections = []
        classes_list = getattr(self, "classes", ["10", "20", "50", "100", "200", "500"])
        for box, score, cid in zip(scaled_boxes, nms_scores, nms_classes):
            cid_int = int(cid)
            lbl = classes_list[cid_int] if cid_int < len(classes_list) else str(cid_int)
            detections.append(Detection(class_id=cid_int, label=lbl, confidence=float(score), bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
        return detections


CurrencyDetector = BanknoteLocalizer
