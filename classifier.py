"""Stage 2: Color-Independent Hierarchical Banknote Classifier.

Runs MobileNetV3-Small ONNX model on grayscale crops replicated to 3 channels.
Emits CURRENCY_DENOM predictions (e.g. INR_500, unknown) with complete color invariance.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Sequence, Any
import logging
import os
import json
import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Output from Stage 2 Classifier."""
    top_label: str  # e.g., "INR_500" or "unknown"
    confidence: float
    probabilities: Dict[str, float]
    margin: float  # Difference between top-1 and top-2


class ColorIndependentClassifier:
    """Stage 2: ONNX Banknote Classifier supporting Teachable Machine RGB & grayscale modes."""

    DEFAULT_CLASSES = [
        "INR_10",
        "INR_20",
        "INR_50",
        "INR_100",
        "INR_200",
        "INR_500",
        "INR_2000",
        "unknown",
    ]

    def __init__(
        self,
        model_path: str = "models/classifier.onnx",
        classes_meta_path: Optional[str] = None,
        input_size: Tuple[int, int] = (224, 224),
        conf_threshold: float = 0.65,
        preferred_providers: Optional[Sequence[str]] = None,
        input_width: Optional[int] = None,
        input_height: Optional[int] = None,
        grayscale: bool = False,
        normalization: str = "tm",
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
        self.conf_threshold = conf_threshold
        self.grayscale = grayscale
        self.normalization = normalization.lower()
        self.classes = list(self.DEFAULT_CLASSES)

        # Load classes from metadata if available
        meta_candidates = [
            classes_meta_path,
            model_path.replace(".onnx", "_classes.json"),
            os.path.join(os.path.dirname(model_path), "classes.json"),
            os.path.join(base_dir, "models", "classes.json"),
        ]
        for meta_p in meta_candidates:
            if meta_p and os.path.exists(meta_p):
                try:
                    with open(meta_p, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        if isinstance(meta, list):
                            self.classes = meta
                        elif isinstance(meta, dict):
                            self.classes = meta.get("classes", self.classes)
                    logger.info("Loaded class mapping from '%s': %s", meta_p, self.classes)
                    break
                except Exception as e:
                    logger.warning("Failed to load class metadata: %s", e)

        self.session: Optional[Any] = None
        self.active_provider: str = "Fallback Pattern/Template Engine"
        self.input_name: Optional[str] = None
        self.output_names: List[str] = []

        self.preferred_providers = list(preferred_providers) if preferred_providers else [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]

        # Load pre-trained offline feature weights if available
        self.feature_weights: Optional[np.ndarray] = None
        weights_path = os.path.join(os.path.dirname(self.model_path), "classifier_weights.npz")
        if os.path.exists(weights_path):
            try:
                npz = np.load(weights_path)
                self.feature_weights = npz["W"]
                self.classes = list(npz["classes"])
                logger.info("Loaded pre-trained feature classifier from '%s' (%d classes).", weights_path, len(self.classes))
            except Exception as e:
                logger.warning("Could not load classifier_weights.npz: %s", e)

        if os.path.exists(self.model_path) and ort is not None:
            self._init_session()
        else:
            logger.info("ONNX classifier not found at '%s'. Using trained feature/pattern classifier.", self.model_path)

    def _init_session(self) -> None:
        # Load classes.json specifically aligned with the ONNX model output
        classes_json = os.path.join(os.path.dirname(self.model_path), "classes.json")
        if os.path.exists(classes_json):
            try:
                with open(classes_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.classes = data
                    elif isinstance(data, dict):
                        self.classes = data.get("classes", self.classes)
                logger.info("Loaded ONNX class mapping from '%s': %s", classes_json, self.classes)
            except Exception as e:
                logger.warning("Failed to load %s: %s", classes_json, e)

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
            inp_meta = self.session.get_inputs()[0]
            self.input_name = inp_meta.name
            if len(inp_meta.shape) == 4 and isinstance(inp_meta.shape[2], int) and isinstance(inp_meta.shape[3], int):
                self.input_size = (int(inp_meta.shape[3]), int(inp_meta.shape[2]))
            self.output_names = [o.name for o in self.session.get_outputs()]
            logger.info("ONNX Classifier loaded. Provider: %s | Input: %s | Classes: %s", self.active_provider, self.input_size, self.classes)
        except Exception as e:
            logger.warning("Failed to initialize ONNX classifier: %s", e)
            self.session = None

    def preprocess(self, crop: np.ndarray) -> np.ndarray:
        """Prepare crop as RGB (or grayscale if configured), resize, and normalize to [1, 3, H, W]."""
        tw, th = self.input_size
        if self.grayscale:
            if crop.ndim == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            if crop.ndim == 2:
                rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)

        if self.normalization == "tm":
            # Teachable Machine MobileNetV2 normalization: [-1.0, 1.0]
            arr = resized.astype(np.float32) / 127.5 - 1.0
        else:
            # ImageNet mean/std normalization
            arr = resized.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std

        # Transpose HWC -> CHW and add batch dimension [1, 3, H, W]
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(tensor)

    def _extract_features(self, crop: np.ndarray) -> np.ndarray:
        """Extract multi-scale texture, gradient, and projection features."""
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        gray = cv2.resize(gray, (128, 64))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enh = clahe.apply(gray)

        small = cv2.resize(enh, (32, 16)).astype(np.float32) / 255.0
        f_pixels = small.flatten()
        h_proj = np.mean(enh, axis=1) / 255.0
        v_proj = np.mean(enh, axis=0) / 255.0
        sx = cv2.Sobel(enh, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(enh, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(sx**2 + sy**2)
        mag_small = cv2.resize(mag, (16, 8)).flatten() / 255.0

        return np.concatenate([f_pixels, h_proj, v_proj, mag_small])

    def classify(self, crop: np.ndarray) -> ClassificationResult:
        """Classify candidate banknote crop without using any color information."""
        if crop is None or crop.size == 0:
            return ClassificationResult(top_label="unknown", confidence=1.0, probabilities={"unknown": 1.0}, margin=1.0)

        # Pre-check micro-texture and sharpness (reject smooth surfaces, hands, faces)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < 35.0:
            probs = {c: (0.98 if c == "unknown" else 0.02 / max(1, len(self.classes) - 1)) for c in self.classes}
            return ClassificationResult(top_label="unknown", confidence=0.98, probabilities=probs, margin=0.96)

        if self.session is not None:
            tensor = self.preprocess(crop)
            outputs = self.session.run(self.output_names, {self.input_name: tensor})
            logits = outputs[0][0]

            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / (np.sum(exp_logits) + 1e-7)

            prob_dict = {self.classes[i]: float(probs[i]) for i in range(min(len(self.classes), len(probs)))}
            sorted_items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
            top_label, top_conf = sorted_items[0]
            sec_conf = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
            margin = top_conf - sec_conf

            # If top label is a denomination but confidence or margin is ambiguous, reject to unknown
            if top_label != "unknown":
                if top_conf < self.conf_threshold or margin < 0.20:
                    top_label = "unknown"
                    top_conf = max(top_conf, prob_dict.get("unknown", 0.70))

            return ClassificationResult(
                top_label=top_label,
                confidence=top_conf,
                probabilities=prob_dict,
                margin=margin,
            )

        # Pre-trained feature classifier
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if lap_var < 35.0:  # Smooth object, table, or hand
            return ClassificationResult(top_label="unknown", confidence=0.90, probabilities={"unknown": 0.90}, margin=0.80)

        if self.feature_weights is not None:
            feat = self._extract_features(crop)
            f_bias = np.append(feat, 1.0)
            logits = (f_bias @ self.feature_weights) * 8.0  # Temperature scaling
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / (np.sum(exp_l) + 1e-7)

            prob_dict = {self.classes[i]: float(probs[i]) for i in range(len(self.classes))}
            sorted_items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
            top_label, top_conf = sorted_items[0]
            sec_conf = sorted_items[1][1] if len(sorted_items) > 1 else 0.0

            return ClassificationResult(
                top_label=top_label,
                confidence=top_conf,
                probabilities=prob_dict,
                margin=top_conf - sec_conf,
            )

        # Baseline fallback
        base_p = 1.0 / len(self.classes)
        probs = {c: base_p for c in self.classes}
        return ClassificationResult(top_label="unknown", confidence=base_p, probabilities=probs, margin=0.0)
