"""Universal Real-Time Currency Denomination Assistant for Visually Impaired Users.

Color-Independent, Two-Stage Architecture with Multi-Signal Verification:
- Stage 1: Single-Class Banknote Localizer with 4-Corner Perspective Unwarping
- Stage 2: Color-Independent Grayscale Classifier (MobileNetV3-Small)
- Verifier A: Offline Numeral Reader with Registry Digit Whitelist
- Verifier B: Structural Feature Matcher (ORB / SIFT)
- Decision Fusion: Weighted Gated Multi-Signal Consensus
- Temporal Stabilizer: 3-of-5 Consensus Voting & Multi-Note Conflict Alert
- Non-Blocking Spoken Feedback via Windows SAPI5 / pyttsx3 / espeak
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time
from typing import Optional, Tuple, Dict, Any, List
import yaml
import numpy as np

from utils import preprocess_frame, draw_detections
from registry import CurrencyRegistry
from detector import BanknoteLocalizer, LocalizedNote
from classifier import ColorIndependentClassifier, ClassificationResult
from numeral_reader import OfflineNumeralReader, NumeralDetection
from feature_matcher import StructuralFeatureMatcher, MatchResult
from color_verifier import ColorVerifier, ColorVerificationResult
from fusion import DecisionFusionEngine, FusedDecision
from stabilizer import TemporalStabilizer, StabilizerResult
from tts_engine import OfflineTTSEngine

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

# Configure clean logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CurrencyAssistant")


class MockPipelineDetector:
    """Mock pipeline for interactive demonstration without requiring trained weights."""

    def __init__(self, registry: CurrencyRegistry):
        self.registry = registry
        self.active_provider = "Simulation / Demo Mode"
        self.active_sim_label: Optional[str] = "INR_100"
        self.sim_confidence: float = 0.94
        self.sim_conflict: bool = False

    def simulate(self, frame: np.ndarray) -> Tuple[List[LocalizedNote], List[FusedDecision]]:
        h, w = frame.shape[:2]
        if self.sim_conflict:
            # Simulate two conflicting notes in view
            n1 = LocalizedNote(bbox=(w * 0.08, h * 0.25, w * 0.48, h * 0.75), confidence=0.92, crop=np.zeros((128, 256, 3), dtype=np.uint8))
            n2 = LocalizedNote(bbox=(w * 0.52, h * 0.25, w * 0.92, h * 0.75), confidence=0.91, crop=np.zeros((128, 256, 3), dtype=np.uint8))
            f1 = FusedDecision(label="INR_100", currency="INR", denomination="100", confidence=0.92, status="confirmed")
            f2 = FusedDecision(label="INR_500", currency="INR", denomination="500", confidence=0.91, status="confirmed")
            return [n1, n2], [f1, f2]

        if not self.active_sim_label:
            return [], []

        curr, denom = self.registry.parse_label(self.active_sim_label)
        n = LocalizedNote(bbox=(w * 0.20, h * 0.25, w * 0.80, h * 0.75), confidence=self.sim_confidence, crop=np.zeros((128, 256, 3), dtype=np.uint8), is_perspective_corrected=True)
        f = FusedDecision(label=self.active_sim_label, currency=curr, denomination=denom, confidence=self.sim_confidence, status="confirmed")
        return [n], [f]


class ThreadedCamera:
    """Dedicated background thread continuously draining camera buffer for 30+ FPS zero-lag."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for video capture.")

        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened() and sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open video capture device with index {camera_index}.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        self.latest_frame: Optional[np.ndarray] = None
        self.is_running = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> "ThreadedCamera":
        self.is_running = True
        self.thread = threading.Thread(target=self._update, name="CameraGrabberThread", daemon=True)
        self.thread.start()
        start_wait = time.time()
        while self.latest_frame is None and (time.time() - start_wait < 3.0):
            time.sleep(0.01)
        return self

    def _update(self) -> None:
        while self.is_running:
            grabbed, frame = self.cap.read()
            if not grabbed:
                time.sleep(0.005)
                continue
            with self.lock:
                self.latest_frame = frame

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            if self.latest_frame is None:
                return False, None
            return True, self.latest_frame.copy()

    def stop(self) -> None:
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap and self.cap.isOpened():
            self.cap.release()
        logger.info("Camera capture released.")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_app_path(path: Optional[str], default_rel: str) -> str:
    p = path or default_rel
    if not os.path.isabs(p):
        cand = os.path.join(BASE_DIR, p)
        if os.path.exists(cand) or not os.path.exists(p):
            return cand
    return p


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration YAML file."""
    if not os.path.isabs(config_path):
        cand = os.path.join(BASE_DIR, config_path)
        if os.path.exists(cand):
            config_path = cand
    if not os.path.exists(config_path):
        logger.warning("Config file not found at %s. Using default settings.", config_path)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Color-Independent Universal Currency Denomination Assistant."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--currencies", type=str, default=None, help="Comma-separated active currencies (e.g. INR,USD)")
    parser.add_argument("--localizer", type=str, default=None, help="Path to Stage 1 Localizer ONNX model")
    parser.add_argument("--classifier", type=str, default=None, help="Path to Stage 2 Classifier ONNX model")
    parser.add_argument("--demo", action="store_true", help="Run interactive demonstration simulation mode")
    parser.add_argument("--camera", type=int, default=None, help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=None, help="Camera resolution width")
    parser.add_argument("--height", type=int, default=None, help="Camera resolution height")
    parser.add_argument("--conf", type=float, default=None, help="Decision confidence threshold")
    parser.add_argument("--iou", type=float, default=None, help="Localizer IoU threshold")
    parser.add_argument("--clahe", action="store_true", default=None, help="Enable CLAHE contrast enhancement")
    parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast enhancement")
    parser.add_argument("--grayscale", action="store_true", default=None, help="Force grayscale inference")
    parser.add_argument("--no-grayscale", action="store_true", help="Allow color frames")
    parser.add_argument("--show", action="store_true", default=None, help="Display video window")
    parser.add_argument("--headless", "--no-show", dest="headless", action="store_true", help="Audio-only mode")
    parser.add_argument("--live-debug", action="store_true", default=None, help="Overlay live multi-stage telemetry")
    parser.add_argument("--language", type=str, default=None, choices=["en", "hi"], help="Speech language (en or hi)")
    parser.add_argument("--tts-backend", type=str, default=None, choices=["pyttsx3", "espeak", "piper", "dummy"], help="Audio backend")
    parser.add_argument("--cooldown", type=float, default=None, help="Same note cooldown in seconds")
    return parser.parse_args()


class DetectionDisplayAdapter:
    """Lightweight adapter allowing FusedDecision to render via draw_detections."""
    def __init__(self, label: str, confidence: float, bbox: Tuple[float, float, float, float]):
        self.label = label
        self.confidence = confidence
        self.bbox = bbox


def run_pipeline(args: argparse.Namespace) -> None:
    config = load_config(args.config)

    # 1. Multi-Currency Registry Initialization
    currencies_dir = _resolve_app_path(config.get("currencies_dir", "currencies"), "currencies")
    active_currencies = config.get("active_currencies", ["INR"])
    if args.currencies:
        active_currencies = [c.strip().upper() for c in args.currencies.split(",")]

    registry = CurrencyRegistry(currencies_dir=currencies_dir, active_currencies=active_currencies)
    logger.info("Active Currencies: %s", [c.code for c in registry.get_all_active()])

    # CLI / Config Resolution
    loc_cfg = config.get("localizer", {})
    cls_cfg = config.get("classifier", {})
    num_cfg = config.get("numeral_reader", {})
    mat_cfg = config.get("feature_matcher", {})
    fuse_cfg = config.get("fusion", {})
    cam_cfg = config.get("camera", {})
    prep_cfg = config.get("preprocessing", {})
    stab_cfg = config.get("stabilizer", {})
    tts_cfg = config.get("tts", {})
    disp_cfg = config.get("display", {})

    localizer_path = _resolve_app_path(args.localizer or loc_cfg.get("model_path"), "models/localizer.onnx")
    classifier_path = _resolve_app_path(args.classifier or cls_cfg.get("model_path"), "models/classifier.onnx")
    references_path = _resolve_app_path(mat_cfg.get("references_dir"), "references")
    camera_index = args.camera if args.camera is not None else cam_cfg.get("index", 0)
    cam_w = args.width or cam_cfg.get("width", 1280)
    cam_h = args.height or cam_cfg.get("height", 720)
    language = args.language or tts_cfg.get("language", "en")
    tts_backend = args.tts_backend or tts_cfg.get("backend", "pyttsx3")
    cooldown = args.cooldown or tts_cfg.get("cooldown_seconds", 3.0)

    # Flags
    enable_clahe = False if args.no_clahe else (True if args.clahe else prep_cfg.get("enable_clahe", True))
    force_grayscale = False if args.no_grayscale else (True if args.grayscale else config.get("grayscale_inference", False))
    show_window = False if args.headless else (True if args.show else disp_cfg.get("show", True))
    live_debug = True if args.live_debug else disp_cfg.get("live_debug", False)

    # 2. Non-blocking TTS Audio Engine
    tts = OfflineTTSEngine(
        backend_name=tts_backend,
        rate=tts_cfg.get("rate", 165),
        volume=tts_cfg.get("volume", 1.0),
        voice_id=tts_cfg.get("voice_id", None),
        cooldown_seconds=cooldown,
        guidance_interval_seconds=tts_cfg.get("guidance_interval_seconds", 12.0),
        min_interval=tts_cfg.get("min_interval", 1.8),
        language=language,
        phrases=tts_cfg.get("phrases", None),
    )

    # 3. Pipeline Stages
    if args.demo:
        logger.info("Starting in DEMO / SIMULATION mode.")
        logger.info("Demo controls: 1=₹10, 2=₹20, 5=₹50, h=₹100, t=₹200, f=₹500, c=Conflict, Space=Clear, q=Exit.")
        mock_detector = MockPipelineDetector(registry)
        localizer = None
        classifier = None
        numeral_reader = None
        feature_matcher = None
        fusion = None
    else:
        mock_detector = None
        # Stage 1: Localizer
        localizer = BanknoteLocalizer(
            model_path=localizer_path,
            input_size=(loc_cfg.get("input_width", 640), loc_cfg.get("input_height", 640)),
            target_crop_size=(256, 128),
            conf_threshold=loc_cfg.get("conf_threshold", 0.50),
            iou_threshold=loc_cfg.get("iou_threshold", 0.45),
            preferred_providers=loc_cfg.get("providers", None),
        )

        # Stage 2: Classifier
        classifier = ColorIndependentClassifier(
            model_path=classifier_path,
            input_size=(cls_cfg.get("input_width", 224), cls_cfg.get("input_height", 224)),
            conf_threshold=args.conf or cls_cfg.get("conf_threshold", 0.65),
            preferred_providers=cls_cfg.get("providers", None),
            grayscale=force_grayscale,
            normalization=cls_cfg.get("normalization", "tm"),
        )

        # Verifier A: Numeral Reader
        numeral_reader = OfflineNumeralReader(
            enabled=num_cfg.get("enabled", True),
            min_confidence=num_cfg.get("min_confidence", 0.60),
            valid_denominations=None,
        )

        # Verifier B: Structural Feature Matcher
        feature_matcher = StructuralFeatureMatcher(
            references_dir=references_path,
            enabled=mat_cfg.get("enabled", True),
            min_inlier_ratio=mat_cfg.get("min_inlier_ratio", 0.18),
            min_matches=mat_cfg.get("min_matches", 12),
        )

        # Verifier C: Color Fingerprint Verifier
        color_verifier = ColorVerifier()

        # Fusion Engine
        fusion = DecisionFusionEngine(
            registry=registry,
            weights=fuse_cfg.get("weights", {"classifier": 0.50, "color": 0.25, "numeral": 0.15, "matcher": 0.10}),
            min_decision_confidence=args.conf or fuse_cfg.get("min_decision_confidence", 0.65),
            high_conf_bypass_threshold=fuse_cfg.get("high_conf_bypass_threshold", 0.93),
            min_agreeing_signals=fuse_cfg.get("min_agreeing_signals", 2),
            require_verifier_agreement=fuse_cfg.get("require_verifier_agreement", True),
            disagreement_cooldown_seconds=fuse_cfg.get("disagreement_cooldown_seconds", 4.0),
        )

    # 4. Temporal Stabilizer
    stabilizer = TemporalStabilizer(
        buffer_size=stab_cfg.get("buffer_size", 5),
        min_hits=stab_cfg.get("min_hits", 3),
        min_conf=args.conf or stab_cfg.get("min_conf", 0.68),
        reset_after_misses=stab_cfg.get("reset_after_misses", 8),
    )

    # 5. Video Camera Thread
    logger.info("Initializing camera (index: %d, %dx%d)...", camera_index, cam_w, cam_h)
    try:
        camera = ThreadedCamera(
            camera_index=camera_index,
            width=cam_w,
            height=cam_h,
            fps=cam_cfg.get("fps", 30),
        ).start()
    except Exception as e:
        logger.error("Camera startup failed: %s", e)
        tts.speak_message("camera_error", is_interrupt=True)
        time.sleep(1.0)
        tts.stop()
        sys.exit(1)

    shutdown_event = threading.Event()

    def signal_handler(sig, frame):
        logger.info("Interrupt received. Shutting down cleanly...")
        shutdown_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    tts.speak_message("startup")

    frame_count = 0
    start_time = time.time()
    last_log_time = time.time()
    current_fps = 0.0
    current_latency = 0.0

    window_name = disp_cfg.get("window_name", "Currency Denomination Assistant")
    if show_window and cv2 is not None:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    logger.info("Pipeline active. Grayscale inference: %s | Live debug: %s", force_grayscale, live_debug)

    try:
        while not shutdown_event.is_set():
            ret, raw_frame = camera.read()
            if not ret or raw_frame is None:
                time.sleep(0.005)
                continue

            loop_t0 = time.perf_counter()
            frame_count += 1

            # Color-Invariance Preprocessing
            if force_grayscale:
                gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
                # Replicate to BGR representation for OpenCV visual overlays
                proc_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                proc_frame = raw_frame

            if enable_clahe:
                proc_frame = preprocess_frame(
                    proc_frame,
                    enable_clahe=True,
                    clahe_clip_limit=prep_cfg.get("clahe_clip_limit", 2.0),
                    clahe_tile_grid_size=tuple(prep_cfg.get("clahe_tile_grid_size", [8, 8])),
                )

            # Execution Pipeline
            fused_decisions = []
            display_detections = []
            debug_info = {}

            if args.demo and mock_detector:
                localized_notes, fused_decisions = mock_detector.simulate(proc_frame)
                for note, decision in zip(localized_notes, fused_decisions):
                    display_detections.append(DetectionDisplayAdapter(decision.label, decision.confidence, note.bbox))
            else:
                # Stage 1: Localizer
                localized_notes = localizer.localize(proc_frame) or []

                # Process each localized banknote candidate
                for note in localized_notes:
                    # Stage 2: Classifier (Grayscale-replicated 256x128 crop)
                    cls_result = classifier.classify(note.crop)

                    # Verifier A: Numeral Reader
                    primary_spec = registry.get(cls_result.top_label.split("_")[0]) if "_" in cls_result.top_label else registry.get("INR")
                    num_results = numeral_reader.read_numerals(note.crop, primary_spec)

                    # Verifier B: Structural Feature Matcher
                    mat_results = feature_matcher.match(note.crop, candidate_currency=primary_spec.code if primary_spec else None)

                    # Verifier C: Color Fingerprint Verifier
                    color_result = color_verifier.verify(note.crop)

                    # Physical Aspect Ratio
                    bw = note.bbox[2] - note.bbox[0]
                    bh = note.bbox[3] - note.bbox[1]
                    aspect = max(bw, bh) / (min(bw, bh) + 1e-5)

                    # Fusion Engine with M-of-N Flexible Consensus Gate
                    fused = fusion.fuse(
                        cls_result=cls_result,
                        numeral_results=num_results,
                        match_results=mat_results,
                        color_result=color_result,
                        aspect_ratio=aspect,
                    )
                    fused_decisions.append(fused)

                    if fused.status in ["confirmed", "high_conf_bypass"]:
                        display_detections.append(DetectionDisplayAdapter(fused.label, fused.confidence, note.bbox))

                    # Prepare live debug telemetry
                    if live_debug:
                        top3 = sorted(cls_result.probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
                        top3_str = " ".join([f"{k}:{v:.2f}" for k, v in top3])
                        num_str = f"{num_results[0].value} ({num_results[0].confidence:.2f})" if num_results else "None"
                        mat_str = f"{mat_results[0].denomination} (inliers: {mat_results[0].inlier_ratio:.2f})" if mat_results else "None"
                        col_str = f"{color_result.denomination} ({color_result.color_name})" if color_result and color_result.denomination else "None"
                        debug_info = {
                            "classifier": {"top3": top3_str},
                            "color": col_str,
                            "numeral": num_str,
                            "matcher": mat_str,
                            "fused": f"{fused.label} ({fused.confidence:.2f}) [{','.join(fused.agreeing_checks)}]",
                            "status": fused.status,
                        }

            # Temporal Stabilization
            valid_candidates = [d for d in fused_decisions if d.status in ["confirmed", "high_conf_bypass"]]
            stab_result = stabilizer.update(valid_candidates)

            # Vocalization Dispatch
            if stab_result.event == "denomination" and stab_result.label:
                spoken_text = registry.format_spoken_text(stab_result.label, language=language)
                tts.announce_denomination(stab_result.label, phrase_override=spoken_text)
            elif stab_result.event == "conflict":
                tts.announce_conflict()
            elif any(d.status == "unable_to_read" for d in fused_decisions):
                tts.speak_message("unable_to_read")
            elif not valid_candidates:
                tts.announce_guidance()

            current_latency = (time.perf_counter() - loop_t0) * 1000.0

            # Periodic Telemetry (every 2 seconds)
            now = time.time()
            if now - last_log_time >= 2.0:
                elapsed = now - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0.0
                active_loc_prov = localizer.active_provider if localizer else "Mock"
                active_cls_prov = classifier.active_provider if classifier else "Mock"
                logger.info(
                    "Speed: %.1f FPS | Latency: %.1f ms | Localizer: %s | Classifier: %s",
                    current_fps,
                    current_latency,
                    active_loc_prov,
                    active_cls_prov,
                )
                last_log_time = now

            # Graphical Rendering
            if show_window and cv2 is not None:
                active_speech = tts.get_current_announcement()
                vis_frame = draw_detections(
                    raw_frame,
                    detections=display_detections,
                    fps=current_fps,
                    latency_ms=current_latency,
                    announcement=active_speech,
                    live_debug=live_debug,
                    debug_info=debug_info,
                )
                cv2.imshow(window_name, vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    logger.info("Exit requested via keyboard.")
                    break
                elif args.demo and mock_detector:
                    if key == ord("1"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_10"
                    elif key == ord("2"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_20"
                    elif key == ord("5"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_50"
                    elif key == ord("h"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_100"
                    elif key == ord("t"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_200"
                    elif key == ord("f"):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = "INR_500"
                    elif key == ord("c"):
                        mock_detector.sim_conflict = True
                        mock_detector.active_sim_label = None
                    elif key == ord(" "):
                        mock_detector.sim_conflict = False
                        mock_detector.active_sim_label = None

    finally:
        logger.info("Releasing pipeline resources...")
        camera.stop()
        tts.stop()
        if show_window and cv2 is not None:
            cv2.destroyAllWindows()
        logger.info("Currency Assistant shut down cleanly.")


if __name__ == "__main__":
    cli_args = parse_arguments()
    run_pipeline(cli_args)
