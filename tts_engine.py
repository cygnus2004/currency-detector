"""Non-blocking offline Text-To-Speech (TTS) engine.

Runs on a dedicated background thread with priority queueing, same-note cooldowns,
instantaneous different-note interruption, multilingual phrase dictionaries,
and rate-limited audio accessibility guidance.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import logging
import queue
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None  # type: ignore

try:
    import win32com.client
except ImportError:
    win32com = None  # type: ignore


@dataclass
class SpeechItem:
    """Item queued for vocalization."""
    text: str
    label: Optional[str] = None
    is_interrupt: bool = False
    timestamp: float = 0.0


class BaseTTSBackend(ABC):
    """Abstract interface for offline TTS backends."""

    @abstractmethod
    def speak(self, text: str) -> bool:
        """Synthesize and vocalize text synchronously inside the worker thread."""
        pass

    def stop(self) -> None:
        """Clean up backend resources."""
        pass


class DummyBackend(BaseTTSBackend):
    """Silent backend for headless testing or systems without sound hardware."""

    def __init__(self):
        self.spoken_log: List[str] = []

    def speak(self, text: str) -> bool:
        logger.info("[TTS Mock Spoken]: %s", text)
        self.spoken_log.append(text)
        return True


class WindowsSAPIBackend(BaseTTSBackend):
    """Native Windows SAPI5 Speech Backend (Zero external package dependencies on Windows)."""

    def __init__(self, rate: int = 165, volume: float = 1.0):
        if win32com is None:
            raise ImportError("pywin32 is not installed.")
        self.speaker = None
        self.rate = rate
        self.volume = volume
        self._init_speaker()

    def _init_speaker(self) -> None:
        try:
            # Dispatch SAPI.SpVoice
            self.speaker = win32com.client.Dispatch("SAPI.SpVoice")
            # SAPI Rate is -10 to 10 (normal 0). Map 100-250 wpm to -5 to +5
            sapi_rate = max(-10, min(10, int((self.rate - 160) / 15)))
            self.speaker.Rate = sapi_rate
            self.speaker.Volume = int(max(0.0, min(1.0, self.volume)) * 100)
        except Exception as e:
            logger.warning("Windows SAPI5 voice initialization failed: %s", e)
            self.speaker = None

    def speak(self, text: str) -> bool:
        if self.speaker is None:
            self._init_speaker()
        if self.speaker is None:
            return False
        try:
            # 0 = SVSFDefault (synchronous inside worker thread)
            self.speaker.Speak(text, 0)
            return True
        except Exception as e:
            logger.error("SAPI5 speak failed: %s", e)
            return False


class Pyttsx3Backend(BaseTTSBackend):
    """Offline speech backend utilizing system native speech (SAPI5/NSSpeech/eSpeak)."""

    def __init__(self, rate: int = 165, volume: float = 1.0, voice_id: Optional[str] = None):
        if pyttsx3 is None:
            raise ImportError(
                "pyttsx3 is not installed. Install pyttsx3 or configure a different TTS backend."
            )
        self.rate = rate
        self.volume = volume
        self.voice_id = voice_id
        self.engine = None
        self._init_engine()

    def _init_engine(self) -> None:
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", self.rate)
            self.engine.setProperty("volume", self.volume)
            if self.voice_id:
                self.engine.setProperty("voice", self.voice_id)
        except Exception as e:
            logger.warning("pyttsx3 failed to initialize properly: %s", e)
            self.engine = None

    def speak(self, text: str) -> bool:
        if self.engine is None:
            self._init_engine()
        if self.engine is None:
            return False

        try:
            self.engine.say(text)
            self.engine.runAndWait()
            return True
        except Exception as e:
            logger.error("pyttsx3 speak failed: %s", e)
            # Try reinitializing on next invocation
            self.engine = None
            return False

    def stop(self) -> None:
        if self.engine:
            try:
                self.engine.stop()
            except Exception:
                pass


class EspeakBackend(BaseTTSBackend):
    """Direct subprocess backend invoking espeak or espeak-ng."""

    def __init__(self, rate: int = 165, voice: str = "en"):
        self.rate = rate
        self.voice = voice
        # Check whether espeak or espeak-ng is available
        self.cmd = None
        for binary in ["espeak-ng", "espeak"]:
            try:
                res = subprocess.run([binary, "--version"], capture_output=True, timeout=2)
                if res.returncode == 0:
                    self.cmd = binary
                    break
            except Exception:
                continue

        if self.cmd is None:
            logger.warning("Neither espeak-ng nor espeak found on PATH.")

    def speak(self, text: str) -> bool:
        if not self.cmd:
            return False
        try:
            args = [self.cmd, "-s", str(self.rate), "-v", self.voice, text]
            subprocess.run(args, check=True, timeout=10)
            return True
        except Exception as e:
            logger.error("espeak execution failed: %s", e)
            return False


class PiperBackend(BaseTTSBackend):
    """Optional high-fidelity offline neural TTS using Piper."""

    def __init__(
        self,
        piper_binary: str = "piper",
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
    ):
        self.piper_binary = piper_binary
        self.model_path = model_path
        self.config_path = config_path

    def speak(self, text: str) -> bool:
        if not self.model_path:
            return False
        try:
            cmd = [self.piper_binary, "--model", self.model_path, "--output-raw"]
            if self.config_path:
                cmd.extend(["--config", self.config_path])
            # Pipe audio to aplayer / ffplay / sox
            piper_proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
            player_proc = subprocess.Popen(
                ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw"],
                stdin=piper_proc.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            piper_proc.stdin.write(text.encode("utf-8"))
            piper_proc.stdin.close()
            piper_proc.wait(timeout=10)
            player_proc.wait(timeout=10)
            return True
        except Exception as e:
            logger.error("Piper TTS playback error: %s", e)
            return False


class OfflineTTSEngine:
    """Threaded, non-blocking TTS manager with cooldowns and localization."""

    DEFAULT_PHRASES = {
        "en": {
            "10": "Ten rupees",
            "20": "Twenty rupees",
            "50": "Fifty rupees",
            "100": "One hundred rupees",
            "200": "Two hundred rupees",
            "500": "Five hundred rupees",
            "conflict": "Multiple notes detected, please show one note at a time.",
            "guidance_no_note": "No note detected, please hold the note steady in front of the camera.",
            "startup": "Currency detector ready. Please present a note to the camera.",
            "model_error": "Model failed to load. Please verify the model file.",
            "camera_error": "Camera failed to initialize. Please check video connection.",
        },
        "hi": {
            "10": "दस रुपये",
            "20": "बीस रुपये",
            "50": "पचास रुपये",
            "100": "सौ रुपये",
            "200": "दो सौ रुपये",
            "500": "पाँच सौ रुपये",
            "conflict": "एक से अधिक नोट दिखे हैं, कृपया एक समय में एक ही नोट दिखाएं।",
            "guidance_no_note": "कोई नोट नहीं दिखा, कृपया नोट को कैमरे के सामने स्थिर रखें।",
            "startup": "करेंसी डिटेक्टर तैयार है। कृपया नोट कैमरे के सामने रखें।",
            "model_error": "मॉडल लोड करने में त्रुटि। कृपया मॉडल फ़ाइल की जाँच करें।",
            "camera_error": "कैमरा शुरू नहीं हो सका। कृपया कनेक्शन की जाँच करें।",
        },
    }

    def __init__(
        self,
        backend_name: str = "pyttsx3",
        rate: int = 165,
        volume: float = 1.0,
        voice_id: Optional[str] = None,
        cooldown_seconds: float = 3.0,
        guidance_interval_seconds: float = 12.0,
        min_interval: float = 0.0,
        language: str = "en",
        phrases: Optional[Dict[str, Dict[str, str]]] = None,
    ):
        self.cooldown_seconds = cooldown_seconds
        self.guidance_interval_seconds = guidance_interval_seconds
        self.min_interval = min_interval
        self.language = language
        self.phrases = phrases or self.DEFAULT_PHRASES

        # State tracking
        self.last_spoken_label: Optional[str] = None
        self.last_spoken_time: float = 0.0
        self.last_guidance_time: float = time.time()
        self.current_announcement: Optional[str] = None
        self._lock = threading.Lock()

        # Instantiate backend with automatic fallbacks
        self.backend = self._create_backend(backend_name, rate, volume, voice_id)

        # Worker thread and thread-safe communication queue
        self._queue: queue.Queue[Optional[SpeechItem]] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._speech_worker, name="TTS-Worker-Thread", daemon=True
        )
        self._worker_thread.start()

    def _create_backend(
        self, backend_name: str, rate: int, volume: float, voice_id: Optional[str]
    ) -> BaseTTSBackend:
        if backend_name == "dummy":
            return DummyBackend()

        if backend_name == "espeak":
            b = EspeakBackend(rate=rate, voice=self.language)
            if b.cmd:
                return b
            logger.warning("espeak requested but not available. Falling back to pyttsx3.")

        if backend_name == "piper":
            return PiperBackend()

        # Default: pyttsx3
        if pyttsx3 is not None:
            try:
                return Pyttsx3Backend(rate=rate, volume=volume, voice_id=voice_id)
            except Exception as e:
                logger.warning("Failed to initialize pyttsx3: %s. Trying Windows SAPI / espeak...", e)

        # Windows Native SAPI5 Fallback
        if win32com is not None:
            try:
                sapi = WindowsSAPIBackend(rate=rate, volume=volume)
                if sapi.speaker is not None:
                    logger.info("Using native Windows SAPI5 Speech backend.")
                    return sapi
            except Exception as e:
                logger.debug("Windows SAPI5 fallback failed: %s", e)

        # Fallback to espeak
        espeak_backend = EspeakBackend(rate=rate, voice=self.language)
        if espeak_backend.cmd:
            return espeak_backend

        # Ultimate fallback
        logger.warning("No functioning audio TTS backend found. Falling back to DummyBackend.")
        return DummyBackend()

    def _speech_worker(self) -> None:
        """Worker loop executing speech synthesis off the main video loop."""
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:  # Shutdown sentinel
                self._queue.task_done()
                break

            with self._lock:
                self.current_announcement = item.text

            try:
                self.backend.speak(item.text)
            except Exception as e:
                logger.error("Error vocalizing '%s': %s", item.text, e)
            finally:
                with self._lock:
                    self.current_announcement = None
                self._queue.task_done()

    def get_phrase(self, key: str) -> str:
        """Resolve localized phrase for key."""
        lang_dict = self.phrases.get(self.language, self.phrases.get("en", {}))
        return lang_dict.get(key, key)

    def announce_denomination(self, label: str, force: bool = False, phrase_override: Optional[str] = None) -> bool:
        """Queue a denomination announcement respecting same-note cooldown.

        Args:
            label: Note label, e.g., "10", "INR_500", "USD_20".
            force: Bypass cooldown checks if True.
            phrase_override: Custom spoken text (e.g., from CurrencyRegistry).

        Returns:
            True if queued, False if suppressed by cooldown.
        """
        now = time.time()
        with self._lock:
            # Check minimum interval between any speech events (if configured)
            if not force and self.min_interval > 0:
                if (now - self.last_spoken_time) < self.min_interval:
                    return False

            # Same denomination cooldown check
            if not force and (label == self.last_spoken_label):
                if (now - self.last_spoken_time) < self.cooldown_seconds:
                    return False  # Blocked by cooldown

            # Different denomination: can interrupt immediately
            is_interrupt = (label != self.last_spoken_label)

            phrase = phrase_override if phrase_override else self.get_phrase(label)
            self.last_spoken_label = label
            self.last_spoken_time = now
            # Reset guidance timer whenever a valid note is detected
            self.last_guidance_time = now

            if is_interrupt:
                self._clear_queue()

            self._queue.put(
                SpeechItem(
                    text=phrase,
                    label=label,
                    is_interrupt=is_interrupt,
                    timestamp=now,
                )
            )
            logger.info("Queued announcement: '%s' (Label: %s)", phrase, label)
            return True

    def announce_conflict(self) -> bool:
        """Announce multiple conflicting denominations visible at once."""
        now = time.time()
        with self._lock:
            # Prevent rapid repetition of conflict warnings
            if self.last_spoken_label == "conflict":
                if (now - self.last_spoken_time) < self.cooldown_seconds:
                    return False

            phrase = self.get_phrase("conflict")
            self.last_spoken_label = "conflict"
            self.last_spoken_time = now
            self.last_guidance_time = now

            self._clear_queue()
            self._queue.put(
                SpeechItem(text=phrase, label="conflict", is_interrupt=True, timestamp=now)
            )
            logger.info("Queued conflict announcement: '%s'", phrase)
            return True

    def announce_guidance(self, force: bool = False) -> bool:
        """Provide spoken assistance cue if no note has been recognized for a while."""
        now = time.time()
        with self._lock:
            if not force and (now - self.last_guidance_time) < self.guidance_interval_seconds:
                return False

            phrase = self.get_phrase("guidance_no_note")
            self.last_guidance_time = now

            # Do not interrupt an active note announcement with a guidance cue
            self._queue.put(
                SpeechItem(text=phrase, label="guidance", is_interrupt=False, timestamp=now)
            )
            logger.info("Queued accessibility guidance cue: '%s'", phrase)
            return True

    def speak_message(self, phrase_key_or_text: str, is_interrupt: bool = False) -> None:
        """Speak a status message or error alert."""
        text = self.get_phrase(phrase_key_or_text)
        with self._lock:
            if is_interrupt:
                self._clear_queue()
            self._queue.put(
                SpeechItem(text=text, is_interrupt=is_interrupt, timestamp=time.time())
            )

    def _clear_queue(self) -> None:
        """Purge pending items from queue to enable low-latency interruption."""
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()
        except (queue.Empty, ValueError):
            pass

    def get_current_announcement(self) -> Optional[str]:
        """Return the text currently being vocalized, if any."""
        with self._lock:
            return self.current_announcement

    def stop(self) -> None:
        """Gracefully terminate worker thread and audio backend."""
        self._stop_event.set()
        self._clear_queue()
        self._queue.put(None)  # Sentinel to unblock get()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self.backend.stop()
        logger.info("TTS engine terminated.")
