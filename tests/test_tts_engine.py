"""Unit tests for Non-blocking Offline TTS Engine and Cooldown Logic."""

import time
from tts_engine import OfflineTTSEngine, DummyBackend


def test_tts_same_denomination_cooldown():
    """Verify that the same denomination is not repeated within the cooldown window."""
    engine = OfflineTTSEngine(backend_name="dummy", cooldown_seconds=0.5)
    try:
        # First announcement should succeed
        assert engine.announce_denomination("100") is True

        # Immediate repeat should be suppressed by cooldown
        assert engine.announce_denomination("100") is False

        # Wait for cooldown to expire
        time.sleep(0.55)

        # Repeating now should succeed
        assert engine.announce_denomination("100") is True
    finally:
        engine.stop()


def test_tts_different_denomination_interrupts_immediately():
    """Verify that a different denomination interrupts immediately without cooldown."""
    engine = OfflineTTSEngine(backend_name="dummy", cooldown_seconds=3.0)
    try:
        # Announce ₹100
        assert engine.announce_denomination("100") is True

        # ₹100 is on cooldown
        assert engine.announce_denomination("100") is False

        # ₹500 should interrupt immediately despite ₹100 cooldown
        assert engine.announce_denomination("500") is True

        # Now ₹500 is on cooldown, but ₹50 can announce immediately
        assert engine.announce_denomination("500") is False
        assert engine.announce_denomination("50") is True
    finally:
        engine.stop()


def test_tts_conflict_announcement():
    """Verify conflict announcement triggers and enforces cooldown."""
    engine = OfflineTTSEngine(backend_name="dummy", cooldown_seconds=0.5)
    try:
        assert engine.announce_conflict() is True
        # Suppressed within cooldown
        assert engine.announce_conflict() is False
    finally:
        engine.stop()


def test_tts_localization_phrases():
    """Verify English and Hindi phrase sets are correctly resolved."""
    engine_en = OfflineTTSEngine(backend_name="dummy", language="en")
    engine_hi = OfflineTTSEngine(backend_name="dummy", language="hi")
    try:
        assert engine_en.get_phrase("100") == "One hundred rupees"
        assert engine_hi.get_phrase("100") == "सौ रुपये"
        assert engine_en.get_phrase("500") == "Five hundred rupees"
        assert engine_hi.get_phrase("500") == "पाँच सौ रुपये"
    finally:
        engine_en.stop()
        engine_hi.stop()


def test_tts_guidance_rate_limiting():
    """Verify spoken guidance cues are heavily rate-limited."""
    engine = OfflineTTSEngine(backend_name="dummy", guidance_interval_seconds=0.4)
    try:
        # First guidance cue succeeds
        assert engine.announce_guidance(force=True) is True

        # Immediate follow-up suppressed
        assert engine.announce_guidance(force=False) is False

        # Wait for guidance interval
        time.sleep(0.45)
        assert engine.announce_guidance(force=False) is True
    finally:
        engine.stop()
