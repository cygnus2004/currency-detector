"""Unit tests for Configuration Loading and Validation."""

import os
from detect import load_config


def test_config_yaml_loading():
    """Verify config.yaml loads valid schema and required keys."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    cfg = load_config(config_path)

    assert "active_currencies" in cfg
    assert "localizer" in cfg
    assert "classifier" in cfg
    assert "camera" in cfg
    assert "preprocessing" in cfg
    assert "stabilizer" in cfg
    assert "tts" in cfg
    assert "display" in cfg

    # Verify active currencies
    assert "INR" in cfg.get("active_currencies", [])

    # Verify threshold defaults
    assert cfg["stabilizer"].get("min_hits") == 3
    assert cfg["stabilizer"].get("buffer_size") == 5

    # Verify classifier input dimensions match exported ONNX model
    assert cfg["classifier"].get("input_width") == 224
    assert cfg["classifier"].get("input_height") == 224
    assert isinstance(cfg.get("grayscale_inference"), bool)


def test_missing_config_returns_empty_dict():
    """Verify loading non-existent config file returns empty dict gracefully."""
    cfg = load_config("non_existent_config.yaml")
    assert isinstance(cfg, dict)
    assert len(cfg) == 0
