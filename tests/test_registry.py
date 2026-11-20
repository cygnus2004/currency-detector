"""Unit tests for Currency Registry and Multi-Currency Specifications."""

import os
from registry import CurrencyRegistry, CurrencySpec


def test_currency_registry_loading():
    """Verify registry loads all currency definition files in currencies/."""
    reg = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR", "USD"])
    active_codes = [c.code for c in reg.get_all_active()]

    assert "INR" in active_codes
    assert "USD" in active_codes

    inr_spec = reg.get("INR")
    assert inr_spec is not None
    assert inr_spec.code == "INR"
    assert inr_spec.name == "Indian Rupee"
    assert inr_spec.symbol == "₹"
    assert "500" in inr_spec.denominations
    assert "100" in inr_spec.denominations


def test_registry_spoken_phrase_formatting():
    """Verify spoken text includes currency name and respects language."""
    reg = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR", "USD"])

    phrase_en = reg.format_spoken_text("INR_500", language="en")
    assert phrase_en == "Five hundred rupees"

    phrase_hi = reg.format_spoken_text("INR_500", language="hi")
    assert phrase_hi == "पाँच सौ रुपये"

    usd_phrase = reg.format_spoken_text("USD_20", language="en")
    assert usd_phrase == "Twenty dollars"


def test_registry_label_parsing():
    """Verify CURRENCY_DENOM label parser."""
    reg = CurrencyRegistry(currencies_dir="currencies")

    curr, denom = reg.parse_label("INR_100")
    assert curr == "INR"
    assert denom == "100"

    curr, denom = reg.parse_label("unknown")
    assert curr is None
    assert denom is None
