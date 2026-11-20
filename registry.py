"""Currency registry and multi-currency specification loader.

Loads currency definitions from YAML files, resolving denominations, localization
phrases, issuer keywords, and aspect ratio priors without hardcoded logic.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import logging
import os
import yaml

logger = logging.getLogger(__name__)


@dataclass
class NumeralRegion:
    """Expected bounding box region for printed denomination digits (normalized 0-1)."""
    name: str
    box: Tuple[float, float, float, float]  # (ymin, xmin, ymax, xmax)
    orientation_deg: List[int] = field(default_factory=lambda: [0])


@dataclass
class CurrencySpec:
    """Specification for a single currency."""
    code: str
    name: str
    symbol: str
    denominations: List[str]
    phrases: Dict[str, Dict[str, str]]  # lang -> {denom: phrase}
    aspect_ratio_range: Tuple[float, float] = (1.8, 2.3)
    issuer_keywords: List[str] = field(default_factory=list)
    digit_whitelist: str = "0123456789"
    numeral_regions: List[NumeralRegion] = field(default_factory=list)

    def get_phrase(self, denomination: str, language: str = "en") -> str:
        """Retrieve spoken phrase for a denomination in the requested language."""
        lang_dict = self.phrases.get(language, self.phrases.get("en", {}))
        return lang_dict.get(denomination, f"{denomination} {self.name}")

    def is_valid_denomination(self, denomination: str) -> bool:
        """Check if denomination belongs to this currency."""
        return denomination in self.denominations


class CurrencyRegistry:
    """Registry managing active currencies and localized speech lookups."""

    def __init__(self, currencies_dir: str = "currencies", active_currencies: Optional[List[str]] = None):
        if not os.path.isabs(currencies_dir) and not os.path.exists(currencies_dir):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(base_dir, currencies_dir)
            if os.path.exists(candidate):
                currencies_dir = candidate

        self.currencies_dir = currencies_dir
        self.currencies: Dict[str, CurrencySpec] = {}
        self.active_currencies: List[str] = [c.upper() for c in active_currencies] if active_currencies else ["INR"]
        self.load_currencies()

    def load_currencies(self) -> None:
        """Load currency definitions from YAML directory."""
        if not os.path.exists(self.currencies_dir):
            logger.warning("Currencies directory not found at '%s'.", self.currencies_dir)
            return

        for filename in os.listdir(self.currencies_dir):
            if not filename.endswith((".yaml", ".yml")):
                continue

            filepath = os.path.join(self.currencies_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)

                if not data or "code" not in data:
                    continue

                code = data["code"].upper()
                num_regions = []
                for nr in data.get("numeral_regions", []):
                    num_regions.append(
                        NumeralRegion(
                            name=nr.get("name", "unnamed"),
                            box=tuple(nr.get("box", [0.0, 0.0, 1.0, 1.0])),
                            orientation_deg=nr.get("orientation_deg", [0]),
                        )
                    )

                spec = CurrencySpec(
                    code=code,
                    name=data.get("name", code),
                    symbol=data.get("symbol", ""),
                    denominations=[str(d) for d in data.get("denominations", [])],
                    phrases=data.get("phrases", {}),
                    aspect_ratio_range=tuple(data.get("aspect_ratio_range", [1.8, 2.3])),
                    issuer_keywords=data.get("issuer_keywords", []),
                    digit_whitelist=data.get("digit_whitelist", "0123456789"),
                    numeral_regions=num_regions,
                )
                self.currencies[code] = spec
                logger.debug("Loaded currency spec for %s (%d denominations)", code, len(spec.denominations))
            except Exception as e:
                logger.error("Failed to parse currency file '%s': %s", filepath, e)

    def get(self, currency_code: str) -> Optional[CurrencySpec]:
        """Get spec for currency code."""
        return self.currencies.get(currency_code.upper())

    def get_all_active(self) -> List[CurrencySpec]:
        """Return list of active currency specifications."""
        return [self.currencies[code] for code in self.active_currencies if code in self.currencies]

    def get_all_active_labels(self) -> List[str]:
        """Return all valid CURRENCY_DENOM labels for active currencies plus unknown."""
        labels = []
        for spec in self.get_all_active():
            for denom in spec.denominations:
                labels.append(f"{spec.code}_{denom}")
        labels.append("unknown")
        return labels

    def parse_label(self, label: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse CURRENCY_DENOM label into (currency, denomination)."""
        if not label or label == "unknown":
            return None, None
        if "_" in label:
            parts = label.split("_", 1)
            return parts[0].upper(), parts[1]
        # Fallback if label is pure denomination
        return "INR", label

    def format_spoken_text(self, label: str, language: str = "en") -> str:
        """Format spoken phrase for a CURRENCY_DENOM label."""
        currency, denom = self.parse_label(label)
        if not currency or not denom:
            return "Unable to identify note"

        spec = self.get(currency)
        if spec:
            return spec.get_phrase(denom, language=language)
        return f"{denom} {currency}"
