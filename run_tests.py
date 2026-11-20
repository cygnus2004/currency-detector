"""Test runner script supporting both standard library execution and pytest."""

import inspect
import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def run_all_tests() -> int:
    try:
        import pytest
        return pytest.main(["-v", "tests"])
    except ImportError:
        print("Note: pytest is not installed. Running test suite using built-in test runner...\n")
        import tests.test_stabilizer as ts
        import tests.test_tts_engine as tt
        import tests.test_utils as tu
        import tests.test_detector as td
        import tests.test_config as tc
        import tests.test_registry as tr
        import tests.test_fusion as tf
        import tests.test_stabilizer_multicurrency as tsm
        import tests.test_color_invariance as tci

        modules = [ts, tt, tu, td, tc, tr, tf, tsm, tci]
        total, passed, failed = 0, 0, 0
        failures = []

        for mod in modules:
            print(f"[{mod.__name__}]")
            for name, obj in inspect.getmembers(mod):
                if name.startswith("test_") and callable(obj):
                    total += 1
                    try:
                        obj()
                        passed += 1
                        print(f"  [PASS] {name}")
                    except Exception as e:
                        failed += 1
                        failures.append((f"{mod.__name__}.{name}", str(e)))
                        print(f"  [FAIL] {name}: {e}")

        print(f"\n==========================================")
        print(f"Results: {passed} passed, {failed} failed out of {total} tests.")
        print(f"==========================================")
        return 1 if failed > 0 else 0

if __name__ == "__main__":
    sys.exit(run_all_tests())
