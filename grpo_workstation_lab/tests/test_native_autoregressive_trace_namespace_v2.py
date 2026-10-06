"""The replacement namespace changes only actor scope and two caller URLs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_autoregressive_trace_namespace_v2 as successor


class NamespaceChecks(unittest.TestCase):
    def test_exact_shared_namespace_and_bounded_caller_rebinding(self):
        bridge = successor.bridge
        original = (bridge.IDENT, bridge.UNIT, bridge.OUT, bridge.REQUEST_ID)
        original_code = successor.verify.run.__code__
        try:
            successor.configure()
            successor.configure()
            self.assertEqual(bridge.IDENT, "RESUMTRACENATIVE5090V2")
            self.assertEqual(bridge.UNIT, "grpo-lab-resumtracenative5090v2.service")
            self.assertEqual(bridge.OUT.name, bridge.IDENT)
            self.assertEqual(bridge.request_body({"prompt": [1], "generated": [2], "seed": 1})["request_id"],
                "resumtrace-native35-v2")
            bound = successor.caller()
            changed = [(a, b) for a, b in zip(original_code.co_consts, bound.__code__.co_consts, strict=True) if a != b]
            self.assertEqual(changed, [
                ("http://127.0.0.1:8033/v1", "http://127.0.0.1:8034/v1"),
                ("http://127.0.0.1:8033/v1/completions", "http://127.0.0.1:8034/v1/completions")])
            self.assertEqual(original_code.co_code, bound.__code__.co_code)
            self.assertIs(bound.__globals__, successor.verify.run.__globals__)
            self.assertIs(successor.verify.run.__code__, original_code)
            bridge.REQUEST_ID = "conflict"
            with self.assertRaisesRegex(ValueError, "Conflicting trace namespace"):
                successor.configure()
        finally:
            bridge.IDENT, bridge.UNIT, bridge.OUT, bridge.REQUEST_ID = original


if __name__ == "__main__":
    unittest.main()
