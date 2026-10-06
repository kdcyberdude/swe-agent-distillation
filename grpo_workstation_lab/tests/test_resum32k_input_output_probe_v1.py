"""Stream token-count controls; no HTTP, service, CUDA or lease operations."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from resum32k_input_output_probe_v1 import consume


class StreamCounts(unittest.TestCase):
    def events(self):
        return [{"choices": [{"index": 0, "prompt_token_ids": [1, 2, 3], "token_ids": [4]}]},
                {"choices": [{"index": 0, "token_ids": [5, 6], "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}}]

    def test_actual_ids_and_usage_are_required(self):
        result = consume(self.events(), [1, 2, 3])
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (3, 3))
        for kind in ("prompt", "missing_ids", "short_output", "usage", "finish"):
            events = self.events()
            if kind == "prompt":
                events[0]["choices"][0]["prompt_token_ids"] = [9, 2, 3]
            elif kind == "missing_ids":
                del events[0]["choices"][0]["prompt_token_ids"]
            elif kind == "short_output":
                events[1]["choices"][0]["token_ids"] = [5]
            elif kind == "usage":
                events[-1]["usage"]["completion_tokens"] = 2
            else:
                events[1]["choices"][0]["finish_reason"] = "stop"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                consume(events, [1, 2, 3])

    def test_duplicate_prompt_and_error_do_not_pass(self):
        events = self.events()
        events[1]["choices"][0]["prompt_token_ids"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            consume(events, [1, 2, 3])
        with self.assertRaises(RuntimeError):
            consume([{"error": "upstream failure"}], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
