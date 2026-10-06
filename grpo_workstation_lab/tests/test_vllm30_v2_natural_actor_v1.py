"""CPU contract tests for the one-token V2 natural actor."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import vllm30_v2_natural_actor_v1 as actor  # noqa: E402


class NaturalActorTests(unittest.TestCase):
    def test_frozen_request_changes_only_output_limit(self):
        tokenize, natural, ids = actor.frozen_requests()
        original = json.loads((actor.ARCHIVE / "action.request.body").read_bytes())
        self.assertEqual(len(ids), 1302)
        self.assertEqual(natural, dict(original, max_tokens=1))
        self.assertEqual(actor.digest(actor.compact(tokenize)),
                         "7ce1fde72c54aa4cf38cd43bb346b67ec40615f843fdccb99d2b214e770377b2")

    def test_source_mutation_fails_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("action.request.body", "input_manifest.json", "tokenize.request.body"):
                (root / name).write_bytes((actor.ARCHIVE / name).read_bytes())
            with patch.object(actor, "ARCHIVE", root):
                (root / "action.request.body").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "input changed"):
                    actor.frozen_requests()

    def test_join_rejects_missing_native_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "capture").mkdir()
            with patch.object(actor, "OUT", root), self.assertRaisesRegex(
                    ValueError, "exactly one"):
                actor.join({}, {}, 200)

    def test_join_rejects_unbound_worker_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            (capture / "worker-x.json").write_text(json.dumps({"pid": 123}))
            (capture / "terminal-x.json").write_text(json.dumps({"pid": 124}))
            with patch.object(actor, "OUT", root), self.assertRaises(ValueError):
                actor.join({}, {}, 200)


if __name__ == "__main__":
    unittest.main()
