"""Completion engine-ID mapping regression from saved V1 failure."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_current_density_probe_v2 as probe


class CompletionIDChecks(unittest.TestCase):
    def test_single_completion_index_suffix_is_private_and_exact(self):
        serving = probe.prior.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py"
        binding = {"source_sha256": {str(serving.relative_to(probe.prior.ROOT)): probe.prior.sha(serving)}}
        body = {"prompt": [2, 10], "n": 1}
        response = {"id": "cmpl-observed", "choices": [{"index": 0}]}
        parsed = {"generated_only_binding_response": {"id": "cmpl-observed", "other": "unchanged"}}
        originals = copy.deepcopy((body, response, parsed))
        with patch.object(probe.prior, "native_join", return_value={"joined": True}) as joined:
            result = probe.native_join(binding, body, response, parsed)
        args = joined.call_args.args
        self.assertEqual(args[2]["id"], "cmpl-observed-0")
        self.assertEqual(args[3]["generated_only_binding_response"]["id"], "cmpl-observed-0")
        self.assertEqual((body, response, parsed), originals)
        self.assertFalse(result["completion_request_id_mapping"]["durable_receipts_modified"])
        body["prompt"] = [[2, 10]]
        with self.assertRaisesRegex(ValueError, "single integer prompt"):
            probe.native_join(binding, body, response, parsed)


if __name__ == "__main__":
    unittest.main()
