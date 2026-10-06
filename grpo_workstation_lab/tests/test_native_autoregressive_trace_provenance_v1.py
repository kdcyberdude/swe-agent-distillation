"""Actual all-PP trace provenance fixture, no runtime or sampler actions."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_autoregressive_trace_provenance_v1 as provenance


class AllPPTraceChecks(unittest.TestCase):
    def test_each_rank_requires_actual_prompt_receipt_and_disclaims_sampling(self):
        case = {"prompt": [2, 105], "generated": [10, 11]}
        prompt_sha = hashlib.sha256(json.dumps(case["prompt"], separators=(",", ":")).encode()).hexdigest()
        for rank in (0, 1, 2):
            receipt = {"native_request_id": "cmpl-resumtrace-native35-v1-0-actual", "prompt_sha256": prompt_sha,
                "prompt_token_count": 2, "policy_version": "base", "lora_request": None,
                "loaded_lora_adapter_ids": [], "pid": rank + 100, "pp_rank": rank, "invocation_id": "actual"}
            value = provenance.provenance(receipt, case["prompt"], case)
            self.assertEqual(value["pp_rank"], rank)
            self.assertTrue(value["actual_V5_native_request_receipt_observed"])
            self.assertFalse(value["this_is_per_rank_sampling_evidence"])
            with self.assertRaisesRegex(ValueError, "Actual V5 original prompt"):
                provenance.provenance(receipt, [2, 106], case)


if __name__ == "__main__":
    unittest.main()
