"""CPU-only exact selected-token parity and archive admission tests."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import qat_policy_parity as parity


class PolicyParityTest(unittest.TestCase):
    def test_no_grad_selected_path_uses_softcap_before_log_softmax(self):
        import torch
        import sys

        sys.path.insert(0, str(parity.ROOT / "benchmarks"))
        import resum_training as resum

        head = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[80., 0.], [0., 40.], [-30., 0.]]))
            hidden = torch.tensor([[1., 0.], [0., 1.]])
            ids = torch.tensor([2, 1])
            selected = resum.selected_logprobs(hidden, head, ids, torch.tensor([1]),
                                                 chunk_size=1, softcap=30.)
            reference = torch.log_softmax(torch.tanh(head(hidden[:1]) / 30.) * 30., dim=-1)[0, 1]
        self.assertTrue(torch.allclose(selected[0], reference, atol=1e-6))

    def test_first_call_selection_covers_every_archived_action_token(self):
        path = Path(__file__).resolve().parents[1] / "experiments/R0SMOKE/group/prepared_rollouts.json"
        records = json.loads(path.read_text())
        cases = parity.first_call_cases(records)
        self.assertEqual([len(case["input_ids"]) for case in cases],
                         [1511, 1496, 1481, 1481, 1520, 1486])
        self.assertEqual([len(case["positions"]) for case in cases],
                         [179, 164, 149, 149, 188, 154])
        for case in cases:
            self.assertEqual(len(case["positions"]), len(case["old_logprobs"]))

    def test_full_token_comparison_reports_signed_and_absolute_sequence_error(self):
        case = {"rank": 0, "rollout_id": "r", "input_ids": [2, 3, 4, 5],
                "positions": [2, 3], "old_logprobs": [-1.0, -2.0]}
        result = parity.compare_selected(case, [-.99, -2.12])
        self.assertEqual([t["token_id"] for t in result["tokens"]], [4, 5])
        self.assertTrue(math.isclose(result["sequence_signed_logprob_delta"], -.11))
        self.assertTrue(math.isclose(result["sequence_abs_logprob_delta"], .13))
        self.assertFalse(result["within_provisional_tolerance"])
        with self.assertRaisesRegex(ValueError, "every selected token"):
            parity.compare_selected(case, [-.99])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            parity.compare_selected(case, [-.99, math.nan])

    def test_detached_or_empty_source_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rollouts = folder / "prepared_rollouts.json"
            proof = folder / "prepared_rollouts_provenance.json"
            rollouts.write_text("[]")
            proof.write_text(json.dumps({"schema_version": 1,
                                         "source_model_sha256": parity.SOURCE_SHA256,
                                         "output_sha256": parity.sha256(rollouts),
                                         "source_hashes": {}}))
            with self.assertRaisesRegex(ValueError, "Incomplete source"):
                parity.load_archive(rollouts, proof, "base")
            with self.assertRaisesRegex(ValueError, "adjacent provenance"):
                parity.load_archive(folder / "detached.json", proof, "base")

    def test_only_explicit_runner_source_drift_is_diagnostic(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            runner = folder / "run_one.py"
            capture = folder / "training_calls.jsonl"
            runner.write_text("old runner")
            capture.write_text("immutable capture")
            archived = {str(runner.resolve()): parity.sha256(runner),
                        str(capture.resolve()): parity.sha256(capture)}
            runner.write_text("new default-off exact-context runner")
            with self.assertRaisesRegex(ValueError, "run_one.py"):
                parity.verify_source_hashes(archived, runner_path=runner)
            drift = parity.verify_source_hashes(archived, runner_path=runner,
                                                 allow_runner_code_drift=True)
            self.assertEqual(drift["archived_sha256"], archived[str(runner.resolve())])
            self.assertEqual(drift["current_sha256"], parity.sha256(runner))
            self.assertNotEqual(drift["archived_sha256"], drift["current_sha256"])
            capture.write_text("altered capture")
            with self.assertRaisesRegex(ValueError, "training_calls.jsonl"):
                parity.verify_source_hashes(archived, runner_path=runner,
                                            allow_runner_code_drift=True)


if __name__ == "__main__":
    unittest.main()
