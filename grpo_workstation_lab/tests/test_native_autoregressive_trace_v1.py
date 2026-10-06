"""Trace/control/score-origin checks; no service, GPU or HTTP actions."""
import copy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_autoregressive_trace_bridge_v1 as bridge
import native_autoregressive_trace_verify_v1 as verify


def fixture():
    case = {"prompt": [2, 105], "generated": [10, 11], "server_scores": [-9., -8.],
        "action_positions": [2, 3], "seed": 42}
    body = bridge.request_body(case)
    response = {"model": bridge.source.MODEL, "choices": [{"index": 0,
        "prompt_token_ids": case["prompt"], "token_ids": case["generated"],
        "logprobs": {"tokens": ["token_id:10", "token_id:11"], "token_logprobs": [-2., -3.]}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}}
    rows = [{"position": i, "native_request_id": "native-test", "selected_token_id": token,
        "raw_current_model_logprob": score, "forced_replay_not_behavior_sampling": True,
        "forced_replay_sampling_logprob": 0, "old_behavior_scores_used_as_current": False,
        "raw_logits_bytes_unchanged": True, "raw_logits_sha256_before": "same", "raw_logits_sha256_after": "same"}
        for i, (token, score) in enumerate(zip(case["generated"], [-2., -3.]))]
    return case, body, response, copy.deepcopy(rows), rows


class NativeTraceChecks(unittest.TestCase):
    def test_bridge_sets_exact_trace_without_changing_density_controls(self):
        case, body, _, _, _ = fixture()
        request = SimpleNamespace(**{**body, "prompt_logprobs": None})
        params = SimpleNamespace(**{**body, "trace_decode_token_ids": None, "prompt_logprobs": None})
        original = copy.deepcopy(vars(params))
        returned = bridge.attach_trace(request, params, case)
        self.assertEqual(returned.trace_decode_token_ids, [10, 11])
        self.assertEqual({k: v for k, v in vars(returned).items() if k != "trace_decode_token_ids"},
            {k: v for k, v in original.items() if k != "trace_decode_token_ids"})
        request.prompt = [2, 106]
        with self.assertRaisesRegex(ValueError, "exact integer prompt"):
            bridge.attach_trace(request, params, case)

    def test_current_density_comes_from_observed_raw_values_not_forced_or_old(self):
        case, body, response, workers, raw = fixture()
        original = copy.deepcopy(case)
        self.assertEqual(verify.verify_density_rows(case, body, response, workers, raw), [-2., -3.])
        self.assertEqual(case, original)
        self.assertNotEqual(verify.verify_density_rows(case, body, response, workers, raw), [0, 0])
        self.assertNotEqual(verify.verify_density_rows(case, body, response, workers, raw), case["server_scores"])

    def test_changed_raw_logits_and_missing_action_are_rejected(self):
        case, body, response, workers, raw = fixture()
        raw[1]["raw_logits_sha256_after"] = "changed"
        with self.assertRaisesRegex(ValueError, "unchanged-logit proof"):
            verify.verify_density_rows(case, body, response, workers, raw)
        _, _, _, _, raw = fixture()
        with self.assertRaisesRegex(ValueError, "position scope"):
            verify.verify_density_rows(case, body, response, workers[:-1], raw)

    def test_native_logit_observer_rejects_mutation_on_CPU(self):
        import torch
        import native_autoregressive_trace_witness_v1 as witness
        case = {"prompt": [2], "generated": [2]}
        sampler = SimpleNamespace(_grpo_trace_requests={"native": {}},
            req_states=SimpleNamespace(total_len=SimpleNamespace(gpu=torch.tensor([1])),
                prompt_len=SimpleNamespace(gpu=torch.tensor([1]))),
            logprobs_mode="raw_logprobs", needs_logits_processing=[False],
            penalties_state=SimpleNamespace(use_penalty=[False]))
        batch = SimpleNamespace(req_ids=["native"], idx_mapping_np=[0])
        def unchanged(_sampler, logits, _batch):
            return SimpleNamespace(num_sampled=torch.tensor([1]), sampled_token_ids=torch.tensor([[2]]),
                logprobs_tensors=SimpleNamespace(logprob_token_ids=torch.tensor([[2]]),
                    logprobs=torch.log_softmax(logits, -1)[:, 2:3]))
        with patch.object(witness, "_case", case), patch.object(witness.ordinary, "_write", return_value="trace-test.json"):
            witness.observe_native_call(unchanged, sampler, torch.tensor([[0., 1., 2.]]), batch)
            def changed(s, logits, b):
                output = unchanged(s, logits, b)
                logits.add_(1)
                return output
            with self.assertRaisesRegex(ValueError, "byte-identical native CURRENT logits"):
                witness.observe_native_call(changed, sampler, torch.tensor([[0., 1., 2.]]), batch)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
