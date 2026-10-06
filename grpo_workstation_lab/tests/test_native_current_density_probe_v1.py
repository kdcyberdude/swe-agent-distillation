"""Focused score-origin and positional checks without HTTP, Torch or CUDA."""
import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import native_current_density_probe_v1 as probe


def fixture():
    case = {"prompt": [2, 105], "generated": [10, 11], "action_positions": [2, 3],
        "server_scores": [-2., -3.], "seed": 42}
    body = probe.request_body(case)
    response = {"id": "cmpl-test", "model": probe.MODEL, "choices": [{"index": 0,
        "prompt_token_ids": [2, 105, 10, 11], "token_ids": [12], "finish_reason": "length",
        "stop_reason": None, "prompt_logprobs": [None, {"105": {"logprob": -5.}},
            {"10": {"logprob": -2.}}, {"11": {"logprob": -3.}}],
        "logprobs": {"tokens": ["token_id:2", "token_id:105", "token_id:10", "token_id:11", "token_id:12"],
            "token_logprobs": [None, -5., -2., -3., -4.]}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}
    return case, body, response


class NativeDensityChecks(unittest.TestCase):
    def test_exact_teacher_forced_ids_and_neutral_controls(self):
        case, body, response = fixture()
        self.assertEqual(body["prompt"], [2, 105, 10, 11])
        self.assertEqual({key: body[key] for key in ("max_tokens", "echo", "logprobs", "prompt_logprobs",
            "top_k", "top_p", "temperature", "min_p", "repetition_penalty")},
            {"max_tokens": 1, "echo": True, "logprobs": 0, "prompt_logprobs": 0,
             "top_k": 0, "top_p": 1, "temperature": 1, "min_p": 0, "repetition_penalty": 1})
        before = copy.deepcopy(case)
        parsed = probe.parse_response(case, body, response)
        self.assertEqual(parsed["current_native_prompt_logprobs"], [-2., -3.])
        self.assertEqual(case, before)

    def test_prompt_scores_are_independent_from_stored_behavior(self):
        case, body, response = fixture()
        response["choices"][0]["prompt_logprobs"][2]["10"]["logprob"] = -2.25
        response["choices"][0]["logprobs"]["token_logprobs"][2] = -2.25
        current = probe.parse_response(case, body, response)["current_native_prompt_logprobs"]
        self.assertEqual(current, [-2.25, -3.])
        self.assertEqual(case["server_scores"], [-2., -3.])
        self.assertFalse(probe.parity(current, case["server_scores"])["strict_selected_actions_pass"])

    def test_echo_position_or_raw_prompt_disagreement_is_rejected(self):
        case, body, response = fixture()
        response["choices"][0]["logprobs"]["tokens"][2] = "token_id:11"
        with self.assertRaisesRegex(ValueError, "Echo scores or token positions"):
            probe.parse_response(case, body, response)
        _, _, response = fixture()
        response["choices"][0]["prompt_logprobs"][2]["10"]["logprob"] = -2.25
        with self.assertRaisesRegex(ValueError, "Raw prompt/echo"):
            probe.parse_response(case, body, response)

    def test_only_extra_generated_token_is_bound_to_sampler(self):
        case, body, response = fixture()
        parsed = probe.parse_response(case, body, response)
        requested = {key: body[key] for key in ("temperature", "top_p", "top_k", "min_p",
            "presence_penalty", "frequency_penalty", "repetition_penalty")}
        step = {"native_request_id": "native-test", "request_id": "native-test", "position": 0,
            "sampled_token_id": 12, "raw_model_logprob": -4., "sampling_logprob": -4., "requested": requested}
        terminal = {"kind": "native_terminal", "native_request_id": "native-test",
            "request_id": "cmpl-test", "generated_token_ids": [12], "finish_reason": "length"}
        joined = probe.bind_captured_completion(steps=[step], terminal=terminal,
            request_body=parsed["generated_only_binding_request"],
            response=parsed["generated_only_binding_response"], http_status=200)
        self.assertEqual(joined["raw_model_logprobs"], [-4.])
        self.assertEqual(joined["generated_token_ids"], [12])
        step["raw_model_logprob"] = -4.01
        with self.assertRaisesRegex(ValueError, "HTTP selected token/score differs"):
            probe.bind_captured_completion(steps=[step], terminal=terminal,
                request_body=parsed["generated_only_binding_request"],
                response=parsed["generated_only_binding_response"], http_status=200)

    def test_combined_ceiling_and_all_action_comparison(self):
        case, _, _ = fixture()
        case["prompt"] = [2] * 32766
        with self.assertRaisesRegex(ValueError, "32768"):
            probe.request_body(case)
        with self.assertRaisesRegex(ValueError, "Every selected action"):
            probe.parity([-2.], [-2., -3.])
        result = probe.parity([-.1, -.1], [0., 0.])
        self.assertEqual(result["thresholds_unchanged"], {"mean_abs": .02, "max_abs": .1})
        self.assertFalse(result["strict_selected_actions_pass"])


if __name__ == "__main__":
    unittest.main()
