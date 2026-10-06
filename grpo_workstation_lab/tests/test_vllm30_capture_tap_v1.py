"""CPU-only source and receipt tests; no service/model load."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT))
from grpo_workstation_lab.adapters import vllm30_capture_patch_v1 as patcher
from grpo_workstation_lab.adapters import vllm30_capture_tap_v1 as tap


def fixture():
    request_id = "chatcmpl-cpu-tap"
    params = SamplingParams(temperature=1, top_p=1, top_k=0, min_p=0,
                            logprobs=1)
    meta = SamplingMetadata(
        temperature=torch.tensor([1.]), all_greedy=False, all_random=True,
        top_p=None, top_k=None, generators={}, max_num_logprobs=1,
        no_penalties=True, prompt_token_ids=None,
        frequency_penalties=torch.tensor([0.]),
        presence_penalties=torch.tensor([0.]),
        repetition_penalties=torch.tensor([1.]), output_token_ids=[[]],
        allowed_token_ids_mask=None, bad_words_token_ids={},
        logitsprocs=LogitsProcessors())
    state = SimpleNamespace(sampling_params=params, output_token_ids=[7],
                            num_prompt_tokens=9)
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=[request_id], sampling_metadata=meta),
        requests={request_id: state}, _grpo_lab_capture_ordinary=True,
        sampler=SimpleNamespace(logprobs_mode="raw_logprobs"),
        use_async_scheduling=False)
    output = SimpleNamespace(sampled_token_ids=torch.tensor([[7]]),
                             logprobs_tensors=SimpleNamespace(
                                 logprob_token_ids=torch.tensor([[7]]),
                                 logprobs=torch.tensor([[-0.25]])))
    return runner, output


class TapTest(unittest.TestCase):
    def test_pinned_render_and_no_installed_write(self):
        root = ROOT / "benchmarks/.venv/lib/python3.12/site-packages"
        rendered = patcher.render(root)
        worker = rendered["vllm/v1/worker/gpu_model_runner.py"]
        terminal = rendered["vllm/v1/engine/output_processor.py"]
        self.assertIn("worker_step(self, sampler_output, req_idx", worker)
        self.assertIn("native_terminal(req_state, finish_reason", terminal)
        self.assertIn("self._grpo_lab_capture_ordinary =", worker)
        self.assertEqual(set(rendered), set(patcher.PINS))

    def test_wrong_source_pin_fails(self):
        with self.assertRaisesRegex(ValueError, "SHA256 differs"):
            with tempfile.TemporaryDirectory() as tmp:
                for relative in patcher.PINS:
                    path = Path(tmp) / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("changed")
                patcher.render(tmp)

    def test_worker_native_receipts_and_duplicate_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            with patch.dict(os.environ, {"GRPO_LAB_CAPTURE_DIR": tmp}):
                runner, output = fixture()
                step = tap.worker_step(runner, output, 0, [7], 0)
                self.assertEqual(step["sampling_logprob"], -0.25)
                receipt = json.loads(next(Path(tmp).glob("worker-*.json")).read_text())
                self.assertEqual(receipt["sampled_token_id"], 7)
                with self.assertRaises(FileExistsError):
                    tap.worker_step(runner, output, 0, [7], 0)
                state = SimpleNamespace(
                    detokenizer=SimpleNamespace(output_token_ids=[7]),
                    external_req_id="chatcmpl-cpu-tap",
                    request_id="chatcmpl-cpu-tap")
                terminal = tap.native_terminal(state, "stop", None)
                self.assertEqual(terminal["generated_token_ids"], [7])
                self.assertEqual(len(list(Path(tmp).glob("terminal-*.json"))), 1)

    def test_three_way_join_and_native_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            with patch.dict(os.environ, {"GRPO_LAB_CAPTURE_DIR": tmp}):
                runner, output = fixture()
                step = tap.worker_step(runner, output, 0, [7], 0)
                terminal_state = SimpleNamespace(
                    detokenizer=SimpleNamespace(output_token_ids=[7]),
                    external_req_id="chatcmpl-cpu-tap",
                    request_id="chatcmpl-cpu-tap")
                terminal = tap.native_terminal(terminal_state, "stop", None)
                body = {"model": "fixture", "stream": False, "n": 1,
                        "logprobs": True, "top_logprobs": 1,
                        "return_token_ids": True,
                        "return_tokens_as_token_ids": True,
                        **step["requested"]}
                response = {"id": "chatcmpl-cpu-tap", "model": "fixture",
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "stop_reason": None, "token_ids": [7],
                                         "logprobs": {"content": [
                                             {"token": "token_id:7", "logprob": -.25}]}}],
                            "usage": {"completion_tokens": 1}}
                joined = tap.bind_captured_completion(
                    steps=[step], terminal=terminal, request_body=body,
                    response=response, http_status=200)
                self.assertEqual(joined["status"], "complete_neutral_density")
                altered = dict(terminal, generated_token_ids=[8])
                with self.assertRaisesRegex(ValueError, "cumulative tokens differ"):
                    tap.bind_captured_completion(
                        steps=[step], terminal=altered, request_body=body,
                        response=response, http_status=200)

    def test_reject_discard_and_unclean_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o700)
            with patch.dict(os.environ, {"GRPO_LAB_CAPTURE_DIR": tmp}):
                runner, output = fixture()
                for committed in ([], [8]):
                    with self.subTest(committed=committed), self.assertRaises(ValueError):
                        tap.worker_step(runner, output, 0, committed, 0)
                runner._grpo_lab_capture_ordinary = False
                with self.assertRaisesRegex(ValueError, "ordinary"):
                    tap.worker_step(runner, output, 0, [7], 0)
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_no_world_readable_dir_or_unknown_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)
            runner, output = fixture()
            with patch.dict(os.environ, {"GRPO_LAB_CAPTURE_DIR": tmp}):
                with self.assertRaisesRegex(ValueError, "private"):
                    tap.worker_step(runner, output, 0, [7], 0)
                state = SimpleNamespace(
                    detokenizer=SimpleNamespace(output_token_ids=[7]),
                    external_req_id="x", request_id="x")
                with self.assertRaisesRegex(ValueError, "unknown"):
                    tap.native_terminal(state, "bogus", None)


if __name__ == "__main__":
    unittest.main()
