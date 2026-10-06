"""CPU regression for the isolated V5 sampler warmup exception."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS))

import vllm30_v2_activation_v5 as activation  # noqa: E402
import vllm30_v2_capture_tap_v2 as tap  # noqa: E402
import vllm30_v2_natural4_boot_clock_v1 as clock  # noqa: E402
import vllm30_v2_natural4_live_witness_patch_v1 as witness_patch  # noqa: E402
import vllm30_v2_natural4_patch_v5 as staged_patch  # noqa: E402
import vllm30_v2_natural4_warmup_v1 as warmup  # noqa: E402
import vllm30_v2_resident_hook_v5 as hook  # noqa: E402


class FakeManager:
    def __init__(self):
        self.ids = set()

    def list_adapters(self):
        return self.ids


class WarmupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.receipts = Path(self.temp.name)
        self.receipts.chmod(0o700)
        env = patch.dict(os.environ, {
            "GRPO_LAB_V2_RESIDENT_DIR": str(self.receipts),
            "GRPO_LAB_CAPTURE_DIR": str(self.receipts),
            "INVOCATION_ID": "cpu-fixture",
        })
        env.start()
        self.addCleanup(env.stop)
        for name, value in (("_rank", 2), ("_boot_id", "cpu-boot")):
            item = patch.object(hook, name, return_value=value)
            item.start()
            self.addCleanup(item.stop)
        self.runner = SimpleNamespace(
            lora_manager=FakeManager(), is_last_pp_rank=True)
        resident = {"pid": os.getpid(), "pp_rank": 2,
                    "invocation_id": "cpu-fixture", "policy_version": "base"}
        with patch.object(hook, "capture_base_resident", return_value=resident):
            hook.after_model_load(self.runner)

    def _request(self, req_id="_warmup_0_", *, params=None, ids=None, lora=None):
        if params is None:
            from vllm.sampling_params import SamplingParams
            params = SamplingParams.for_sampler_warmup()
        if ids is None:
            ids = [0, 1]
        return SimpleNamespace(req_id=req_id, prompt_token_ids=ids,
                               prefill_token_ids=ids, num_computed_tokens=0,
                               mm_features=[], pooling_params=None,
                               lora_request=lora, sampling_params=params)

    def test_source_pinned_staged_imports_and_helper_pins(self):
        source_root = Path(__file__).resolve().parents[2] / "benchmarks/.venv/lib/python3.12/site-packages"
        activation.validate_pins(source_root, activation.STAGED)
        activation.validate_lab_helpers(ADAPTERS)
        warmup.check_sources(source_root)
        rendered = staged_patch.render()
        for relative, raw in rendered.items():
            self.assertEqual(raw, (activation.STAGED / relative).read_bytes())
        worker = rendered["vllm/v1/worker/gpu/model_runner.py"].decode()
        output = rendered["vllm/v1/engine/output_processor.py"].decode()
        self.assertEqual(worker.count("vllm30_v2_resident_hook_v5"), 3)
        self.assertEqual(worker.count("vllm30_v2_capture_tap_v2"), 2)
        self.assertIn("from vllm30_v2_capture_tap_v2 import native_terminal", output)
        self.assertIn('getattr(self, "_grpo_v2_warmup_ids", None)', worker)

    def test_isolated_v5_overlay_import_receipts(self):
        root = self.receipts
        for name in ("imports", "capture", "resident"):
            (root / name).mkdir(mode=0o700)
        env = dict(os.environ)
        env.update({
            "PYTHONPATH": f"{ADAPTERS / 'vllm30_v2_activation_site_v5'}:{ADAPTERS}",
            "GRPO_LAB_V2_RESIDENT_ENABLE": "1",
            "GRPO_LAB_V2_IMPORT_DIR": str(root / "imports"),
            "GRPO_LAB_CAPTURE_DIR": str(root / "capture"),
            "GRPO_LAB_V2_RESIDENT_DIR": str(root / "resident"),
            "CUDA_VISIBLE_DEVICES": "",
            "INVOCATION_ID": "cpu-v5-import",
        })
        process = subprocess.run(
            [sys.executable, "-c",
             "import vllm.v1.worker.gpu.model_runner as w; "
             "import vllm.v1.engine.output_processor as o; "
             "print(w.__file__); print(o.__file__)"],
            env=env, capture_output=True, text=True, timeout=40)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip().splitlines(), [
            str(activation.STAGED / "vllm/v1/worker/gpu/model_runner.py"),
            str(activation.STAGED / "vllm/v1/engine/output_processor.py")])
        rows = [json.loads(path.read_text()) for path in (root / "imports").iterdir()]
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["event"] for row in rows},
                         {"overlay_activated", "module_imported"})
        self.assertEqual(len({row["boot_id"] for row in rows}), 1)
        self.assertEqual(len({row["pid"] for row in rows}), 1)
        self.assertEqual({row["invocation_id"] for row in rows}, {"cpu-v5-import"})

    def test_exact_warmup_no_actor_receipts_and_finish(self):
        request = self._request()
        self.assertTrue(warmup.classify_request(request))
        self.assertEqual(hook.before_request(self.runner, request, request.req_id)["event"],
                         "internal_sampler_warmup")
        tap.register(self.runner, request)
        # Must return before touching sampler, event, grammar, or capture writer.
        tap.capture_postprocess(self.runner, SimpleNamespace(req_ids=[request.req_id]),
                                object(), object())
        with patch.object(hook, "capture_after_request", return_value={}) as after:
            result = hook.after_request_finished(self.runner, request.req_id)
        self.assertEqual(result["event"], "internal_sampler_warmup_finished")
        after.assert_called_once()
        self.assertEqual(list(self.receipts.glob("request-*.json")), [])
        self.assertEqual(list(self.receipts.glob("post-request-*.json")), [])
        self.assertEqual(list(self.receipts.glob("worker-*.json")), [])
        self.assertEqual(list(self.receipts.glob("terminal-*.json")), [])
        with self.assertRaisesRegex(ValueError, "not registered"):
            hook.after_request_finished(self.runner, request.req_id)

    def test_unknown_warmup_id_or_params_fails_closed(self):
        from vllm.sampling_params import SamplingParams
        for req_id in ("_warmup_1_", "_warmup_0_x", "_warmup_decode_"):
            with self.subTest(req_id=req_id), self.assertRaisesRegex(ValueError, "unrecognized"):
                hook.before_request(self.runner, self._request(req_id), req_id)
        wrong = SamplingParams.for_sampler_warmup()
        wrong.top_p = 0.8
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            hook.before_request(self.runner, self._request(params=wrong), "_warmup_0_")
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            tap.register(self.runner, self._request(params=wrong))
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            hook.before_request(self.runner, self._request(ids=[0, 2]), "_warmup_0_")
        self.assertFalse(list(self.receipts.glob("request-*.json")))

    def test_zero_adapter_and_unregistered_warmup_enforced(self):
        with self.assertRaisesRegex(ValueError, "has a LoRA"):
            hook.before_request(self.runner, self._request(lora=object()), "_warmup_0_")
        self.runner.lora_manager.ids.add(32)
        with self.assertRaisesRegex(ValueError, "adapter became loaded"):
            hook.before_request(self.runner, self._request(), "_warmup_0_")
        self.runner.lora_manager.ids.clear()
        with self.assertRaisesRegex(ValueError, "not registered"):
            tap.capture_postprocess(self.runner, SimpleNamespace(req_ids=["_warmup_0_"]),
                                    object(), object())
        with self.assertRaisesRegex(ValueError, "external native terminal"):
            tap.native_terminal(SimpleNamespace(request_id="_warmup_0_"), "stop", None)

    def test_ordinary_request_still_strict_and_receipted(self):
        neutral = SimpleNamespace(
            n=1, logprobs=1, temperature=1.0, top_p=1.0, top_k=0,
            min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0,
            repetition_penalty=1.0, allowed_token_ids=None, bad_words=[],
            extra_args=None, logit_bias=None, trace_decode_token_ids=None,
            repetition_detection=None, structured_outputs=None,
            logits_processors=None, min_tokens=0)
        req = self._request("external-1", params=neutral, ids=[10, 20])
        self.assertFalse(warmup.classify_request(req))
        row = hook.before_request(self.runner, req, req.req_id)
        tap.register(self.runner, req)
        self.assertEqual(row["event"], "zero_adapter_request_registered")
        self.assertEqual(self.runner._grpo_v2_requests[req.req_id]["prompt_token_count"], 2)
        self.assertEqual(len(list(self.receipts.glob("request-*.json"))), 1)
        wrong = SimpleNamespace(**vars(neutral))
        wrong.top_p = 0.9
        with self.assertRaisesRegex(ValueError, "only neutral"):
            tap.register(self.runner, self._request("external-2", params=wrong))
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            tap.capture_postprocess(self.runner, SimpleNamespace(req_ids=["_warmup_2_"]),
                                    object(), object())
        with patch.object(tap, "_native_terminal", return_value={"native_request_id": "external-1"}) as terminal:
            row = tap.native_terminal(SimpleNamespace(request_id="external-1"), "stop", None)
        self.assertEqual(row["native_request_id"], "external-1")
        terminal.assert_called_once()

    def test_linux_clock_id7_and_pinned_witness_patch(self):
        self.assertEqual(clock.LINUX_CLOCK_BOOTTIME, 7)
        now = time.clock_gettime_ns(clock.LINUX_CLOCK_BOOTTIME)
        self.assertGreater(now, 0)
        self.assertGreater(time.time_ns(), now)
        for executable in (Path("/usr/bin/python3"), Path(sys.executable)):
            probe = subprocess.run(
                [str(executable), "-c", "import time; print(time.clock_gettime_ns(7))"],
                check=True, capture_output=True, text=True, timeout=5)
            self.assertGreater(int(probe.stdout.strip()), 0)
        self.assertEqual(clock.process_start_epoch_ns(250, wall_ns=10_000_000_000,
                                                    boottime_ns=8_000_000_000, hz=100),
                         4_500_000_000)
        source = witness_patch.render_clock_fix()
        self.assertIn("process_start_epoch_ns(", source)
        self.assertNotIn("time.CLOCK_BOOTTIME", source)
        self.assertEqual(hashlib.sha256(witness_patch.SOURCE.read_bytes()).hexdigest(),
                         witness_patch.SOURCE_SHA256)


if __name__ == "__main__":
    unittest.main()
