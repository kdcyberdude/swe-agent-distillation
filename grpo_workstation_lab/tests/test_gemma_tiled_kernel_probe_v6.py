"""Same original bounded admission and changed algorithm/source controls."""

import copy
import builtins
import dis
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import gemma_tiled_kernel_probe_v6 as probe
import gemma_tiled_kernel_launch_v6 as parent


import grpo_workstation_lab.tests.test_gemma_tiled_kernel_probe_v2 as fixtures
_fixture = FunctionType(fixtures.AdmissionV2.fixture.__code__, dict(fixtures.__dict__, probe=probe))


class Candidate(unittest.TestCase):
    def test_real_frozen_source_and_pending_review_prevent_parent_admission(self):
        manifest = probe.load(probe.MANIFEST)
        probe.validate(manifest)
        with patch.object(probe, "validate", wraps=probe.validate), \
                patch.object(parent.lease_run, "launch") as called, self.assertRaisesRegex(ValueError, "Independent exact-byte review"):
            parent.launch()
        called.assert_not_called()
        self.assertFalse((probe.OUT / "parent_admission.json").exists())

    def test_precision_contract_original_cases_gates_and_versioned_globals(self):
        manifest = probe.load(probe.MANIFEST)
        for key, value in {"attention_work_dtype": "bfloat16", "bf16_input_output_preserved": False}.items():
            changed = copy.deepcopy(manifest)
            changed[key] = value
            changed["control_sha256"] = probe.control_sha(changed)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "FP32 attention"):
                probe.validate(changed)
        self.assertEqual(probe.CASES, probe.controls.CASES)
        self.assertEqual(probe.GATE, probe.controls.GATE)
        self.assertEqual(probe.SEED, probe.controls.SEED)
        self.assertIs(probe.run.__globals__["validate"], probe.validate)
        self.assertIs(probe.run.__globals__["owned_lease"], probe.owned_lease)
        self.assertIs(parent.launch.__globals__["probe"], probe)
        self.assertIn("gemma_tiled_efficient_training_v2", probe.run.__code__.co_names)
        self.assertEqual(probe.owned_lease.__code__, probe.controls.owned_lease.__code__)

    def test_actual_cuda_run_resolves_numerical_globals_before_tensor_allocation(self):
        import torch
        import gemma_tiled_efficient_training_v2
        names = {i.argval for i in dis.get_instructions(probe.run) if i.opname == "LOAD_GLOBAL"}
        self.assertFalse(names - probe.run.__globals__.keys() - set(vars(builtins)))
        class ReachedTensorAllocation(Exception):
            pass
        gpu = SimpleNamespace(device_count=lambda: 2, set_device=lambda _: None,
            get_device_properties=lambda _: SimpleNamespace(
                uuid=SimpleNamespace(bytes=probe.run.__globals__["uuid"].UUID(probe.GPU_UUIDS[0][4:]).bytes),
                total_memory=32 * 2**30, name="synthetic", major=12, minor=0),
            set_per_process_memory_fraction=lambda *_: None, mem_get_info=lambda _: (8 * 2**30, 32 * 2**30))
        scope = {**probe.run.__globals__, "validate": lambda *_args, **_kwargs: None,
                 "owned_lease": lambda _: {}, "save": lambda *_: None}
        run = FunctionType(probe.run.__code__, scope)
        with ExitStack() as stack:
            for name, value in vars(gpu).items():
                stack.enter_context(patch.object(torch.cuda, name, value))
            stack.enter_context(patch.object(torch, "set_num_threads"))
            stack.enter_context(patch.object(torch, "Generator", side_effect=ReachedTensorAllocation))
            stack.enter_context(patch.object(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=True)))
            stack.enter_context(patch.object(torch.backends.cuda, "allow_fp16_bf16_reduction_math_sdp"))
            with self.assertRaises(ReachedTensorAllocation):
                run(probe.load(probe.MANIFEST))

    def test_actual_run_writer_uses_own_output_and_create_only_publication(self):
        writer = probe.run.__globals__["save"]
        self.assertIs(writer, probe.save)
        self.assertEqual(writer.__globals__["OUT"], probe.OUT)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            with patch.dict(writer.__globals__, OUT=out):
                writer("writer_route_regression.json", {"status": "synthetic_CPU_fixture"})
                self.assertEqual(probe.load(out / "writer_route_regression.json"),
                    {"status": "synthetic_CPU_fixture"})
                with self.assertRaises(FileExistsError):
                    writer("writer_route_regression.json", {})

    def test_actual_helpers_query_new_unit_and_accept_only_new_command(self):
        actual_fields = probe.unit_fields
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            manifest, _, fields, _, _, _, process, _, _ = _fixture(self, Path(temporary), stack)
            manifest.update(attention_work_dtype="float32", bf16_input_output_preserved=True,
                source_numerical_failure={"path": str(probe.controls.OUT / "parent_terminal_summary_v1.json"),
                    "sha256": probe.sha(probe.controls.OUT / "parent_terminal_summary_v1.json")})
            manifest["control_sha256"] = probe.control_sha(manifest)
            probe.CANDIDATE.write_text(json.dumps(manifest))
            review_path = Path(manifest["independent_review"]["artifact_path"])
            review = probe.load(review_path)
            review.update(approval_marker="APPROVED_GEMMATILEDKERNEL6",
                candidate_manifest_sha256=probe.sha(probe.CANDIDATE), control_sha256=manifest["control_sha256"])
            review_path.write_text(json.dumps(review))
            manifest["independent_review"]["artifact_sha256"] = probe.sha(review_path)
            probe.MANIFEST.write_text(json.dumps(manifest))
            digest = probe.sha(probe.MANIFEST)
            for name in ("launch.json", "original_runtime_identity.json", "parent_admission.json"):
                path = probe.OUT / name
                row = probe.load(path)
                if name == "launch.json":
                    row["source_sha256"][str(probe.MANIFEST.relative_to(probe.ROOT))] = digest
                else:
                    row.update(manifest_sha256=digest, control_sha256=manifest["control_sha256"])
                path.write_text(json.dumps(row))
            calls = []
            def shown(argv, **kwargs):
                calls.append(argv)
                return SimpleNamespace(stdout="".join(k + "=" + v + "\n" for k, v in fields.items()))
            with patch.object(probe, "unit_fields", actual_fields), patch.object(probe.subprocess, "run", side_effect=shown):
                probe.validate(manifest, execute=True)
                self.assertEqual(probe.owned_lease(digest)["main_start_ticks"], 123)
                self.assertEqual(calls[0][:4], ["systemctl", "--user", "show", probe.UNIT])
                process.joinpath("cmdline").write_bytes(("\0".join(probe.controls.COMMAND[-3:]) + "\0").encode())
                with self.assertRaisesRegex(ValueError, "Main process command differs"):
                    probe.owned_lease(digest)


if __name__ == "__main__":
    unittest.main()
