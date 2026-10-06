"""CPU admission, real-launcher and checkpoint-trace faults for tiled probe."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import gemma_tiled_kernel_probe_v1 as probe


class TiledGuards(unittest.TestCase):
    def manifest(self):
        return json.loads(probe.MANIFEST.read_text())

    def test_real_contract_and_unapproved_run_fail_before_torch(self):
        probe.validate(self.manifest())
        with patch.object(probe, "owned_lease", side_effect=AssertionError("Lease reached before approval")):
            with self.assertRaisesRegex(ValueError, "review absent"):
                probe.run(self.manifest())

    def test_frozen_case_chunk_seed_resources_command_and_pin_set(self):
        for key in ("cases", "seed", "query_chunk_tokens", "resource_request", "command", "code_sha256"):
            bad = copy.deepcopy(self.manifest())
            if key in ("seed", "query_chunk_tokens"):
                bad[key] += 1
            elif key == "cases":
                bad[key][0][1] += 1
            else:
                bad[key] = {} if isinstance(bad[key], dict) else []
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "contract changed"):
                probe.validate(bad)

    def test_changed_source_digest_rejected(self):
        bad = self.manifest()
        key = "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py"
        bad["code_sha256"][key] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Pinned source changed"):
            probe.validate(bad)

    def test_actual_launcher_snapshots_entry_backend_and_imported_guard_source(self):
        spec = importlib.util.spec_from_file_location("tiled_lease", LAB / "orchestration/lease_run.py")
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as temporary:
            hashes = launcher.snapshot_code(probe.MANIFEST, probe.MANIFEST.read_bytes(),
                                            probe.COMMAND, Path(temporary))
        for path in ("grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py",
                     "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py",
                     "grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py"):
            self.assertEqual(hashes[path], self.manifest()["code_sha256"][path])
        self.assertEqual(hashes[str(probe.MANIFEST.relative_to(probe.ROOT))], probe.sha(probe.MANIFEST))

    def test_trace_requires_recomputation_and_backward_for_every_tile(self):
        forward = "aten::_scaled_dot_product_efficient_attention"
        backward = "aten::_scaled_dot_product_efficient_attention_backward"
        probe.require_tiled_trace({forward: 4, backward: 2}, tiles=2)
        for counts in ({forward: 2, backward: 2}, {forward: 4, backward: 1},
                       {forward: 4}, {forward: 4, backward: 2, "aten::_scaled_dot_product_attention_math": 1}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                probe.require_tiled_trace(counts, tiles=2)

    def fixture(self, root):
        lab = root / "grpo_workstation_lab"
        out = lab / "experiments" / probe.RUN_ID
        (lab / "orchestration").mkdir(parents=True)
        out.mkdir(parents=True)
        manifest = out / "manifest.json"
        lease = {"id": probe.RUN_ID, "unit": probe.UNIT, "gpu_uuids": probe.GPU_UUIDS,
                 "ports": [], "docker_slots": 0, "main_pid_at_launch": "39"}
        state = lab / "orchestration/state.json"
        state.write_text(json.dumps({"active_lab_jobs": [lease]}))
        (out / "launch.json").write_text(json.dumps({"stderr": "invocation ID: " + "a" * 32,
            "source_sha256": {str(manifest.relative_to(root)): "source"}}))
        return lab, out, manifest, state

    def test_original_invocation_and_pid_not_same_name_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab, out, manifest, _ = self.fixture(root)
            for invocation, pid in (("a" * 32, "39"), ("b" * 32, "39"), ("a" * 32, "40")):
                fields = f"MainPID={pid}\nInvocationID={invocation}\nActiveState=active\n"
                with patch.object(probe, "ROOT", root), patch.object(probe, "LAB", lab), \
                     patch.object(probe, "OUT", out), patch.object(probe, "MANIFEST", manifest), \
                     patch.object(probe.os, "getpid", return_value=39), \
                     patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}), \
                     patch.object(probe.subprocess, "run", return_value=SimpleNamespace(stdout=fields)):
                    if invocation == "a" * 32 and pid == "39":
                        self.assertEqual(probe.owned_lease("source")["invocation_id"], invocation)
                    else:
                        with self.assertRaisesRegex(ValueError, "Original unit"):
                            probe.owned_lease("source")

    def test_missing_lease_times_out_before_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab, out, manifest, state = self.fixture(root)
            state.write_text(json.dumps({"active_lab_jobs": []}))
            with patch.object(probe, "LAB", lab), patch.dict(os.environ,
                    {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}), \
                 patch.object(probe.time, "monotonic", side_effect=[0, 11]):
                with self.assertRaisesRegex(ValueError, "ten seconds"):
                    probe.owned_lease("source")


if __name__ == "__main__":
    unittest.main()
