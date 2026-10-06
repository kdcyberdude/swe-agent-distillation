"""CPU faults for the primitive's real snapshot, lease, and numerical guards."""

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
import gemma_efficient_kernel_probe_v1 as probe


class Guards(unittest.TestCase):
    def manifest(self):
        return json.loads(probe.MANIFEST.read_text())

    def test_real_manifest_and_unapproved_execution(self):
        probe.validate(self.manifest())
        with self.assertRaisesRegex(ValueError, "review absent"):
            probe.validate(self.manifest(), execute=True)

    def test_missing_pin_and_changed_controls_rejected(self):
        for field in ("cases", "numerical_gate", "seed", "resource_request", "command", "code_sha256"):
            candidate = copy.deepcopy(self.manifest())
            if field == "cases":
                candidate[field][0][1] += 1
            elif field in ("numerical_gate", "resource_request", "code_sha256"):
                candidate[field] = {}
            elif field == "seed":
                candidate[field] += 1
            else:
                candidate[field] = ["/tmp/unreviewed.py"]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "contract changed"):
                probe.validate(candidate)

    def test_real_launcher_snapshots_entry_and_wrapper(self):
        path = LAB / "orchestration/lease_run.py"
        spec = importlib.util.spec_from_file_location("real_lease_run", path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with tempfile.TemporaryDirectory() as temporary:
            hashes = launcher.snapshot_code(probe.MANIFEST, probe.MANIFEST.read_bytes(),
                                            probe.COMMAND, Path(temporary))
        for relative in ("grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py",
                         "grpo_workstation_lab/adapters/gemma_efficient_attention_v1.py"):
            self.assertEqual(hashes[relative], self.manifest()["code_sha256"][relative])
        self.assertEqual(hashes[str(probe.MANIFEST.relative_to(probe.ROOT))], probe.sha(probe.MANIFEST))

    def test_operator_trace_rejects_missing_backward_and_math(self):
        good = ["aten::_scaled_dot_product_efficient_attention",
                "aten::_scaled_dot_product_efficient_attention_backward"]
        probe.require_backend(good)
        for names in (good[:1], good + ["aten::_scaled_dot_product_attention_math"]):
            with self.assertRaisesRegex(ValueError, "trace missing"):
                probe.require_backend(names)

    def test_gradient_failure_is_not_hidden_by_output_pass(self):
        diffs = {key: {"mean_abs": 0.0, "max_abs": 0.0} for key in ("output", "q", "k", "v")}
        self.assertTrue(probe.passes_gate(diffs))
        for key in diffs:
            bad = copy.deepcopy(diffs)
            bad[key]["max_abs"] = (probe.GATE["output_max_abs_max"] if key == "output"
                                    else probe.GATE["gradient_max_abs_max"]) + 1e-6
            with self.subTest(key=key):
                self.assertFalse(probe.passes_gate(bad))

    def test_nonfinite_scores_rejected(self):
        import torch
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            probe.metrics(torch.tensor([float("nan")]), torch.ones(1))
        self.assertFalse(torch.cuda.is_initialized())

    def lease_fixture(self, root, invocation, source_hash="frozen"):
        lab = root / "grpo_workstation_lab"
        out = lab / "experiments" / probe.RUN_ID
        (lab / "orchestration").mkdir(parents=True)
        out.mkdir(parents=True)
        lease = {"id": probe.RUN_ID, "unit": probe.UNIT, "gpu_uuids": probe.GPU_UUIDS,
                 "ports": [], "docker_slots": 0, "main_pid_at_launch": "27"}
        (lab / "orchestration/state.json").write_text(json.dumps({"active_lab_jobs": [lease]}))
        manifest = out / "manifest.json"
        (out / "launch.json").write_text(json.dumps({
            "stderr": f"Running as unit; invocation ID: {invocation}\n",
            "source_sha256": {str(manifest.relative_to(root)): source_hash}}))
        return lab, out, manifest

    def test_owned_lease_uses_real_snapshot_schema_and_exact_invocation(self):
        a, b = "a" * 32, "b" * 32
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab, out, manifest = self.lease_fixture(root, a)
            for current in (a, b):
                show = f"MainPID=27\nInvocationID={current}\nActiveState=active\n"
                with patch.object(probe, "ROOT", root), patch.object(probe, "LAB", lab), \
                     patch.object(probe, "OUT", out), patch.object(probe, "MANIFEST", manifest), \
                     patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}), \
                     patch.object(probe.os, "getpid", return_value=27), \
                     patch.object(probe.subprocess, "run", return_value=SimpleNamespace(stdout=show)):
                    if current == a:
                        self.assertEqual(probe.owned_lease("frozen")["invocation_id"], a)
                    else:
                        with self.assertRaisesRegex(ValueError, "snapshot differs"):
                            probe.owned_lease("frozen")

    def test_lease_arrival_wait_precedes_cuda(self):
        a = "a" * 32
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab, out, manifest = self.lease_fixture(root, a)
            state_path = lab / "orchestration/state.json"
            ready = state_path.read_text()
            state_path.write_text(json.dumps({"active_lab_jobs": []}))
            def publish(_):
                state_path.write_text(ready)
            show = f"MainPID=27\nInvocationID={a}\nActiveState=active\n"
            with patch.object(probe, "ROOT", root), patch.object(probe, "LAB", lab), \
                 patch.object(probe, "OUT", out), patch.object(probe, "MANIFEST", manifest), \
                 patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}), \
                 patch.object(probe.os, "getpid", return_value=27), patch.object(probe.time, "sleep", side_effect=publish), \
                 patch.object(probe.subprocess, "run", return_value=SimpleNamespace(stdout=show)):
                self.assertEqual(probe.owned_lease("frozen")["manifest_sha256"], "frozen")


if __name__ == "__main__":
    unittest.main()
