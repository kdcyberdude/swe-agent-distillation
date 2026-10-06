"""CPU faults for both independently found pre-CUDA admission defects."""

import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import gemma_tiled_kernel_probe_v2 as probe


class AdmissionV2(unittest.TestCase):
    def fixture(self, root, stack):
        actual_root = probe.ROOT
        lab, out = root / "grpo_workstation_lab", root / "grpo_workstation_lab/experiments" / probe.RUN_ID
        out.mkdir(parents=True)
        (lab / "orchestration").mkdir(parents=True)
        (lab / "reports").mkdir()
        for name in probe.SOURCE_FILES:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(actual_root / name, path)
            archive = out / "parent_source_snapshot" / name
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, archive)
        request = dict(probe.REQUEST, artifact_root=str(out))
        for name, value in {"ROOT": root, "LAB": lab, "OUT": out,
                "MANIFEST": out / "manifest.json", "CANDIDATE": out / "candidate_manifest.json",
                "REQUEST": request, "PROC": root / "proc", "CGROUP_ROOT": root / "cgroup"}.items():
            stack.enter_context(patch.object(probe, name, value))
        manifest = copy.deepcopy(probe.load(probe.prior.MANIFEST))
        manifest.update(id=probe.RUN_ID, resource_request=request, command=probe.COMMAND,
            ownership_contract="original_parent_identity_effective_bounds_v2",
            code_sha256={name: probe.sha(root / name) for name in sorted(probe.SOURCE_FILES)})
        manifest["control_sha256"] = probe.control_sha(manifest)
        probe.CANDIDATE.write_text(json.dumps(manifest))
        review = {"decision": "approved", "approval_marker": "APPROVED_GEMMATILEDKERNEL2",
            "run_id": probe.RUN_ID, "candidate_manifest_sha256": probe.sha(probe.CANDIDATE),
            "control_sha256": manifest["control_sha256"], "code_sha256": manifest["code_sha256"]}
        report = lab / "reports/review.json"
        report.write_text(json.dumps(review))
        manifest.update(admission="approved_after_independent_review", independent_review={
            "decision": "approved", "artifact_path": str(report), "artifact_sha256": probe.sha(report)})
        probe.MANIFEST.write_text(json.dumps(manifest))
        manifest_sha = probe.sha(probe.MANIFEST)
        pid, invocation = 39, "a" * 32
        cgroup = "/user.slice/user-1000.slice/user@1000.service/app.slice/" + probe.UNIT
        fields = {"ActiveState": "active", "MainPID": str(pid), "InvocationID": invocation,
            "ControlGroup": cgroup, "CPUQuotaPerSecUSec": "2s", "MemoryMax": str(34 * 2**30),
            "MemorySwapMax": "0", "RuntimeMaxUSec": "5min", "TimeoutStopUSec": "1min 30s",
            "KillMode": "control-group", "Restart": "no", "NRestarts": "0"}
        lease = {"id": probe.RUN_ID, "unit": probe.UNIT, "gpu_uuids": probe.GPU_UUIDS,
            "ports": [], "docker_slots": 0, "artifact_root": str(out), "cpu_threads": 2,
            "host_ram_peak_gib_estimate": 2, "host_ram_reserve_gib": 32,
            "timeout_seconds": 300, "main_pid_at_launch": str(pid)}
        state = lab / "orchestration/state.json"
        state.write_text(json.dumps({"active_lab_jobs": [lease]}))
        launch = {"returncode": 0, "argv": probe.launch_argv(manifest),
            "stderr": "invocation ID: " + invocation,
            "source_sha256": {str(probe.MANIFEST.relative_to(root)): manifest_sha}}
        (out / "launch.json").write_text(json.dumps(launch))
        original = {"main_pid": pid, "main_start_ticks": 123, "invocation_id": invocation,
            "cgroup": cgroup, "unit": probe.UNIT, "manifest_sha256": manifest_sha,
            "control_sha256": manifest["control_sha256"]}
        (out / "original_runtime_identity.json").write_text(json.dumps(original))
        (out / "parent_admission.json").write_text(json.dumps({"manifest_sha256": manifest_sha,
            "control_sha256": manifest["control_sha256"], "code_sha256": manifest["code_sha256"]}))
        process = probe.PROC / str(pid)
        process.mkdir(parents=True)
        process.joinpath("cgroup").write_text("0::" + cgroup + "\n")
        process.joinpath("cmdline").write_bytes(("\0".join(probe.COMMAND[-3:]) + "\0").encode())
        process.joinpath("stat").write_text("39 (python) " + " ".join(["S"] + ["0"] * 18 + ["123"]))
        group = probe.CGROUP_ROOT / cgroup.lstrip("/")
        group.mkdir(parents=True)
        for name, value in {"memory.max": str(34 * 2**30), "memory.swap.max": "0",
                           "memory.swap.current": "0", "cpu.max": "200000 100000"}.items():
            group.joinpath(name).write_text(value + "\n")
        stack.enter_context(patch.object(probe.os, "getpid", return_value=pid))
        stack.enter_context(patch.object(probe.os, "getuid", return_value=1000))
        stack.enter_context(patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}))
        stack.enter_context(patch.object(probe, "unit_fields", side_effect=lambda: fields))
        return manifest, manifest_sha, fields, lease, launch, original, process, group, state

    def test_pending_real_manifest_rejected_before_ownership(self):
        manifest = probe.load(probe.MANIFEST)
        probe.validate(manifest)
        with patch.object(probe, "owned_lease", side_effect=AssertionError("Reached ownership")):
            with self.assertRaisesRegex(ValueError, "review absent"):
                probe.run(manifest)

    def test_approved_binding_and_original_owned_fixture(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            manifest, digest, *_ = self.fixture(Path(temporary), stack)
            probe.validate(manifest, execute=True)
            self.assertEqual(probe.owned_lease(digest)["main_start_ticks"], 123)

    def test_coordinated_source_and_pin_drift_cannot_reuse_review(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            manifest, *_ = self.fixture(Path(temporary), stack)
            name = "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py"
            source = probe.ROOT / name
            source.write_text(source.read_text() + "\n# changed bytes\n")
            manifest["code_sha256"][name] = probe.sha(source)
            manifest["control_sha256"] = probe.control_sha(manifest)
            with self.assertRaisesRegex(ValueError, "does not bind"):
                probe.validate(manifest, execute=True)

    def test_original_effective_unit_bounds_faults(self):
        bad = {"ControlGroup": "/wrong-owner", "MainPID": "40", "InvocationID": "b" * 32,
            "CPUQuotaPerSecUSec": "infinity", "MemoryMax": "infinity", "MemorySwapMax": "infinity",
            "RuntimeMaxUSec": "infinity", "TimeoutStopUSec": "infinity", "KillMode": "process",
            "Restart": "always", "NRestarts": "1"}
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            _, digest, fields, *_ = self.fixture(Path(temporary), stack)
            for key, value in bad.items():
                old = fields[key]
                fields[key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "effective bounds"):
                    probe.owned_lease(digest)
                fields[key] = old

    def test_complete_lease_and_original_launcher_faults(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            _, digest, _, lease, launch, _, _, _, state = self.fixture(Path(temporary), stack)
            for key, value in {"cpu_threads": 999, "host_ram_peak_gib_estimate": 999,
                    "host_ram_reserve_gib": 0, "timeout_seconds": 9000}.items():
                bad = dict(lease, **{key: value})
                state.write_text(json.dumps({"active_lab_jobs": [bad]}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Complete original lease"):
                    probe.owned_lease(digest)
            state.write_text(json.dumps({"active_lab_jobs": [lease]}))
            launch["argv"].append("--property=MemorySwapMax=infinity")
            (probe.OUT / "launch.json").write_text(json.dumps(launch))
            with self.assertRaisesRegex(ValueError, "bounded launcher"):
                probe.owned_lease(digest)

    def test_start_identity_membership_and_cgroup_kernel_bounds(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            _, digest, _, _, _, original, process, group, _ = self.fixture(Path(temporary), stack)
            original["main_start_ticks"] = 124
            (probe.OUT / "original_runtime_identity.json").write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "start identity"):
                probe.owned_lease(digest)
            original["main_start_ticks"] = 123
            (probe.OUT / "original_runtime_identity.json").write_text(json.dumps(original))
            process.joinpath("cgroup").write_text("0::/wrong\n")
            with self.assertRaisesRegex(ValueError, "outside"):
                probe.owned_lease(digest)
            process.joinpath("cgroup").write_text("0::" + original["cgroup"] + "\n")
            for name, bad in {"memory.max": "max", "memory.swap.max": "max",
                    "cpu.max": "max 100000", "memory.swap.current": "1"}.items():
                path = group / name
                old = path.read_text()
                path.write_text(bad)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    probe.owned_lease(digest)
                path.write_text(old)


if __name__ == "__main__":
    unittest.main()
