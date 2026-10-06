"""CPU-only checks for the frozen NATURAL6 prospective launch package."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ADAPTERS = LAB / "adapters"
sys.path.insert(0, str(ADAPTERS))
sys.path.insert(0, str(LAB / "orchestration"))

import vllm30_v2_natural6_resident_launcher_v1 as launcher
from vllm30_v2_natural6_resident_launcher_v1 import argv, plan, verify_sources
import vllm30_v2_natural6_actor_admission_v1 as admission
from vllm30_v2_natural6_live_witness_v1 import ACTOR_PLAN_SHA
from vllm30_v2_natural4_boot_clock_v1 import process_start_epoch_ns
from lease_run import systemd_command
import vllm30_v2_natural6_monitor_v1 as monitor
import vllm30_v2_natural6_admission_guard_v1 as guard

OUT = LAB / "experiments/VLLM30V2NATURAL6"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Natural6Package(unittest.TestCase):
    def test_exact_pins_and_fresh_paths(self):
        p = plan()
        self.assertEqual(p["experiment_id"], "VLLM30V2NATURAL6")
        self.assertEqual(p["artifact_root"], str(OUT))
        self.assertEqual(p["environment"]["PYTHONPATH"].split(":")[0],
                         str(ADAPTERS / "vllm30_v2_activation_site_v5"))
        self.assertEqual(p["environment"]["CUDA_VISIBLE_DEVICES"], "0,1,5")
        self.assertEqual(p["environment"]["TMPDIR"], f"/tmp/grpo-v2n6-u{os.getuid()}")
        self.assertEqual(p["argv"], argv())
        self.assertEqual(p["argv"][p["argv"].index("--max-model-len") + 1], "65536")
        self.assertEqual(p["argv"][p["argv"].index("--pipeline-parallel-size") + 1], "3")
        self.assertEqual(len(p["source_sha256"]), len(set(p["source_sha256"])))
        for relative, expected in p["source_sha256"].items():
            self.assertEqual(sha(ROOT / relative), expected, relative)
        self.assertEqual(verify_sources()["sha256"],
                         "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20")
        self.assertNotIn("NATURAL3", json.dumps(p))

    def test_manifest_controls_and_one_token_task(self):
        m = json.loads((OUT / "manifest.json").read_text())
        c = json.loads((LAB / "configs/vllm30_v2_natural6_contract_v1.json").read_text())
        actor = json.loads((OUT / "actor_control_plan.json").read_text())
        gates = json.loads((OUT / "live_gates_plan.json").read_text())
        x = json.loads((OUT / "external_controls_plan.json").read_text())
        self.assertEqual(m["resource_request"]["timeout_seconds"], 900)
        self.assertEqual(m["resource_request"]["timeout_stop_seconds"], 90)
        self.assertEqual(m["resource_request"]["terminal_reservation_seconds_estimate"], 1000)
        self.assertEqual(c["budget"]["wall_seconds_max"], 1000)
        self.assertEqual(c["budget"]["reserved_rtx5090_gpu_seconds_max"], 3000)
        self.assertEqual(x["gpu_systemd_command"], systemd_command(m))
        self.assertIn("--property=TimeoutStopSec=90", x["gpu_systemd_command"])
        self.assertEqual(x["terminal_reservation"]["reserved_rtx5090_gpu_seconds_estimate"], 3000)
        for support in ("monitor_command", "telemetry_command"):
            self.assertIn("--property=MemorySwapMax=0", x[support])
        self.assertEqual(m["resource_request"]["physical_gpu_indices"], [0, 1, 5])
        self.assertEqual(m["resource_request"]["per_gpu_reserve_gib"], 2)
        self.assertEqual(m["resource_request"]["docker_slots"], 0)
        self.assertEqual(c["task_number"], 5)
        self.assertEqual(c["budget"]["natural_generated_tokens_max"], 1)
        self.assertEqual(c["budget"]["memory_swap_max_bytes"], 0)
        self.assertEqual(actor["one_actor_no_retry"], True)
        self.assertEqual(actor["all_pp_native_finish_required"], True)
        self.assertEqual(actor["resident_promotion_cutoff_seconds"], 300)
        self.assertEqual(actor["actor_runtime_seconds_max"], 360)
        self.assertEqual(actor["server_monitor_stop_seconds"], 895)
        self.assertEqual(x["manifest_sha256"], sha(OUT / "manifest.json"))
        self.assertEqual(x["live_gates_sha256"], sha(OUT / "live_gates_plan.json"))
        self.assertEqual(x["admission_guard_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural6_admission_guard_v1.py"))
        self.assertEqual(gates["actor_admission_command"][1],
                         str(ADAPTERS / "vllm30_v2_natural6_admission_guard_v1.py"))
        self.assertEqual(gates["actor_admission_target_command"][1],
                         str(ADAPTERS / "vllm30_v2_natural6_actor_admission_v1.py"))
        self.assertEqual(x["monitor_source_sha256"],
                         sha(LAB / "orchestration/vllm30_v2_natural6_monitor_v1.py"))
        self.assertEqual(gates["witness_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural6_live_witness_v1.py"))
        self.assertEqual(gates["admission_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural6_actor_admission_v1.py"))
        self.assertEqual(ACTOR_PLAN_SHA, sha(OUT / "actor_control_plan.json"))
        self.assertEqual(admission.ACTOR_PLAN_SHA, ACTOR_PLAN_SHA)
        for command in (x["gpu_systemd_command"], x["monitor_command"],
                        x["telemetry_command"], actor["argv"], gates["pre_command"],
                        gates["post_command"]):
            self.assertIn("natural6", " ".join(command).lower())
            self.assertNotIn("natural3", " ".join(command).lower())
        self.assertEqual(x["telemetry_command"][-2:], ["--interval-seconds", "5"])
        self.assertEqual(x["short_tmpdir_cleanup_command"][-1], "--cleanup")

    def test_pre_attestation_failure_blocks_actor(self):
        with patch.object(admission, "check_actor_plan", return_value=({"id": "VLLM30V2NATURAL6"}, "hash")):
            with self.assertRaisesRegex(ValueError, "resident or actor/service unit identity differs"):
                admission.admit(pre={"status": "failed"}, properties={}, members=set(),
                                processes={}, actor_state="inactive", ss_output="", gpu_csv="",
                                health_status=200, models_status=200, models={}, monotonic_now=0)
        self.assertFalse((OUT / "actor_start.json").exists())
        self.assertFalse((OUT / "actor_admission.json").exists())

    def test_changed_pinned_source_fails_before_launch(self):
        with patch.object(launcher, "sha256", return_value="0" * 64):
            with self.assertRaisesRegex(RuntimeError, "pinned source changed"):
                launcher.plan()
        self.assertFalse((OUT / "server_config.json").exists())

    def test_live_source_closure_and_parent_admission_guard(self):
        gates = monitor.require_gate_sources()
        self.assertEqual(sha(OUT / "live_gates_plan.json"), monitor.FROZEN_GATES_SHA256)
        target, raw = guard.checked_admission_bytes(OUT / "actor_admission.json")
        self.assertEqual(target, ADAPTERS / "vllm30_v2_natural6_actor_admission_v1.py")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), gates["admission_source_sha256"])
        with patch.object(monitor, "sha", side_effect=lambda p: "0" * 64 if p.name ==
                          "vllm30_v2_natural6_live_witness_v1.py" else sha(p)):
            with self.assertRaisesRegex(RuntimeError, "gate source changed"):
                monitor.require_gate_sources()
        with patch.object(monitor, "sha", side_effect=lambda p: "0" * 64 if p.name ==
                          "vllm30_v2_natural6_actor_admission_v1.py" else sha(p)):
            with self.assertRaisesRegex(RuntimeError, "gate source changed"):
                monitor.require_gate_sources()

    def test_checked_bytes_reject_mismatch_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.py"
            source.write_bytes(b"print('trusted')\n")
            digest = sha(source)
            self.assertEqual(guard.read_checked(source, digest), source.read_bytes())
            source.write_bytes(b"print('changed')\n")
            with self.assertRaisesRegex(RuntimeError, "SHA differs"):
                guard.read_checked(source, digest)
            link = Path(tmp) / "link.py"
            link.symlink_to(source)
            with self.assertRaises(OSError):
                guard.read_checked(link, sha(source))

    def test_clock_repair_and_legacy_lease_command(self):
        witness = (ADAPTERS / "vllm30_v2_natural6_live_witness_v1.py").read_text()
        self.assertIn("time.clock_gettime_ns(7)", witness)
        self.assertIn("vllm30_v2_natural4_boot_clock_v1", witness)
        self.assertTrue(callable(process_start_epoch_ns))
        manifest = json.loads((OUT / "manifest.json").read_text())
        legacy = json.loads(json.dumps(manifest))
        del legacy["resource_request"]["timeout_stop_seconds"]
        self.assertNotIn("TimeoutStopSec", " ".join(systemd_command(legacy)))
        for bad in (True, 0, -1, 601, 90.0, "90"):
            legacy["resource_request"]["timeout_stop_seconds"] = bad
            with self.assertRaises(ValueError):
                systemd_command(legacy)


if __name__ == "__main__":
    unittest.main()
