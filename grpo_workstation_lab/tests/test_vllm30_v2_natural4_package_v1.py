"""CPU-only checks for the frozen NATURAL4 prospective launch package."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ADAPTERS = LAB / "adapters"
sys.path.insert(0, str(ADAPTERS))

import vllm30_v2_natural4_resident_launcher_v1 as launcher
from vllm30_v2_natural4_resident_launcher_v1 import argv, plan, verify_sources
import vllm30_v2_natural4_actor_admission_v1 as admission
from vllm30_v2_natural4_live_witness_v1 import ACTOR_PLAN_SHA
from vllm30_v2_natural4_live_witness_patch_v1 import render_clock_fix

OUT = LAB / "experiments/VLLM30V2NATURAL4"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Natural4Package(unittest.TestCase):
    def test_exact_pins_and_fresh_paths(self):
        p = plan()
        self.assertEqual(p["experiment_id"], "VLLM30V2NATURAL4")
        self.assertEqual(p["artifact_root"], str(OUT))
        self.assertEqual(p["environment"]["PYTHONPATH"].split(":")[0],
                         str(ADAPTERS / "vllm30_v2_activation_site_v5"))
        self.assertEqual(p["environment"]["CUDA_VISIBLE_DEVICES"], "0,1,5")
        self.assertEqual(p["environment"]["TMPDIR"], f"/tmp/grpo-v2n4-u{os.getuid()}")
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
        c = json.loads((LAB / "configs/vllm30_v2_natural4_contract_v1.json").read_text())
        actor = json.loads((OUT / "actor_control_plan.json").read_text())
        gates = json.loads((OUT / "live_gates_plan.json").read_text())
        x = json.loads((OUT / "external_controls_plan.json").read_text())
        self.assertEqual(m["resource_request"]["timeout_seconds"], 900)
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
        self.assertEqual(x["monitor_source_sha256"],
                         sha(LAB / "orchestration/vllm30_v2_natural4_monitor_v1.py"))
        self.assertEqual(gates["witness_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural4_live_witness_v1.py"))
        self.assertEqual(gates["admission_source_sha256"],
                         sha(ADAPTERS / "vllm30_v2_natural4_actor_admission_v1.py"))
        self.assertEqual(ACTOR_PLAN_SHA, sha(OUT / "actor_control_plan.json"))
        self.assertEqual(admission.ACTOR_PLAN_SHA, ACTOR_PLAN_SHA)
        for command in (x["gpu_systemd_command"], x["monitor_command"],
                        x["telemetry_command"], actor["argv"], gates["pre_command"],
                        gates["post_command"]):
            self.assertIn("natural4", " ".join(command).lower())
            self.assertNotIn("natural3", " ".join(command).lower())
        self.assertEqual(x["telemetry_command"][-2:], ["--interval-seconds", "5"])
        self.assertEqual(x["short_tmpdir_cleanup_command"][-1], "--cleanup")

    def test_pre_attestation_failure_blocks_actor(self):
        with patch.object(admission, "check_actor_plan", return_value=({"id": "VLLM30V2NATURAL4"}, "hash")):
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

    def test_clock_repair_bound_to_reviewed_source(self):
        rendered = render_clock_fix()
        actual = (ADAPTERS / "vllm30_v2_natural4_live_witness_v1.py").read_text()
        self.assertEqual(actual, rendered.replace("VLLM30V2NATURAL3", "VLLM30V2NATURAL4")
                         .replace("NATURAL3", "NATURAL4").replace("natural3", "natural4")
                         .replace("vllm30v2natural3", "vllm30v2natural4")
                         .replace("vllm30_v2_activation_v4", "vllm30_v2_activation_v5")
                         .replace("vllm30_v2_capture_tap_v1", "vllm30_v2_capture_tap_v2")
                         .replace("953c72a69ea33e606671c9553bc27bc72b4f76671c2222c909def52a00b0f31d",
                                  ACTOR_PLAN_SHA))
        self.assertIn("time.clock_gettime_ns(7)", actual)


if __name__ == "__main__":
    unittest.main()
