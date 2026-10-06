"""CPU checks for the fresh V9/V5 one-shot task candidate."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "openscience_workstation_lab"
MANIFEST = LAB / "experiments/OPENSCIENCEREALTASKV9QATV5_LEASE/manifest.json"
PROPOSAL = LAB / "configs/openscience_real_task_v9_qatservicev5_candidate.json"
sys.path.insert(0, str(LAB / "adapters"))
import run_one_openscience_v9 as runner  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BindingTests(unittest.TestCase):
    def test_exact_v5_service_artifacts_and_frozen_v9_runner(self):
        row = json.loads(MANIFEST.read_text())
        binding = row["service_binding"]
        self.assertEqual(binding["service_id"], "QATSERVICEV5")
        self.assertEqual(binding["service_manifest_sha256"], sha(
            ROOT / "grpo_workstation_lab/experiments/QATSERVICEV5/manifest.json"))
        self.assertEqual(binding["service_manifest_sha256"],
                         "99fd79292db5bf6d2f4b774965fe9765c400d7e91f7e31550cdb144572decea3")
        self.assertEqual(set(binding["source_sha256"]), {
            "grpo_workstation_lab/orchestration/qatservicev5_promote.py",
            "grpo_workstation_lab/adapters/qatservicev5_attest.py",
            "grpo_workstation_lab/adapters/qatservicev5_launcher.py"})
        for relative, expected in binding["source_sha256"].items():
            self.assertEqual(sha(ROOT / relative), expected)
        self.assertEqual(sha(LAB / "adapters/openscience_live_qat_v9.py"),
                         "5a96e04c8fca03d02617d3b7693f56ea2b29d0d49450955a0392be2c3888a56c")
        self.assertEqual(sha(LAB / "adapters/run_one_openscience_v9.py"),
                         "e494961c15117893e640f90795327c925c0580e55f463eb8a1d3a987834eea22")

    def test_new_task_identity_and_resource_contract(self):
        row = json.loads(MANIFEST.read_text())
        self.assertEqual(MANIFEST.read_bytes(), PROPOSAL.read_bytes())
        self.assertEqual(row["id"], "OPENSCIENCEREALTASKV9QATV5")
        self.assertEqual(row["status"], "candidate_pending_independent_review")
        req = row["resource_request"]
        self.assertEqual(req["uses_live_service"], "grpo-lab-qatservicev5.service")
        self.assertEqual((req["gpu_uuids"], req["ports"], req["docker_slots"]), ([], [], 1))
        self.assertEqual((req["timeout_seconds"], req["timeout_stop_seconds"]), (3600, 90))
        self.assertEqual(req["artifact_root"], str(MANIFEST.parent))
        command = row["command"]
        self.assertEqual(command[command.index("--task-manifest") + 1], str(MANIFEST))
        self.assertEqual(command[command.index("--service-root") + 1], str(
            ROOT / "grpo_workstation_lab/experiments/QATSERVICEV5"))
        self.assertEqual(command[command.index("--output-dir") + 1], str(
            LAB / "experiments/OPENSCIENCEREALTASKV9QATV5"))
        self.assertIn(str(LAB / "adapters/run_one_openscience_v9.py"), command)
        self.assertIn("GRPO_LAB_BOUNDED_DOCKER=1", command)

    def test_native_source_and_canonical_task_gate(self):
        runner.source_gate()
        self.assertEqual(json.loads((ROOT / "benchmarks/task_ids.json").read_text())[8],
                         "fastapi_14492")
        self.assertEqual(runner.INSTANCE, "fastapi_14492")


if __name__ == "__main__":
    unittest.main()
