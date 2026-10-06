"""CPU checks for the separate live-status V9/V5 one-shot manifest."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "openscience_workstation_lab"
CANDIDATE = LAB / "experiments/OPENSCIENCEREALTASKV9QATV5_LEASE/manifest.json"
MANIFEST = LAB / "experiments/OPENSCIENCEREALTASKV9QATV5LIVE1_LEASE/manifest.json"
PROPOSAL = LAB / "configs/openscience_real_task_v9_qatservicev5_live1.json"
sys.path.insert(0, str(LAB / "adapters"))
import run_one_openscience_v9 as runner  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LiveBindingTests(unittest.TestCase):
    def test_only_id_paths_status_parent_differ_from_reviewed_candidate(self):
        old = json.loads(CANDIDATE.read_text())
        new = json.loads(MANIFEST.read_text())
        self.assertEqual(MANIFEST.read_bytes(), PROPOSAL.read_bytes())
        self.assertEqual(new["id"], "OPENSCIENCEREALTASKV9QATV5LIVE1")
        self.assertEqual(new["status"], "independently_reviewed_live_candidate")
        self.assertEqual(new["parent"], old["id"])
        self.assertEqual(new["service_binding"], old["service_binding"])
        old.pop("id")
        new.pop("id")
        old.pop("status")
        new.pop("status")
        old.pop("parent")
        new.pop("parent")
        old_text = json.dumps(old, sort_keys=True).replace(
            "OPENSCIENCEREALTASKV9QATV5", "OPENSCIENCEREALTASKV9QATV5LIVE1")
        self.assertEqual(json.dumps(new, sort_keys=True), old_text)

    def test_exact_service_sources_and_resource_limits(self):
        row = json.loads(MANIFEST.read_text())
        binding = row["service_binding"]
        self.assertEqual(binding["service_id"], "QATSERVICEV5")
        self.assertEqual(binding["service_manifest_sha256"], sha(
            ROOT / "grpo_workstation_lab/experiments/QATSERVICEV5/manifest.json"))
        for relative, expected in binding["source_sha256"].items():
            self.assertEqual(sha(ROOT / relative), expected)
        req = row["resource_request"]
        self.assertEqual(req["uses_live_service"], "grpo-lab-qatservicev5.service")
        self.assertEqual((req["gpu_uuids"], req["ports"], req["docker_slots"]), ([], [], 1))
        self.assertEqual((req["timeout_seconds"], req["timeout_stop_seconds"]), (3600, 90))
        self.assertEqual(req["artifact_root"], str(MANIFEST.parent))
        command = row["command"]
        self.assertEqual(command[command.index("--task-manifest") + 1], str(MANIFEST))
        self.assertEqual(command[command.index("--output-dir") + 1], str(
            LAB / "experiments/OPENSCIENCEREALTASKV9QATV5LIVE1"))
        self.assertIn(str(LAB / "adapters/run_one_openscience_v9.py"), command)
        self.assertIn("GRPO_LAB_BOUNDED_DOCKER=1", command)

    def test_reviewed_runner_and_canonical_task(self):
        self.assertEqual(sha(LAB / "adapters/openscience_live_qat_v9.py"),
                         "5a96e04c8fca03d02617d3b7693f56ea2b29d0d49450955a0392be2c3888a56c")
        self.assertEqual(sha(LAB / "adapters/run_one_openscience_v9.py"),
                         "e494961c15117893e640f90795327c925c0580e55f463eb8a1d3a987834eea22")
        runner.source_gate()
        self.assertEqual(json.loads((ROOT / "benchmarks/task_ids.json").read_text())[8],
                         "fastapi_14492")
        self.assertEqual(runner.INSTANCE, "fastapi_14492")


if __name__ == "__main__":
    unittest.main()
