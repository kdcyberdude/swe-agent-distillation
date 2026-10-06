import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))
import run_one_openscience_v19 as runner
import openscience_live_qat_v19 as live
import test_run_one_openscience_v19 as fixtures

MANIFEST = LAB / "experiments/OPENSCIENCECOHORTV19QATV90TASK04_LEASE/manifest.json"
SERVICE = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV90"


class CompetitionBindingTests(unittest.TestCase):
    def test_actual_entry_constructs_predeclared_24step_900second_plan(self):
        manifest = json.loads(MANIFEST.read_text())
        command = manifest["command"]
        start = command.index(str(ROOT / "openscience_workstation_lab/adapters/run_one_openscience_v19.py"))
        read_text = Path.read_text
        digest = runner.base.sha256
        pending = {SERVICE / name for name in ("server_config.json", "pre_request_attestation.json", "promotion.json")}
        def planned_read(path, *args, **kwargs):
            return read_text(SERVICE / "planned_server_config.json") if path == SERVICE / "server_config.json" else read_text(path, *args, **kwargs)
        with patch.object(sys, "argv", command[start:]), \
                patch.dict("os.environ", {"GRPO_LAB_BOUNDED_DOCKER": "1"}), \
                patch.object(Path, "read_text", planned_read), \
                patch.object(runner.base, "sha256", side_effect=lambda path: "a" * 64 if path in pending else digest(path)), \
                patch.object(runner.live, "await_initial_attestation", side_effect=RuntimeError("CPU sentinel")) as attest, \
                patch.object(runner, "run") as execute:
            with self.assertRaisesRegex(RuntimeError, "CPU sentinel"):
                runner.main()
        execute.assert_not_called()
        plan = attest.call_args.args[0]
        self.assertEqual((plan["context"], plan["max_output"], plan["steps"], plan["deadline"]),
                         (32768, 2048, 24, 900))
        self.assertEqual(plan["task_manifest_path"], str(MANIFEST))

    def test_planned_v9_contract_and_64k_config_rejection_with_fabricated_identity(self):
        task = json.loads(MANIFEST.read_text())
        manifest = json.loads((SERVICE / "manifest.json").read_text())
        config = json.loads((SERVICE / "planned_server_config.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            service = Path(directory) / "QATSERVICEV90"
            service.mkdir()
            manifest["resource_request"]["artifact_root"] = str(service)
            (service / "manifest.json").write_text(json.dumps(manifest))
            (service / "server_config.json").write_text(json.dumps(config))
            task["service_binding"]["service_manifest_sha256"] = live.sha(service / "manifest.json")
            # CPU contract fixtures; these do not attest any running service.
            attestation = {"status": "live_selected_resident_identity_pass",
                "attestation_limit": "selected_resident_bytes_and_quant_structure_not_full_resident_equivalence",
                "unit": "grpo-lab-qatservicev90.service",
                "checkpoint_full_sha256_prior_preflight": live.WEIGHT_SHA,
                "server_config_sha256": live.sha(service / "server_config.json"),
                "service_manifest_sha256": live.sha(service / "manifest.json"),
                "workers": [{}, {}, {}], "invocation_id": "a" * 32, "main_pid": 123}
            (service / "pre_request_attestation.json").write_text(json.dumps(attestation))
            promotion = {"schema_version": 1, "status": "promoted",
                "unit": attestation["unit"], "invocation_id": attestation["invocation_id"],
                "main_pid": 123, "worker_count": 3,
                "attestation_sha256": live.sha(service / "pre_request_attestation.json")}
            self.assertEqual(live.validate_contract(manifest, attestation, config, service,
                             task, promotion), ("QATSERVICEV90", "grpo-lab-qatservicev90.service"))
            changed = copy.deepcopy(config)
            changed["argv"][changed["argv"].index("--max-model-len") + 1] = "65536"
            with self.assertRaisesRegex(RuntimeError, "serving config differs"):
                live.validate_contract(manifest, attestation, changed, service, task, promotion)
            changed_task = copy.deepcopy(task)
            key = next(iter(changed_task["service_binding"]["source_sha256"]))
            changed_task["service_binding"]["source_sha256"][key] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "source pin differs"):
                live.validate_contract(manifest, attestation, config, service, changed_task, promotion)

    def test_wrong_resident_context_rejected_even_when_receipt_rehashed(self):
        fixture = fixtures.LiveServiceTests()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service, state, plan, properties, argv = fixture.fixture(root)
            receipt = next((service / "resident").glob("*.json"))
            row = json.loads(receipt.read_text())
            row["max_model_len"] = 65536
            receipt.write_text(json.dumps(row))
            attestation = service / "pre_request_attestation.json"
            row = json.loads(attestation.read_text())
            for worker in row["workers"]:
                if worker["pid"] == json.loads(receipt.read_text())["pid"]:
                    worker["resident_sha256"] = live.sha(receipt)
            attestation.write_text(json.dumps(row))
            promotion = service / "promotion.json"
            row = json.loads(promotion.read_text())
            row["attestation_sha256"] = live.sha(attestation)
            promotion.write_text(json.dumps(row))
            plan.update(service_attestation_sha256=live.sha(attestation),
                        service_promotion_sha256=live.sha(promotion))
            with fixture.checks(root, state, properties, argv), self.assertRaisesRegex(
                    RuntimeError, "resident"):
                live.attest(plan)

    def test_canonical_task_and_native_source_gate(self):
        runner.source_gate()
        self.assertEqual(json.loads((ROOT / "benchmarks/task_ids.json").read_text())[runner.CANONICAL_NUMBER - 1],
                         runner.INSTANCE)


if __name__ == "__main__":
    unittest.main()
