import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))
import run_one_openscience_v10 as runner
import openscience_live_qat_v10 as live
import test_run_one_openscience_v10 as fixtures

MANIFEST = LAB / "experiments/OPENSCIENCEREALTASKV10QATV8LIVE1_LEASE/manifest.json"
SERVICE = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV8"


class CompetitionBindingTests(unittest.TestCase):
    def test_actual_v8_contract_and_64k_config_rejection_without_execution(self):
        task = json.loads(MANIFEST.read_text())
        manifest = json.loads((SERVICE / "manifest.json").read_text())
        attestation = json.loads((SERVICE / "pre_request_attestation.json").read_text())
        config = json.loads((SERVICE / "server_config.json").read_text())
        promotion = json.loads((SERVICE / "promotion.json").read_text())
        self.assertEqual(live.validate_contract(manifest, attestation, config, SERVICE,
                         task, promotion), ("QATSERVICEV8", "grpo-lab-qatservicev8.service"))
        changed = copy.deepcopy(config)
        changed["argv"][changed["argv"].index("--max-model-len") + 1] = "65536"
        with self.assertRaisesRegex(RuntimeError, "serving config differs"):
            live.validate_contract(manifest, attestation, changed, SERVICE, task, promotion)
        changed_task = copy.deepcopy(task)
        key = next(iter(changed_task["service_binding"]["source_sha256"]))
        changed_task["service_binding"]["source_sha256"][key] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "source pin differs"):
            live.validate_contract(manifest, attestation, config, SERVICE, changed_task, promotion)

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
        self.assertEqual(json.loads((ROOT / "benchmarks/task_ids.json").read_text())[8],
                         runner.INSTANCE)


if __name__ == "__main__":
    unittest.main()
