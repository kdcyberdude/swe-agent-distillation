"""Checkpoint-faithful, CPU-only QAT trainability smoke."""

import importlib.util
import json
import unittest
from pathlib import Path
import sys


MODULE = Path(__file__).resolve().parents[1] / "adapters/qat_train.py"
spec = importlib.util.spec_from_file_location("qat_train", MODULE)
qat_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qat_train)
sys.path.insert(0, str(MODULE.parent))
import qat_full_update


class QATTrainProbeTest(unittest.TestCase):
    def test_cuda_rank_mapping_rejects_unallocated_gpu_six(self):
        inventory = json.loads((qat_train.ROOT / "grpo_workstation_lab/inventory/hardware.json").read_text())
        expected = inventory["gpus"][5]
        identity = qat_full_update.assert_rank_identity(
            5, "0000:E1:00.0", expected["uuid"], inventory)
        self.assertEqual(identity["physical_index"], 5)
        with self.assertRaisesRegex(RuntimeError, "expected physical GPU 5"):
            qat_full_update.assert_rank_identity(
                5, inventory["gpus"][6]["pci_bus_id"], inventory["gpus"][6]["uuid"], inventory)

    def test_every_text_weight_maps_to_qat_source(self):
        result = qat_train.plan_full_model(qat_train.BASE)
        self.assertEqual(result["missing_source_tensors"], 0)
        self.assertEqual(result["packed_source_tensors"], 410)
        self.assertEqual(result["lora_parameters"], 43827200)

    def test_real_packed_projection_has_frozen_base_lora_gradient(self):
        result = qat_train.probe_projection(qat_train.BASE)
        self.assertEqual(result["dequantized_shape"], [8192, 5376])
        self.assertEqual(result["lora_rank"], 32)
        self.assertGreater(result["lora_B_grad_norm"], 0)
        self.assertTrue(result["base_unchanged"])
        self.assertFalse(result["full_model_qualified"])


if __name__ == "__main__":
    unittest.main()
