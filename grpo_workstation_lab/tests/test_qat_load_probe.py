"""CPU-only admission tests for the leased QAT full-model load probe."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
import sys
sys.path.insert(0, str(ADAPTERS))
spec = importlib.util.spec_from_file_location("qat_load_probe", ADAPTERS / "qat_load_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class LoadProbeAdmissionTest(unittest.TestCase):
    def test_lease_and_exact_mapping_required(self):
        env = {"QAT_LAB_GPU_LEASE": "1", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WORLD_SIZE": "6"}
        with patch.dict(os.environ, env, clear=True):
            probe.require_lease(probe.BASE)
            with self.assertRaisesRegex(RuntimeError, "exact local checkpoint"):
                probe.require_lease(Path("/tmp/other-model"))
        for key, bad in (("QAT_LAB_GPU_LEASE", "0"), ("CUDA_VISIBLE_DEVICES", "0,1,2"),
                         ("CUDA_DEVICE_ORDER", "FASTEST_FIRST"), ("WORLD_SIZE", "3")):
            with patch.dict(os.environ, {**env, key: bad}, clear=True):
                with self.assertRaises(RuntimeError):
                    probe.require_lease(probe.BASE)

    def test_rank_identity_rejects_excluded_gpu_six(self):
        for rank, (bus_id, uuid) in enumerate(probe.EXPECTED_GPUS):
            self.assertEqual(probe.assert_rank_gpu_identity(rank, bus_id, uuid)["uuid"], uuid)
        excluded_bus = "00000000:E2:00.0"
        excluded_uuid = "GPU-de4ab831-1ea8-9d1b-1077-336952bb134c"
        with self.assertRaisesRegex(RuntimeError, "expected physical GPU 5"):
            probe.assert_rank_gpu_identity(5, excluded_bus, excluded_uuid)
        self.assertEqual(probe.canonical_pci_bus_id("0000:01:00.0"), "00000000:01:00.0")

    def test_source_manifest_and_selected_names(self):
        self.assertEqual(probe.source_digest(probe.BASE),
                         "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20")
        self.assertEqual(len(probe.FINGERPRINTS), 3)
        self.assertTrue(all(name.startswith("text_model.layers.") for name in probe.FINGERPRINTS))


if __name__ == "__main__":
    unittest.main()
