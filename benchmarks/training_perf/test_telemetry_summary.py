import csv
from pathlib import Path
import tempfile
import unittest

from telemetry_summary import FIELDS, measured_samples


class TelemetryWindows(unittest.TestCase):
    def test_excludes_setup_warmup_other_gpus_and_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.csv"
            with path.open("w") as file:
                writer = csv.DictWriter(file, fieldnames=["uuid", "utc", *FIELDS])
                writer.writeheader()
                for uuid, second, watts in [("a", 0, 10), ("a", 1, 20), ("a", 3, 100),
                                             ("b", 3, 999), ("a", 4, None), ("a", 6, 15)]:
                    writer.writerow({"uuid": uuid, "utc": f"2026-10-07T00:00:0{second}+00:00", "board_power_watts": watts})
            rank = {"rows": [{"warmup": True, "started_utc": "2026-10-07T00:00:00+00:00", "ended_utc": "2026-10-07T00:00:02+00:00"},
                             {"warmup": False, "started_utc": "2026-10-07T00:00:03+00:00", "ended_utc": "2026-10-07T00:00:05+00:00"}]}
            result = measured_samples(path, rank, "a")
            self.assertEqual(len(result["samples"]), 2)
            self.assertEqual(result["summary"]["board_power_watts"]["mean"], 100)
            self.assertIsNone(result["summary"]["pcie_rx_nvml_kb_s"]["mean"])

    def test_missing_step_boundaries_are_not_invented(self):
        result = measured_samples(Path("absent.csv"), {"rows": [{"warmup": False}]}, "a")
        self.assertIsNone(result["summary"])
        self.assertEqual(result["samples"], [])


if __name__ == "__main__":
    unittest.main()
