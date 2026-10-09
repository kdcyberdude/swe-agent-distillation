import unittest
from pathlib import Path
import tempfile

from energy import counter_delta, historical_energy, integrate_samples


class EnergyTests(unittest.TestCase):
    def test_clips_and_interpolates_boundaries(self):
        row = integrate_samples([(0, 0), (1, 100), (2, 200)], .5, 1.5)
        self.assertAlmostEqual(row["joules"], 100)
        self.assertEqual(row["coverage_fraction"], 1)

    def test_gap_and_missing_boundary_are_not_full_energy(self):
        self.assertIsNone(integrate_samples([(0, 100), (10, 100)], 0, 10)["joules"])
        row = integrate_samples([(1, 100), (2, 100)], 0, 2)
        self.assertIsNone(row["joules"])
        self.assertEqual(row["covered_joules"], 100)
        self.assertEqual(row["coverage_fraction"], .5)

    def test_counter_reset_and_units(self):
        self.assertEqual(counter_delta(1000, 2500), 1.5)
        self.assertIsNone(counter_delta(2500, 1000))
        self.assertIsNone(counter_delta(None, 1000))

    def test_local_csv_timezone_and_excluded_gpu(self):
        from datetime import datetime, timezone
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "power.csv"
            path.write_text("timestamp, uuid, power.draw [W]\n"
                "2026/10/07 12:00:00.000, GPU-a, 100 W\n"
                "2026/10/07 12:00:00.000, GPU-excluded, 999 W\n"
                "2026/10/07 12:00:01.000, GPU-a, 200 W\n"
                "2026/10/07 12:00:01.000, GPU-excluded, 999 W\n")
            start = datetime(2026, 10, 7, 6, 30, tzinfo=timezone.utc).timestamp()
            result = historical_energy(path, start, start + 1, ["GPU-a"])
            self.assertEqual(result["joules"], 150)
            self.assertEqual(set(result["per_gpu"]), {"GPU-a"})


if __name__ == "__main__":
    unittest.main()
